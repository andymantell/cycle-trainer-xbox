# build_med.py - the farmhouses of the two Mediterranean stages, textured and modelled in full (they stand
# 10 m from the trail):
#
#     farmhouse   a Val d'Orcia podere (the Tuscan stage's house, in its villages and alone on the hilltops at the
#                 end of a white road): two storeys of limestone rubble patched with brick, the old ochre intonaco
#                 flaking off it; a low roof of coppi over rafters; a colombaia (dovecote tower) rising above one
#                 end with its flight holes and pyramid roof; the outside stair up the front to a loggia under
#                 the roof's catslide, the store under its landing; an arched cart door in the tower's foot;
#                 louvred green persiane; a brick chimney under its own little roof; lemon trees in tubs,
#                 geraniums on the stair's parapet, the winter's wood stacked behind.
#     mas_0       a Provencal mas (the lavender stage's): a long two-storey house of pale limestone, what is left of
#                 its lime render clinging under the eaves; a roof of tuiles canal on a two-row genoise; plank
#                 shutters in faded blue with their Z battens showing when folded back; the north wall almost
#                 blind; a lower barn (remise) with its arched cart door on the east end, the roof stepping down
#                 to it; before the south front a treille (vine trellis) on stone pillars over a flagged terrace,
#                 a stone bassin fed by a spout.
#     mas_1       the same country's house in ochre render with pale bands round its openings, lavender-grey
#                 shutters, and a pigeonnier on its west end: the single-pitch tower of the Luberon, its three
#                 walls rising above the roof against the mistral, a band of glazed tiles to stop the rats, the
#                 flight holes over their ledge; a vine on a wire along the front, a bench, pots of lavender.
#
# Each house has its own atlas, of its own name (the two mas are too long to share one at a centimetre and a
# half to the texel). Each has a "_mid" twin (the same
# outline and footing in a fifth of the triangles) and a flat-coloured "_far" twin. Built with build_buildings.py's
# kit (its Layer, Atlas, Mesh, Wall and Far: each wall painted whole as an elevation, the geometry cutting the
# openings into it), and with its conventions: Y up, metres, origin at the base centre on the ground, the front
# (the door) towards +Z; one mesh / one primitive per .glb with POSITION, NORMAL, TEXCOORD_0, material
# "plant:<atlas>", no images embedded; DirectX normal maps; baseColorFactor = the mean linear colour of the
# atlas's opaque texels. Every wall runs on 0.8 m below y = 0 (FT): the houses stand on slopes.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_med.py              # textures + models + previews + check
#     python3 -I tools/buildings/build_med.py textures     # only the atlases
#     python3 -I tools/buildings/build_med.py models       # only the .glb files
#     python3 -I tools/buildings/build_med.py previews     # only the preview renders
#     python3 -I tools/buildings/build_med.py check        # verify the written files
#     python3 -I tools/buildings/build_med.py mas_0 ...    # any step, only for these houses
#     python3 -I tools/buildings/build_med.py street       # the plans of each country along a lane, into /tmp/prev-variants
#
# Each house has other plans besides (farmhouse_1-3 on farmhouse's atlas; mas_2 on mas_0's, mas_3 on mas_1's):
# see "the other plans" below. They add models and previews, never textures.
#
# Output (relative to the repo root):
#     game/assets/models/{farmhouse,mas_0,mas_1}{,_mid,_far}.glb
#     game/assets/plants/textures/{farmhouse,mas_0,mas_1}_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/{farmhouse,mas_0,mas_1}.png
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
from build_buildings import (Atlas, Far, Layer, Mesh, V, Wall, boards, ct_flat, ct_leaf, foot, lathe, log_ends, mix, palette,  # noqa: E402
                             plank_door, plaster, stonework, streaks, window)
from build_plants import blur, rgb, smoothstep, unit  # noqa: E402

TEX, PREV, MODEL_DIR, S = bp.TEX, bp.PREV, bp.MODEL_DIR, bb.S
FT = 0.8  # how far the walls run on below y = 0
BUDGET, MID_BUDGET, FAR_BUDGET = 8000, 1500, 60
ROW = 0.22  # a roof's rows of tiles: from one cover tile to the next
EXPO = 0.36  # how much of a tile shows, down the slope
TC, TH = 0.075, 0.055  # a cover tile's half width and its height
RB = 0.06  # the tiles' bed (and its thickness) above the wall's top, at the wall's face
UP = V(0, 1, 0)


def hsh(a, b, s=0.0):
    """A random number in 0..1 for each cell (a, b)."""
    return np.abs(np.modf(np.sin(a * 12.9898 + b * 78.233 + s * 37.719) * 43758.5453)[0])


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def canal_tiles(L, cols, age=1.0, yellow=0.5, moss=None):
    """A roof of coppi / tuiles canal seen square on: rows of cover tiles ROW apart (they run up the picture),
    the pans in the channels between them, every tile lapping the one below; a century of lichen."""
    X, Y = L.X, L.Y
    ones = np.ones_like(L.hgt)
    k = np.floor(X / ROW)
    ax = np.abs((X / ROW - k - 0.5) * ROW)
    oc = hsh(k, 1.0) * EXPO
    jc = np.floor((Y + oc) / EXPO)
    fc = (Y + oc) / EXPO - jc
    cw = TC * (1.0 - 0.10 * fc) + 0.005 * (hsh(k, jc, 2.0) - 0.5)  # (tapered: the wide end down)
    cover = smoothstep(cw + 0.005, cw - 0.005, ax)
    ccol = palette(cols, hsh(k, jc, 3.0)) * (1 + 0.18 * (hsh(k, jc, 4.0) - 0.5))[..., None]
    chgt = 0.026 * np.sqrt(np.clip(1 - (ax / np.maximum(cw, 1e-3)) ** 2, 0, 1)) + 0.010 * (1 - fc)
    kp = np.floor(X / ROW + 0.5)
    op = hsh(kp, 5.0) * EXPO
    jp = np.floor((Y + op) / EXPO)
    fp = (Y + op) / EXPO - jp
    pcol = palette(cols, hsh(kp, jp, 6.0)) * (0.84 + 0.14 * (hsh(kp, jp, 7.0) - 0.5))[..., None]
    dp = np.clip((ROW / 2 - ax) / (ROW / 2 - TC + 0.02), 0, 1)
    phgt = -0.012 * (1 - dp ** 2) + 0.006 * (1 - fp)
    L.put(ones, mix(pcol, ccol, cover), mix(phgt, chgt, cover), 0.84)
    L.shade((1 - cover) * smoothstep(0.90, 1.0, fp), 0.35)  # under the tail of the tile above
    L.shade(cover * smoothstep(0.93, 1.0, fc), 0.42)
    L.col = L.col * (1 + 0.10 * cover * smoothstep(0.14, 0.0, fc))[..., None]  # a tail's lit lip
    L.shade((1 - cover) * smoothstep(TC + 0.04, TC, ax), 0.38, 0.4)  # in the covers' lee
    big, st = L.noise(1.2), streaks(L, 0.06, 1.6)
    L.col = L.col * (1 + 0.07 * big + 0.06 * st)[..., None]
    L.tint((1 - cover) * smoothstep(-0.4, 1.0, L.noise(0.3, beta=1.6)), rgb(92, 78, 60), 0.42 * age)  # what lies in the channels
    L.tint(smoothstep(0.6, 1.4, L.noise(0.12, beta=1.3) + 0.3 * big) * (0.35 + 0.65 * cover), rgb(198, 194, 176), 0.5 * age)  # grey lichen
    L.tint(smoothstep(0.9, 1.7, L.noise(0.2, beta=1.5) + 0.4 * st), rgb(76, 68, 60), 0.42 * age)  # black
    L.tint(smoothstep(1.25, 1.85, L.noise(0.05, beta=1.0)) * cover, rgb(216, 178, 72), 0.65 * yellow)  # and the yellow that likes the sun
    if moss is not None:
        L.tint((1 - cover) * smoothstep(0.4, 1.3, L.noise(0.25, beta=1.5) + 0.8 * smoothstep(1.0, 0.0, Y)), moss, 0.45)
    L.ao = 1 - 0.3 * (1 - cover)


def ridge_tiles(L, cols, mortar, n, seg):
    """n ridge tiles side by side, each `seg` long (u along the ridge), bedded in mortar."""
    cell = np.floor(L.X / seg)
    fx = L.X / seg - cell
    L.mat(np.ones_like(L.hgt), plaster(L, cols[0], cols[1], 0.25, 0.002, 0.002))
    L.col = L.col * (1 + 0.14 * np.sin(cell * 12.9898))[..., None]
    L.shade(smoothstep(0.9, 1.0, fx), 0.4)
    L.col = L.col * (1 + 0.1 * smoothstep(0.1, 0.0, fx))[..., None]
    L.put(np.maximum(smoothstep(0.035, 0.012, L.Y), smoothstep(L.hm - 0.035, L.hm - 0.012, L.Y)) * 0.85, mortar, -0.002, 0.9)
    L.tint(smoothstep(0.5, 1.3, L.noise(0.15, beta=1.3)), rgb(198, 194, 176), 0.5)
    L.tint(smoothstep(1.1, 1.7, L.noise(0.06, beta=1.0)), rgb(216, 178, 72), 0.6)
    L.tint(smoothstep(0.9, 1.6, L.noise(0.2, beta=1.4)), rgb(76, 68, 60), 0.4)


def tile_end(L, col, plug=None):
    """The mouth of a cover tile at the eaves: its edge, the dark under it (or the mortar it is stopped with)."""
    d = np.hypot((L.X - L.wm / 2) / (L.wm / 2), L.Y / L.hm)
    L.put(np.ones_like(L.hgt), col * (1 + 0.08 * L.noise(0.05, beta=1.0))[..., None], 0.0, 0.85)
    inner = smoothstep(0.80, 0.70, d)
    if plug is None:
        L.put(inner, rgb(22, 17, 14), -0.02, 0.95, 0.3)
    else:
        L.put(inner, plug * (1 + 0.08 * L.noise(0.03, beta=1.0))[..., None], -0.004, 0.92, 0.8)


def eave_edge(L, col, n):
    """The tiles' bed seen from in front along the eaves: the pans' ends, the dark between."""
    k = np.floor(L.X / ROW + 0.5)
    ax = np.abs(L.X - k * ROW)  # from the middle of a channel
    L.put(np.ones_like(L.hgt), rgb(30, 24, 20), -0.01, 0.95, 0.4)
    lip = smoothstep(0.012, 0.0, np.abs(L.Y - (0.018 + 0.9 * ax ** 2 / 0.09)) - 0.009) * (ax < ROW / 2 - 0.03)
    L.put(lip, col * (0.9 + 0.2 * hsh(k, 9.0))[..., None], 0.004, 0.85, 0.9)
    L.put(smoothstep(L.hm - 0.02, L.hm - 0.008, L.Y), col * 0.8, 0.0, 0.85, 0.8)


def shutter_louvre(L, x0, y0, x1, y1, c, seed):
    """A Tuscan persiana: slats in a frame, a rail across the middle; the green gone chalky, flaking low down."""
    m = L.rect(x0, y0, x1, y1, 0.6)
    c = np.asarray(c, np.float32)
    st = 0.05
    inner = L.rect(x0 + st, y0 + st, x1 - st, y1 - st, 0.6)
    ym = (y0 + y1) / 2
    slat = inner * (1 - L.rect(x0, ym - 0.035, x1, ym + 0.035, 0.6))
    ph = ((L.Y - y0) / 0.062) % 1.0
    n = L.noise(0.3, beta=1.6)
    col = c[None, None, :] * ((1 + 0.08 * n) * (1 - slat * 0.5 * smoothstep(0.5, 1.0, ph) + slat * 0.14 * smoothstep(0.3, 0.0, ph)))[..., None]
    L.shade(np.clip(blur(m, 2.0) - m, 0, 1) * 2, 0.35)
    L.put(m, col, 0.014 * (1 - slat) + slat * 0.010 * (1 - ph), 0.6, 1.0)
    L.tint(m * smoothstep(0.2, 1.4, L.noise(0.5, beta=2.0)), rgb(150, 166, 140), 0.3)  # chalked by the sun
    peel = smoothstep(1.0, 1.6, L.noise(0.1, beta=1.4) + 0.7 * smoothstep(y0 + 0.45, y0, L.Y))
    L.tint(m * peel, rgb(132, 122, 106), 0.75)


def shutter_plank(L, x0, y0, x1, y1, dark, light, seed, z=0):
    """A Provencal volet: upright boards; z = +1 / -1: seen from behind, folded back against the wall (its two
    bars and the brace between them, which leans one way or the other), 0: from in front, its strap hinges."""
    m = L.rect(x0, y0, x1, y1, 0.6)
    D = Layer(L.wm, L.hm, L.ppm, 7000 + seed)
    mt, _ = boards(D, False, 0.105, dark, light, 0.004, 0.0, None, 0.18, phase=-x0)
    L.shade(np.clip(blur(m, 2.0) - m, 0, 1) * 2, 0.35)
    L.put(m, mt[0], mt[1] + 0.006, 0.62, 1.0)
    h = y1 - y0
    light = np.asarray(light, np.float32)
    if z:
        ya, yb = y0 + 0.17 * h, y0 + 0.83 * h
        bar = np.maximum(L.rect(x0, ya - 0.045, x1, ya + 0.045, 0.6), L.rect(x0, yb - 0.045, x1, yb + 0.045, 0.6))
        xa, xb = (x0 + 0.04, x1 - 0.04) if z > 0 else (x1 - 0.04, x0 + 0.04)
        bar = np.maximum(bar, L.lines([((xa, ya), (xb, yb))], 0.075, 0.5) * m)
        L.shade(np.clip(blur(bar, 1.5) - bar, 0, 1) * 2 * m, 0.3)
        L.put(bar * m, light * (0.92 + 0.08 * L.noise(0.4, 0.02, 1.4))[..., None], 0.022, 0.62)
    else:
        for yy in (y0 + 0.17 * h, y0 + 0.83 * h):
            L.put(L.rect(x0, yy - 0.02, x1 - 0.03, yy + 0.02, 0.6), rgb(34, 31, 30), 0.012, 0.5)
    L.tint(m * smoothstep(0.2, 1.4, L.noise(0.5, beta=2.0)), light * 1.15, 0.3)  # bleached
    peel = smoothstep(0.9, 1.5, L.noise(0.09, 0.3, 1.4) + 0.7 * smoothstep(y0 + 0.4, y0, L.Y))
    L.tint(m * peel, rgb(146, 136, 120), 0.75)  # down to the grey wood


def arch_y(X, x0, x1, y1, rise):
    """The height of an arch's soffit over X: a segment of a circle springing `rise` below its crown y1."""
    hw, xm = (x1 - x0) / 2, (x0 + x1) / 2
    r = (hw * hw + rise * rise) / (2 * rise)
    return y1 - r + np.sqrt(np.clip(r * r - (X - xm) ** 2, 0, None))


def arch_mask(L, x0, y0, x1, y1, rise, grow=0.0):
    ay = arch_y(np.clip(L.X, x0 - grow, x1 + grow), x0 - grow, x1 + grow, y1 + grow, rise + grow * 0.6)
    return L.rect(x0 - grow, y0 - 1.0, x1 + grow, y1 + grow + 1.0, 0.6) * np.clip((ay - L.Y) * L.ppm + 0.5, 0, 1) * (L.Y > y0 - grow * 0 - 0.001)


def soldier(L, m, cols, mortar, along, w=0.072, seed=0.0):
    """Bricks on edge side by side where the mask is (an arch's ring, a flat arch, a sill): `along` the
    coordinate that runs from brick to brick."""
    k = np.floor(along / w)
    f = along / w - k
    col = palette(cols, hsh(k, 11.0 + seed)) * (1 + 0.14 * (hsh(k, 12.0 + seed) - 0.5) + 0.05 * L.noise(0.02, beta=1.0))[..., None]
    jt = 1 - smoothstep(0.0, 0.2, np.minimum(f, 1 - f))
    col = mix(col, np.asarray(mortar, np.float32), jt * 0.85)
    L.put(m, col, 0.004 * (1 - jt), 0.85, 1.0)
    L.shade(np.clip(blur(m, 1.5) - m, 0, 1) * 2, 0.25)


def dressed(L, m, c, hgt=0.012, course=None):
    """Dressed stone where the mask is: tooled, a shadow line round it; `course`: a bed joint every so often."""
    c = np.asarray(c, np.float32)
    L.put(m, c * (1 + 0.06 * L.noise(0.3) + 0.03 * L.noise(0.02, beta=0.8))[..., None], hgt + 0.002 * L.noise(0.03, beta=1.2), 0.82, 1.0)
    L.shade(np.clip(blur(m, 1.5) - m, 0, 1) * 2, 0.3)
    if course:
        f = (L.Y / course) % 1.0
        L.shade(m * (1 - smoothstep(0.0, 0.05, np.minimum(f, 1 - f))), 0.35)


def render_coat(L, keep, c1, c2, thick=0.006, seed=0):
    """Lime render (intonaco, enduit) where `keep` (a field, about -1..1) lets it stay: its broken edge
    standing off the stone, the stone's ghost through the thin places. Returns where it lies."""
    cov = smoothstep(-0.07, 0.07, keep + 0.5 * L.noise(1.3, beta=3.0) + 0.07 * L.noise(0.12, beta=1.8))
    col, h, r = plaster(L, c1, c2, 0.9, 0.002, 0.004)
    thin = smoothstep(0.0, 0.5, cov) * (1 - smoothstep(0.5, 1.0, cov))
    below = np.clip(np.roll(cov, 2, axis=0) - cov, 0, 1)  # the edge's shadow on the stone under it
    L.shade(below, 0.4)
    L.col = mix(L.col, col, cov * (0.97 - 0.25 * thin))
    L.hgt = L.hgt * (1 - cov) + (h + thick) * cov
    L.rough = L.rough * (1 - cov) + r * cov
    L.ao = L.ao * (1 - cov) + cov
    return cov


def masonry(L, sty, seed, opens=(), quoin=(True, True), amount=None):
    """A wall of the style's rubble, with its brick patches and its quoins: the mask of the stones."""
    W, X, Y = L.wm, L.X, L.Y
    ones = np.ones_like(L.hgt)
    rh, sw, cols, mortar, joint, bulge = sty["stone"]
    st, sm = stonework(L, rh, sw, cols, mortar, joint=joint, r=0.035, bulge=bulge, jh=0.45, jw=0.55, wob=0.012, tone=0.12)
    L.mat(ones, st)
    L.ao = 0.62 + 0.38 * sm
    if sty.get("brick"):
        bc, bmort, amt = sty["brick"]
        amt = amt if amount is None else amount
        B = Layer(W, L.hm, L.ppm, seed + 500)
        bk, bm = stonework(B, 0.07, 0.29, bc, bmort, joint=0.014, r=0.008, bulge=0.005, jh=0.1, jw=0.12, wob=0.004, tone=0.14)
        patch = smoothstep(0.78, 0.92, L.noise(0.9, 0.45, 2.4) * 0.6 + amt)  # old repairs
        k = np.floor(Y / 0.21)
        ql = np.where(k % 2 == 0, 0.30, 0.46)
        if quoin[0]:
            patch = np.maximum(patch, smoothstep(0.006, -0.006, X - ql))
        if quoin[1]:
            patch = np.maximum(patch, smoothstep(0.006, -0.006, W - ql - X))
        for op in opens:  # brick jambs to the openings, toothed into the stone
            kind, x0, y0, x1, y1 = op[:5]
            if kind in ("win", "arch", "door", "vent"):
                jw = np.where(k % 2 == 0, 0.15, 0.30)
                top = y1 - (op[5].get("rise", 0.0) if kind == "arch" else 0.0)
                jm = np.maximum(L.rect(0, y0 - 0.1, W, top, 0.6) * smoothstep(0.006, -0.006, np.abs(X - x0 + jw / 2) - jw / 2),
                                L.rect(0, y0 - 0.1, W, top, 0.6) * smoothstep(0.006, -0.006, np.abs(X - x1 - jw / 2) - jw / 2))
                patch = np.maximum(patch, jm)
        L.put(patch, bk[0], bk[1], bk[2])
        L.ao = mix(L.ao, 0.66 + 0.34 * bm, patch)
        sm = mix(sm, bm, patch)
    elif sty.get("quoin") is not None:
        k = np.floor(Y / 0.29)
        ql = np.where(k % 2 == 0, 0.52, 0.30)
        qm = np.zeros_like(L.hgt)
        if quoin[0]:
            qm = np.maximum(qm, smoothstep(0.005, -0.005, X - ql))
        if quoin[1]:
            qm = np.maximum(qm, smoothstep(0.005, -0.005, W - ql - X))
        dressed(L, qm, sty["quoin"], 0.014, 0.29)
        L.col = L.col * (1 + qm * 0.06 * np.sin(k * 7.3))[..., None]
        sm = np.maximum(sm, qm)
    return sm


def paint_surround(L, op, sty):
    """What frames an opening in the masonry itself: brick arches and flat arches, stone lintels."""
    kind, x0, y0, x1, y1 = op[:5]
    o = op[5] if len(op) > 5 else {}
    X, Y = L.X, L.Y
    if sty["lintel"] == "brick":
        bc, bmort = sty["brick"][0], sty["brick"][1]
        if kind == "arch":
            rise = o["rise"]
            ring = arch_mask(L, x0, y0, x1, y1, rise, 0.27) * (1 - arch_mask(L, x0, y0, x1, y1, rise)) * (Y > y1 - rise - 0.02)
            hw, xm = (x1 - x0) / 2, (x0 + x1) / 2
            r = (hw * hw + rise * rise) / (2 * rise)
            soldier(L, ring, bc, bmort, np.arctan2(X - xm, Y - (y1 - r)) * (r + 0.13))
        elif kind in ("win", "door", "vent"):
            h = 0.22 if kind != "vent" else 0.15
            band = L.rect(x0 - 0.1, y1, x1 + 0.1, y1 + h, 0.6)
            soldier(L, band, bc, bmort, X + (X - (x0 + x1) / 2) * (Y - y1) * 0.5)  # (a flat arch: its bricks fan a little)
    elif sty["lintel"] == "stone":
        if kind == "arch":
            rise = o["rise"]
            ring = arch_mask(L, x0, y0, x1, y1, rise, 0.30) * (1 - arch_mask(L, x0, y0, x1, y1, rise)) * (Y > y1 - rise - 0.3)
            hw, xm = (x1 - x0) / 2, (x0 + x1) / 2
            r = (hw * hw + rise * rise) / (2 * rise)
            dressed(L, ring, sty["dress"], 0.014)
            ang = np.arctan2(X - xm, Y - (y1 - r)) * (r + 0.15) / 0.3
            L.shade(ring * (1 - smoothstep(0.0, 0.05, np.minimum(ang % 1.0, 1 - ang % 1.0))), 0.35)
            jm = np.maximum(L.rect(x0 - 0.3, y0, x0, y1 - rise - 0.28, 0.6), L.rect(x1, y0, x1 + 0.3, y1 - rise - 0.28, 0.6))
            dressed(L, jm, sty["dress"], 0.014, 0.33)
        elif kind in ("win", "door"):
            dressed(L, L.rect(x0 - 0.14, y1, x1 + 0.14, y1 + 0.2, 0.6), sty["dress"], 0.014)
            jm = np.maximum(L.rect(x0 - 0.15, y0, x0, y1, 0.6), L.rect(x1, y0, x1 + 0.15, y1, 0.6))
            dressed(L, jm, np.asarray(sty["dress"]) * 0.97, 0.012, 0.31)
        elif kind == "vent":
            dressed(L, L.rect(x0 - 0.1, y1, x1 + 0.1, y1 + 0.14, 0.6), sty["dress"], 0.012)


def paint_content(L, i, op, sty):
    """An opening's sill, glass or boards, and its shutters; the sill's drip down the wall."""
    kind, x0, y0, x1, y1 = op[:5]
    o = op[5] if len(op) > 5 else {}
    W = L.wm
    if kind == "holes":  # a dovecote's flight holes
        for (hx_, hy, hw_, hh) in o["at"]:
            hm_ = L.rect(hx_ - hw_ / 2, hy, hx_ + hw_ / 2, hy + hh - hw_ / 2, 0.6)
            hm_ = np.maximum(hm_, L.discs([(hx_, hy + hh - hw_ / 2, hw_ / 2)], 0.6))
            L.shade(np.clip(blur(hm_, 2.0) - hm_, 0, 1) * 2, 0.3)
            L.put(hm_, rgb(18, 15, 13), -0.05, 0.95, 0.25)
            L.tint(L.rect(hx_ - hw_ * 0.6, hy - 0.5, hx_ + hw_ * 0.6, hy - 0.03, 3.0) * smoothstep(-0.3, 0.9, streaks(L, 0.03, 0.5)) * smoothstep(hy - 0.55, hy - 0.05, L.Y),
                   rgb(226, 222, 210), 0.4)  # the birds' white down the wall
        return
    if kind in ("win", "vent"):
        sc = sty["sill"]
        sm_ = L.rect(x0 - 0.08, y0 - 0.07, x1 + 0.08, y0, 0.6)
        if isinstance(sc, str):
            soldier(L, sm_, sty["brick"][0], sty["brick"][1], L.X, 0.072, 3.0)
        else:
            dressed(L, sm_, sc, 0.016)
        run = L.rect(x0 - 0.1, y0 - 0.95, x1 + 0.1, y0 - 0.07, 4.0) * smoothstep(-0.2, 0.9, streaks(L, 0.05, 0.9)) * smoothstep(y0 - 1.0, y0 - 0.1, L.Y)
        L.tint(run, sty["grime"], 0.32)
        for xe in (x0 - 0.08, x1 + 0.08):
            L.tint(L.rect(xe - 0.035, y0 - 0.8, xe + 0.035, y0 - 0.07, 3.0) * smoothstep(y0 - 0.85, y0 - 0.2, L.Y), sty["grime"] * 0.8, 0.35)
    skind, sdark, slight = sty["shut"]

    def leaf(a, b, c, d, z, sd):
        if skind == "louvre":
            shutter_louvre(L, a, b, c, d, slight, sd)
        else:
            shutter_plank(L, a, b, c, d, sdark, slight, sd, z)
    if kind == "win":
        sh = o.get("sh")
        if sh == "closed":
            xm = (x0 + x1) / 2
            L.put(L.rect(x0, y0, x1, y1, 0.6), rgb(20, 17, 15), -0.01, 0.9, 0.5)
            leaf(x0 + 0.012, y0 + 0.012, xm - 0.004, y1 - 0.012, 0, 20 + 2 * i)
            leaf(xm + 0.004, y0 + 0.012, x1 - 0.012, y1 - 0.012, 0, 21 + 2 * i)
            L.shade(L.rect(x0, y1 - 0.09, x1, y1, 2.0), 0.4)  # the lintel's shadow
        else:
            window(L, x0, y0, x1, y1, sty["frame"], 0.055, 2, 3, 0.024, curtain=sty.get("curtain"), sky=0.9)
            L.shade(L.rect(x0, y1 - 0.12, x1, y1, 3.0), 0.35)
            if sh == "open":
                wl = (x1 - x0) / 2
                leaf(x0 - wl - 0.012, y0 - 0.02, x0 - 0.012, y1 + 0.02, 1, 20 + 2 * i)
                leaf(x1 + 0.012, y0 - 0.02, x1 + wl + 0.012, y1 + 0.02, -1, 21 + 2 * i)
    elif kind == "vent":  # a store's small window: no glass, iron bars
        L.put(L.rect(x0, y0, x1, y1, 0.6), rgb(16, 14, 13), -0.03, 0.95, 0.3)
        nb = max(2, int(round((x1 - x0) / 0.14)))
        for j in range(1, nb):
            xb = x0 + (x1 - x0) * j / nb
            L.put(L.rect(xb - 0.011, y0, xb + 0.011, y1, 0.5), rgb(58, 46, 40), 0.0, 0.5, 0.7)
        L.put(L.rect(x0, (y0 + y1) / 2 - 0.011, x1, (y0 + y1) / 2 + 0.011, 0.5), rgb(58, 46, 40), 0.0, 0.5, 0.7)
    elif kind in ("door", "arch"):
        dk, lt = o.get("col", sty["door"])
        D = Layer(W, L.hm, L.ppm, 8000 + i)
        if o.get("void"):  # an open archway: the dark inside, what light the floor throws back
            D.put(np.ones_like(D.hgt), mix(rgb(40, 33, 26), rgb(12, 10, 9), smoothstep(y0, y0 + 0.9, D.Y)), -0.05, 0.95, 0.3)
        else:
            fr = 0.07 if kind == "door" else 0.0
            D.put(np.ones_like(D.hgt), np.asarray(dk, np.float32) * 0.7, 0.0, 0.7, 0.9)
            plank_door(D, x0 + fr, y0, x1 - fr, y1 - fr, dk, lt, o.get("bw", 0.15), iron=not o.get("double"), grey=o.get("grey", 0.35), cgrey=rgb(140, 132, 120), seed=60 + i)
            if o.get("double"):  # two leaves: the gap where they meet, strap hinges at either side, a ring
                xm = (x0 + x1) / 2
                D.put(D.rect(xm - 0.008, y0, xm + 0.008, y1, 0.5), rgb(14, 12, 11), -0.01, 0.9, 0.4)
                for yy in (y0 + 0.2 * (y1 - y0), y0 + 0.62 * (y1 - y0)):
                    for (a, b) in ((x0, x0 + 0.34 * (x1 - x0)), (x1 - 0.34 * (x1 - x0), x1)):
                        D.put(D.rect(a, yy - 0.024, b, yy + 0.024, 0.6), rgb(30, 27, 26), 0.006, 0.5)
                D.put(D.discs([(xm + 0.09, y0 + 0.45 * (y1 - y0), 0.04)]), rgb(30, 27, 26), 0.01, 0.45)
            D.tint(smoothstep(y0 + 0.5, y0, D.Y + 0.1 * D.noise(0.2)), sty["dirt"], 0.45)  # the foot of it: splashed, rotten
        dm = arch_mask(L, x0, y0, x1, y1, o["rise"]) if kind == "arch" else L.rect(x0, y0, x1, y1, 0.6)
        L.put(dm, D.col, D.hgt, D.rough, D.ao)
        top = arch_y(np.clip(L.X, x0, x1), x0, x1, y1, o["rise"]) if kind == "arch" else y1
        L.shade(dm * smoothstep(0.16, 0.0, top - L.Y), 0.45)


def paint_wall(L, sty, opens, seed, keep=None, top=None, quoin=(True, True), eave=0.45, amount=None, band=None, ground=0.15):
    """A whole wall as an elevation: masonry, what frames its openings, the render that is left on it, the
    weather, then the windows, doors and shutters, and the dirt at its foot. keep: where the render
    stays (a field, or None for bare stone); top: the height of its top (the eaves' shadow lies under it)."""
    X, Y = L.X, L.Y
    sm = masonry(L, sty, seed, opens, quoin, amount)
    for op in opens:
        paint_surround(L, op, sty)
    cov = None
    if keep is not None and sty.get("render"):
        cov = render_coat(L, keep, *sty["render"])
        L.col = L.col * (1 - 0.05 * cov * (1 - sm))[..., None]
    if band is not None:  # a smooth pale band round each opening, as the plasterer leaves it
        for op in opens:
            kind, x0, y0, x1, y1 = op[:5]
            if kind in ("win", "door"):
                bm = L.rect(x0 - 0.15, y0 - (0.0 if kind == "door" else 0.07), x1 + 0.15, y1 + 0.17, 0.6)
                L.put(bm, np.asarray(band, np.float32) * (1 + 0.03 * L.noise(0.4) + 0.02 * L.noise(0.03, beta=1.0))[..., None], 0.009, 0.88, 1.0)
                L.shade(np.clip(blur(bm, 1.2) - bm, 0, 1) * 2, 0.18)
    L.col = L.col * (1 + 0.07 * L.noise(1.6) + 0.05 * streaks(L, 0.07, 1.4))[..., None]
    L.tint(smoothstep(0.5, 1.5, L.noise(1.2, beta=2.2)), sty["grime"], 0.2)
    topv = L.hm if top is None else top
    if eave:
        L.shade(smoothstep(eave, 0.0, topv - Y), 0.4, 0.45)
        L.tint(smoothstep(0.2, 1.2, streaks(L, 0.05, 1.3)) * smoothstep(1.5, 0.1, topv - Y), sty["grime"], 0.25)  # runs from the eaves
    for i, op in enumerate(opens):
        paint_content(L, i, op, sty)
    foot(L, sty["dirt"], 0.6, 0.5, sty["algae"], y0=ground)
    return cov


def paint_footing(L, sty, seed):
    """What the walls stand on, below the ground line: the same stone going on down, earthy."""
    rh, sw, cols, mortar, joint, bulge = sty["stone"]
    ft, fm = stonework(L, rh * 1.3, sw * 1.4, [np.asarray(k) * 0.82 for k in cols], np.asarray(mortar) * 0.8, joint=joint, r=0.04, bulge=bulge, jh=0.3, jw=0.4, wob=0.012, tone=0.12)
    L.mat(np.ones_like(L.hgt), ft)
    L.ao = 0.6 + 0.4 * fm
    L.tint(smoothstep(L.hm + 0.25, 0.2, L.Y + 0.15 * L.noise(0.5)), sty["dirt"], 0.6)
    L.tint(smoothstep(0.2, 1.1, L.noise(0.4, beta=1.8)) * smoothstep(0.3, 0.8, L.Y), sty["algae"], 0.3)
    L.shade(np.ones_like(L.hgt), 0.1)


def leaf_card(L, n, cols, r, dens=None, lobes=2.5, stems=None, seed_pts=None):
    """Leaves on a cut-out card: n of them where dens(x, y) allows."""
    rng = L.rng
    L.a[:] = 0
    L.col[:] = np.asarray(cols[0], np.float32)
    if stems:
        sm_ = L.lines(stems, 0.014, 0.3)
        L.put(sm_, rgb(70, 54, 40), 0.004, 0.8)
        L.a = np.maximum(L.a, np.clip(sm_ * 1.6, 0, 1))
    at, tries = [], 0
    while len(at) < n and tries < 60000:
        tries += 1
        x, y = rng.uniform(0, L.wm), rng.uniform(0, L.hm)
        if dens is not None and rng.random() > dens(x, y):
            continue
        at.append((x, y))
        ct_leaf(L, x, y, rng.uniform(*r), np.asarray(cols[rng.integers(len(cols))]) * rng.uniform(0.75, 1.2), lobes)
    return at


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def arch_pts(u0, u1, v1, rise, n):
    """The arch's soffit from its right springing over to its left: n + 1 points (u, v)."""
    hw, um = (u1 - u0) / 2, (u0 + u1) / 2
    r = (hw * hw + rise * rise) / (2 * rise)
    a = math.asin(min(1.0, hw / r))
    return [(um + r * math.sin(t), v1 - r + r * math.cos(t)) for t in (a - 2 * a * i / n for i in range(n + 1))]


def arch_open(w, u0, v0, u1, v1, rise, depth, rev, n=6):
    """An arched doorway cut in a wall whose fill() has left its bounding box open: the wall between the
    box and the arch, the reveals round it, and the door (the elevation's picture of it) set `depth` back."""
    arc = arch_pts(u0, u1, v1, rise, n)
    for p, q in zip(arc, arc[1:]):
        w.face([(p[0], p[1], 0), (p[0], v1, 0), (q[0], v1, 0), (q[0], q[1], 0)])
    out = [(u0, v0), (u1, v0)] + arc
    ctr = w.P((u0 + u1) / 2, (v0 + v1 - rise) / 2, -depth / 2)
    for p, q in zip(out, out[1:] + out[:1]):
        a, b = w.P(*p, 0), w.P(*q, 0)
        w.m.quad(rev, a, b, w.P(*q, -depth), w.P(*p, -depth), ctr - (a + b) / 2)
    w.face([(p[0], p[1], -depth) for p in out])


def frame_bars(w, u0, v0, u1, v1, d, nx=2, ny=3, fw=0.055, mw=0.024):
    """A casement's frame and glazing bars standing off the glass (as build_buildings' ct_frame)."""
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


CUT = ("win", "door", "arch", "vent")


def do_wall(m, R, reg, o, ud, nd, polys, opens, full, uoff=0.0, voff=0.0, rev="reveal", cut=None):
    """A wall from its elevation: its surface (the convex polygons, less the openings), then each opening's
    reveals, frame, sill and shutters. In the mid twin only the doorways are cut: the rest is paint."""
    w = Wall(m, reg, o, ud, nd, uoff=uoff, voff=voff)
    rv = R[rev]
    ops = [op for op in opens if op[0] in CUT and (full or op[0] in ("arch", "door")) and (cut is None or cut(op))]
    for poly in polys:
        w.fill(poly, [op[1:5] for op in ops])
    for op in ops:
        kind, u0, v0, u1, v1 = op[:5]
        q = op[5] if len(op) > 5 else {}
        if kind == "arch":
            arch_open(w, u0, v0, u1, v1, q["rise"], q.get("depth", 0.3), rv, 6 if full else 4)
        elif kind == "door":
            w.opening(u0, v0, u1, v1, 0.26, rv)
        elif kind == "vent":
            w.opening(u0, v0, u1, v1, 0.16, rv)
            w.ebox(u0 - 0.08, v0 - 0.07, u1 + 0.08, v0, 0.04)
        else:
            sh = q.get("sh")
            w.opening(u0, v0, u1, v1, 0.07 if sh == "closed" else 0.2, rv)
            w.ebox(u0 - 0.08, v0 - 0.07, u1 + 0.08, v0, 0.05)
            if sh != "closed":
                frame_bars(w, u0, v0, u1, v1, 0.2)
            if sh == "open":
                wl = (u1 - u0) / 2
                w.ebox(u0 - wl - 0.012, v0 - 0.02, u0 - 0.012, v1 + 0.02, 0.045, 0.012)
                w.ebox(u1 + 0.012, v0 - 0.02, u1 + wl + 0.012, v1 + 0.02, 0.045, 0.012)
    return w


def footing(m, R, a, b, u0=0.0):
    """The wall from (x, z) a to b (its outside on the right of that way... seen from outside, a is on the left) going on down."""
    a, b = V(a[0], 0, a[1]), V(b[0], 0, b[1])
    nd = unit(np.cross(b - a, UP))
    m.quad(R["footing"], a - UP * FT, b - UP * FT, b, a, nd, rnd=False, u0=u0, v0=0.0)


def tile_slope(m, R, O, A, U, W, Ls, full, seed, top=None, sag=None, caps=True, edge=True, sides=(False, False), key="roof", lift=0.0):
    """A slope of canal tiles. O: the left end of its tail (on the bed's top), A: along the eaves (level),
    U: up the slope, W wide and Ls long; top(x): where a row at x stops (a hip's triangle). The bed is
    one sheet of the roof's picture; in full each row's cover tiles stand up off it. Returns P(x, s, lift)."""
    O, A, U = V(*O), unit(A), unit(U)
    Nn = unit(np.cross(A, U))
    assert Nn[1] > 0
    rf, te, ee = R[key], R["tileend"], R["eaveedge"]
    N = int(round(rf.wm / ROW))
    n = max(1, int(round(W / ROW)))
    p = W / n
    sv = min(1.0, rf.hm / Ls)
    sagf = sag or (lambda x, s: 0.0)
    rng = np.random.default_rng(seed)

    def P(x, s, l=0.0):
        return O + A * x + U * s + Nn * (l + lift) - UP * sagf(x, s)
    if top is None:
        step = 4 if sag else N
        ks = sorted({0, n} | set(range(0, n, step)))
        ss = [0.0, Ls / 2, Ls] if sag else [0.0, Ls]
        for k0, k1 in zip(ks, ks[1:]):
            ua, ub = (k0 % N) * ROW, (k0 % N + k1 - k0) * ROW
            for s0, s1 in zip(ss, ss[1:]):
                m.poly([P(k0 * p, s0), P(k1 * p, s0), P(k1 * p, s1), P(k0 * p, s1)], [rf.uv(ua, s0 * sv), rf.uv(ub, s0 * sv), rf.uv(ub, s1 * sv), rf.uv(ua, s1 * sv)], Nn)
            if edge:
                e0, e1 = min(ua, ee.wm), min(ub, ee.wm)
                m.poly([P(k0 * p, 0, -RB), P(k1 * p, 0, -RB), P(k1 * p, 0), P(k0 * p, 0)], [ee.uv(e0, 0), ee.uv(e1, 0), ee.uv(e1, ee.hm), ee.uv(e0, ee.hm)], -U)
    else:
        assert n <= N, "a hipped slope wider than the roof's picture"
        xs = [0.0, W / 2, W]
        pts = [(0.0, 0.0), (W, 0.0)] + [(x, top(x)) for x in xs[::-1] if top(x) > 1e-6]
        m.poly([P(x, s) for x, s in pts], [rf.uv(x * ROW / p, s * sv) for x, s in pts], Nn)
        if edge:
            m.poly([P(0, 0, -RB), P(W, 0, -RB), P(W, 0), P(0, 0)], [ee.uv(0, 0), ee.uv(n * ROW, 0), ee.uv(n * ROW, ee.hm), ee.uv(0, ee.hm)], -U)
    mo = R["mortar"]
    for on, x, sg in ((sides[0], 0.0, -1), (sides[1], W, 1)):
        if on:
            m.quad(mo, P(x, 0, -RB), P(x, Ls, -RB), P(x, Ls), P(x, 0), A * sg)
    if not full:
        return P
    offs, hs, angs = (-TC, -TC * 0.5, TC * 0.5, TC), (0.0, TH, TH, 0.0), (-65, -22, 22, 65)
    nr = [unit(Nn * math.cos(math.radians(a)) + A * math.sin(math.radians(a))) for a in angs]
    for k in range(n):
        xc = (k + 0.5) * p
        j1, j2 = rng.random(), rng.random()
        lf = 0.012 * j1
        st = -0.04 + 0.03 * j2 if caps else 0.0
        tp = [Ls if top is None else top(xc + d) for d in offs]
        if min(tp) < 0.22:
            continue
        ss = [st, Ls / 2, Ls] if (sag and top is None) else [st, None]
        uc = (k % N + 0.5) * ROW
        for a in range(len(ss) - 1):
            for i in range(3):
                s00, s01 = ss[a], ss[a + 1] if ss[a + 1] is not None else tp[i]
                s10, s11 = ss[a], ss[a + 1] if ss[a + 1] is not None else tp[i + 1]
                m.poly([P(xc + offs[i], s00, hs[i] + lf), P(xc + offs[i + 1], s10, hs[i + 1] + lf), P(xc + offs[i + 1], s11, hs[i + 1] + lf), P(xc + offs[i], s01, hs[i] + lf)],
                       [rf.uv(uc + offs[i], max(s00, 0) * sv), rf.uv(uc + offs[i + 1], max(s10, 0) * sv), rf.uv(uc + offs[i + 1], s11 * sv), rf.uv(uc + offs[i], s01 * sv)],
                       nr[i] + nr[i + 1], [nr[i], nr[i + 1], nr[i + 1], nr[i]])
        if caps:
            m.poly([P(xc + offs[i], st, hs[i] + lf) for i in range(4)], [te.uv(0, 0), te.uv(te.wm * 0.25, te.hm), te.uv(te.wm * 0.75, te.hm), te.uv(te.wm, 0)], -U)
    return P


def ridge_run(m, R, a, b, full, seed, r=0.115, h=0.085, seg=0.40, ends=(True, True), up=UP, key="ridge"):
    """Ridge tiles from a to b, bedded end to end, no two quite in line."""
    a, b = V(*a), V(*b)
    t = unit(b - a)
    upv = unit(np.asarray(up, float) - t * np.dot(up, t))
    s = np.cross(t, upv)
    ln = np.linalg.norm(b - a)
    n = max(1, int(round(ln / seg))) if full else 1
    rg, te = R[key], R["tileend"]
    nt = max(1, int(round(rg.wm / seg)))
    rng = np.random.default_rng(seed)
    prof = [(-r, -0.03), (-r * 0.5, h), (r * 0.5, h), (r, -0.03)]
    nr = [unit(upv * math.cos(math.radians(g)) + s * math.sin(math.radians(g))) for g in (-65, -22, 22, 65)]
    for k in range(n):
        p0, p1 = a + t * ln * k / n, a + t * (ln * (k + 1) / n + (0.02 if k < n - 1 else 0.0))
        j = rng.uniform(-1, 1, 2) * (0.008 if full else 0.0)
        l0, l1 = 0.0 + j[0], 0.014 + j[1]  # (each laps the next)
        ua, ub = ((k % nt) * seg + 0.005, (k % nt + 1) * seg - 0.005) if full else (0.005, rg.wm - 0.005)
        A_ = [p0 + s * q[0] + upv * (q[1] + l0) for q in prof]
        B_ = [p1 + s * q[0] * 1.06 + upv * (q[1] + l1) for q in prof]
        for i in range(3):
            va, vb = rg.hm * i / 3, rg.hm * (i + 1) / 3
            m.poly([A_[i], B_[i], B_[i + 1], A_[i + 1]], [rg.uv(ua, va), rg.uv(ub, va), rg.uv(ub, vb), rg.uv(ua, vb)], nr[i] + nr[i + 1], [nr[i], nr[i], nr[i + 1], nr[i + 1]])
        uvs = [te.uv(0, 0), te.uv(te.wm * 0.25, te.hm), te.uv(te.wm * 0.75, te.hm), te.uv(te.wm, 0)]
        if k == 0 and ends[0]:
            m.poly(A_, uvs, -t)
        if k == n - 1 and ends[1]:
            m.poly(B_, uvs, t)


def rafter(m, R, a, b, s, w=0.07, h=0.09):
    """A rafter's foot under the eaves from a to b (its top edge against the soffit): two sides, its
    underside and its sawn end."""
    a, b, s = V(*a), V(*b), unit(s)
    t = unit(b - a)
    dn = unit(np.cross(s, t))
    dn = dn if dn[1] < 0 else -dn
    wo = R["wood"]
    for sg in (-1, 1):
        m.quad(wo, a + s * sg * w / 2, b + s * sg * w / 2, b + s * sg * w / 2 + dn * h, a + s * sg * w / 2 + dn * h, s * sg)
    m.quad(wo, a - s * w / 2 + dn * h, b - s * w / 2 + dn * h, b + s * w / 2 + dn * h, a + s * w / 2 + dn * h, dn)
    m.quad(R["wood"], b - s * w / 2, b + s * w / 2, b + s * w / 2 + dn * h, b - s * w / 2 + dn * h, t)


def tuscan_eave(m, R, a, b, out, y2, tn, over, full, ext=(0.0, 0.0), spacing=0.4):
    """Eaves alla toscana: the soffit of flat tiles from the wall's top out to the tiles' tails, and in full
    the rafters' feet under it. a, b: the ends of the wall's top line (x, z); ext: how far the soffit's outer
    edge runs on past each end (a hipped corner)."""
    A_, B_, o = V(a[0], y2, a[1]), V(b[0], y2, b[1]), unit(out)
    t = unit(B_ - A_)
    drop = o * over - UP * over * tn
    sf = R["soffit"]
    ln = np.linalg.norm(B_ - A_)
    pts = [A_, B_, B_ + drop + t * ext[1], A_ + drop - t * ext[0]]
    m.poly(pts, [sf.uv(ext[0], 0), sf.uv(ext[0] + ln, 0), sf.uv(ext[0] + ln + ext[1], over), sf.uv(0, over)], o * 0.3 - UP)
    if full:
        n = max(1, int(round(ln / spacing)))
        for i in range(n):
            p = A_ + t * ln * (i + 0.5) / n
            rafter(m, R, p - drop * 0.02, p + drop * 0.97, t)


def genoise(m, R, a, b, out, y2, rows=2, ends=(True, True)):
    """A genoise: rows of tiles bedded in mortar under the eaves, each standing out past the one below.
    a, b: the wall's top line (x, z)."""
    A_, B_, o = V(a[0], y2, a[1]), V(b[0], y2, b[1]), unit(out)
    t = unit(B_ - A_)
    ln = np.linalg.norm(B_ - A_)
    ge, gu, mo = R["genoise"], R["gunder"], R["mortar"]
    step, rh = GEN_OUT, GEN_H
    nch = max(1, int(math.ceil(ln / ge.wm - 1e-6)))
    for i in range(rows):
        pj, pj0 = step * (i + 1), step * i
        y0, y1 = -rh * (rows - i), -rh * (rows - i - 1)
        for c in range(nch):
            la, lb = ln * c / nch, ln * (c + 1) / nch
            p, q = A_ + t * la, A_ + t * lb
            v0, v1 = rh * i, rh * (i + 1)
            m.poly([p + o * pj + UP * y0, q + o * pj + UP * y0, q + o * pj + UP * y1, p + o * pj + UP * y1],
                   [ge.uv(0, v0), ge.uv(lb - la, v0), ge.uv(lb - la, v1), ge.uv(0, v1)], o)
            m.quad(gu, p + o * pj0 + UP * y0, q + o * pj0 + UP * y0, q + o * pj + UP * y0, p + o * pj + UP * y0, -UP)
        for on, p, sg in ((ends[0], A_, -1), (ends[1], B_, 1)):
            if on:
                m.quad(mo, p + UP * y0, p + o * pj + UP * y0, p + o * pj + UP * y1, p + UP * y1, t * sg)
    return step * rows


GEN_OUT, GEN_H = 0.11, 0.105


def chimney(m, R, cx, cz, yb, yt, sx, sz, full, seed, flat=False):
    """A stack and its hood: a collar, four little piers, and over them a roof of a few tiles (two slopes;
    `flat`: a slab with tiles laid on it, as in Provence)."""
    sk, bk = R["stack"], R["brick"]
    for sg in (1, -1):
        m.quad(sk, (cx - sg * sx / 2, yb, cz + sg * sz / 2), (cx + sg * sx / 2, yb, cz + sg * sz / 2), (cx + sg * sx / 2, yt, cz + sg * sz / 2), (cx - sg * sx / 2, yt, cz + sg * sz / 2),
               (0, 0, sg), rnd=False, u0=0.0, v0=sk.hm - (yt - yb))
        m.quad(sk, (cx + sg * sx / 2, yb, cz + sg * sz / 2), (cx + sg * sx / 2, yb, cz - sg * sz / 2), (cx + sg * sx / 2, yt, cz - sg * sz / 2), (cx + sg * sx / 2, yt, cz + sg * sz / 2),
               (sg, 0, 0), rnd=False, u0=0.0, v0=sk.hm - (yt - yb))
    m.box(bk, (cx - sx / 2 - 0.035, yt, cz - sz / 2 - 0.035), (cx + sx / 2 + 0.035, yt + 0.07, cz + sz / 2 + 0.035), None, end=bk)
    y0, y1 = yt + 0.07, yt + 0.27
    if full:
        for ax in (-1, 1):
            for az in (-1, 1):
                x, z = cx + ax * (sx / 2 - 0.06), cz + az * (sz / 2 - 0.06)
                m.box(bk, (x - 0.06, y0, z - 0.06), (x + 0.06, y1, z + 0.06), None, skip="-y+y")
    m.box(R["dark"], (cx - sx / 2 + 0.1, y0, cz - sz / 2 + 0.1), (cx + sx / 2 - 0.1, y1, cz + sz / 2 - 0.1), None, skip="-y+y")
    if flat:
        m.box(R["stone"], (cx - sx / 2 - 0.07, y1, cz - sz / 2 - 0.07), (cx + sx / 2 + 0.07, y1 + 0.045, cz + sz / 2 + 0.07), "x")
        if full:
            for dz in (-0.14, 0.14):
                ridge_run(m, R, (cx - sx / 2 - 0.05, y1 + 0.075, cz + dz), (cx + sx / 2 + 0.05, y1 + 0.075, cz + dz), False, seed, r=0.1, h=0.07)
        return
    half, tn = sz / 2 + 0.1, math.tan(math.radians(24))
    W = sx + 0.2
    cs = math.cos(math.radians(24))
    yr = y1 + half * tn
    for sg in (1, -1):
        O = (cx - sg * W / 2, y1 + RB * 0.5, cz + sg * half)
        tile_slope(m, R, O, (sg, 0, 0), (0, tn * cs, -sg * cs), W, half / cs, full, seed + sg, edge=False)
        m.quad(R["soffit"], (cx - W / 2, y1, cz + sg * half), (cx + W / 2, y1, cz + sg * half), (cx + W / 2, yr - 0.01, cz), (cx - W / 2, yr - 0.01, cz), (0, -1, sg * 0.3), fit=True)
    for sg in (1, -1):
        ct_flat(m, R["mortar"], [(cx + sg * W / 2, y1, cz - half), (cx + sg * W / 2, y1, cz + half), (cx + sg * W / 2, yr + RB * 0.5, cz)], (sg, 0, 0))
    ridge_run(m, R, (cx - W / 2 - 0.02, yr + 0.05, cz), (cx + W / 2 + 0.02, yr + 0.05, cz), False, seed, r=0.1, h=0.07)


def pot(m, R, x, y, z, r, h, n=9, key="terra"):
    """A terracotta pot standing at (x, y, z): its rolled rim, the earth in it."""
    tr = R[key]
    b0, b1 = V(x, y, z), V(x, y + h, z)
    m.cyl(tr, b0, b1 - UP * 0.04, r * 0.66, r * 0.95, n, caps=(False, False), ref=(1, 0, 0))
    m.cyl(tr, b1 - UP * 0.04, b1, r, r, n, end=R["dark"], caps=(True, True), ref=(1, 0, 0))


def cards(m, reg, base, wd, ht, u0, u1, n=2, a0=0.5, v1=None):
    """Crossed cut-out cards standing on `base`: wd wide, ht tall, showing u0..u1 of their region."""
    base = V(*base)
    for i in range(n):
        a = a0 + math.pi * i / n
        d = V(math.cos(a), 0, math.sin(a)) * wd / 2
        nn = V(-d[2], 0, d[0])
        vt = reg.hm if v1 is None else v1
        for sg in (1, -1):  # (seen from both sides)
            m.poly([base - d, base + d, base + d + UP * ht, base - d + UP * ht], [reg.uv(u0, 0), reg.uv(u1, 0), reg.uv(u1, vt), reg.uv(u0, vt)], nn * sg, [unit(nn * sg / wd + UP)] * 4)


def slab(m, R, lo, hi, key="paving", side="footing"):
    """A paved platform: its top at hi's height, its sides going on down to the footing's depth."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    pv, fg = R[key], R[side]
    m.quad(pv, (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0), UP)
    for a, b in (((x0, z1), (x1, z1)), ((x1, z1), (x1, z0)), ((x1, z0), (x0, z0)), ((x0, z0), (x0, z1))):
        A_, B_ = V(a[0], y0, a[1]), V(b[0], y0, b[1])
        nd = unit(np.cross(B_ - A_, UP))
        m.quad(fg, A_, B_, B_ + UP * (y1 - y0), A_ + UP * (y1 - y0), nd, rnd=False, u0=0.0, v0=max(0.0, fg.hm - (y1 - y0)))


# ----------------------------------------------------------------------------------------------
# farmhouse: a podere of the Val d'Orcia
# ----------------------------------------------------------------------------------------------
T_STONE = [rgb(178, 162, 130), rgb(160, 146, 118), rgb(192, 174, 138), rgb(146, 134, 112), rgb(172, 150, 114), rgb(186, 172, 148), rgb(158, 132, 102)]
T_MORTAR = rgb(192, 180, 154)
T_BRICK = [rgb(172, 98, 68), rgb(152, 86, 62), rgb(188, 114, 78), rgb(162, 106, 80), rgb(144, 80, 60), rgb(196, 130, 94)]
T_TILE = [rgb(198, 132, 98), rgb(182, 114, 82), rgb(208, 152, 114), rgb(170, 102, 74), rgb(216, 170, 132), rgb(190, 140, 106), rgb(152, 98, 76)]
T_GREEN = (rgb(52, 76, 56), rgb(84, 112, 84))
SERENA = rgb(150, 148, 138)  # pietra serena: sills, treads
T_STY = dict(stone=(0.19, 0.34, T_STONE, T_MORTAR, 0.016, 0.016), brick=(T_BRICK, rgb(186, 172, 146), 0.12), render=(rgb(220, 194, 146), rgb(204, 172, 122)),
             lintel="brick", sill=SERENA, shut=("louvre",) + T_GREEN, frame=rgb(96, 70, 50), curtain=None, door=(rgb(74, 56, 40), rgb(138, 108, 76)),
             grime=rgb(104, 92, 76), dirt=rgb(150, 134, 104), algae=rgb(104, 108, 66))
FH = dict(hx=3.5, hz=2.5, y2=5.0, tn=math.tan(math.radians(17)), over=0.42, verge=0.14, tx=1.0, ty=7.3, tover=0.36,
          floor=2.6, sz=1.2, lx=-2.2, fx=0.9, par=0.85, pt=0.2, lz=3.95, ppm=74)
FH["cs"] = math.cos(math.radians(17))
FH["sn"] = math.sin(math.radians(17))
FH_FRONT = [("arch", 0.35, 2.62, 1.2, 4.6, dict(rise=0.16)),  # the door off the landing
            ("win", 2.6, 3.4, 3.5, 4.6, dict(sh="open")),
            ("vent", 3.8, 1.5, 4.3, 2.0),
            ("arch", 5.0, 0.14, 6.5, 2.55, dict(rise=0.6, double=True, bw=0.19)),  # the cart door in the tower's foot
            ("win", 5.3, 3.4, 6.2, 4.6, dict(sh="closed"))]
FH_BACK = [("vent", 0.9, 1.4, 1.45, 1.95), ("arch", 3.0, 0.14, 4.1, 2.15, dict(rise=0.28, grey=0.6)), ("vent", 5.5, 1.4, 6.05, 1.95),
           ("win", 1.0, 3.5, 1.8, 4.5, dict(sh="closed")), ("win", 5.2, 3.5, 6.0, 4.5, dict(sh="open"))]
FH_GABLE = [("win", 3.2, 3.4, 4.0, 4.5, dict(sh="open")), ("vent", 0.95, 1.4, 1.5, 1.95)]
FH_TOWER = [("arch", 0.9, 6.05, 1.6, 6.9, dict(rise=0.35, void=True, depth=0.3)),
            ("holes", 0, 0, 0, 0, dict(at=[(0.33, 6.28, 0.15, 0.24), (0.62, 6.28, 0.15, 0.24), (1.88, 6.28, 0.15, 0.24), (2.17, 6.28, 0.15, 0.24)]))]
FH_STAIR = [("arch", 0.32, 0.12, 1.12, 1.75, dict(rise=0.4, grey=0.7, depth=0.3))]


def fh_shift(ops, dv):
    """Openings given in world heights, moved into a region that starts dv up the wall."""
    out = []
    for op in ops:
        q = dict(op[5]) if len(op) > 5 else {}
        if "at" in q:
            q["at"] = [(a, b - dv, c, d) for a, b, c, d in q["at"]]
        out.append((op[0], op[1], op[2] - dv, op[3], op[4] - dv, q))
    return out


def fh_paint(atl):
    c = FH
    W, D, y2, tn, pm = 2 * c["hx"], 2 * c["hz"], c["y2"], c["tn"], c["ppm"]
    sty = T_STY
    L = Layer(W, y2, pm, 401)
    keep = -0.55 + 1.0 * smoothstep(0.8, 4.2, L.Y) + 0.55 * smoothstep(4.3, 4.7, L.X) - 0.5 * smoothstep(1.2, 0.0, np.abs(L.X - 2.0)) * smoothstep(3.2, 2.0, L.Y)
    paint_wall(L, sty, FH_FRONT, 401, keep)
    atl.add("front", L)
    L = Layer(W, y2, pm, 402)
    paint_wall(L, sty, FH_BACK, 402, -0.8 + 1.1 * smoothstep(1.5, 4.6, L.Y), amount=0.2)
    L.tint(smoothstep(0.2, 1.2, L.noise(0.8, beta=2.0)) * smoothstep(2.2, 0.2, L.Y), sty["algae"], 0.3)  # the north wall: damp
    atl.add("back", L)
    L = Layer(D, y2 + c["hz"] * tn + 0.02, pm, 403)
    top = y2 + (c["hz"] - np.abs(L.X - c["hz"])) * tn
    paint_wall(L, sty, FH_GABLE, 403, -0.5 + 1.0 * smoothstep(1.0, 4.5, L.Y), top=top, eave=0.3)
    atl.add("gable", L)
    L = Layer(2 * c["hz"] / 2, c["ty"] - y2, pm, 404)  # the tower above the eaves, the same on its four sides
    ops = fh_shift(FH_TOWER, y2)
    paint_wall(L, sty, ops, 404, 0.45 + 0.0 * L.Y, eave=0.4, ground=-5.0, amount=0.05)
    for ya, yb in ((0.02, 0.14), (0.93, 1.05)):  # the string courses: bricks on edge
        soldier(L, L.rect(-1, ya, 9, yb, 0.6), T_BRICK, sty["brick"][1], L.X, 0.072, ya)
        L.tint(L.rect(-1, ya - 0.5, 9, ya, 3.0) * smoothstep(-0.2, 0.9, streaks(L, 0.05, 0.6)) * smoothstep(ya - 0.55, ya - 0.02, L.Y), sty["grime"], 0.3)
    atl.add("tower", L)
    # The stair's flank, from the house's corner to its foot: the landing's end with the store's door under it.
    L = Layer(c["fx"] + c["hx"], c["floor"] + c["par"] + 0.02, pm, 405)
    paint_wall(L, sty, FH_STAIR, 405, -0.75 + 0.0 * L.Y, eave=0, amount=0.2, quoin=(True, False))
    atl.add("stair", L)
    L = Layer(c["sz"], c["floor"] + c["par"] + 0.02, pm, 406)
    paint_wall(L, sty, [], 406, -0.6 + 0.0 * L.Y, eave=0, quoin=(False, True))
    atl.add("stairend", L)
    L = Layer(W, FT, 46, 407)
    paint_footing(L, sty, 407)
    atl.add("footing", L)
    L = Layer(16 * ROW, (c["hz"] + c["over"]) / c["cs"] + 0.03, 72, 408)
    canal_tiles(L, T_TILE, 1.0, 0.6)
    atl.add("roof", L)
    L = Layer(2.4, 0.3, 64, 409)
    ridge_tiles(L, (T_TILE[1], T_TILE[3]), rgb(196, 186, 164), 6, 0.4)
    atl.add("ridge", L)
    L = Layer(0.16, 0.07, 200, 410)
    tile_end(L, T_TILE[1])
    atl.add("tileend", L)
    L = Layer(16 * ROW, 0.07, 72, 411)
    eave_edge(L, T_TILE[0], 16)
    atl.add("eaveedge", L)
    L = Layer(1.8, 0.42, 72, 412)  # the soffit: flat tiles (mezzane) laid on the rafters, limewashed once
    st, sm = stonework(L, 0.14, 0.29, [k * 0.82 for k in T_BRICK], rgb(170, 158, 136), joint=0.012, r=0.006, bulge=0.003, jh=0.05, jw=0.08, wob=0.003, tone=0.12)
    L.mat(np.ones_like(L.hgt), st)
    L.tint(smoothstep(0.0, 1.2, L.noise(0.3, beta=1.6)), rgb(206, 196, 176), 0.3)
    L.shade(np.ones_like(L.hgt), 0.25)
    atl.add("soffit", L)
    L = Layer(1.6, 0.3, 72, 413)  # chestnut: rafters, the loggia's beam, lintels
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.15, rgb(58, 42, 30), rgb(120, 92, 64), 0.002, 0.35, rgb(132, 124, 112), 0.2, depth=0.002)[0])
    atl.add("wood", L)
    L = Layer(1.3, 1.3, 72, 414)  # brick: the loggia's piers, copings, the stack's collar
    bk, bm = stonework(L, 0.07, 0.29, T_BRICK, sty["brick"][1], joint=0.014, r=0.008, bulge=0.005, jh=0.1, jw=0.12, wob=0.004, tone=0.14)
    L.mat(np.ones_like(L.hgt), bk)
    L.ao = 0.66 + 0.34 * bm
    L.col = L.col * (1 + 0.07 * L.noise(0.8) + 0.05 * streaks(L, 0.06, 1.0))[..., None]
    L.tint(smoothstep(0.6, 1.5, L.noise(0.3, beta=1.6)), rgb(196, 190, 170), 0.3)
    atl.add("brick", L)
    L = Layer(1.7, 1.3, 64, 415)  # rubble: the parapet's inner face, odd corners
    masonry(L, sty, 415, quoin=(False, False), amount=0.1)
    L.col = L.col * (1 + 0.07 * L.noise(0.9) + 0.05 * streaks(L, 0.06, 1.0))[..., None]
    atl.add("rub", L)
    L = Layer(0.62, 1.7, 72, 416)  # the stack: brick under what is left of its render, sooted at the top
    bk, bm = stonework(L, 0.07, 0.29, T_BRICK, sty["brick"][1], joint=0.014, r=0.008, bulge=0.005, jh=0.1, jw=0.12, wob=0.004, tone=0.14)
    L.mat(np.ones_like(L.hgt), bk)
    render_coat(L, 0.1 - 0.5 * smoothstep(0.9, 1.6, L.Y), *sty["render"])
    L.col = L.col * (1 + 0.06 * L.noise(0.8) + 0.06 * streaks(L, 0.05, 1.0))[..., None]
    L.tint(smoothstep(1.0, 1.7, L.Y + 0.15 * L.noise(0.3)), rgb(44, 38, 34), 0.6)
    L.tint(smoothstep(0.3, 1.2, L.noise(0.3, beta=1.4)) * smoothstep(1.3, 0.4, L.Y), rgb(196, 190, 150), 0.3)
    atl.add("stack", L)
    L = Layer(1.8, 1.1, 64, 417)  # paving: the landing, the treads, the brick and stone before the cart door
    st, sm = stonework(L, 0.36, 0.55, [SERENA, SERENA * 0.9, SERENA * 1.08, rgb(168, 156, 132)], rgb(120, 110, 92), joint=0.014, r=0.02, bulge=0.004, jh=0.2, jw=0.3, wob=0.006, tone=0.08)
    L.mat(np.ones_like(L.hgt), st)
    L.ao = 0.7 + 0.3 * sm
    L.col = L.col * (1 + 0.08 * L.noise(0.6))[..., None]
    L.tint(smoothstep(0.3, 1.3, L.noise(0.4, beta=1.8)), sty["dirt"], 0.4)
    atl.add("paving", L)
    L = Layer(1.4, 0.5, 64, 418)  # reveals: render over brick, rubbed
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(198, 176, 134), rgb(170, 148, 112), 0.4, 0.003, 0.004))
    L.tint(smoothstep(0.4, 1.4, L.noise(0.2, beta=1.5)), T_BRICK[1], 0.4)
    atl.add("reveal", L)
    L = Layer(0.3, 0.3, 48, 419)
    L.put(np.ones_like(L.hgt), rgb(20, 17, 15), 0.0, 0.95, 0.4)
    atl.add("dark", L)
    L = Layer(0.8, 0.22, 64, 420)
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(196, 186, 164), rgb(160, 150, 130), 0.2, 0.004, 0.004))
    L.tint(smoothstep(0.3, 1.3, L.noise(0.1, beta=1.3)), rgb(104, 100, 80), 0.4)
    atl.add("mortar", L)
    L = Layer(0.5, 0.74, 72, 421)  # terracotta: the tubs, the pots (u up the pot)
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(190, 112, 72), rgb(156, 88, 58), 0.2, 0.002, 0.002))
    L.tint(smoothstep(0.2, 1.2, L.noise(0.1, beta=1.4)), rgb(214, 204, 184), 0.4)  # limed with standing out
    L.tint(smoothstep(0.12, 0.0, L.X + 0.03 * L.noise(0.1)), rgb(92, 104, 60), 0.5)
    for xx in (0.1, 0.38):
        L.shade(L.rect(xx - 0.008, -1, xx + 0.008, 9, 0.6), 0.3)  # a moulded band round it
    atl.add("terra", L)
    # Cut-out cards: a lemon tree's head, geraniums (two pots' worth side by side).
    L = Layer(0.9, 0.9, 110, 422)
    rng = L.rng
    stems = [((0.45, 0.0), (0.45, 0.3))] + [((0.45, 0.3), (0.45 + 0.3 * math.cos(a), 0.45 + 0.3 * math.sin(a))) for a in (0.5, 1.2, 1.9, 2.6)]
    at = leaf_card(L, 520, [rgb(52, 84, 40), rgb(66, 100, 44), rgb(44, 72, 38), rgb(80, 112, 50)], (0.03, 0.05),
                   lambda x, y: 1.0 if math.hypot(x - 0.45, (y - 0.56) * 1.15) < 0.33 + 0.05 * math.sin(7 * x + 5 * y) else 0.0, 1.0, stems)
    for i in rng.choice(len(at), 24, replace=False):
        ct_leaf(L, at[i][0], at[i][1] - 0.02, 0.03, mix(rgb(238, 206, 60), rgb(226, 180, 44), rng.random()), 0, 0.02, 0.5)
    atl.add("lemon", L)
    L = Layer(0.9, 0.4, 130, 423)
    L.a[:] = 0
    L.col[:] = rgb(60, 104, 46)
    rng = L.rng
    for i, flc in enumerate(([rgb(206, 40, 36), rgb(226, 64, 50)], [rgb(226, 96, 120), rgb(240, 140, 156)], [rgb(206, 40, 36), rgb(232, 232, 226)])):
        cx = 0.15 + 0.3 * i
        pts = []
        for _ in range(150):
            a, rr = rng.uniform(0.0, math.pi), 0.125 * rng.random() ** 0.6
            x, y = cx + rr * math.cos(a), 0.015 + rr * math.sin(a) * 1.9
            pts.append((x, y))
            ct_leaf(L, x, y, rng.uniform(0.014, 0.024), [rgb(60, 104, 46), rgb(80, 126, 56), rgb(50, 90, 42)][rng.integers(3)] * rng.uniform(0.9, 1.3), 1.0, 0.006)
        for j in rng.permutation(len(pts))[:26]:
            x, y = pts[j]
            if y > 0.08:
                ct_leaf(L, x, y + 0.012, rng.uniform(0.016, 0.028), flc[rng.integers(len(flc))] * rng.uniform(0.9, 1.1), 2.5, 0.008, 0.6)
    atl.add("plants", L)
    L = Layer(1.7, 1.25, 64, 424)  # the wood stack, seen end on
    log_ends(L, 0.062, rgb(132, 98, 62), rgb(214, 184, 134), rgb(70, 56, 44), split=0.6)
    L.shade(smoothstep(0.5, 0.0, L.Y), 0.3)
    L.shade(np.ones_like(L.hgt), 0.1)
    atl.add("logs", L)
    L = Layer(0.9, 0.3, 64, 425)  # its top and sides: bark, split faces
    n1, n2 = L.noise(0.4, 0.02, 1.5), L.noise(0.05, 0.006, 1.0)
    L.put(np.ones_like(L.hgt), mix(rgb(60, 48, 38), rgb(150, 126, 96), np.clip(0.45 + 0.3 * n1 + 0.2 * n2, 0, 1)), 0.004 * n1 + 0.002 * n2, 0.9)
    f = (L.Y / 0.1) % 1.0
    L.shade(1 - smoothstep(0.0, 0.12, np.minimum(f, 1 - f)), 0.5)
    atl.add("bark", L)


def fh_sag(x, s, Ls):
    return 0.05 * max(0.0, 1 - (x / 3.6) ** 2) * math.sin(math.pi * min(max(s / Ls, 0.0), 1.0)) ** 2 + 0.012 * math.sin(x * 2.3 + 1.0) * math.sin(math.pi * min(max(s / Ls, 0.0), 1.0))


FH_LEAN = dict(w=2.4, z0=-1.5, z1=2.0, y=2.1, over=0.3, verge=0.14)  # the lean-to against the gable of farmhouse_3


def fh_tower_roof(m, R, cxt, czt, tw, ty, full):
    """The colombaia's roof: four hipped slopes to a point, a ball of terracotta on it."""
    c = FH
    tn, cs, sn, to = c["tn"], c["cs"], c["sn"], c["tover"]
    hw = tw / 2 + to
    Lt = hw / cs
    ytt = ty + RB - to * tn
    top = lambda x: Lt * (1 - abs(x - hw) / hw)  # noqa: E731
    for k, (ax, az) in enumerate(((1, 0), (0, -1), (-1, 0), (0, 1))):
        A_ = V(ax, 0, az)
        o_ = V(az, 0, -ax) * -1  # outward of this side
        O = V(cxt, ytt, czt) + o_ * hw - A_ * hw
        tile_slope(m, R, O, A_, -o_ * cs + UP * sn, 2 * hw, Lt, full, 60 + k, top=top)
        a, b = V(cxt, 0, czt) + o_ * tw / 2 - A_ * tw / 2, V(cxt, 0, czt) + o_ * tw / 2 + A_ * tw / 2
        tuscan_eave(m, R, (a[0], a[2]), (b[0], b[2]), o_, ty, tn, to, full, ext=(to, to))
        ridge_run(m, R, O + UP * 0.03, V(cxt, ytt + hw * tn + 0.05, czt), full, 64 + k, seg=0.42, ends=(True, False), r=0.088, h=0.07)
    ya = ytt + hw * tn
    lathe(m, R["terra"], [(0.09, ya), (0.06, ya + 0.16), (0.1, ya + 0.24), (0.1, ya + 0.3), (0.0, ya + 0.4)], 6 if full else 4, 1, at=(cxt, 0, czt), fit=True)


def fh_build(R, mid=False, tower=True):
    """The podere. tower=False: the poorer house with no colombaia (farmhouse_3), a lean-to against its right gable."""
    c = FH
    m = Mesh(41)
    full = not mid
    hx, hz, y2, tn, cs, sn, over, verge = c["hx"], c["hz"], c["y2"], c["tn"], c["cs"], c["sn"], c["over"], c["verge"]
    W, D = 2 * hx, 2 * hz
    tx, ty = c["tx"], c["ty"]
    yr = y2 + hz * tn  # the walls' height under the ridge
    # The walls.
    do_wall(m, R, R["front"], (-hx, 0, hz), (1, 0, 0), (0, 0, 1), [[(0, 0), (W, 0), (W, y2), (0, y2)]], FH_FRONT, full)
    do_wall(m, R, R["back"], (hx, 0, -hz), (-1, 0, 0), (0, 0, -1), [[(0, 0), (W, 0), (W, y2), (0, y2)]], FH_BACK, full)
    do_wall(m, R, R["gable"], (-hx, 0, hz), (0, 0, -1), (-1, 0, 0), [[(0, 0), (D, 0), (D, y2), (hz, yr), (0, y2)]], FH_GABLE, full)
    if tower:
        do_wall(m, R, R["gable"], (hx, 0, hz), (0, 0, -1), (1, 0, 0), [[(0, 0), (D, 0), (D, y2), (0, y2)], [(hz, y2), (D, y2), (hz, yr)]], FH_GABLE, full)
    else:  # (the vent is behind the lean-to)
        do_wall(m, R, R["gable"], (hx, 0, hz), (0, 0, -1), (1, 0, 0), [[(0, 0), (D, 0), (D, y2), (hz, yr), (0, y2)]], FH_GABLE, full, cut=lambda op: op[0] == "win")
    footing(m, R, (-hx, hz), (hx, hz))
    footing(m, R, (hx, hz), (hx, -hz), 1.0)
    footing(m, R, (hx, -hz), (-hx, -hz))
    footing(m, R, (-hx, -hz), (-hx, hz), 1.5)
    # The tower above the eaves: the same elevation on its four sides (behind and on the left it stands out of the roof).
    tw = D / 2
    for o, ud, nd, poly, low in (((tx, 0, hz), (1, 0, 0), (0, 0, 1), [(0, y2), (tw, y2), (tw, ty), (0, ty)], True),
                                 ((hx, 0, hz), (0, 0, -1), (1, 0, 0), [(0, y2), (tw, y2), (tw, ty), (0, ty)], True),
                                 ((hx, 0, 0), (-1, 0, 0), (0, 0, -1), [(0, yr - 0.02), (tw, yr - 0.02), (tw, ty), (0, ty)], False),
                                 ((tx, 0, 0), (0, 0, 1), (-1, 0, 0), [(0, yr - 0.02), (tw, y2 + 0.02), (tw, ty), (0, ty)], False)) if tower else ():
        w = do_wall(m, R, R["tower"], o, ud, nd, [poly], FH_TOWER, True, voff=-y2)
        if low:
            w.ebox(0, y2 + 0.02, tw, y2 + 0.14, 0.04, sides="tb")
        if full:
            w.ebox(0, y2 + 0.93, tw, y2 + 1.05, 0.05, sides="tb")
    # The roof. Behind, one slope the whole length; in front it stops against the tower, and on the left
    # it runs on down over the landing (the loggia's roof is the house's own).
    l0, l1 = -hx - verge, hx + verge
    Ls = (hz + over) / cs
    yt = y2 + RB - over * tn  # the bed's top at the tails
    lx2 = c["lx"] + 0.15  # where the catslide ends
    sag = lambda x0, sg: (lambda x, s: fh_sag(x0 + sg * x, s, Ls))  # noqa: E731
    tile_slope(m, R, (l1, yt, -hz - over), (-1, 0, 0), (0, sn, cs), l1 - l0, Ls, full, 51, sag=sag(l1, -1), sides=(True, True))
    tile_slope(m, R, (l0, yt, hz + over), (1, 0, 0), (0, sn, -cs), lx2 - l0, Ls, full, 52, sag=sag(l0, 1), caps=False, edge=False, sides=(True, False))
    rx = tx if tower else l1  # where the front slope stops
    tile_slope(m, R, (lx2, yt, hz + over), (1, 0, 0), (0, sn, -cs), rx - lx2, Ls, full, 53, sag=sag(lx2, 1), sides=(False, not tower))
    lz = c["lz"]
    Ll = (lz - hz - over) / cs
    yl = y2 + RB - (lz - hz) * tn
    tile_slope(m, R, (l0, yl, lz), (1, 0, 0), (0, sn, -cs), lx2 - l0, Ll, full, 54, sides=(True, True))
    ridge_run(m, R, (l0 - 0.02, yr + RB + 0.04, 0), (tx if tower else l1 + 0.02, yr + RB + 0.04, 0), full, 55, ends=(True, not tower))
    # The eaves: rafters' feet, the flat tiles they carry.
    tuscan_eave(m, R, (hx, -hz), (-hx, -hz), (0, 0, -1), y2, tn, over, full)
    tuscan_eave(m, R, (lx2, hz), (tx if tower else hx, hz), (0, 0, 1), y2, tn, over, full)
    tuscan_eave(m, R, (-hx, hz), (lx2, hz), (0, 0, 1), y2, tn, lz - hz, False)
    sf = R["soffit"]
    for xa, xb, sg in ((l0, -hx, -1), (hx, l1, 1)):  # the verges' undersides
        for s in (1, -1):
            if sg > 0 and s > 0 and tower:
                continue  # (the tower)
            ze = (lz if sg < 0 else hz + over) if s > 0 else hz + over
            m.quad(sf, (xa, y2 - (ze - hz) * tn, s * ze), (xb, y2 - (ze - hz) * tn, s * ze), (xb, yr, 0), (xa, yr, 0), (0, -1, 0))
    if tower:
        fh_tower_roof(m, R, (tx + hx) / 2, hz / 2, tw, ty, full)
    # The chimney, on the back slope.
    chx, chz = -1.9, -1.15
    chimney(m, R, chx, chz, y2 + (hz - abs(chz) - 0.3) * tn - 0.1, yr + 0.55, 0.6, 0.48, full, 70)
    # The outside stair along the front: a landing at the house's left corner under the roof's catslide,
    # the flight falling to the right between the wall and its parapet.
    fl, sz, lx, fx, par, pt = c["floor"], c["sz"], c["lx"], c["fx"], c["par"], c["pt"]
    zo, zi = hz + sz, hz + sz - pt  # the parapet's outer and inner faces
    ptop = fl + par
    rise = fl / (lx - fx)  # (negative: it falls to the right)
    do_wall(m, R, R["stair"], (-hx, 0, zo), (1, 0, 0), (0, 0, 1), [[(0, 0), (fx + hx, 0), (fx + hx, par), (lx + hx, ptop), (0, ptop)]], FH_STAIR, full)
    footing(m, R, (-hx, zo), (fx, zo))
    Wall(m, R["stairend"], (-hx, 0, zo), (0, 0, -1), (-1, 0, 0)).fill([(0, 0), (sz, 0), (sz, ptop), (0, ptop)])
    footing(m, R, (-hx, hz), (-hx, zo), 3.0)
    rb, pv, bk = R["rub"], R["paving"], R["brick"]
    # the parapet: its inner faces, its foot end, its brick coping
    m.poly([V(lx, fl, zi), V(fx, 0, zi), V(fx, par, zi), V(lx, ptop, zi)], [rb.uv(0, 0.3), rb.uv(1.7, 0.3 - 0.3), rb.uv(1.7, par), rb.uv(0, par + 0.3)], (0, 0, -1))
    m.quad(rb, (-hx + pt, fl, zi), (lx, fl, zi), (lx, ptop, zi), (-hx + pt, ptop, zi), (0, 0, -1))
    m.quad(rb, (-hx + pt, fl, hz), (-hx + pt, fl, zi), (-hx + pt, ptop, zi), (-hx + pt, ptop, hz), (1, 0, 0))
    m.quad(rb, (fx, -FT, zi), (fx, -FT, zo), (fx, par, zo), (fx, par, zi), (1, 0, 0), rnd=False, u0=0.0, v0=0.0)
    cp = 0.03  # the coping oversails
    for a, b in ((V(-hx - 0.0, ptop, zo + cp), V(lx, ptop, zo + cp)), (V(lx, ptop, zo + cp), V(fx + cp, par, zo + cp))):
        d = V(0, 0, -(pt + 2 * cp))
        m.quad(bk, a, b, b + d, a + d, UP)
        m.quad(bk, a - UP * 0.06, b - UP * 0.06, b, a, (0, 0, 1))
        if full:
            m.quad(bk, b + d - UP * 0.06, a + d - UP * 0.06, a + d, b + d, (0, 0, -1))
    m.quad(bk, (-hx, ptop, hz), (-hx, ptop, zo + cp), (-hx + pt + cp, ptop, zo + cp), (-hx + pt + cp, ptop, hz), UP)
    m.quad(bk, (fx + cp, par - 0.06, zi - cp), (fx + cp, par - 0.06, zo + cp), (fx + cp, par, zo + cp), (fx + cp, par, zi - cp), (1, 0, 0))
    # the landing and the treads
    m.quad(pv, (-hx + pt, fl, zi), (lx, fl, zi), (lx, fl, hz), (-hx + pt, fl, hz), UP)
    nst = 13 if full else 4
    go, rs = (fx - lx) / (nst - 1), fl / nst
    for i in range(nst):
        xa, y = lx + go * i, fl - rs * (i + 1)
        m.quad(pv, (xa, y, zi), (xa, y, hz), (xa, y + rs, hz), (xa, y + rs, zi), (1, 0, 0), rnd=True)
        if i < nst - 1:
            m.quad(pv, (xa, y, zi), (xa + go, y, zi), (xa + go, y, hz), (xa, y, hz), UP)
    m.quad(R["footing"], (fx, -FT, zi), (fx, -FT, hz), (fx, 0, hz), (fx, 0, zi), (1, 0, 0), rnd=False, u0=2.0, v0=0.0)
    # the loggia: two brick piers on the parapet, a chestnut beam, the rafters over
    zb = zo - 0.15
    yb = y2 - (zb - hz) * tn - 0.09  # the beam's top
    for xp in (-hx + 0.16, lx - 0.02):
        m.box(bk, (xp - 0.15, ptop, zo - 0.3), (xp + 0.15, yb - 0.16, zo), None, skip="-y+y")
    wo = R["wood"]
    m.beam(wo, (l0 + 0.02, yb - 0.08, zb), (lx2, yb - 0.08, zb), 0.14, 0.16, up=UP)
    if full:
        for xr in np.linspace(-hx + 0.1, lx - 0.0, 4):
            rafter(m, R, (xr, y2 - 0.005, hz), (xr, y2 - (lz - hz) * tn * 0.98, hz + (lz - hz) * 0.98), (1, 0, 0))
    # Before the cart door: a strip of paving, the sill.
    slab(m, R, (fx, -FT, hz), (hx + 0.1, 0.08, hz + 1.25))
    if not tower:
        fh_leanto(m, R, full)
    if mid:
        return m
    # Lemon trees in their tubs either side of the cart door; geraniums along the landing's parapet.
    tr, lm, pg = R["terra"], R["lemon"], R["plants"]
    for x, z, r, h, tall in ((1.24, hz + 0.42, 0.24, 0.42, 1.25), (3.27, hz + 0.46, 0.27, 0.46, 1.4)):
        pot(m, R, x, 0.08, z, r, h, 10)
        cards(m, lm, (x, 0.08 + h - 0.03, z), tall * 0.95, tall, 0.0, 0.9, 2, 0.4 + x)
    for k, (x, z, r, h) in enumerate(((-3.1, zo - 0.1, 0.1, 0.17), (-2.72, zo - 0.1, 0.085, 0.15), (-hx + 0.1, hz + 0.75, 0.1, 0.17))):
        pot(m, R, x, ptop, z, r, h, 7)
        cards(m, pg, (x, ptop + h - 0.02, z), 0.34, 0.32, 0.3 * k + 0.004, 0.3 * (k + 1) - 0.004, 2, 0.5 + k)
    pot(m, R, fx + 0.2, 0.08, zo + 0.0, 0.13, 0.22, 8)
    cards(m, pg, (fx + 0.2, 0.28, zo), 0.4, 0.36, 0.004, 0.296, 2, 1.1)
    lathe(m, tr, [(0.13, 0.0), (0.27, 0.22), (0.31, 0.45), (0.25, 0.68), (0.15, 0.78), (0.19, 0.84), (0.14, 0.84)], 10, 1, at=(-hx + 0.55, 0, zo + 0.3), fit=True)
    m.cyl(R["dark"], (-hx + 0.55, 0.835, zo + 0.3), (-hx + 0.55, 0.84, zo + 0.3), 0.14, 0.14, 10, caps=(False, True), ref=(1, 0, 0))
    # The winter's wood, stacked against the back wall under the eaves.
    lg, bark = R["logs"], R["bark"]
    xa, xb, za, zb_, yl_ = -3.1, -1.45, -hz - 0.36, -hz, 1.2
    m.quad(lg, (xb, -0.05, za), (xa, -0.05, za), (xa, yl_, za), (xb, yl_, za), (0, 0, -1), fit=True)
    m.quad(bark, (xb, yl_, za), (xa, yl_, za), (xa, yl_, zb_), (xb, yl_, zb_), UP)
    for x, sg in ((xa, -1), (xb, 1)):
        m.quad(bark, (x, yl_, za), (x, yl_, zb_), (x, -0.05, zb_), (x, -0.05, za), (sg, 0, 0))
    slab(m, R, (xa - 0.1, -FT, za - 0.05), (xb + 0.1, -0.05, zb_))
    return m


def far_pyramid(f, tile, cx, cz, hw, ty):
    """A tower's four hipped slopes."""
    ap = V(cx, ty + hw * FH["tn"] + 0.2, cz)
    cn = [V(cx - hw, ty - 0.05, cz - hw), V(cx + hw, ty - 0.05, cz - hw), V(cx + hw, ty - 0.05, cz + hw), V(cx - hw, ty - 0.05, cz + hw)]
    for i in range(4):
        f.poly(tile, [cn[i], cn[(i + 1) % 4], ap], (cn[i] + cn[(i + 1) % 4]) / 2 - V(ap[0], 0, ap[2]) + UP)


def fh_far(f, tower=True):
    c = FH
    hx, hz, y2, tx, ty = c["hx"], c["hz"], c["y2"], c["tx"], c["ty"]
    wall = f.group("wall", f.colour((-hx - 0.05, 0.4, -hz - 0.05), (hx + 0.05, y2, hz + 0.05)))
    f.box(wall, (-hx, -FT, -hz), (hx, y2, hz), "-y+y")
    tile = f.group("tile", f.colour(lo=(-9, y2 - 0.6, -9), ny=(0.5, 1)))
    f.roof(tile, f.group("eaves", f.colour(lo=(-9, y2 - 0.6, -9), ny=(-1, -0.5))), wall, "x", hz, c["over"], y2 + RB, math.atan(c["tn"]), -hx - c["verge"], hx + c["verge"], RB, -hx, hx)
    if tower:
        tw = f.group("tower", f.colour((tx - 0.1, y2, -0.1), (hx + 0.1, ty, hz + 0.1)))
        f.box(tw, (tx, y2, 0), (hx, ty, hz), "-y+y")
        far_pyramid(f, tile, (tx + hx) / 2, hz / 2, hz / 2 + c["tover"], ty)
    else:
        q = FH_LEAN
        xo = hx + q["w"]
        lt = f.group("leanto", f.colour((hx + 0.1, 0.2, q["z0"] - 0.05), (xo + 0.05, q["y"], q["z1"] + 0.05)))
        f.box(lt, (hx, -FT, q["z0"]), (xo, q["y"], q["z1"]), "-y+y-x")
        f.poly(tile, [(xo + q["over"], q["y"] - 0.03, q["z1"] + 0.14), (xo + q["over"], q["y"] - 0.03, q["z0"] - 0.14),
                      (hx, q["y"] + q["w"] * c["tn"] + 0.1, q["z0"] - 0.14), (hx, q["y"] + q["w"] * c["tn"] + 0.1, q["z1"] + 0.14)], (0.3, 1, 0))
    st = f.group("stair", f.colour((-hx - 0.1, 0.2, hz + 0.3), (c["fx"], 3.4, hz + c["sz"] + 0.1)))
    zo, pt_ = hz + c["sz"], c["floor"] + c["par"]
    f.poly(st, [(-hx, -FT, zo), (c["fx"], -FT, zo), (c["fx"], c["par"], zo), (c["lx"], pt_, zo), (-hx, pt_, zo)], (0, 0, 1))
    f.poly(st, [(-hx, -FT, hz), (-hx, -FT, zo), (-hx, pt_, zo), (-hx, pt_, hz)], (-1, 0, 0))
    f.poly(st, [(-hx, pt_, hz), (-hx, pt_, zo), (c["lx"], pt_, zo), (c["fx"], c["par"], zo), (c["fx"], c["par"], hz)], (0, 1, 0))
    yl = y2 + RB - (c["lz"] - hz) * c["tn"]
    f.poly(tile, [(-hx - c["verge"], yl, c["lz"]), (c["lx"] + 0.15, yl, c["lz"]), (c["lx"] + 0.15, y2, hz), (-hx - c["verge"], y2, hz)], (0, 1, 0.3))


# ----------------------------------------------------------------------------------------------
# mas_0, mas_1: the farmhouses of the Luberon and the plateau de Valensole
# ----------------------------------------------------------------------------------------------
P_STONE = [rgb(212, 198, 166), rgb(196, 182, 150), rgb(222, 210, 182), rgb(184, 170, 142), rgb(204, 184, 148), rgb(218, 206, 186), rgb(194, 174, 138)]
P_MORTAR = rgb(214, 202, 176)
P_TILE = [rgb(212, 158, 118), rgb(224, 180, 140), rgb(198, 140, 104), rgb(230, 194, 150), rgb(188, 128, 96), rgb(216, 170, 128), rgb(204, 150, 120)]
P_DRESS = rgb(224, 214, 192)
P_STY = dict(stone=(0.17, 0.32, P_STONE, P_MORTAR, 0.022, 0.012), quoin=rgb(214, 204, 180), render=(rgb(228, 210, 172), rgb(212, 192, 152)),
             lintel="stone", dress=P_DRESS, sill=rgb(212, 204, 184), shut=("plank", rgb(92, 124, 152), rgb(138, 168, 190)), frame=rgb(222, 218, 204),
             curtain=None, door=(rgb(92, 124, 152), rgb(138, 168, 190)), grime=rgb(140, 130, 112), dirt=rgb(180, 164, 132), algae=rgb(124, 128, 88))
P_STY1 = dict(P_STY, render=(rgb(226, 180, 116), rgb(210, 160, 98)), shut=("plank", rgb(118, 116, 146), rgb(160, 158, 184)),
              door=(rgb(118, 116, 146), rgb(160, 158, 184)))
P_BAND = rgb(236, 222, 190)
PTN = math.tan(math.radians(16.7))  # a canal-tile roof's pitch: three in ten
PCS, PSN = math.cos(math.radians(16.7)), math.sin(math.radians(16.7))
M0 = dict(x0=-4.6, x1=2.8, hz=2.7, y2=5.0, bx1=7.5, bz=2.3, by=3.4, over=0.27, verge=0.1, tz=4.6, ta=-4.25, tb=1.0, th=2.5)
M0_FRONT = [("win", 0.85, 1.0, 1.75, 2.25, dict(sh="open")), ("door", 3.2, 0.1, 4.2, 2.25), ("win", 5.5, 1.0, 6.4, 2.25, dict(sh="open")),
            ("win", 0.85, 3.25, 1.75, 4.4, dict(sh="open")), ("win", 3.25, 3.25, 4.15, 4.4, dict(sh="closed")), ("win", 5.5, 3.25, 6.4, 4.4, dict(sh="open"))]
M0_BARN = [("arch", 1.75, 0.1, 4.05, 2.75, dict(rise=0.75, double=True, bw=0.2, col=(rgb(96, 82, 66), rgb(150, 134, 112)), grey=0.6))]
M0_BACK = [("win", 5.0, 3.4, 5.7, 4.3, dict(sh="closed")), ("vent", 1.6, 1.5, 2.1, 1.95)]
M0_BBACK = [("vent", 2.0, 2.0, 2.5, 2.4)]
M0_GABLE = [("win", 2.4, 4.55, 3.0, 5.15, dict(sh="closed"))]
M0_BGABLE = [("win", 2.05, 2.45, 2.95, 3.5, dict(sh="closed")), ("vent", 0.9, 1.4, 1.4, 1.85)]
M1 = dict(x0=-3.2, x1=3.9, hz=2.6, y2=4.9, over=0.38, verge=0.1, tx0=-6.5, tz0=-2.6, tz1=1.2, ys=6.3, yS=6.7, yN=7.85, pt=0.3, tover=0.27)
M1_FRONT = [("win", 0.9, 1.0, 1.8, 2.25, dict(sh="open")), ("door", 3.05, 0.1, 4.05, 2.25), ("win", 5.3, 1.0, 6.2, 2.25, dict(sh="closed")),
            ("win", 0.9, 3.2, 1.8, 4.3, dict(sh="open")), ("win", 3.1, 3.2, 4.0, 4.3, dict(sh="open")), ("win", 5.3, 3.2, 6.2, 4.3, dict(sh="open"))]
M1_BACK = [("win", 4.9, 3.3, 5.6, 4.2, dict(sh="closed")), ("vent", 1.5, 1.5, 2.0, 1.95)]
M1_GABLE = [("win", 3.4, 3.2, 4.2, 4.3, dict(sh="open"))]
M1_TSOUTH = [("door", 1.35, 0.1, 2.3, 2.1, dict(col=(rgb(96, 82, 66), rgb(150, 134, 112)), grey=0.55)), ("win", 1.4, 3.1, 2.2, 4.0, dict(sh="closed")),
             ("holes", 0, 0, 0, 0, dict(at=[(0.75 + 0.36 * i, 5.63, 0.15, 0.24) for i in range(6)]))]
M1_TSIDE = [("vent", 1.6, 1.5, 2.1, 1.95)]
M1_BAND = (5.08, 5.22)  # the pigeonnier's band of glazed tiles, which no rat can climb past
M1_LEDGE = (5.5, 5.56)


def genoise_paint(L, cols, mortar, rows):
    """The genoise seen from in front: each row the mouths of canal tiles bedded in mortar, a flat tile's edge over them."""
    ones = np.ones_like(L.hgt)
    mortar = np.asarray(mortar, np.float32)
    L.put(ones, mortar * (1 + 0.05 * L.noise(0.3) + 0.03 * L.noise(0.03, beta=1.0))[..., None], 0.0, 0.9)
    cw = 0.2
    for i in range(rows):
        y0, y1 = GEN_H * i, GEN_H * (i + 1)
        band = (L.Y >= y0) & (L.Y < y1)
        k = np.floor(L.X / cw + 0.5 * (i % 2))
        xc = (k + 0.5 - 0.5 * (i % 2)) * cw
        d = np.hypot(L.X - xc, (L.Y - y0) * 1.05)
        tc = palette(cols, hsh(k, 20.0 + i)) * (1 + 0.16 * (hsh(k, 30.0 + i) - 0.5))[..., None]
        ring = band * smoothstep(0.011, 0.005, np.abs(d - 0.079))
        L.put(band * smoothstep(0.076, 0.070, d), mortar * 0.80, -0.006, 0.92, 0.75)  # the mortar the mouths are stopped with, in their shade
        L.put(ring, tc, 0.006, 0.85)
        L.put(L.rect(-1, y1 - 0.02, 99, y1 - 0.002, 0.5), palette(cols, hsh(np.floor(L.X / 0.31), 40.0 + i)) * 0.92, 0.004, 0.85)
        L.shade(L.rect(-1, y0, 99, y0 + 0.02, 1.5) * (1 if i else 0), 0.3)
    L.tint(smoothstep(0.4, 1.4, L.noise(0.3, beta=1.5)), rgb(110, 104, 90), 0.25)
    L.tint(smoothstep(0.9, 1.6, L.noise(0.08, beta=1.2)), rgb(214, 184, 96), 0.3)


def glazed(L, y0, y1, cols=(rgb(52, 110, 78), rgb(214, 168, 62))):
    """A band of glazed tiles round a pigeonnier: green and yellow, the glaze crazed and chipped."""
    m = L.rect(-1, y0, 99, y1, 0.6)
    k = np.floor(L.X / 0.14)
    f = L.X / 0.14 - k
    col = np.where((k % 2 == 0)[..., None], np.asarray(cols[0], np.float32), np.asarray(cols[1], np.float32)) * (1 + 0.2 * (hsh(k, 50.0) - 0.5))[..., None]
    jt = 1 - smoothstep(0.0, 0.07, np.minimum(f, 1 - f))
    L.shade(np.clip(blur(m, 2.0) - m, 0, 1) * 2 * (L.Y < y0), 0.4)
    L.put(m, mix(col, np.asarray(rgb(170, 160, 140), np.float32), jt * 0.8), 0.012 * (1 - jt), 0.3, 1.0)
    L.tint(m * smoothstep(1.0, 1.7, L.noise(0.06, beta=1.2)), rgb(186, 120, 86), 0.8)  # chipped to the biscuit
    L.tint(L.rect(-1, y0 - 0.5, 99, y0, 3.0) * smoothstep(-0.2, 0.9, streaks(L, 0.05, 0.6)) * smoothstep(y0 - 0.55, y0 - 0.02, L.Y), rgb(124, 114, 98), 0.25)


def mas_misc(atl, sty, W, Ls, seed, plain=None):
    """The regions both mas need besides their walls."""
    L = Layer(W, FT, 44, seed + 1)
    paint_footing(L, sty, seed + 1)
    atl.add("footing", L)
    L = Layer(16 * ROW, Ls + 0.03, 64, seed + 2)
    canal_tiles(L, P_TILE, 0.8, 0.45)
    L.col = mix(L.col, np.asarray(rgb(226, 206, 176), np.float32), 0.10)  # bleached
    atl.add("roof", L)
    L = Layer(2.4, 0.3, 60, seed + 3)
    ridge_tiles(L, (P_TILE[0], P_TILE[2]), rgb(214, 204, 180), 6, 0.4)
    atl.add("ridge", L)
    L = Layer(0.16, 0.07, 200, seed + 4)
    tile_end(L, P_TILE[2], rgb(206, 196, 172))  # (stopped with mortar against the mistral)
    atl.add("tileend", L)
    L = Layer(16 * ROW, 0.07, 64, seed + 5)
    eave_edge(L, P_TILE[0], 16)
    atl.add("eaveedge", L)
    L = Layer(3.2, 3 * GEN_H, 72, seed + 6)
    genoise_paint(L, P_TILE, rgb(218, 208, 184), 3)
    atl.add("genoise", L)
    L = Layer(1.2, 0.12, 60, seed + 7)  # under each row of the genoise: the tiles' bellies, mortar
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(190, 176, 150), rgb(160, 144, 120), 0.2, 0.003, 0.003))
    f = (L.X / 0.2) % 1.0
    L.tint(smoothstep(0.3, 0.1, np.abs(f - 0.5)), P_TILE[2] * 0.8, 0.6)
    L.shade(np.ones_like(L.hgt), 0.3)
    atl.add("gunder", L)
    L = Layer(1.4, 0.3, 64, seed + 8)  # weathered wood: the treille's poles, lintels
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.15, rgb(84, 70, 56), rgb(150, 134, 112), 0.002, 0.6, rgb(150, 144, 132), 0.2, depth=0.002)[0])
    atl.add("wood", L)
    L = Layer(1.3, 1.32, 60, seed + 9)  # dressed limestone: pillars, the bassin, the bench, copings
    st, sm = stonework(L, 0.33, 0.62, [P_DRESS, P_DRESS * 0.93, P_DRESS * 1.04, rgb(206, 192, 164)], rgb(188, 176, 150), joint=0.012, r=0.012, bulge=0.004, jh=0.03, jw=0.2, wob=0.003, tone=0.08)
    L.mat(np.ones_like(L.hgt), st)
    L.ao = 0.72 + 0.28 * sm
    L.col = L.col * (1 + 0.06 * L.noise(0.7) + 0.05 * streaks(L, 0.06, 1.0))[..., None]
    L.tint(smoothstep(0.5, 1.5, L.noise(0.3, beta=1.6)), rgb(120, 116, 100), 0.3)
    L.tint(smoothstep(1.0, 1.7, L.noise(0.08, beta=1.2)), rgb(206, 176, 90), 0.35)
    atl.add("stone", L)
    L = Layer(0.74, 1.5, 64, seed + 10)  # the stack: rendered, sooted at the top
    L.mat(np.ones_like(L.hgt), plaster(L, sty["render"][0], sty["render"][1], 0.6, 0.003, 0.004))
    L.col = L.col * (1 + 0.06 * L.noise(0.8) + 0.07 * streaks(L, 0.05, 1.0))[..., None]
    L.tint(smoothstep(0.9, 1.5, L.Y + 0.15 * L.noise(0.3)), rgb(52, 46, 42), 0.55)
    L.tint(smoothstep(0.3, 1.2, L.noise(0.3, beta=1.4)), rgb(130, 122, 104), 0.25)
    atl.add("stack", L)
    L = Layer(1.9, 1.2, 56, seed + 11)  # the terrace's flags
    st, sm = stonework(L, 0.42, 0.6, [P_DRESS * 0.9, P_DRESS * 0.82, P_DRESS * 0.96, rgb(190, 174, 146)], rgb(140, 128, 104), joint=0.016, r=0.03, bulge=0.004, jh=0.3, jw=0.4, wob=0.01, tone=0.08)
    L.mat(np.ones_like(L.hgt), st)
    L.ao = 0.7 + 0.3 * sm
    L.col = L.col * (1 + 0.08 * L.noise(0.6))[..., None]
    L.tint(smoothstep(0.3, 1.3, L.noise(0.4, beta=1.8)), sty["dirt"], 0.4)
    atl.add("paving", L)
    L = Layer(1.4, 0.5, 60, seed + 12)  # reveals: limewashed
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(226, 216, 192), rgb(200, 188, 162), 0.4, 0.003, 0.004))
    atl.add("reveal", L)
    L = Layer(0.3, 0.3, 48, seed + 13)
    L.put(np.ones_like(L.hgt), rgb(22, 19, 17), 0.0, 0.95, 0.4)
    atl.add("dark", L)
    L = Layer(0.8, 0.22, 60, seed + 14)
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(214, 204, 180), rgb(180, 168, 144), 0.2, 0.004, 0.004))
    L.tint(smoothstep(0.3, 1.3, L.noise(0.1, beta=1.3)), rgb(120, 114, 96), 0.35)
    atl.add("mortar", L)
    L = Layer(0.5, 0.6, 64, seed + 15)  # terracotta pots
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(196, 124, 84), rgb(164, 98, 66), 0.2, 0.002, 0.002))
    L.tint(smoothstep(0.2, 1.2, L.noise(0.1, beta=1.4)), rgb(218, 208, 188), 0.4)
    atl.add("terra", L)
    L = Layer(0.4, 0.3, 48, seed + 16)  # the water in the bassin: the sky in it, weed at its edge
    L.put(np.ones_like(L.hgt), mix(rgb(44, 64, 58), rgb(92, 122, 128), np.clip(0.5 + 0.4 * L.noise(0.3), 0, 1)), 0.0, 0.12)
    atl.add("water", L)
    L = Layer(0.9, 0.24, 60, seed + 17)  # a vine's trunk: grey, stringy
    n1, n2 = L.noise(0.5, 0.02, 1.5), L.noise(0.06, 0.006, 1.0)
    L.put(np.ones_like(L.hgt), mix(rgb(66, 54, 44), rgb(150, 132, 110), np.clip(0.45 + 0.3 * n1 + 0.2 * n2, 0, 1)), 0.004 * n1 + 0.002 * n2, 0.9)
    atl.add("bark", L)
    # Cut-out cards: the vine's leaves (a spray thinning downwards); lavender in flower.
    L = Layer(1.6, 0.8, 92, seed + 18)
    N = L.noise(0.4, beta=2.2)

    def dens(x, y):  # a spray of leaves: ragged all round, gaps in it
        e = min(x, 1.6 - x, y * 1.3, (0.8 - y) * 1.3) / 0.16
        return min(1.0, max(0.0, e + 0.5 * math.sin(9.0 * x + 4.0 * y))) * (1.0 if N[min(L.h - 1, int((0.8 - y) * L.ppm)), min(L.w - 1, int(x * L.ppm))] > -0.75 else 0.0)
    stems = [((0.08, 0.42), (1.52, 0.38))] + [((0.2 + 0.3 * i, 0.4), (0.3 + 0.3 * i + 0.1 * math.sin(i * 2.1), 0.4 + 0.25 * math.cos(i * 2.7))) for i in range(5)]
    leaf_card(L, 520, [rgb(74, 112, 44), rgb(92, 132, 50), rgb(60, 96, 40), rgb(110, 146, 60), rgb(138, 156, 66), rgb(84, 122, 46)], (0.042, 0.07), dens, 2.5, stems)
    atl.add("vine", L)
    L = Layer(0.56, 0.44, 120, seed + 19)
    L.a[:] = 0
    L.col[:] = rgb(128, 140, 116)
    rng = L.rng
    segs, tips = [], []
    for _ in range(150):
        a = rng.uniform(0.25, math.pi - 0.25)
        ln = rng.uniform(0.22, 0.4)
        x0_ = 0.28 + rng.uniform(-0.07, 0.07)
        x1_, y1_ = x0_ + ln * math.cos(a) * 0.72, 0.02 + ln * math.sin(a)
        segs.append(((x0_, 0.0), (x1_, y1_)))
        tips.append((x0_, x1_, y1_))
    sm_ = L.lines(segs, 0.007, 0.3)
    L.put(sm_, rgb(128, 140, 116) * (0.8 + 0.4 * np.clip(L.noise(0.05, beta=1.0), -1, 1))[..., None], 0.004, 0.8)
    L.a = np.maximum(L.a, np.clip(sm_ * 1.8, 0, 1))
    for _ in range(260):  # the grey leaves low down
        a, rr = rng.uniform(0.2, math.pi - 0.2), 0.17 * rng.random() ** 0.5
        ct_leaf(L, 0.28 + rr * math.cos(a) * 1.1, 0.01 + rr * math.sin(a), rng.uniform(0.012, 0.02), rgb(122, 138, 112) * rng.uniform(0.8, 1.25), 1.0, 0.006)
    for (xa, xb, yb) in tips:
        for j in range(5):
            t = 1 - 0.055 * j
            ct_leaf(L, xa + (xb - xa) * t, yb * t, 0.011, mix(rgb(108, 84, 170), rgb(142, 116, 196), rng.random()) * rng.uniform(0.85, 1.15), 0, 0.006, 0.6)
    atl.add("lavender", L)
    if plain is not None:  # the wall's own coat, with nothing on it: the inner faces of the parapets
        L = Layer(1.6, 0.6, 56, seed + 20)
        paint_wall(L, sty, [], seed + 20, plain + 0.0 * L.Y, eave=0, quoin=(False, False), ground=-5.0)
        atl.add("plain", L)


def mas0_paint(atl):
    c, sty = M0, P_STY
    W, D, y2, pm = c["x1"] - c["x0"], 2 * c["hz"], c["y2"], 72
    bw, bd, by = c["bx1"] - c["x1"], c["bz"] + c["hz"], c["by"]
    L = Layer(W, y2, pm, 501)
    paint_wall(L, sty, M0_FRONT, 501, -1.05 + 1.25 * smoothstep(2.8, 4.9, L.Y) + 0.5 * smoothstep(1.6, 0.0, np.abs(L.X - 5.9)) * smoothstep(2.4, 3.4, L.Y))
    atl.add("front", L)
    L = Layer(bw, by, pm, 502)
    paint_wall(L, sty, M0_BARN, 502, -1.2 + 0.9 * smoothstep(2.4, 3.4, L.Y), quoin=(False, True))
    bx0, bx1_ = 0.15, 1.45  # the bassin against this wall: the slab its spout comes through, the green under it
    dressed(L, L.rect(0.52, 0.62, 1.08, 1.22, 0.6), P_DRESS, 0.014)
    L.tint(L.rect(bx0, 0.0, bx1_, 0.75, 4.0) * smoothstep(-0.3, 0.8, L.noise(0.3, beta=1.6)), rgb(86, 104, 62), 0.5)
    L.tint(L.rect(0.7, 0.6, 0.9, 0.98, 3.0), rgb(86, 104, 62), 0.5)
    atl.add("bfront", L)
    L = Layer(W, y2, 50, 503)
    paint_wall(L, sty, M0_BACK, 503, -1.1 + 0.9 * smoothstep(3.0, 4.9, L.Y))
    L.tint(smoothstep(0.2, 1.2, L.noise(0.8, beta=2.0)) * smoothstep(2.0, 0.2, L.Y), sty["algae"], 0.25)
    atl.add("back", L)
    L = Layer(bw, by, 50, 504)
    paint_wall(L, sty, M0_BBACK, 504, None, quoin=(True, False))
    atl.add("bback", L)
    L = Layer(D, y2 + c["hz"] * PTN + 0.02, 66, 505)
    paint_wall(L, sty, M0_GABLE, 505, -1.0 + 1.3 * smoothstep(3.2, 5.4, L.Y), top=y2 + (c["hz"] - np.abs(L.X - c["hz"])) * PTN, eave=0.25)
    atl.add("gable", L)
    L = Layer(bd, by + bd / 2 * PTN + 0.02, 66, 506)
    paint_wall(L, sty, M0_BGABLE, 506, None, top=by + (bd / 2 - np.abs(L.X - bd / 2)) * PTN, eave=0.25)
    atl.add("bgable", L)
    mas_misc(atl, sty, W, (c["hz"] + c["over"]) / PCS, 520)


def mas1_paint(atl):
    c, sty = M1, P_STY1
    W, D, y2, pm = c["x1"] - c["x0"], 2 * c["hz"], c["y2"], 72
    tw, td = c["x0"] - c["tx0"], c["tz1"] - c["tz0"]

    def keep(L, lo=0.9):  # the render whole, but for what the damp has had off the foot of the wall and a patch or two
        return 0.95 - 1.5 * smoothstep(lo, 0.0, L.Y) - 0.9 * smoothstep(1.5, 2.3, L.noise(1.5, beta=2.6))
    L = Layer(W, y2, pm, 601)
    paint_wall(L, sty, M1_FRONT, 601, keep(L), band=P_BAND)
    atl.add("front", L)
    L = Layer(W, y2, 50, 602)
    paint_wall(L, sty, M1_BACK, 602, keep(L, 1.6), band=P_BAND)
    L.tint(smoothstep(0.2, 1.2, L.noise(0.8, beta=2.0)) * smoothstep(2.0, 0.2, L.Y), sty["algae"], 0.25)
    atl.add("back", L)
    L = Layer(D, y2 + c["hz"] * PTN + 0.02, 66, 603)
    paint_wall(L, sty, M1_GABLE, 603, keep(L), top=y2 + (c["hz"] - np.abs(L.X - c["hz"])) * PTN, eave=0.25, band=P_BAND)
    atl.add("gable", L)
    L = Layer(tw, c["yS"] + 0.03, pm, 604)
    paint_wall(L, sty, M1_TSOUTH, 604, keep(L), eave=0, band=P_BAND)
    L.shade(smoothstep(0.4, 0.0, c["ys"] - L.Y) * (L.Y < c["ys"]), 0.4, 0.45)
    glazed(L, *M1_BAND)
    dressed(L, L.rect(-1, M1_LEDGE[0], 99, M1_LEDGE[1], 0.6), P_DRESS, 0.016)
    L.shade(L.rect(-1, M1_LEDGE[0] - 0.06, 99, M1_LEDGE[0], 1.5), 0.35)
    dressed(L, L.rect(0.3, 0.62, 0.86, 1.22, 0.6), P_DRESS, 0.014)  # the trough's spout-stone
    L.tint(L.rect(0.1, 0.0, 1.1, 0.75, 4.0) * smoothstep(-0.3, 0.8, L.noise(0.3, beta=1.6)), rgb(86, 104, 62), 0.5)
    L.tint(L.rect(0.48, 0.6, 0.68, 0.98, 3.0), rgb(86, 104, 62), 0.5)
    atl.add("tsouth", L)
    L = Layer(td, c["yN"] + 0.03, 62, 605)
    paint_wall(L, sty, M1_TSIDE, 605, keep(L), eave=0, band=P_BAND)
    glazed(L, *M1_BAND)
    atl.add("tside", L)
    L = Layer(tw, c["yN"] + 0.03, 46, 606)
    paint_wall(L, sty, [], 606, keep(L, 1.8), eave=0)
    glazed(L, *M1_BAND)
    L.tint(smoothstep(0.2, 1.2, L.noise(0.8, beta=2.0)) * smoothstep(2.4, 0.2, L.Y), sty["algae"], 0.25)
    atl.add("tnorth", L)
    mas_misc(atl, sty, W, (c["hz"] + c["over"]) / PCS, 620, plain=0.9)


def mas_eave(m, R, a, b, out, y2, over, rows, ends=(True, True)):
    """The eaves of a mas: a genoise under the tiles' tails, what closes the roof over it."""
    yg = y2 - over * PTN
    pj = genoise(m, R, a, b, out, yg, rows, ends)
    A_, B_, o = V(a[0], yg, a[1]), V(b[0], yg, b[1]), unit(out)
    t = unit(B_ - A_)
    m.quad(R["gunder"], A_ + o * pj, B_ + o * pj, B_ + o * over, A_ + o * over, -UP)
    for on, p, sg in ((ends[0], A_, -1), (ends[1], B_, 1)):
        if on:
            ct_flat(m, R["mortar"], [p, p + o * over, p + UP * over * PTN], t * sg)


def mas_roof(m, R, xa, xb, zc, half, y2, over, rows, full, seed, verge=(0.1, 0.1), sag=0.03, ridge_ends=(True, True)):
    """A two-pitched roof of canal tiles, its ridge along x at z = zc from xa to xb (the walls' ends; `verge`
    how far it runs on past each), genoises under both eaves."""
    l0, l1 = xa - verge[0], xb + verge[1]
    Ls = (half + over) / PCS
    yt = y2 + RB - over * PTN
    yr = y2 + half * PTN
    mid_x, hl = (l0 + l1) / 2, (l1 - l0) / 2

    def sg_(x0, sgn):
        return lambda x, s: sag * max(0.0, 1 - ((x0 + sgn * x - mid_x) / hl) ** 2) * math.sin(math.pi * min(max(s / Ls, 0.0), 1.0)) ** 2
    tile_slope(m, R, (l1, yt, zc - half - over), (-1, 0, 0), (0, PSN, PCS), l1 - l0, Ls, full, seed, sag=sg_(l1, -1) if sag else None, sides=(verge[0] > 0, verge[1] > 0)[::-1])
    tile_slope(m, R, (l0, yt, zc + half + over), (1, 0, 0), (0, PSN, -PCS), l1 - l0, Ls, full, seed + 1, sag=sg_(l0, 1) if sag else None, sides=(verge[0] > 0, verge[1] > 0))
    ridge_run(m, R, (l0 - 0.02 * ridge_ends[0], yr + RB + 0.04, zc), (l1 + 0.02 * ridge_ends[1], yr + RB + 0.04, zc), full, seed + 2, ends=ridge_ends)
    mas_eave(m, R, (l1, zc - half), (l0, zc - half), (0, 0, -1), y2, over, rows, ends=(verge[1] > 0, verge[0] > 0))
    mas_eave(m, R, (l0, zc + half), (l1, zc + half), (0, 0, 1), y2, over, rows, ends=(verge[0] > 0, verge[1] > 0))
    gu = R["gunder"]
    for on, xi, xo in ((verge[0] > 0, xa, l0), (verge[1] > 0, xb, l1)):  # the verges' undersides
        if on:
            for s in (1, -1):
                m.quad(gu, (xi, y2, zc + s * half), (xo, y2, zc + s * half), (xo, yr, zc), (xi, yr, zc), (0, -1, 0))
    return yr


def pier(m, reg, x, z, s, y0, y1, full, foot_reg=None):
    """A square stone pillar, its picture not stretched; below the ground it is the footing's stone."""
    if foot_reg is not None:
        m.box(foot_reg, (x - s / 2, -FT, z - s / 2), (x + s / 2, y0, z + s / 2), None, skip="-y+y")
    n = max(1, int(math.ceil((y1 - y0) / reg.hm - 1e-6))) if full else 1
    for i in range(n):
        m.box(reg, (x - s / 2, y0 + (y1 - y0) * i / n, z - s / 2), (x + s / 2, y0 + (y1 - y0) * (i + 1) / n, z + s / 2), None, skip="-y" + ("" if i == n - 1 else "+y"))


def bassin(m, R, x0, x1, z0, z1, h, full, spout=True):
    """A stone trough against a wall (which stands at z0), full of water; the iron spout that fills it."""
    st, fg = R["stone"], R["footing"]
    m.box(fg, (x0, -FT, z0), (x1, 0, z1), None, skip="-y+y-z")
    m.box(st, (x0, 0, z0), (x1, h, z1), None, skip="-y+y-z")
    t = 0.11
    if not full:
        m.quad(st, (x0, h, z1), (x1, h, z1), (x1, h, z0), (x0, h, z0), UP)
        return
    hw = h - 0.09
    m.quad(st, (x0, h, z1), (x1, h, z1), (x1, h, z1 - t), (x0, h, z1 - t), UP)  # the rim
    m.quad(st, (x0, h, z1 - t), (x0 + t, h, z1 - t), (x0 + t, h, z0), (x0, h, z0), UP)
    m.quad(st, (x1 - t, h, z1 - t), (x1, h, z1 - t), (x1, h, z0), (x1 - t, h, z0), UP)
    m.quad(st, (x1 - t, hw, z1 - t), (x0 + t, hw, z1 - t), (x0 + t, h, z1 - t), (x1 - t, h, z1 - t), (0, 0, -1))  # its inside
    m.quad(st, (x0 + t, hw, z1 - t), (x0 + t, hw, z0), (x0 + t, h, z0), (x0 + t, h, z1 - t), (1, 0, 0))
    m.quad(st, (x1 - t, hw, z0), (x1 - t, hw, z1 - t), (x1 - t, h, z1 - t), (x1 - t, h, z0), (-1, 0, 0))
    m.quad(R["water"], (x0 + t, hw, z1 - t), (x1 - t, hw, z1 - t), (x1 - t, hw, z0), (x0 + t, hw, z0), UP, fit=True)
    if spout:
        xm = (x0 + x1) / 2
        bb.ct_pipe(m, R["dark"], [(xm, 0.98, z0 - 0.02), (xm, 0.98, z0 + 0.2), (xm, 0.93, z0 + 0.25)], 0.017, 5)


def leaf_sheet(m, reg, p0, p1, p2, p3, u0, u1, v0, v1, up):
    """A cut-out card of leaves seen from both sides: p0 -> p1 along u, p0 -> p3 along v."""
    uv = [reg.uv(u0, v0), reg.uv(u1, v0), reg.uv(u1, v1), reg.uv(u0, v1)]
    pts = [V(*p) for p in (p0, p1, p2, p3)]
    n = unit(np.cross(pts[1] - pts[0], pts[3] - pts[0]))
    for sg in (1, -1):
        m.poly(pts, uv, n * sg, [unit(n * sg + UP * 0.6)] * 4 if abs(n[1]) < 0.5 else None)


def lavender_pot(m, R, x, y, z, r, h, a0=0.3, full=True):
    pot(m, R, x, y, z, r, h, 8)
    cards(m, R["lavender"], (x, y + h - 0.03, z), r * 4.4, r * 3.4, 0.0, 0.56, 2, a0)


def bench(m, R, x0, x1, z0, z1, y0=0.0):
    """A stone bench: a slab on two blocks."""
    st = R["stone"]
    for xa in (x0 + 0.08, x1 - 0.3):
        m.box(st, (xa, y0, z0 + 0.04), (xa + 0.22, y0 + 0.38, z1 - 0.06), None, skip="-y+y")
    m.box(st, (x0, y0 + 0.38, z0), (x1, y0 + 0.46, z1), "x")


def mas_treille(m, R, hz, tz, ta, tb, th, full):
    """The terrace before a south front and the treille over it: stone pillars, poles, the vine."""
    slab(m, R, (ta - 0.2, -FT, hz), (tb + 0.2, 0.06, tz + 0.2))
    st, wo, vn = R["stone"], R["wood"], R["vine"]
    px = [ta + 0.0, (ta + tb) / 2, tb]
    for x in px:
        pier(m, st, x, tz, 0.3, 0.06, th, full)
    m.beam(wo, (ta - 0.3, th + 0.06, tz), (tb + 0.3, th + 0.06, tz), 0.11, 0.12)
    yw = th + 0.2  # the poles' height at the wall
    n = 9 if full else 0
    for i in range(n):
        x = ta + (tb - ta) * i / (n - 1)
        m.cyl(wo, (x, yw, hz + 0.02), (x, th + 0.17, tz + 0.22), 0.04, 0.035, 5, ref=(1, 0, 0))
    yl = th + 0.25
    xa_, xb_, za_, zb_ = ta - 0.4, tb + 0.4, hz + 0.05, tz + 0.3
    nx, nz = (4, 2) if full else (2, 1)
    k = 0
    for j in range(nz):  # the vine over the poles: sprays of leaves overlapping, none quite level
        for i in range(nx):
            xl, xr = max(xa_, xa_ + (xb_ - xa_) * (i - 0.12) / nx), min(xb_, xa_ + (xb_ - xa_) * (i + 1.12) / nx)
            zl, zr = max(za_, za_ + (zb_ - za_) * (j - 0.1) / nz), min(zb_, za_ + (zb_ - za_) * (j + 1.1) / nz)
            h0, h1 = 0.05 * math.sin(k * 2.3), 0.05 * math.cos(k * 1.7)
            u0, u1 = (0.0, 1.6) if k % 2 == 0 else (1.6, 0.0)
            leaf_sheet(m, vn, (xl, yl + h0, zr), (xr, yl + h1, zr), (xr, yl + 0.08 - h0, zl), (xl, yl + 0.08 - h1, zl), u0, u1, 0.0, 0.8, (0, 1, 0))
            k += 1
    nf = 4 if full else 2
    for i in range(nf):  # what hangs from the front pole
        xl, xr = max(xa_, xa_ + (xb_ - xa_) * (i - 0.08) / nf), min(xb_, xa_ + (xb_ - xa_) * (i + 1.08) / nf)
        u0, u1 = (1.6, 0.0) if i % 2 == 0 else (0.0, 1.6)
        dz = 0.06 * math.sin(i * 1.9)
        leaf_sheet(m, vn, (xl, yl - 0.55, tz + 0.2 + dz), (xr, yl - 0.5, tz + 0.2 - dz), (xr, yl + 0.14, tz + 0.1 - dz), (xl, yl + 0.14, tz + 0.1 + dz), u0, u1, 0.0, 0.8, (0, 0.6, 1))
    if full:
        for x, sg in ((xa_ + 0.08, -1), (xb_ - 0.08, 1)):
            leaf_sheet(m, vn, (x, yl - 0.5, za_ + 0.3), (x, yl - 0.55, zb_), (x - sg * 0.08, yl + 0.14, zb_), (x - sg * 0.08, yl + 0.14, za_ + 0.3), 0.0, 1.6, 0.0, 0.8, (sg, 0.6, 0))
        bk = R["bark"]  # the vine's trunk up the west pillar and along the pole
        pts = [V(px[0] + 0.24, -0.05, tz + 0.1), V(px[0] + 0.2, 0.7, tz + 0.17), V(px[0] + 0.12, 1.5, tz + 0.19), V(px[0] + 0.17, 2.2, tz + 0.17), V(px[0] + 0.4, th + 0.16, tz + 0.1), V(px[0] + 1.6, th + 0.2, tz + 0.08)]
        rs = [0.07, 0.055, 0.05, 0.045, 0.04, 0.025]
        for a, b, ra, rb in zip(pts, pts[1:], rs, rs[1:]):
            m.cyl(bk, a, b, ra, rb, 5, caps=(False, False), ref=(1, 0, 0))


def mas0_build(R, mid=False):
    c = M0
    m = Mesh(51)
    full = not mid
    R = dict(R, brick=R["stone"])
    x0, x1, hz, y2, bx1, bz, by, over = c["x0"], c["x1"], c["hz"], c["y2"], c["bx1"], c["bz"], c["by"], c["over"]
    W, D, bw, bd = x1 - x0, 2 * hz, bx1 - x1, bz + hz
    yr = y2 + hz * PTN
    bzc = (bz - hz) / 2
    byr = by + bd / 2 * PTN
    # The house, and the barn (remise) on its east end, set back a little from the front.
    do_wall(m, R, R["front"], (x0, 0, hz), (1, 0, 0), (0, 0, 1), [[(0, 0), (W, 0), (W, y2), (0, y2)]], M0_FRONT, full)
    do_wall(m, R, R["back"], (x1, 0, -hz), (-1, 0, 0), (0, 0, -1), [[(0, 0), (W, 0), (W, y2), (0, y2)]], M0_BACK, full)
    do_wall(m, R, R["gable"], (x0, 0, hz), (0, 0, -1), (-1, 0, 0), [[(0, 0), (D, 0), (D, y2), (hz, yr), (0, y2)]], M0_GABLE, full)
    do_wall(m, R, R["gable"], (x1, 0, hz), (0, 0, -1), (1, 0, 0), [[(0, 0), (D, 0), (D, y2), (hz, yr), (0, y2)]], M0_GABLE, full)
    do_wall(m, R, R["bfront"], (x1, 0, bz), (1, 0, 0), (0, 0, 1), [[(0, 0), (bw, 0), (bw, by), (0, by)]], M0_BARN, full)
    do_wall(m, R, R["bback"], (bx1, 0, -hz), (-1, 0, 0), (0, 0, -1), [[(0, 0), (bw, 0), (bw, by), (0, by)]], M0_BBACK, full)
    do_wall(m, R, R["bgable"], (bx1, 0, bz), (0, 0, -1), (1, 0, 0), [[(0, 0), (bd, 0), (bd, by), (bd / 2, byr), (0, by)]], M0_BGABLE, full)
    footing(m, R, (x0, hz), (x1, hz))
    footing(m, R, (x1, hz), (x1, bz), 0.5)
    footing(m, R, (x1, bz), (bx1, bz), 1.0)
    footing(m, R, (bx1, bz), (bx1, -hz), 2.0)
    footing(m, R, (bx1, -hz), (x1, -hz), 0.3)
    footing(m, R, (x1, -hz), (x0, -hz))
    footing(m, R, (x0, -hz), (x0, hz), 1.5)
    mas_roof(m, R, x0, x1, 0.0, hz, y2, over, 2, full, 61)
    mas_roof(m, R, x1, bx1, bzc, bd / 2, by, over, 2, full, 65, verge=(0.0, 0.1), sag=0.045, ridge_ends=(False, True))
    chimney(m, R, x0 + 0.5, 0.0, yr - 0.15, yr + 0.5, 0.5, 0.72, full, 70, flat=True)
    mas_treille(m, R, hz, c["tz"], c["ta"], c["tb"], c["th"], full)
    st = R["stone"]
    # The bassin against the barn, fed from the spring; the threshold; a bench under the vine; pots.
    bassin(m, R, x1 + 0.15, x1 + 1.45, bz, bz + 0.72, 0.6, full)
    slab(m, R, (x1 + 1.75, -FT, bz), (x1 + 4.05, 0.1, bz + 0.5), key="paving")
    if mid:
        return m
    m.box(st, (x0 + 3.1, 0.06, hz), (x0 + 4.3, 0.1, hz + 0.34), "x", skip="-y-z")
    bench(m, R, x0 + 4.55, x0 + 5.55 - 0.1, hz + 0.02, hz + 0.42, 0.06)
    lavender_pot(m, R, x0 + 2.85, 0.06, hz + 0.3, 0.17, 0.3, 0.3)
    lavender_pot(m, R, x0 + 4.9 - 0.4 + 2.2, 0.06, hz + 1.45, 0.2, 0.34, 0.9)
    pot(m, R, x0 + 2.45, 0.06, hz + 0.24, 0.12, 0.2, 7)
    cards(m, R["lavender"], (x0 + 2.45, 0.24, hz + 0.24), 0.5, 0.4, 0.0, 0.56, 2, 1.3)
    return m


def far_roof(f, tile, wall, xa, xb, zc, half, over, y2, gables=(True, True), verge=0.1):
    yr = y2 + half * PTN + RB
    for s in (1, -1):
        f.poly(tile, [(xa - verge * gables[0], y2 + RB - over * PTN, zc + s * (half + over)), (xb + verge * gables[1], y2 + RB - over * PTN, zc + s * (half + over)),
                      (xb + verge * gables[1], yr, zc), (xa - verge * gables[0], yr, zc)], (0, 1, s * 0.3))
    for on, x, sg in ((gables[0], xa, -1), (gables[1], xb, 1)):
        if on:
            f.poly(wall, [(x, y2, zc - half), (x, y2, zc + half), (x, yr - RB, zc)], (sg, 0, 0))


def mas0_far(f):
    c = M0
    x0, x1, hz, y2, bx1, bz, by, over = c["x0"], c["x1"], c["hz"], c["y2"], c["bx1"], c["bz"], c["by"], c["over"]
    wall = f.group("wall", f.colour((x0 - 0.05, 0.4, -hz - 0.05), (x1 + 0.05, y2, hz + 0.05)))
    f.box(wall, (x0, -FT, -hz), (x1, y2, hz), "-y+y")
    tile = f.group("tile", f.colour(lo=(-9, by, -9), ny=(0.5, 1)))
    far_roof(f, tile, wall, x0, x1, 0.0, hz, over, y2)
    barn = f.group("barn", f.colour((x1 + 0.3, 0.4, -hz - 0.05), (bx1 + 0.05, by, bz + 0.05)))
    f.box(barn, (x1, -FT, -hz), (bx1, by, bz), "-y+y-x")
    far_roof(f, tile, barn, x1, bx1, (bz - hz) / 2, (bz + hz) / 2, over, by, gables=(False, True))
    yr = y2 + hz * PTN
    stack = f.group("stack", f.colour((x0, yr + 0.1, -0.5), (x0 + 1.0, yr + 0.5, 0.5)))
    f.box(stack, (x0 + 0.25, yr - 0.1, -0.36), (x0 + 0.75, yr + 0.8, 0.36), "-y+y")
    tz, ta, tb, th = c["tz"], c["ta"], c["tb"], c["th"]
    vine = f.group("vine", f.colour((ta - 0.4, th, hz + 0.3), (tb + 0.4, th + 0.6, tz + 0.4), ny=(-1, 1)))
    f.poly(vine, [(ta - 0.35, th + 0.25, tz + 0.3), (tb + 0.35, th + 0.25, tz + 0.3), (tb + 0.35, th + 0.33, hz), (ta - 0.35, th + 0.33, hz)], (0, 1, 0))
    f.poly(vine, [(ta - 0.35, th - 0.3, tz + 0.2), (tb + 0.35, th - 0.3, tz + 0.2), (tb + 0.35, th + 0.25, tz + 0.2), (ta - 0.35, th + 0.25, tz + 0.2)], (0, 0, 1))
    stone = f.group("stone", f.colour((ta - 0.3, 0.1, tz - 0.2), (tb + 0.3, th, tz + 0.2)))
    for x in (ta, (ta + tb) / 2, tb):
        f.poly(stone, [(x - 0.15, -FT, tz + 0.15), (x + 0.15, -FT, tz + 0.15), (x + 0.15, th, tz + 0.15), (x - 0.15, th, tz + 0.15)], (0, 0, 1))
    pv = f.group("terrace", f.colour((ta - 0.2, 0.0, hz + 0.3), (tb + 0.2, 0.1, tz + 0.2), ny=(0.5, 1)))
    f.poly(pv, [(ta - 0.2, 0.06, tz + 0.2), (tb + 0.2, 0.06, tz + 0.2), (tb + 0.2, 0.06, hz), (ta - 0.2, 0.06, hz)], (0, 1, 0))


def mas1_build(R, mid=False):
    c = M1
    m = Mesh(52)
    full = not mid
    R = dict(R, brick=R["stone"])
    x0, x1, hz, y2, over = c["x0"], c["x1"], c["hz"], c["y2"], c["over"]
    tx0, tz0, tz1, ys, yS, yN, pt, tover = c["tx0"], c["tz0"], c["tz1"], c["ys"], c["yS"], c["yN"], c["pt"], c["tover"]
    W, D, tw, td = x1 - x0, 2 * hz, x0 - tx0, tz1 - tz0
    yr = y2 + hz * PTN
    rake = lambda u: yS + (yN - yS) * u / td  # noqa: E731  (the side walls' tops, u from the south)
    never = lambda op: False  # noqa: E731
    # The house.
    do_wall(m, R, R["front"], (x0, 0, hz), (1, 0, 0), (0, 0, 1), [[(0, 0), (W, 0), (W, y2), (0, y2)]], M1_FRONT, full)
    do_wall(m, R, R["back"], (x1, 0, -hz), (-1, 0, 0), (0, 0, -1), [[(0, 0), (W, 0), (W, y2), (0, y2)]], M1_BACK, full)
    do_wall(m, R, R["gable"], (x1, 0, hz), (0, 0, -1), (1, 0, 0), [[(0, 0), (D, 0), (D, y2), (hz, yr), (0, y2)]], M1_GABLE, full)
    gw = hz - tz1 + 0.02  # of the west gable only the strip in front of the pigeonnier shows
    do_wall(m, R, R["gable"], (x0, 0, hz), (0, 0, -1), (-1, 0, 0), [[(0, 0), (gw, 0), (gw, y2 + gw * PTN), (0, y2)]], M1_GABLE, full, cut=never)
    # The pigeonnier: a tower under a single pitch that falls to the south, its other three walls standing up past the tiles.
    do_wall(m, R, R["tsouth"], (tx0, 0, tz1), (1, 0, 0), (0, 0, 1),
            [[(0, 0), (tw, 0), (tw, ys), (0, ys)], [(0, ys), (pt, ys), (pt, yS), (0, yS)], [(tw - pt, ys), (tw, ys), (tw, yS), (tw - pt, yS)]], M1_TSOUTH, full)
    w = do_wall(m, R, R["tside"], (tx0, 0, tz1), (0, 0, -1), (-1, 0, 0), [[(0, 0), (td, 0), (td, yN), (0, yS)]], M1_TSIDE, full)
    ue = hz and (tz1 - 0.0)  # where the house's ridge meets the east wall
    do_wall(m, R, R["tside"], (x0, 0, tz1), (0, 0, -1), (1, 0, 0),
            [[(0, y2 + (hz - tz1) * PTN - 0.05), (ue, yr - 0.05), (ue, rake(ue)), (0, yS)], [(ue, yr - 0.05), (td, y2 - 0.05), (td, yN), (ue, rake(ue))]], M1_TSIDE, full, cut=never)
    wn = do_wall(m, R, R["tnorth"], (x0, 0, tz0), (-1, 0, 0), (0, 0, -1), [[(0, 0), (tw, 0), (tw, yN), (0, yN)]], [], full)
    ws = Wall(m, R["tsouth"], (tx0, 0, tz1), (1, 0, 0), (0, 0, 1))
    we = Wall(m, R["tside"], (x0, 0, tz1), (0, 0, -1), (1, 0, 0))
    if full:  # the glazed band and the flight ledge stand proud
        ws.ebox(0, M1_BAND[0], tw, M1_BAND[1], 0.03, sides="tb")
        w.ebox(0, M1_BAND[0], td, M1_BAND[1], 0.03, sides="tb")
        wn.ebox(0, M1_BAND[0], tw, M1_BAND[1], 0.03, sides="tb")
    ws.ebox(0.45, M1_LEDGE[0], tw - 0.45, M1_LEDGE[1], 0.14)
    footing(m, R, (x0, hz), (x1, hz))
    footing(m, R, (x1, hz), (x1, -hz), 1.0)
    footing(m, R, (x1, -hz), (x0, -hz))
    footing(m, R, (x0, tz0), (tx0, tz0), 2.0)
    footing(m, R, (tx0, tz0), (tx0, tz1), 0.5)
    footing(m, R, (tx0, tz1), (x0, tz1), 3.0)
    footing(m, R, (x0, tz1), (x0, hz), 1.5)
    mas_roof(m, R, x0, x1, 0.0, hz, y2, over, 3, full, 71, verge=(0.1, 0.1), ridge_ends=(False, True))
    chimney(m, R, x1 - 0.5, 0.0, yr - 0.15, yr + 0.5, 0.5, 0.72, full, 80, flat=True)
    # the pigeonnier's roof between its walls
    zi = tz0 + pt
    Lt = (tz1 - zi + tover) / PCS
    yt = ys + RB - tover * PTN
    tile_slope(m, R, (tx0 + pt, yt, tz1 + tover), (1, 0, 0), (0, PSN, -PCS), tw - 2 * pt, Lt, full, 75, sides=(True, True))
    mas_eave(m, R, (tx0, tz1), (x0, tz1), (0, 0, 1), ys, tover, 2)
    pl, st = R["plain"], R["stone"]
    bed = lambda z: ys + RB + (tz1 - z) * PTN - 0.04  # noqa: E731
    for xi, sg in ((tx0 + pt, 1), (x0 - pt, -1)):  # the parapets' inner faces
        m.quad(pl, (xi, bed(tz1), tz1), (xi, bed(zi), zi), (xi, rake(tz1 - zi), zi), (xi, yS, tz1), (sg, 0, 0))
    m.quad(pl, (tx0 + pt, bed(zi), zi), (x0 - pt, bed(zi), zi), (x0 - pt, yN, zi), (tx0 + pt, yN, zi), (0, 0, 1))
    e = 0.03  # their copings: flat stones, oversailing a little
    for xa, xb in ((tx0 - e, tx0 + pt + e), (x0 - pt - e, x0 + e)):
        a0, a1, b0, b1 = V(xa, yS, tz1 + e), V(xb, yS, tz1 + e), V(xa, rake(td - pt), zi), V(xb, rake(td - pt), zi)
        up = V(0, 0.05, 0)
        m.quad(st, a0 + up, a1 + up, b1 + up, b0 + up, UP)
        m.quad(st, a0, a1, a1 + up, a0 + up, (0, 0, 1))
        m.quad(st, b0, a0, a0 + up, b0 + up, (-1, 0, 0))
        m.quad(st, a1, b1, b1 + up, a1 + up, (1, 0, 0))
    m.box(st, (tx0 - e, yN - 0.0, tz0 - e), (x0 + e, yN + 0.05, zi + 0.0), "x", skip="-y")
    m.quad(st, (tx0 - e, yN, zi), (x0 + e, yN, zi), (x0 + e, yN, tz0 - e), (tx0 - e, yN, tz0 - e), -UP)
    # The trough in the corner by the tower door; the terrace along the front, a vine trained along a wire.
    bassin(m, R, tx0 + 0.1, tx0 + 1.06, tz1, tz1 + 0.62, 0.6, full)
    zt = hz + 0.95
    slab(m, R, (x0 + 0.1, -FT, hz), (x1 - 0.1, 0.06, zt))
    if mid:
        return m
    m.box(st, (x0 + 2.95, 0.06, hz), (x0 + 4.15, 0.1, hz + 0.34), "x", skip="-y-z")
    m.box(st, (tx0 + 1.25, 0.0, tz1), (tx0 + 2.4, 0.1, tz1 + 0.3), "x", skip="-y-z")
    vn, bk = R["vine"], R["bark"]
    for i in range(5):  # sprays of leaves along the wire, some standing further off the wall than others
        xl = x0 + 0.1 + 1.28 * i
        off, lift = (0.1, 0.0) if i % 2 == 0 else (0.24, 0.07)
        u0, u1 = (0.0, 1.6) if i % 2 == 0 else (1.6, 0.0)
        leaf_sheet(m, vn, (xl, 2.28 + lift, hz + off + 0.08), (xl + 1.75, 2.3 + lift, hz + off + 0.08), (xl + 1.75, 3.12 + lift, hz + off), (xl, 3.1 + lift, hz + off), u0, u1, 0.0, 0.8, (0, 0.5, 1))
    pts = [V(x0 + 2.72, 0.0, hz + 0.1), V(x0 + 2.66, 0.8, hz + 0.09), V(x0 + 2.74, 1.6, hz + 0.08), V(x0 + 2.62, 2.4, hz + 0.09), V(x0 + 2.0, 2.78, hz + 0.1)]
    rs = [0.07, 0.055, 0.045, 0.04, 0.02]
    for a, b, ra, rb in zip(pts, pts[1:], rs, rs[1:]):
        m.cyl(bk, a, b, ra, rb, 5, caps=(False, False), ref=(1, 0, 0))
    m.cyl(bk, pts[3], V(x0 + 3.6, 2.8, hz + 0.1), 0.035, 0.02, 4, caps=(False, False), ref=(0, 0, 1))
    bench(m, R, x0 + 4.25, x0 + 5.2, hz + 0.02, hz + 0.4, 0.06)
    lavender_pot(m, R, x0 + 2.25, 0.06, hz + 0.32, 0.18, 0.3, 0.3)
    lavender_pot(m, R, x0 + 6.6, 0.06, hz + 0.45, 0.21, 0.36, 0.9)
    lavender_pot(m, R, x0 + 0.5, 0.06, hz + 0.5, 0.19, 0.32, 1.6)
    return m


def mas1_far(f):
    c = M1
    x0, x1, hz, y2, over = c["x0"], c["x1"], c["hz"], c["y2"], c["over"]
    tx0, tz0, tz1, ys, yS, yN = c["tx0"], c["tz0"], c["tz1"], c["ys"], c["yS"], c["yN"]
    wall = f.group("wall", f.colour((x0 + 0.3, 0.4, -hz - 0.05), (x1 + 0.05, y2, hz + 0.05)))
    f.box(wall, (x0, -FT, -hz), (x1, y2, hz), "-y+y")
    tile = f.group("tile", f.colour(lo=(x0, y2, -9), ny=(0.5, 1)))
    far_roof(f, tile, wall, x0, x1, 0.0, hz, over, y2, gables=(False, True))
    tw = f.group("tower", f.colour((tx0 - 0.05, 0.4, tz0 - 0.05), (x0 + 0.05, ys, tz1 + 0.05)))
    f.poly(tw, [(tx0, -FT, tz1), (x0, -FT, tz1), (x0, ys, tz1), (tx0, ys, tz1)], (0, 0, 1))
    f.poly(tw, [(x0, -FT, tz0), (tx0, -FT, tz0), (tx0, yN, tz0), (x0, yN, tz0)], (0, 0, -1))
    for x, sg in ((tx0, -1), (x0, 1)):
        f.poly(tw, [(x, -FT, tz1), (x, -FT, tz0), (x, yN, tz0), (x, yS, tz1)], (sg, 0, 0))
    f.poly(tile, [(tx0, ys, tz1 + 0.27), (x0, ys, tz1 + 0.27), (x0, yN - 0.4, tz0), (tx0, yN - 0.4, tz0)], (0, 1, 0.3))
    yr = y2 + hz * PTN
    stack = f.group("stack", f.colour((x1 - 1.0, yr + 0.1, -0.5), (x1, yr + 0.5, 0.5)))
    f.box(stack, (x1 - 0.75, yr - 0.1, -0.36), (x1 - 0.25, yr + 0.8, 0.36), "-y+y")
    pv = f.group("terrace", f.colour((x0, 0.0, hz + 0.1), (x1, 0.1, hz + 1.0), ny=(0.5, 1)))
    f.poly(pv, [(x0 + 0.1, 0.06, hz + 0.95), (x1 - 0.1, 0.06, hz + 0.95), (x1 - 0.1, 0.06, hz), (x0 + 0.1, 0.06, hz)], (0, 1, 0))
    f.poly(pv, [(x0 + 0.1, -FT, hz + 0.95), (x1 - 0.1, -FT, hz + 0.95), (x1 - 0.1, 0.06, hz + 0.95), (x0 + 0.1, -FT + 0.86, hz + 0.95)], (0, 0, 1))


# ----------------------------------------------------------------------------------------------
# the other plans: the same walls and roofs (each house's own atlas) put together as other houses of the
# same country, so that a village is not one house many times over
#
#     farmhouse_1   the casa colonica of the Lorraine dukes' reforms (a "leopoldina"): a square block under a
#                   hipped roof, the colombaia rising out of the middle of it
#     farmhouse_2   a house that grew: two storeys over the cart house, a low stalla added on its end
#     farmhouse_3   the poorer podere: no tower; the outside stair to the loggia, a lean-to (the pigsty and
#                   the oven) against the gable; the other way round
#     mas_2         a mazet: one low storey of dwelling under its treille, the hay barn (feniere) standing
#                   higher than it on the west end (mas_0's stone)
#     mas_3         a small bastide: the square house under a hipped roof, a genoise all round it, a stack
#                   at each end of its short ridge (mas_1's ochre)
# ----------------------------------------------------------------------------------------------
def crop(ops, u0=0.0, u1=99.0, v0=0.0, v1=99.0):
    """The openings of an elevation that lie in the part u0..u1, v0..v1 of it, measured from that part's corner."""
    return [(op[0], op[1] - u0, op[2] - v0, op[3] - u0, op[4] - v0) + tuple(op[5:]) for op in ops
            if op[0] in CUT and op[1] >= u0 and op[3] <= u1 and op[2] >= v0 and op[4] <= v1]


def shift_x(m, dx):
    m.verts = [(x + dx, y, z) for x, y, z in m.verts]
    return m


def far_moved(far, dx=0.0, mirror=False):
    """A far twin described where its house was built, for a house then moved dx along x (and mirrored)."""
    sg = -1.0 if mirror else 1.0

    def fn(f):
        f.pt = np.stack([f.pt[:, 0] * sg - dx, f.pt[:, 1], f.pt[:, 2]], 1)  # (x_built = x * sg - dx: see moved())
        far(f)
        for _, _, tris in f.groups:
            out = []
            for a, b, d in tris:
                a, b, d = (np.array(((p[0] + dx) * sg, p[1], p[2])) for p in (a, b, d))
                out.append((a, d, b) if mirror else (a, b, d))
            tris[:] = out
    return fn


def moved(build, dx=0.0, mirror=False):
    def fn(R, mid=False):
        m = shift_x(build(R, mid), dx)
        return bb.ct_mirror(m) if mirror else m
    return fn


def hip_roof(m, R, xa, xb, hz, y2, over, tn, full, seed, ridge=True):
    """A hipped roof of canal tiles over the walls xa..xb, -hz..hz: two long slopes, a triangle at each end, the
    hips' tiles, the ridge between them. Returns the ridge's height."""
    cs, sn = 1 / math.hypot(1, tn), tn / math.hypot(1, tn)
    hw = hz + over
    Ls, yt, yr = hw / cs, y2 + RB - over * tn, y2 + hz * tn
    rise, fall = (lambda x: Ls * x / hw), (lambda x: Ls * (1 - x / hw))
    k = 0
    for O, A, U, parts in ((V(xa - over, yt, hw), V(1, 0, 0), V(0, sn, -cs), ((hw, rise), (xb - xa - 2 * hz, None), (hw, fall))),
                           (V(xb + over, yt, -hw), V(-1, 0, 0), V(0, sn, cs), ((hw, rise), (xb - xa - 2 * hz, None), (hw, fall))),
                           (V(xa - over, yt, -hw), V(0, 0, 1), V(cs, sn, 0), ((hw, rise), (hw, fall))),
                           (V(xb + over, yt, hw), V(0, 0, -1), V(-cs, sn, 0), ((hw, rise), (hw, fall)))):
        at = 0.0
        for W, top in parts:
            if W > 1e-6:
                tile_slope(m, R, O + A * at, A, U, W, Ls, full, seed + k, top=top)
            at += W
            k += 1
    for sx, xe, xr in ((-1, xa - over, xa + hz), (1, xb + over, xb - hz)):
        for sz in (1, -1):
            ridge_run(m, R, (xe, yt + 0.03, sz * hw), (xr, yr + RB + 0.05, 0), full, seed + k, seg=0.42, ends=(True, False))
            k += 1
    if ridge and xb - xa - 2 * hz > 0.3:
        ridge_run(m, R, (xa + hz - 0.12, yr + RB + 0.06, 0), (xb - hz + 0.12, yr + RB + 0.06, 0), full, seed + k)
    return yr


def far_hip(f, tile, xa, xb, hz, y2, over, tn):
    hw, ye, yr = hz + over, y2 + RB - over * tn, y2 + hz * tn + RB + 0.05
    a, b = V(xa + hz, yr, 0), V(xb - hz, yr, 0)
    for s in (1, -1):
        f.poly(tile, [(xa - over, ye, s * hw), (xb + over, ye, s * hw), b, a], (0, 1, s * 0.3))
    f.poly(tile, [(xa - over, ye, -hw), (xa - over, ye, hw), a], (-0.3, 1, 0))
    f.poly(tile, [(xb + over, ye, hw), (xb + over, ye, -hw), b], (0.3, 1, 0))


def fh_roof(m, R, xa, xb, zc, half, y2, full, seed, verge=(0.14, 0.14), sag=0.04):
    """A two-pitched roof of coppi alla toscana, its ridge along x at z = zc over the walls xa..xb: rafters' feet
    under both eaves; verge: how far it runs on past each end (0: it stops against a wall there)."""
    c = FH
    tn, cs, sn, over = c["tn"], c["cs"], c["sn"], c["over"]
    l0, l1 = xa - verge[0], xb + verge[1]
    Ls, yt, yr = (half + over) / cs, y2 + RB - over * tn, y2 + half * tn
    mid_x, hl = (l0 + l1) / 2, (l1 - l0) / 2
    on = (verge[0] > 0, verge[1] > 0)

    def sg_(x0, sgn):
        return lambda x, s: sag * max(0.0, 1 - ((x0 + sgn * x - mid_x) / hl) ** 2) * math.sin(math.pi * min(max(s / Ls, 0.0), 1.0)) ** 2
    tile_slope(m, R, (l1, yt, zc - half - over), (-1, 0, 0), (0, sn, cs), l1 - l0, Ls, full, seed, sag=sg_(l1, -1), sides=on[::-1])
    tile_slope(m, R, (l0, yt, zc + half + over), (1, 0, 0), (0, sn, -cs), l1 - l0, Ls, full, seed + 1, sag=sg_(l0, 1), sides=on)
    ridge_run(m, R, (l0 - 0.02 * on[0], yr + RB + 0.04, zc), (l1 + 0.02 * on[1], yr + RB + 0.04, zc), full, seed + 2, ends=on)
    tuscan_eave(m, R, (xb, zc - half), (xa, zc - half), (0, 0, -1), y2, tn, over, full)
    tuscan_eave(m, R, (xa, zc + half), (xb, zc + half), (0, 0, 1), y2, tn, over, full)
    sf = R["soffit"]
    for ok, xi, xo in ((on[0], xa, l0), (on[1], xb, l1)):  # the verges' undersides
        if ok:
            for s in (1, -1):
                ze = half + over
                m.quad(sf, (min(xi, xo), y2 - over * tn, zc + s * ze), (max(xi, xo), y2 - over * tn, zc + s * ze), (max(xi, xo), yr, zc), (min(xi, xo), yr, zc), (0, -1, 0))
    return yr


def fh_leanto(m, R, full):
    """farmhouse_3's lean-to against the right gable: three low walls of the stair's stone (its door in the end
    one), a single slope of tiles falling away from the house."""
    c, q = FH, FH_LEAN
    hx, tn, cs, sn = c["hx"], c["tn"], c["cs"], c["sn"]
    lw, z0, z1, yl, ol, vg = q["w"], q["z0"], q["z1"], q["y"], q["over"], q["verge"]
    yh = yl + lw * tn  # its walls' height against the house
    xo, dl = hx + lw, z1 - z0
    do_wall(m, R, R["stair"], (hx, 0, z1), (1, 0, 0), (0, 0, 1), [[(0, 0), (lw, 0), (lw, yl), (0, yh)]], [], full, uoff=2.0)
    do_wall(m, R, R["stair"], (xo, 0, z1), (0, 0, -1), (1, 0, 0), [[(0, 0), (dl, 0), (dl, yl), (0, yl)]], FH_STAIR, full)
    do_wall(m, R, R["stair"], (xo, 0, z0), (-1, 0, 0), (0, 0, -1), [[(0, 0), (lw, 0), (lw, yh), (0, yl)]], [], full, uoff=2.0)
    footing(m, R, (hx, z1), (xo, z1), 2.0)
    footing(m, R, (xo, z1), (xo, z0))
    footing(m, R, (xo, z0), (hx, z0), 2.0)
    yt = yl + RB - ol * tn
    tile_slope(m, R, (xo + ol, yt, z1 + vg), (0, 0, -1), (-cs, sn, 0), dl + 2 * vg, (lw + ol) / cs, full, 57, sides=(True, True))
    tuscan_eave(m, R, (xo, z1), (xo, z0), (1, 0, 0), yl, tn, ol, full)
    sf, mo = R["soffit"], R["mortar"]
    for s, zf in ((1, z1), (-1, z0)):
        m.quad(sf, (xo + ol, yl - ol * tn, zf), (xo + ol, yl - ol * tn, zf + s * vg), (hx, yh, zf + s * vg), (hx, yh, zf), (0, -1, 0))
    # where its tiles meet the gable: a fillet of mortar
    m.quad(mo, (hx, yh + RB, z1 + vg), (hx, yh + RB, z0 - vg), (hx + 0.02, yh + RB + 0.14, z0 - vg), (hx + 0.02, yh + RB + 0.14, z1 + vg), (1, 0.3, 0))
    if full:
        slab(m, R, (xo, -FT, z1 - 1.45), (xo + 0.45, 0.06, z1 - 0.1))


def fh_furnish(m, R, tubs=(), jar=None, logs=None, door=None):
    """What stands about a podere: lemon trees in tubs, an oil jar, the winter's wood against a north wall
    (logs: x from, x to, the wall's z), geraniums by a door."""
    tr, lm, pg = R["terra"], R["lemon"], R["plants"]
    for x, z, r, h, tall in tubs:
        pot(m, R, x, 0.08, z, r, h, 10)
        cards(m, lm, (x, 0.08 + h - 0.03, z), tall * 0.95, tall, 0.0, 0.9, 2, 0.4 + x)
    if jar:
        lathe(m, tr, [(0.13, 0.0), (0.27, 0.22), (0.31, 0.45), (0.25, 0.68), (0.15, 0.78), (0.19, 0.84), (0.14, 0.84)], 10, 1, at=(jar[0], 0, jar[1]), fit=True)
        m.cyl(R["dark"], (jar[0], 0.835, jar[1]), (jar[0], 0.84, jar[1]), 0.14, 0.14, 10, caps=(False, True), ref=(1, 0, 0))
    if logs:
        lg, bark = R["logs"], R["bark"]
        xa, xb, zw = logs
        za, yl_ = zw - 0.36, 1.2
        m.quad(lg, (xb, -0.05, za), (xa, -0.05, za), (xa, yl_, za), (xb, yl_, za), (0, 0, -1), fit=True)
        m.quad(bark, (xb, yl_, za), (xa, yl_, za), (xa, yl_, zw), (xb, yl_, zw), UP)
        for x, sg in ((xa, -1), (xb, 1)):
            m.quad(bark, (x, yl_, za), (x, yl_, zw), (x, -0.05, zw), (x, -0.05, za), (sg, 0, 0))
        slab(m, R, (xa - 0.1, -FT, za - 0.05), (xb + 0.1, -0.05, zw))
    for k, (x, z, y) in enumerate(door or ()):
        pot(m, R, x, y, z, 0.12, 0.2, 8)
        cards(m, pg, (x, y + 0.18, z), 0.4, 0.36, 0.3 * (k % 3) + 0.004, 0.3 * (k % 3 + 1) - 0.004, 2, 1.1 + k)


F1 = dict(dy=0.75, skirt=5.3)  # farmhouse_1's tower: how far above the base house's it stands, where its walls start


def fh1_build(R, mid=False):
    c = FH
    m = Mesh(42)
    full = not mid
    hx, hz, y2, tn, over, ty = c["hx"], c["hz"], c["y2"], c["tn"], c["over"], c["ty"]
    W, D = 2 * hx, 2 * hz
    # The block: its door in the middle of the south front (the base house's back elevation), the same behind.
    box = [[(0, 0), (W, 0), (W, y2), (0, y2)]]
    do_wall(m, R, R["back"], (-hx, 0, hz), (1, 0, 0), (0, 0, 1), box, FH_BACK, full)
    do_wall(m, R, R["back"], (hx, 0, -hz), (-1, 0, 0), (0, 0, -1), box, FH_BACK, full)
    gb = [[(0, 0), (D, 0), (D, y2), (0, y2)]]
    do_wall(m, R, R["gable"], (-hx, 0, hz), (0, 0, -1), (-1, 0, 0), gb, FH_GABLE, full)
    do_wall(m, R, R["gable"], (hx, 0, -hz), (0, 0, 1), (1, 0, 0), gb, FH_GABLE, full)
    footing(m, R, (-hx, hz), (hx, hz))
    footing(m, R, (hx, hz), (hx, -hz), 1.0)
    footing(m, R, (hx, -hz), (-hx, -hz))
    footing(m, R, (-hx, -hz), (-hx, hz), 1.5)
    hip_roof(m, R, -hx, hx, hz, y2, over, tn, full, 151, ridge=False)
    for a, b, o in (((-hx, hz), (hx, hz), (0, 0, 1)), ((hx, hz), (hx, -hz), (1, 0, 0)), ((hx, -hz), (-hx, -hz), (0, 0, -1)), ((-hx, -hz), (-hx, hz), (-1, 0, 0))):
        tuscan_eave(m, R, a, b, o, y2, tn, over, full, ext=(over, over))
    # The colombaia, out of the middle of the roof: the base house's tower, standing dy higher on a plain skirt.
    tw, dy, sk = D / 2, F1["dy"], F1["skirt"]
    h = tw / 2
    for o, ud, nd in (((-h, 0, h), (1, 0, 0), (0, 0, 1)), ((h, 0, h), (0, 0, -1), (1, 0, 0)), ((h, 0, -h), (-1, 0, 0), (0, 0, -1)), ((-h, 0, -h), (0, 0, 1), (-1, 0, 0))):
        Wall(m, R["tower"], o, ud, nd, voff=0.3 - sk).fill([(0, sk), (tw, sk), (tw, y2 + dy), (0, y2 + dy)])
        w = do_wall(m, R, R["tower"], (o[0], dy, o[2]), ud, nd, [[(0, y2), (tw, y2), (tw, ty), (0, ty)]], FH_TOWER, True, voff=-y2)
        w.ebox(0, y2 + 0.02, tw, y2 + 0.14, 0.04, sides="tb")
        if full:
            w.ebox(0, y2 + 0.93, tw, y2 + 1.05, 0.05, sides="tb")
    fh_tower_roof(m, R, 0.0, 0.0, tw, ty + dy, full)
    chimney(m, R, -1.7, -1.5, 5.1, y2 + hz * tn + 0.45, 0.6, 0.48, full, 170)
    slab(m, R, (-1.5, -FT, hz), (1.6, 0.08, hz + 1.15))
    if mid:
        return m
    fh_furnish(m, R, tubs=((-1.0, hz + 0.45, 0.25, 0.44, 1.3), (1.12, hz + 0.47, 0.27, 0.46, 1.4)), jar=(-2.6, hz + 0.42), logs=(1.3, 2.95, -hz),
               door=((2.55, hz + 0.3, 0.0), (2.9, hz + 0.26, 0.0)))
    return m


def fh1_far(f):
    c = FH
    hx, hz, y2, ty = c["hx"], c["hz"], c["y2"], c["ty"] + F1["dy"]
    wall = f.group("wall", f.colour((-hx - 0.05, 0.4, -hz - 0.05), (hx + 0.05, y2, hz + 0.05)))
    f.box(wall, (-hx, -FT, -hz), (hx, y2, hz), "-y+y")
    tile = f.group("tile", f.colour(lo=(-9, y2 - 0.6, -9), ny=(0.5, 1)))
    far_hip(f, tile, -hx, hx, hz, y2, c["over"], c["tn"])
    h = hz / 2
    tw = f.group("tower", f.colour((-h - 0.1, y2 + 1.0, -h - 0.1), (h + 0.1, ty, h + 0.1)))
    f.box(tw, (-h, y2 + 0.3, -h), (h, ty, h), "-y+y")
    far_pyramid(f, tile, 0.0, 0.0, h + c["tover"], ty)
    pv = f.group("paving", f.colour((-1.5, 0.0, hz + 0.1), (1.6, 0.1, hz + 1.2), ny=(0.5, 1)))
    f.poly(pv, [(-1.5, 0.08, hz + 1.15), (1.6, 0.08, hz + 1.15), (1.6, 0.08, hz), (-1.5, 0.08, hz)], (0, 1, 0))


F2 = dict(xw=-4.95, xj=0.0, xm=4.9, u0=2.1, yw=2.6, zf=2.0, zb=-1.9)  # farmhouse_2: the wing, the join, the house; the wing's eaves, front, back


def fh2_build(R, mid=False):
    c, q = FH, F2
    m = Mesh(43)
    full = not mid
    hz, y2, tn = c["hz"], c["y2"], c["tn"]
    xw, xj, xm, u0, yw, zf, zb = q["xw"], q["xj"], q["xm"], q["u0"], q["yw"], q["zf"], q["zb"]
    W, D, Ww, Dw = xm - xj, 2 * hz, xj - xw, zf - zb
    yr, zc = y2 + hz * tn, (zf + zb) / 2
    ywr = yw + Dw / 2 * tn
    # The house: the right-hand part of the base house's front (the cart door, the windows over it), of its back.
    box = [[(0, 0), (W, 0), (W, y2), (0, y2)]]
    gb = [[(0, 0), (D, 0), (D, y2), (hz, yr), (0, y2)]]
    do_wall(m, R, R["front"], (xj, 0, hz), (1, 0, 0), (0, 0, 1), box, crop(FH_FRONT, u0), full, uoff=u0)
    do_wall(m, R, R["back"], (xm, 0, -hz), (-1, 0, 0), (0, 0, -1), box, crop(FH_BACK, u0), full, uoff=u0)
    do_wall(m, R, R["gable"], (xm, 0, hz), (0, 0, -1), (1, 0, 0), gb, FH_GABLE, full)
    do_wall(m, R, R["gable"], (xj, 0, hz), (0, 0, -1), (-1, 0, 0), gb, FH_GABLE, full, cut=lambda op: op[0] == "win")
    # The stalla: one storey, the foot of the back elevation on both its long walls; its gable the top of the house's.
    lowb = [[(0, 0), (Ww, 0), (Ww, yw), (0, yw)]]
    do_wall(m, R, R["back"], (xw, 0, zf), (1, 0, 0), (0, 0, 1), lowb, crop(FH_BACK, 0.0, Ww, 0.0, yw), full)
    ub = 2 * c["hx"] - Ww
    do_wall(m, R, R["back"], (xj, 0, zb), (-1, 0, 0), (0, 0, -1), lowb, crop(FH_BACK, ub, 99.0, 0.0, yw), full, uoff=ub)
    gu, gv = (D - Dw) / 2, y2 - yw
    do_wall(m, R, R["gable"], (xw, 0, zf), (0, 0, -1), (-1, 0, 0), [[(0, 0), (Dw, 0), (Dw, yw), (Dw / 2, ywr), (0, yw)]], crop(FH_GABLE, gu, gu + Dw, gv), full, uoff=gu, voff=gv)
    footing(m, R, (xw, zf), (xj, zf))
    footing(m, R, (xj, zf), (xj, hz), 3.0)
    footing(m, R, (xj, hz), (xm, hz), 1.0)
    footing(m, R, (xm, hz), (xm, -hz), 1.0)
    footing(m, R, (xm, -hz), (xj, -hz))
    footing(m, R, (xj, -hz), (xj, zb), 3.0)
    footing(m, R, (xj, zb), (xw, zb), 1.0)
    footing(m, R, (xw, zb), (xw, zf), 1.5)
    fh_roof(m, R, xj, xm, 0.0, hz, y2, full, 251)
    fh_roof(m, R, xw, xj, zc, Dw / 2, yw, full, 255, verge=(0.14, 0.0), sag=0.03)
    mo = R["mortar"]  # the fillet where the wing's tiles meet the house
    for s in (1, -1):
        m.quad(mo, (xj, yw + RB - 0.42 * tn, zc + s * (Dw / 2 + 0.42)), (xj, ywr + RB, zc), (xj - 0.02, ywr + RB + 0.14, zc), (xj - 0.02, yw + RB - 0.42 * tn + 0.14, zc + s * (Dw / 2 + 0.42)), (-1, 0.3, 0))
    chimney(m, R, xj + 1.1, -1.15, y2 + (hz - 1.15 - 0.3) * tn - 0.1, yr + 0.55, 0.6, 0.48, full, 270)
    ax = 5.0 - u0 + xj  # the cart door's left jamb
    slab(m, R, (ax - 0.35, -FT, hz), (xm + 0.1, 0.08, hz + 1.25))
    slab(m, R, (xw + 2.8, -FT, zf), (xw + 4.3, 0.06, zf + 0.6))
    if mid:
        return m
    fh_furnish(m, R, tubs=((ax - 0.2, hz + 0.42, 0.22, 0.4, 1.2),), jar=(xw + 2.3, zf + 0.42), logs=(xw + 0.35, xw + 2.0, zb),
               door=((xw + 4.6, zf + 0.25, 0.0), (xj + 0.4, hz + 0.3, 0.0), (xj + 0.78, hz + 0.24, 0.0)))
    return m


def fh2_far(f):
    c, q = FH, F2
    hz, y2 = c["hz"], c["y2"]
    xw, xj, xm, yw, zf, zb = q["xw"], q["xj"], q["xm"], q["yw"], q["zf"], q["zb"]
    wall = f.group("wall", f.colour((xj + 0.3, 0.4, -hz - 0.05), (xm + 0.05, y2, hz + 0.05)))
    f.box(wall, (xj, -FT, -hz), (xm, y2, hz), "-y+y")
    tile = f.group("tile", f.colour(lo=(-9, yw - 0.3, -9), ny=(0.5, 1)))
    eaves = f.group("eaves", f.colour(lo=(-9, yw - 0.6, -9), ny=(-1, -0.5)))
    f.roof(tile, eaves, wall, "x", hz, c["over"], y2 + RB, math.atan(c["tn"]), xj - c["verge"], xm + c["verge"], RB, xj, xm)
    wing = f.group("wing", f.colour((xw - 0.05, 0.3, zb - 0.05), (xj - 0.3, yw, zf + 0.05)))
    f.box(wing, (xw, -FT, zb), (xj, yw, zf), "-y+y+x")
    zc, half = (zf + zb) / 2, (zf - zb) / 2
    ye, yr = yw + RB - c["over"] * c["tn"], yw + half * c["tn"] + RB
    for s in (1, -1):
        f.poly(tile, [(xw - 0.14, ye, zc + s * (half + c["over"])), (xj, ye, zc + s * (half + c["over"])), (xj, yr, zc), (xw - 0.14, yr, zc)], (0, 1, s * 0.3))
    f.poly(wing, [(xw, yw, zb), (xw, yw, zf), (xw, yr - RB, zc)], (-1, 0, 0))


def fh3_build(R, mid=False):
    return fh_build(R, mid, tower=False)


FH3_DX = -1.28


# ---- mas_2: the mazet --------------------------------------------------------------------------
M2 = dict(x0=-4.8, x1=0.1, bx1=4.8, yh=2.9, tz=4.4, th=2.2)


def mas2_build(R, mid=False):
    c, q = M0, M2
    m = Mesh(53)
    full = not mid
    R = dict(R, brick=R["stone"])
    hz, bz, by, over = c["hz"], c["bz"], c["by"], c["over"]
    x0, x1, bx1, yh = q["x0"], q["x1"], q["bx1"], q["yh"]
    W, D, bw, bd = x1 - x0, 2 * hz, bx1 - x1, bz + hz
    gv = c["y2"] - yh  # the gable's picture, moved down to these eaves
    yr = yh + hz * PTN
    bzc, byr = (bz - hz) / 2, by + bd / 2 * PTN
    never = lambda op: False  # noqa: E731
    # The dwelling: the foot of mas_0's front, two bays of it; its north wall blind.
    low = [[(0, 0), (W, 0), (W, yh), (0, yh)]]
    do_wall(m, R, R["front"], (x0, 0, hz), (1, 0, 0), (0, 0, 1), low, crop(M0_FRONT, 0.0, W, 0.0, yh), full)
    ub = (c["x1"] - c["x0"]) - W
    do_wall(m, R, R["back"], (x1, 0, -hz), (-1, 0, 0), (0, 0, -1), low, [], full, uoff=ub)
    do_wall(m, R, R["gable"], (x0, 0, hz), (0, 0, -1), (-1, 0, 0), [[(0, 0), (D, 0), (D, yh), (hz, yr), (0, yh)]], crop(M0_GABLE, 0.0, 99.0, gv), full, voff=gv)
    gw = hz - bz + 0.02  # of its east gable only the strip in front of the barn shows
    do_wall(m, R, R["gable"], (x1, 0, hz), (0, 0, -1), (1, 0, 0), [[(0, 0), (gw, 0), (gw, yh + gw * PTN), (0, yh)]], [], full, voff=gv)
    # The barn, higher than the house: its west gable stands up out of the house's roof.
    do_wall(m, R, R["bfront"], (x1, 0, bz), (1, 0, 0), (0, 0, 1), [[(0, 0), (bw, 0), (bw, by), (0, by)]], M0_BARN, full)
    do_wall(m, R, R["bback"], (bx1, 0, -hz), (-1, 0, 0), (0, 0, -1), [[(0, 0), (bw, 0), (bw, by), (0, by)]], M0_BBACK, full)
    do_wall(m, R, R["bgable"], (bx1, 0, bz), (0, 0, -1), (1, 0, 0), [[(0, 0), (bd, 0), (bd, by), (bd / 2, byr), (0, by)]], M0_BGABLE, full)
    do_wall(m, R, R["bgable"], (x1, 0, -hz), (0, 0, 1), (-1, 0, 0), [[(0, yh - 0.2), (bd, yh - 0.2), (bd, by), (bd / 2, byr), (0, by)]], M0_BGABLE, full, cut=never)
    footing(m, R, (x0, hz), (x1, hz))
    footing(m, R, (x1, hz), (x1, bz), 0.5)
    footing(m, R, (x1, bz), (bx1, bz), 1.0)
    footing(m, R, (bx1, bz), (bx1, -hz), 2.0)
    footing(m, R, (bx1, -hz), (x1, -hz), 0.3)
    footing(m, R, (x1, -hz), (x0, -hz))
    footing(m, R, (x0, -hz), (x0, hz), 1.5)
    mas_roof(m, R, x0, x1, 0.0, hz, yh, over, 2, full, 161, ridge_ends=(True, False))
    mas_roof(m, R, x1, bx1, bzc, bd / 2, by, over, 2, full, 165, sag=0.045)
    chimney(m, R, x0 + 0.5, 0.0, yr - 0.15, yr + 0.75, 0.5, 0.72, full, 170, flat=True)
    mas_treille(m, R, hz, q["tz"], x0 + 0.35, x1 - 0.25, q["th"], full)
    st = R["stone"]
    bassin(m, R, x1 + 0.15, x1 + 1.45, bz, bz + 0.72, 0.6, full)
    slab(m, R, (x1 + 1.75, -FT, bz), (x1 + 4.05, 0.1, bz + 0.5), key="paving")
    if mid:
        return m
    m.box(st, (x0 + 3.1, 0.06, hz), (x0 + 4.3, 0.1, hz + 0.34), "x", skip="-y-z")
    bench(m, R, x0 + 1.9, x0 + 2.85, hz + 0.02, hz + 0.42, 0.06)
    lavender_pot(m, R, x0 + 0.45, 0.06, hz + 0.4, 0.2, 0.34, 0.3)
    lavender_pot(m, R, x0 + 4.6, 0.06, hz + 0.3, 0.17, 0.3, 0.9)
    pot(m, R, x0 + 3.0, 0.06, hz + 1.3, 0.12, 0.2, 7)
    cards(m, R["lavender"], (x0 + 3.0, 0.24, hz + 1.3), 0.5, 0.4, 0.0, 0.56, 2, 1.3)
    return m


def mas2_far(f):
    c, q = M0, M2
    hz, bz, by, over = c["hz"], c["bz"], c["by"], c["over"]
    x0, x1, bx1, yh, tz, th = q["x0"], q["x1"], q["bx1"], q["yh"], q["tz"], q["th"]
    ta, tb = x0 + 0.35, x1 - 0.25
    wall = f.group("wall", f.colour((x0 - 0.05, 0.4, -hz - 0.05), (x1 - 0.3, yh - 0.4, hz + 0.05)))
    f.box(wall, (x0, -FT, -hz), (x1, yh, hz), "-y+y+x")
    tile = f.group("tile", f.colour(lo=(-9, yh - 0.2, -9), ny=(0.5, 1)))
    far_roof(f, tile, wall, x0, x1, 0.0, hz, over, yh, gables=(True, False))
    barn = f.group("barn", f.colour((x1 + 0.3, 0.4, -hz - 0.05), (bx1 + 0.05, by, bz + 0.05)))
    f.box(barn, (x1, -FT, -hz), (bx1, by, bz), "-y+y")
    far_roof(f, tile, barn, x1, bx1, (bz - hz) / 2, (bz + hz) / 2, over, by)
    yr = yh + hz * PTN
    stack = f.group("stack", f.colour((x0, yr + 0.1, -0.5), (x0 + 1.0, yr + 0.7, 0.5)))
    f.box(stack, (x0 + 0.25, yr - 0.1, -0.36), (x0 + 0.75, yr + 1.05, 0.36), "-y+y")
    vine = f.group("vine", f.colour((ta - 0.4, th, hz + 0.3), (tb + 0.4, th + 0.6, tz + 0.4), ny=(-1, 1)))
    f.poly(vine, [(ta - 0.35, th + 0.25, tz + 0.3), (tb + 0.35, th + 0.25, tz + 0.3), (tb + 0.35, th + 0.33, hz), (ta - 0.35, th + 0.33, hz)], (0, 1, 0))
    f.poly(vine, [(ta - 0.35, th - 0.3, tz + 0.2), (tb + 0.35, th - 0.3, tz + 0.2), (tb + 0.35, th + 0.25, tz + 0.2), (ta - 0.35, th + 0.25, tz + 0.2)], (0, 0, 1))
    pv = f.group("terrace", f.colour((ta - 0.2, 0.0, hz + 0.3), (tb + 0.2, 0.1, tz + 0.2), ny=(0.5, 1)))
    f.poly(pv, [(ta - 0.2, 0.06, tz + 0.2), (tb + 0.2, 0.06, tz + 0.2), (tb + 0.2, 0.06, hz), (ta - 0.2, 0.06, hz)], (0, 1, 0))
    f.poly(pv, [(ta - 0.2, -FT, tz + 0.2), (tb + 0.2, -FT, tz + 0.2), (tb + 0.2, 0.06, tz + 0.2), (ta - 0.2, 0.06, tz + 0.2)], (0, 0, 1))


# ---- mas_3: the bastide ------------------------------------------------------------------------
M3 = dict(hx=3.55, rows=3)


def genoise_ring(m, R, xa, xb, hz, y2, over, rows):
    """A genoise all round a hipped house, mitred at the corners; what closes the roof over it."""
    yg = y2 - over * PTN
    ge, gu = R["genoise"], R["gunder"]
    cn = [V(xa, yg, hz), V(xb, yg, hz), V(xb, yg, -hz), V(xa, yg, -hz)]
    for k in range(4):
        a, b = cn[k], cn[(k + 1) % 4]
        t = unit(b - a)
        o = unit(np.cross(t, UP))
        ln = np.linalg.norm(b - a)
        for i in range(rows):
            pj, pj0 = GEN_OUT * (i + 1), GEN_OUT * i
            y0, y1 = -GEN_H * (rows - i), -GEN_H * (rows - i - 1)
            p, q_ = a + o * pj - t * pj, b + o * pj + t * pj
            nch = max(1, int(math.ceil((ln + 2 * pj) / ge.wm - 1e-6)))
            for ch in range(nch):
                pa, pb = p + (q_ - p) * ch / nch, p + (q_ - p) * (ch + 1) / nch
                lu = (ln + 2 * pj) / nch
                m.poly([pa + UP * y0, pb + UP * y0, pb + UP * y1, pa + UP * y1], [ge.uv(0, GEN_H * i), ge.uv(lu, GEN_H * i), ge.uv(lu, GEN_H * (i + 1)), ge.uv(0, GEN_H * (i + 1))], o)
            m.quad(gu, a + o * pj0 - t * pj0 + UP * y0, b + o * pj0 + t * pj0 + UP * y0, q_ + UP * y0, p + UP * y0, -UP)
        pj = GEN_OUT * rows
        m.quad(gu, a + o * pj - t * pj, b + o * pj + t * pj, b + o * over + t * over, a + o * over - t * over, -UP)


def mas3_build(R, mid=False):
    c, q = M1, M3
    m = Mesh(54)
    full = not mid
    R = dict(R, brick=R["stone"])
    hx, hz, y2, over, rows = q["hx"], c["hz"], c["y2"], c["over"], q["rows"]
    W, D = 2 * hx, 2 * hz
    box, gb = [[(0, 0), (W, 0), (W, y2), (0, y2)]], [[(0, 0), (D, 0), (D, y2), (0, y2)]]
    do_wall(m, R, R["front"], (-hx, 0, hz), (1, 0, 0), (0, 0, 1), box, M1_FRONT, full)
    do_wall(m, R, R["back"], (hx, 0, -hz), (-1, 0, 0), (0, 0, -1), box, M1_BACK, full)
    do_wall(m, R, R["gable"], (hx, 0, hz), (0, 0, -1), (1, 0, 0), gb, M1_GABLE, full)
    do_wall(m, R, R["gable"], (-hx, 0, -hz), (0, 0, 1), (-1, 0, 0), gb, M1_GABLE, full)
    footing(m, R, (-hx, hz), (hx, hz))
    footing(m, R, (hx, hz), (hx, -hz), 1.0)
    footing(m, R, (hx, -hz), (-hx, -hz))
    footing(m, R, (-hx, -hz), (-hx, hz), 1.5)
    yr = hip_roof(m, R, -hx, hx, hz, y2, over, PTN, full, 181)
    genoise_ring(m, R, -hx, hx, hz, y2, over, rows)
    for k, cx in enumerate((-(hx - hz) + 0.2, hx - hz - 0.2)):
        chimney(m, R, cx, 0.0, yr - 0.2, yr + 0.55, 0.5, 0.72, full, 190 + k, flat=True)
    zt = hz + 0.95
    slab(m, R, (-hx + 0.1, -FT, hz), (hx - 0.1, 0.06, zt))
    if mid:
        return m
    x0 = -hx
    st, vn, bk = R["stone"], R["vine"], R["bark"]
    m.box(st, (x0 + 2.95, 0.06, hz), (x0 + 4.15, 0.1, hz + 0.34), "x", skip="-y-z")
    for i in range(5):  # the vine on its wire between the storeys
        xl = x0 + 0.1 + 1.28 * i
        off, lift = (0.1, 0.0) if i % 2 == 0 else (0.24, 0.07)
        u0, u1 = (0.0, 1.6) if i % 2 == 0 else (1.6, 0.0)
        leaf_sheet(m, vn, (xl, 2.28 + lift, hz + off + 0.08), (xl + 1.75, 2.3 + lift, hz + off + 0.08), (xl + 1.75, 3.12 + lift, hz + off), (xl, 3.1 + lift, hz + off), u0, u1, 0.0, 0.8, (0, 0.5, 1))
    pts = [V(x0 + 4.38, 0.0, hz + 0.1), V(x0 + 4.44, 0.8, hz + 0.09), V(x0 + 4.36, 1.6, hz + 0.08), V(x0 + 4.48, 2.4, hz + 0.09), V(x0 + 5.1, 2.78, hz + 0.1)]
    rs = [0.07, 0.055, 0.045, 0.04, 0.02]
    for a, b, ra, rb in zip(pts, pts[1:], rs, rs[1:]):
        m.cyl(bk, a, b, ra, rb, 5, caps=(False, False), ref=(1, 0, 0))
    m.cyl(bk, pts[3], V(x0 + 3.5, 2.8, hz + 0.1), 0.035, 0.02, 4, caps=(False, False), ref=(0, 0, 1))
    bench(m, R, x0 + 1.85, x0 + 2.8, hz + 0.02, hz + 0.4, 0.06)
    for x, r, h, a0 in ((x0 + 2.55 + 0.25, 0.0, 0.0, 0.0), (x0 + 0.5, 0.2, 0.34, 0.3), (x0 + 6.6, 0.2, 0.34, 0.9), (x0 + 4.75, 0.17, 0.3, 1.6)):
        if r:
            lavender_pot(m, R, x, 0.06, hz + 0.5, r, h, a0)
    return m


def mas3_far(f):
    c, q = M1, M3
    hx, hz, y2, over = q["hx"], c["hz"], c["y2"], c["over"]
    wall = f.group("wall", f.colour((-hx - 0.05, 0.4, -hz - 0.05), (hx + 0.05, y2 - 0.4, hz + 0.05)))
    f.box(wall, (-hx, -FT, -hz), (hx, y2, hz), "-y+y")
    tile = f.group("tile", f.colour(lo=(-9, y2 - 0.2, -9), ny=(0.5, 1)))
    far_hip(f, tile, -hx, hx, hz, y2, over, PTN)
    yr = y2 + hz * PTN
    stack = f.group("stack", f.colour((-1.4, yr + 0.1, -0.5), (1.4, yr + 0.5, 0.5)))
    for cx in (-(hx - hz) + 0.2, hx - hz - 0.2):
        f.box(stack, (cx - 0.25, yr - 0.2, -0.36), (cx + 0.25, yr + 0.85, 0.36), "-y+y")
    pv = f.group("terrace", f.colour((-hx, 0.0, hz + 0.1), (hx, 0.1, hz + 1.0), ny=(0.5, 1)))
    f.poly(pv, [(-hx + 0.1, 0.06, hz + 0.95), (hx - 0.1, 0.06, hz + 0.95), (hx - 0.1, 0.06, hz), (-hx + 0.1, 0.06, hz)], (0, 1, 0))
    f.poly(pv, [(-hx + 0.1, -FT, hz + 0.95), (hx - 0.1, -FT, hz + 0.95), (hx - 0.1, 0.06, hz + 0.95), (-hx + 0.1, 0.06, hz + 0.95)], (0, 0, 1))


# ----------------------------------------------------------------------------------------------
# the registry, export, check, previews
# ----------------------------------------------------------------------------------------------
ATLASES = {"farmhouse": fh_paint, "mas_0": mas0_paint, "mas_1": mas1_paint}
MODELS = {"farmhouse": ("farmhouse", fh_build, fh_far), "mas_0": ("mas_0", mas0_build, mas0_far), "mas_1": ("mas_1", mas1_build, mas1_far),  # name -> (atlas, build(R, mid), far(f))
          "farmhouse_1": ("farmhouse", fh1_build, fh1_far), "farmhouse_2": ("farmhouse", fh2_build, fh2_far),
          "farmhouse_3": ("farmhouse", moved(fh3_build, FH3_DX, True), far_moved(lambda f: fh_far(f, tower=False), FH3_DX, True)),
          "mas_2": ("mas_0", moved(mas2_build, 0.0, True), far_moved(mas2_far, 0.0, True)), "mas_3": ("mas_1", mas3_build, mas3_far)}
GROUND = {"farmhouse": (0.30, 0.26, 0.13), "mas_0": (0.36, 0.30, 0.19), "mas_1": (0.36, 0.30, 0.19)}
GROUND.update({n: GROUND[MODELS[n][0]] for n in MODELS if n not in GROUND})
STREETS = {"farmhouse": ("farmhouse_2", "farmhouse", "farmhouse_1", "farmhouse_3"), "mas": ("mas_2", "mas_0", "mas_3", "mas_1")}


def check(names):
    bad = []

    def load(path):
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
    for name in names:
        atlas = MODELS[name][0]

        def ok(cond, what):
            if not cond:
                bad.append(name + ": " + what)
                print("   FAIL:", what)
        res = {}
        for twin, budget in (("", BUDGET), ("_mid", MID_BUDGET)):
            j, acc = load(os.path.join(MODEL_DIR, name + twin + ".glb"))
            ok(len(j["meshes"]) == 1 and len(j["meshes"][0]["primitives"]) == 1, twin + " one mesh, one primitive")
            ok(len(j["nodes"]) == 1 and not any(k in j["nodes"][0] for k in ("translation", "rotation", "scale", "matrix")), twin + " node transform")
            for k in ("images", "textures", "skins", "animations"):
                ok(not j.get(k), twin + " no " + k)
            pr = j["meshes"][0]["primitives"][0]
            ok(sorted(pr["attributes"]) == ["NORMAL", "POSITION", "TEXCOORD_0"], twin + " attributes")
            pos, nrm, uv = (acc(pr["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
            idx = acc(pr["indices"]).ravel()
            tris = len(idx) // 3
            ok(tris <= budget, "%s triangles %d <= %d" % (twin, tris, budget))
            ok(j["materials"][0]["name"] == "plant:" + atlas, twin + " material name")
            bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
            ok(np.abs(bcf[:3] - np.array(bp.atlas_mean_linear(atlas))).max() < 2e-3, twin + " baseColorFactor")
            ok(abs(pos[:, 1].min() + FT) < 1e-4, "%s base at y = %g (%g)" % (twin, -FT, pos[:, 1].min()))
            ok(uv.min() >= 0 and uv.max() <= 1, twin + " uv range")
            ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, twin + " unit normals")
            t = pos[idx.reshape(-1, 3)]
            gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ok((np.linalg.norm(gn, axis=1) > 1e-10).all(), twin + " no degenerate triangles")
            ok(((gn * nrm[idx.reshape(-1, 3)].sum(1)).sum(1) > 0).all(), twin + " normals agree with winding")
            res[twin] = (tris, pos)
            print("%-14s tris %4d  verts %5d  min %s  max %s" % (name + twin, tris, len(pos), pos.min(0).round(2).tolist(), pos.max(0).round(2).tolist()))
        pos, mp = res[""][1], res["_mid"][1]
        ok(res["_mid"][0] * 3 <= res[""][0], "mid twin: a third of the triangles at most")
        ok(np.abs(mp.min(0) - pos.min(0)).max() < 0.5 and np.abs(mp.max(0) - pos.max(0)).max() < 0.5, "mid twin: the same outline")
        for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
            p = os.path.join(TEX, atlas + suf)
            ok(os.path.exists(p) and Image.open(p).size == (S, S), "texture " + suf)
        j, acc = load(os.path.join(MODEL_DIR, name + "_far.glb"))
        fp = np.concatenate([acc(p["attributes"]["POSITION"]) for p in j["meshes"][0]["primitives"]])
        ok(len(fp) // 3 <= FAR_BUDGET, "far twin: triangles %d <= %d" % (len(fp) // 3, FAR_BUDGET))
        ok(abs(fp[:, 1].min() + FT) < 1e-4, "far twin: base at y = %g" % -FT)
        ok(np.abs((fp.max(0) - fp.min(0)) / (pos.max(0) - pos.min(0)) - 1).max() < 0.25, "far twin: size %s" % ((fp.max(0) - fp.min(0)) / (pos.max(0) - pos.min(0))).round(2))
        print("%-14s  far %4d tris, %d colours" % ("", len(fp) // 3, len(j["materials"])))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


def load_model(name, atlas, x=0.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.location.x += x
        if not name.endswith("_far"):
            for mt in ob.data.materials:
                bb.atlas_material(mt, atlas)
    bpy.context.view_layer.update()
    return obs


def render_one(name, atlas, ground, out=None, az=-58, el=7, dist=None, res=(960, 720), target=None, lens=50, samples=None):
    """The house from the road side: Blender's -Y is the model's +Z (its front)."""
    import bpy
    from mathutils import Vector
    bp.reset_scene()
    obs = load_model(name, atlas)
    quick = bool(os.environ.get("QUICK"))
    sc = bb.stage((640, 480) if quick else res, ground, samples=samples or (24 if quick else 64))
    pts = [o.matrix_world @ Vector(c) for o in obs for c in o.bound_box]
    hi = max(p[2] for p in pts)
    bb.camera(sc, target or (0, 0, hi * 0.45), az, el, dist or 24.0, lens)
    sc.render.filepath = out or os.path.join(PREV, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_street(base, out="/tmp/prev-variants"):
    """The plans of one country along a lane, as a village has them: each turned a little, 13 m apart."""
    import bpy
    bp.reset_scene()
    names = STREETS[base]
    for i, name in enumerate(names):
        for ob in load_model(name, MODELS[name][0], x=13.0 * i):
            ob.rotation_euler.z += math.radians((6, -9, 4, -5)[i % 4])
            ob.location.y += (0.0, 1.2, -0.8, 0.6)[i % 4]
    sc = bb.stage((2400, 800), GROUND[names[0]], samples=24 if os.environ.get("QUICK") else 64)
    bb.camera(sc, (6.5 * (len(names) - 1), 0, 2.6), -90 - 10, 4, 62, lens=40)
    os.makedirs(out, exist_ok=True)
    sc.render.filepath = os.path.join(out, "street-%s.png" % base)
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def main():
    args = sys.argv[1:]
    if "street" in args:  # (the lineups of the plans, to look at: not part of the build)
        for base in STREETS:
            render_street(base)
        return
    steps = [a for a in args if a in ("textures", "models", "previews", "check")] or ["textures", "models", "previews", "check"]
    names = [a for a in args if a in MODELS] or list(MODELS)
    os.makedirs(TEX, exist_ok=True)
    os.makedirs(PREV, exist_ok=True)
    if "textures" in steps or "models" in steps:
        for atlas in sorted({MODELS[n][0] for n in names}):
            atl = Atlas(atlas)
            ATLASES[atlas](atl)
            regs = atl.pack()
            if "textures" in steps:
                atl.write()
            if "models" not in steps:
                continue
            for name in names:
                if MODELS[name][0] != atlas:
                    continue
                _, build, far = MODELS[name]
                m = build(regs)
                lo = min(v[1] for v in m.verts)
                assert abs(lo + FT) < 1e-6, "%s: lowest point %g" % (name, lo)
                assert len(m.tris) <= BUDGET, "%s: %d triangles" % (name, len(m.tris))
                bp.export_model(name, atlas, m)
                mm = build(regs, mid=True)
                assert abs(min(v[1] for v in mm.verts) - lo) < 1e-6
                assert len(mm.tris) <= MID_BUDGET, "%s_mid: %d triangles" % (name, len(mm.tris))
                bp.export_model(name + "_mid", atlas, mm)
                f = Far(atlas, m)
                far(f)
                assert sum(len(t) for _, _, t in f.groups) <= FAR_BUDGET, name
                f.write(name)
    if "previews" in steps:
        for name in names:
            render_one(name, MODELS[name][0], GROUND[name])
    if "check" in steps and not check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
