# build_japan.py - the farmhouses (minka) of the cherry blossom valley, textured:
#
#     minka_0   a tiled farmhouse of rural Kyoto / Nara: a timber frame standing on foundation stones on a low
#               stone-faced earth platform, dark-stained posts and beams with white shikkui plaster between and a
#               wainscot of burnt cedar weatherboards; along the front an open veranda (engawa) before four glass
#               sliding doors with the paper shoji behind them, the box for the storm shutters (tobukuro) at its
#               end, a lattice sliding door to the earth-floored entrance; a heavy hip-and-gable (irimoya) roof of
#               smoked grey pan tiles (kawara) laid in stepped courses, round eave tile ends, raised ridges of
#               stacked tiles under a round cap, onigawara at their ends, rafters under the deep eaves, copper
#               gutters emptying down rain chains into stone basins, firewood stacked under the eaves.
#     minka_1   an older thatched farmhouse: weathered bare timber and earth plaster (tsuchikabe), a thick hipped
#               roof of miscanthus thatch (kayabuki) with softly rounded hips and deep eaves whose cut edge shows,
#               moss on it, a tiled saddle along its ridge; a tiled pent roof (hisashi) on posts along the front
#               over the veranda and the big plank door, a bamboo gutter and a rain chain, firewood by the door,
#               bamboo poles leaning in the corner.
#
# Built with build_buildings.py's kit (Layer, Atlas, Mesh, Wall: each wall painted whole as an elevation, the
# geometry giving it depth), with the same conventions: Y up, metres, origin at the base centre on the ground (y = 0
# the ground at the door), the front towards +Z; one mesh / one primitive per .glb with POSITION, NORMAL,
# TEXCOORD_0, material "plant:<name>", no images embedded; DirectX normal maps. Each house has its own 1024 atlas
# (minka_0, minka_1; a few regions are cut out by the mask: the lattices, the eave tiles' ends, the onigawara, the
# rain chains), a lighter "_mid" twin on the same atlas and a flat-coloured "_far" twin. The platform's stone
# face runs on 0.8 m below y = 0 (the houses stand on slopes).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_japan.py              # textures + models + previews + check
#     python3 -I tools/buildings/build_japan.py textures     # only the atlases
#     python3 -I tools/buildings/build_japan.py models       # only the .glb files
#     python3 -I tools/buildings/build_japan.py previews     # only the preview renders
#     python3 -I tools/buildings/build_japan.py close        # close views into /tmp/prev-japan
#     python3 -I tools/buildings/build_japan.py check        # verify the written files
#     python3 -I tools/buildings/build_japan.py minka_1 ...  # any step, only for that house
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
from build_buildings import Atlas, Far, Layer, Mesh, V, Wall, boards, clip_convex, cracks, ct_gutter, end_grain, foot, log_ends, mix, palette, plaster, streaks  # noqa: E402
from build_plants import blur, rgb, smoothstep, unit  # noqa: E402

TEX, PREV, MODEL_DIR = bp.TEX, bp.PREV, bp.MODEL_DIR
FOOT = 0.8  # the platform's face runs this far below y = 0
P0 = 0.10  # the platform's top: the ground the house stands on
UP = V(0, 1, 0)
LIMIT, MID_LIMIT = 8000, 1500
GRID = 0.9  # half a ken: the posts' spacing
PW = 0.12  # a post's width
VSTONE, VSILL, VWAIN, VRAIL, VK0, VK1 = 0.14, 0.30, 1.12, 1.18, 2.22, 2.34  # heights on a wall's elevation
KAW_P, KAW_E = 0.27, 0.225  # a pan tile's width, and how much of its length shows

KAWARA = [rgb(96, 98, 100), rgb(106, 108, 110), rgb(86, 88, 91), rgb(114, 115, 115), rgb(100, 97, 93), rgb(92, 95, 98)]
FIELD = [rgb(128, 122, 110), rgb(108, 104, 96), rgb(142, 134, 118), rgb(96, 94, 90), rgb(120, 110, 94), rgb(134, 130, 122)]
MOSS, MOSS2, LICHEN = rgb(74, 92, 42), rgb(104, 124, 50), rgb(172, 176, 152)
PAPER = rgb(236, 228, 206)
KAYA_D, KAYA_L, KAYA_G = rgb(70, 58, 44), rgb(150, 128, 94), rgb(118, 112, 102)

ST = {
    "minka_0": dict(timber=(rgb(36, 28, 24), rgb(72, 54, 42), 0.05, rgb(124, 116, 106)), wain=(rgb(36, 29, 26), rgb(66, 52, 43), 0.10, rgb(120, 114, 106)),
                    pl=(rgb(234, 230, 218), rgb(212, 208, 196)), earthen=False, deck=(rgb(92, 70, 50), rgb(150, 122, 90), 0.3)),
    "minka_1": dict(timber=(rgb(80, 62, 48), rgb(114, 92, 70), 0.2, rgb(142, 134, 122)), wain=(rgb(80, 65, 52), rgb(110, 91, 73), 0.2, rgb(140, 134, 124)),
                    pl=(rgb(200, 168, 128), rgb(174, 142, 104)), earthen=True, deck=(rgb(84, 66, 48), rgb(140, 114, 86), 0.45)),
}


def lerp(a, b, t):
    return a + (b - a) * t


def mark(m, what):
    """TRIS=1 in the environment: print how many triangles each part of a house took."""
    if os.environ.get("TRIS"):
        print("   %-10s %5d" % (what, len(m.tris) - getattr(m, "_mark", 0)))
        m._mark = len(m.tris)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def wood(L, horiz, spec, tone=0.0):
    """Stained (or bare, greyed) timber, the grain along X (`horiz`) or Y: (col, hgt, rough)."""
    dark, light, grey, cg = spec
    g = L.noise(0.9, 0.012, 1.5) if horiz else L.noise(0.012, 0.9, 1.5)
    f = L.noise(0.3, 0.004, 1.0) if horiz else L.noise(0.004, 0.3, 1.0)
    big = L.noise(0.6, beta=2.0)
    t = np.clip(0.5 + tone + 0.15 * g + 0.07 * f + 0.09 * big, 0, 1)
    col = mix(dark, light, t)
    col = mix(col, np.asarray(cg, np.float32) * (0.7 + 0.6 * t)[..., None], np.clip(grey + 0.14 * g + 0.16 * big, 0, 1) * (grey > 0))
    return col, 0.0012 * g + 0.0006 * f, 0.78 + 0.08 * g.clip(-1, 1)


def put_wood(L, m, wd, hgt=0.0, k=1.0):
    L.put(m, wd[0] * k, wd[1] + hgt, wd[2], 1.0)


def stonework(L, *a, **kw):
    """build_buildings.py's, with nothing undefined at the layer's edges."""
    with np.errstate(divide="ignore", invalid="ignore"):
        (col, hgt, rough), stone = bb.stonework(L, *a, **kw)
    return (np.nan_to_num(col), np.nan_to_num(hgt), rough), np.nan_to_num(stone)


def wall_layout(W, H, feats):
    """Where a wall's posts stand, the bays that have the weatherboard wainscot, the lengths of its ground sill."""
    n = int(round(W / GRID))
    wide = [f for f in feats if f[0] in ("glass", "door", "plank", "gwin")]
    posts = []
    for k in range(n + 1):
        u = W * k / n
        if any(f[1] + 0.05 < u < f[3] - 0.05 for f in wide):
            continue
        posts.append((0.0, PW) if k == 0 else ((W - PW, W) if k == n else (u - PW / 2, u + PW / 2)))
    wain = [(a1, b0) for (a0, a1), (b0, b1) in zip(posts, posts[1:]) if not any(f[1] < b0 - 0.01 and f[3] > a1 + 0.01 and f[2] < VRAIL for f in feats)]
    sill, u = [], 0.0
    for f in sorted(f for f in feats if f[2] < VSILL - 0.01):
        sill.append((u, f[1]))
        u = f[3]
    sill.append((u, W))
    return dict(posts=posts, wain=wain, sill=sill)


def shoji(L, x0, y0, x1, y1):
    """Paper screens seen through glass: the paper, the kumiko lattice on it."""
    fx, fy = (L.X - x0) % 0.29, (L.Y - y0) % 0.215
    k = np.maximum(1 - smoothstep(0.004, 0.011, np.minimum(fx, 0.29 - fx)), 1 - smoothstep(0.004, 0.011, np.minimum(fy, 0.215 - fy)))
    return np.asarray(PAPER, np.float32) * (0.94 + 0.05 * L.noise(0.4, beta=2.0))[..., None] * (1 - 0.45 * k)[..., None]


def glazed(L, m, x0, y0, x1, y1, state, mid=None):
    """Glass over the mask: shoji behind it ('shut'), the dark of the room ('open'), or half of each."""
    sj = shoji(L, x0, y0, x1, y1)
    dark = np.asarray(rgb(26, 24, 22), np.float32) * (1 + 0.2 * L.noise(0.3, beta=2.0))[..., None]
    if state == "shut":
        c = sj
    elif state == "open":
        c = dark
    else:
        xm = (x0 + x1) / 2 if mid is None else mid
        c = mix(dark, sj, smoothstep(xm - 0.004, xm + 0.004, L.X))
        c = c * (1 - 0.5 * np.exp(-((L.X - xm - 0.012) / 0.012) ** 2))[..., None]  # the screen's stile
    fy = np.clip((L.Y - y0) / (y1 - y0), 0, 1)
    c = mix(c * 0.84, rgb(132, 152, 176), 0.10 + 0.14 * fy ** 1.5 * (0.6 + 0.4 * L.noise(0.5, beta=2.2).clip(-1, 1)))  # the sky in the glass
    L.put(m, c, -0.008, 0.12, 0.92)


def paint_feat(L, f, st, wv, wh, seed):
    kind, x0, y0, x1, y1 = f
    fr = 0.05
    if kind == "glass":  # glass sliding doors, a boarded panel at the foot of each, the shoji behind
        put_wood(L, L.rect(x0 - 0.04, VSILL - 0.02, x1 + 0.04, y0, 0.6), wh, 0.012)  # the threshold they run in
        n = max(1, int(round((x1 - x0) / 0.88)))
        states = ["shut", "half", "shut", "shut", "open", "shut"]
        for i in range(n):
            a, b = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
            put_wood(L, L.rect(a, y0, b, y1, 0.6), wv, 0.006, 1.12)
            put_wood(L, L.rect(a + fr, y0 + 0.07, b - fr, y0 + 0.36, 0.6), wh, 0.0, 0.95)
            g = L.rect(a + fr, y0 + 0.42, b - fr, y1 - fr, 0.6)
            glazed(L, g, a, y0, b, y1, states[(i + seed) % len(states)])
            bars = sum(L.rect(a + fr, yy - 0.011, b - fr, yy + 0.011, 0.6) for yy in np.linspace(y0 + 0.42, y1 - fr, 5)[1:-1])
            L.shade(np.clip(blur(bars, 1.5) - bars, 0, 1) * g, 0.4, 0.2)
            put_wood(L, bars, wh, 0.004, 1.12)
            L.shade(L.rect(a - 0.006, y0, a + 0.006, y1, 0.5), 0.55)
    elif kind == "door":  # a pair of lattice sliding doors (koshi-do)
        n = 2
        for i in range(n):
            a, b = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
            put_wood(L, L.rect(a, y0, b, y1, 0.6), wv, 0.008, 1.1)
            put_wood(L, L.rect(a + fr, y0 + 0.08, b - fr, y0 + 0.50, 0.6), wv, 0.0, 0.92)
            g = L.rect(a + fr, y0 + 0.56, b - fr, y1 - fr, 0.6)
            L.put(g, np.asarray(rgb(118, 122, 112), np.float32) * (0.8 + 0.2 * smoothstep(y0, y1, L.Y) + 0.08 * L.noise(0.3, beta=2.0))[..., None], -0.008, 0.3, 0.85)  # frosted glass
            fxx = (L.X - a - fr) % 0.058
            bars = g * (fxx < 0.026)
            for yy in (y0 + 0.56 + (y1 - fr - y0 - 0.56) * 0.36, y0 + 0.56 + (y1 - fr - y0 - 0.56) * 0.72):
                bars = np.maximum(bars, L.rect(a + fr, yy - 0.014, b - fr, yy + 0.014, 0.6))
            put_wood(L, bars, wv, 0.006, 1.1)
            L.shade(L.rect(a - 0.006, y0, a + 0.006, y1, 0.5), 0.55)
        L.put(L.rect(x0 + (x1 - x0) / 2 + 0.07, y0 + 0.95, x0 + (x1 - x0) / 2 + 0.085, y0 + 1.1, 0.5), rgb(20, 18, 16), -0.004, 0.5)  # the pull
    elif kind == "plank":  # heavy boarded sliding doors (odo), or one boarded back door
        n = max(1, int(round((x1 - x0) / 0.85)))
        D = Layer(L.wm, L.hm, L.ppm, 7000 + seed)
        dark, light, grey, cg = st["wain"]
        mt, _ = boards(D, False, 0.15, dark, light, 0.004, grey + 0.1, cg, 0.25, phase=-x0)
        for i in range(n):
            a, b = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
            m = L.rect(a, y0, b, y1, 0.6)
            L.put(m, mt[0], mt[1] - 0.002, mt[2], 0.97)
            edge = m * (1 - L.rect(a + fr, y0 + fr, b - fr, y1 - fr, 0.6))
            for yy in np.linspace(y0 + fr, y1 - fr, 5)[1:-1]:
                edge = np.maximum(edge, L.rect(a + fr, yy - 0.035, b - fr, yy + 0.035, 0.6))
            L.shade(np.clip(blur(edge, 1.5) - edge, 0, 1) * m, 0.4, 0.2)
            put_wood(L, edge, wh, 0.012, 1.05)
            L.shade(L.rect(a - 0.006, y0, a + 0.006, y1, 0.5), 0.55)
            L.put(L.rect(b - 0.14, y0 + 0.92, b - 0.125, y0 + 1.08, 0.5), rgb(20, 18, 16), -0.004, 0.5)
        L.tint(smoothstep(0.5, 0.0, L.Y - y0) * L.rect(x0, y0, x1, y1, 0.6), rgb(112, 100, 82), 0.35)
    elif kind in ("win", "gwin"):  # a window: glass with the shoji behind it; `win` has a lattice of bars before it
        put_wood(L, L.rect(x0 - fr, y0 - fr, x1 + fr, y1 + fr, 0.6), wh, 0.012, 1.05)
        n = max(1, int(round((x1 - x0) / 0.85)))
        states = ["shut", "half", "shut"] if kind == "gwin" else ["shut"]
        for i in range(n):
            a, b = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
            put_wood(L, L.rect(a, y0, b, y1, 0.6), wv, 0.004, 1.12)
            g = L.rect(a + 0.04, y0 + 0.04, b - 0.04, y1 - 0.04, 0.6)
            glazed(L, g, a, y0, b, y1, states[(i + seed) % len(states)])
            if kind == "gwin":
                ym = (y0 + y1) / 2
                bar = L.rect(a + 0.04, ym - 0.01, b - 0.04, ym + 0.01, 0.6)
                L.shade(np.clip(blur(bar, 1.5) - bar, 0, 1) * g, 0.4, 0.2)
                put_wood(L, bar, wh, 0.004, 1.12)
        if kind == "win":
            L.shade(L.rect(x0, y0, x1, y1, 0.6), 0.25, 0.3)  # (in the lattice's shade)
        else:  # the rain off its sill
            L.tint(L.rect(x0 - 0.05, y0 - 0.6, x1 + 0.05, y0 - fr, 4.0) * (0.5 + 0.5 * streaks(L).clip(-1, 1)), rgb(120, 116, 104), 0.25)
    elif kind == "tobu":  # the box the storm shutters are kept in: boards in a frame
        D = Layer(L.wm, L.hm, L.ppm, 7100 + seed)
        dark, light, grey, cg = st["wain"]
        mt, _ = boards(D, False, 0.14, dark, light, 0.003, grey + 0.12, cg, 0.2, phase=-x0)
        m = L.rect(x0, y0, x1, y1, 0.6)
        L.put(m, mt[0] * 1.08, mt[1], mt[2], 1.0)
        ym = (y0 + y1) / 2
        edge = np.maximum(m * (1 - L.rect(x0 + 0.06, y0 + 0.06, x1 - 0.06, y1 - 0.06, 0.6)), L.rect(x0, ym - 0.03, x1, ym + 0.03, 0.6))
        L.shade(np.clip(blur(edge, 1.5) - edge, 0, 1) * m, 0.4, 0.2)
        put_wood(L, edge, wh, 0.012, 1.08)
        L.tint(m * smoothstep(0.8, 0.0, L.Y - y0) * (0.5 + 0.5 * streaks(L).clip(-1, 1)), rgb(128, 122, 110), 0.3)


def paint_wall(L, W, H, st, feats, seed):
    """A wall's elevation: plaster between the posts and beams, the wainscot, its openings, the weather on it."""
    lay = wall_layout(W, H, feats)
    c, c2 = st["pl"]
    L.mat(np.ones_like(L.hgt), plaster(L, c, c2, feat=0.9, bump=0.002, wave=0.004))
    if st["earthen"]:  # earth plaster: chopped straw in it, the coats worn through in patches
        L.tint(smoothstep(1.3, 2.3, L.noise(0.008, 0.05, 0.6)), rgb(222, 200, 150), 0.55)
        L.tint(smoothstep(0.4, 1.6, L.noise(0.6, beta=2.2)), rgb(156, 124, 90), 0.4)
        L.tint(smoothstep(1.0, 2.0, L.noise(0.3, beta=2.0)) * smoothstep(1.0, 2.4, L.Y), rgb(212, 190, 150), 0.4)
    else:  # white shikkui: grey where the rain reaches it, a patch or two fallen to the earth coat beneath
        L.tint(smoothstep(0.2, 1.6, L.noise(0.7, beta=2.0)), rgb(176, 172, 158), 0.22)
        pat = smoothstep(2.25, 2.5, L.noise(0.5, beta=2.6) + 0.2 * L.noise(0.05, beta=1.5))
        L.put(pat, np.asarray(rgb(168, 138, 98), np.float32) * (1 + 0.08 * L.noise(0.02, beta=1.0))[..., None], -0.006, 0.95)
        L.shade(np.clip(blur(pat, 1.2) - pat, 0, 1), 0.3)
    sk = streaks(L)
    L.tint(smoothstep(0.2, 1.6, sk) * smoothstep(0.9, 2.3, L.Y), rgb(120, 116, 104), 0.16 if not st["earthen"] else 0.2)
    L.shade(cracks(L, 3, 0.45, 0.004, region=(0, VRAIL, W, H)), 0.22)
    L.tint(smoothstep(0.9, 0.0, L.Y - VRAIL) * smoothstep(0.0, 1.5, L.noise(0.5, beta=2.0)), rgb(150, 146, 126), 0.16)  # damp over the wainscot
    wv, wh = wood(L, False, st["timber"]), wood(L, True, st["timber"])
    # Where timber will lie, for its shadow on the plaster.
    tm = L.rect(0, H - 0.2, W, H) + L.rect(0, VK0, W, VK1)
    for a, b in lay["posts"]:
        tm = np.maximum(tm, L.rect(a, VSTONE, b, H))
    L.shade(blur(np.clip(tm, 0, 1), 3.0), 0.32, 0.4)
    # The dark under the floor, a few stones packed in it.
    L.put(L.rect(-1, -1, W + 1, VSTONE, 0.6), np.asarray(rgb(26, 23, 20), np.float32) * (1 + 0.3 * L.noise(0.1, beta=1.5))[..., None], -0.03, 0.95, 0.45)
    rs = np.random.default_rng(seed + 5)
    pk = L.discs([(rs.uniform(0, W), rs.uniform(0.0, 0.05), rs.uniform(0.05, 0.1)) for _ in range(int(W * 2.5))], 1.5)
    L.put(pk * L.rect(-1, -1, W + 1, VSTONE - 0.02), palette(FIELD, L.noise(0.12, beta=1.0) * 0.3 + 0.5) * 0.62, 0.02 * pk, 0.9, 0.7)
    # The wainscot: weatherboards lapped one over the next, held by upright battens.
    D = Layer(L.wm, L.hm, L.ppm, seed + 1)
    dark, light, grey, cg = st["wain"]
    bw = 0.165
    mt, _ = boards(D, True, bw, dark, light, 0.003, grey, cg, 0.14, depth=0.003)
    fyb = ((L.Y - VSILL) / bw) % 1.0
    wcol = mt[0] * (1 - 0.4 * smoothstep(0.82, 1.0, fyb))[..., None] * (1 + 0.1 * smoothstep(0.12, 0.0, fyb))[..., None]
    for a, b in lay["wain"]:
        m = L.rect(a, VSILL, b, VWAIN, 0.6)
        L.put(m, wcol, mt[1] + 0.008 * (1 - fyb), mt[2], 1 - 0.3 * smoothstep(0.82, 1.0, fyb))
        nb = max(1, int(round((b - a) / 0.42)))
        bat = sum(L.rect(a + (b - a) * i / nb - 0.019, VSILL, a + (b - a) * i / nb + 0.019, VWAIN, 0.6) for i in range(1, nb)) if nb > 1 else np.zeros_like(L.hgt)
        L.shade(np.clip(blur(bat, 1.6) - bat, 0, 1) * m, 0.45, 0.25)
        put_wood(L, bat, wv, 0.022, 1.0)
        put_wood(L, L.rect(a, VWAIN, b, VRAIL, 0.6), wh, 0.02)
        L.tint(m * smoothstep(0.3, 1.6, streaks(L)), cg, 0.25)
    put_wood(L, L.rect(-1, VK0, W + 1, VK1, 0.6), wh, 0.012)
    for a, b in lay["posts"]:
        put_wood(L, L.rect(a, VSTONE, b, H, 0.6), wv, 0.016)
        L.tint(L.rect(a, VSTONE, b, VSTONE + 0.5, 0.6) * smoothstep(0.5, 0.0, L.Y - VSTONE), st["timber"][3], 0.35)  # bleached at the foot
    for a, b in lay["sill"]:
        if b - a > 0.02:
            put_wood(L, L.rect(a - (1 if a == 0 else 0), VSTONE, b + (1 if b == W else 0), VSILL, 0.6), wh, 0.022, 0.95)
    put_wood(L, L.rect(-1, H - 0.2, W + 1, H + 1, 0.6), wh, 0.022)
    for i, f in enumerate(feats):
        paint_feat(L, f, st, wv, wh, seed + i)
    foot(L, rgb(104, 92, 72), 0.55, 0.42, green=rgb(84, 100, 52))
    L.shade(smoothstep(H - 0.8, H, L.Y), 0.2, 0.45)  # under the eaves


def paint_kawara(L, ncol, nrow, moss=0.5):
    """Smoked pan tiles (sangawara), the eave at the bottom: each a shallow trough with a roll along its right
    edge, lapped over the tile below. Tiles across and up it exactly, so it can be laid end to end."""
    cx, fx = np.floor(L.X / KAW_P).astype(int) % ncol, (L.X / KAW_P) % 1.0
    ry, fy = np.floor(L.Y / KAW_E).astype(int) % nrow, (L.Y / KAW_E) % 1.0
    rnd = L.rng.random((nrow, ncol, 3)).astype(np.float32)[ry, cx]
    roll = np.exp(-((fx - 0.84) / 0.10) ** 2)
    pan = np.sin(np.clip(fx / 0.70, 0, 1) * math.pi)
    big, fine = L.noise(0.6, beta=2.0), L.noise(0.02, beta=1.0)
    col = palette(KAWARA, rnd[..., 0]) * (1 + 0.10 * (rnd[..., 1] - 0.5) + 0.05 * big + 0.04 * fine)[..., None]
    lip = smoothstep(0.84, 1.0, fy)
    side = 1 - smoothstep(0.0, 0.035, np.minimum(fx, 1 - fx))
    col = col * ((0.84 + 0.34 * roll - 0.10 * pan) * (1 - 0.6 * lip) * (1 - 0.4 * side) * (1 + 0.14 * smoothstep(0.10, 0.0, fy)))[..., None]
    hgt = 0.030 * roll - 0.012 * pan + 0.018 * (1 - fy) + 0.002 * (rnd[..., 2] - 0.5) - 0.008 * side
    L.put(np.ones_like(L.hgt), col, hgt, 0.60 + 0.08 * fine.clip(-1, 1), 1 - 0.45 * lip)
    L.tint(pan * smoothstep(-0.5, 1.5, L.noise(0.05, 1.5, 1.6)), rgb(58, 60, 62), 0.22)  # where the water runs
    li = smoothstep(1.2, 2.0, L.noise(0.35, beta=2.2) + 0.5 * L.noise(0.03, beta=1.2))
    L.tint(li, LICHEN, 0.4)
    ms = smoothstep(0.9, 1.7, L.noise(0.5, beta=2.2) + 0.7 * pan - 0.35 + 0.6 * L.noise(0.04, beta=1.3)) * moss
    L.tint(ms, MOSS, 0.75)
    L.hgt += 0.006 * ms
    L.rough = np.clip(L.rough + 0.35 * np.maximum(ms, li), 0, 1)


def paint_common(atl, name, st, roof=(20, 18, 76)):
    """The strips both houses' pieces take: tiles, ridges, stone, timber, the cut-out cards."""
    s = 100 * (1 + int(name[-1]))
    L = Layer(roof[0] * KAW_P, roof[1] * KAW_E, roof[2], s + 1)
    paint_kawara(L, roof[0], roof[1], 0.45 if name == "minka_0" else 0.8)
    atl.add("roof", L)
    L = Layer(0.54, 0.05, 100, s + 2)  # the tiles' butts
    L.put(np.ones_like(L.hgt), np.asarray(KAWARA[2], np.float32) * (0.75 + 0.1 * L.noise(0.05, beta=1.0))[..., None], 0.0, 0.6)
    L.shade(smoothstep(0.02, 0.0, L.Y), 0.5)
    atl.add("tedge", L)
    # The eave tiles' ends, cut out: a round boss on each roll, the pans' aprons between.
    L = Layer(4 * KAW_P, 0.12, 150, s + 3)
    fx = (L.X / KAW_P) % 1.0
    d = np.hypot((fx - 0.84) * KAW_P, L.Y - 0.068)
    boss = np.clip((0.05 - d) * L.ppm + 0.5, 0, 1)
    apron = np.clip((L.Y - (0.052 - 0.018 * np.sin(np.clip(fx / 0.70, 0, 1) * math.pi))) * L.ppm + 0.5, 0, 1)
    L.put(np.ones_like(L.hgt), np.asarray(KAWARA[0], np.float32) * (0.8 + 0.08 * L.noise(0.05, beta=1.2))[..., None], 0.0, 0.5)
    L.put(boss, np.asarray(KAWARA[1], np.float32) * (0.78 + 0.3 * smoothstep(0.05, 0.03, d) - 0.25 * smoothstep(0.022, 0.012, d) + 0.25 * smoothstep(0.012, 0.0, d))[..., None],
          0.012 * smoothstep(0.05, 0.035, d), 0.5)
    L.shade(smoothstep(0.075, 0.10, L.Y) * (1 - boss), 0.35)
    L.tint(smoothstep(0.8, 1.8, L.noise(0.2, 0.05, 1.5)), MOSS, 0.35)
    L.a = np.maximum(boss, apron).astype(np.float32)
    atl.add("noki", L)
    # A ridge's side: flat tiles (noshi) stacked in courses on a bed of white plaster.
    L = Layer(1.8, 0.30, 100, s + 4)
    rh = 0.052
    k, fy = np.floor(L.Y / rh), (L.Y / rh) % 1.0
    fxj = ((L.X + 0.15 * (k % 2)) / 0.30) % 1.0
    tn = np.sin(k * 12.9898 + np.floor((L.X + 0.15 * (k % 2)) / 0.30) * 78.233) * 0.5
    col = palette(KAWARA, np.clip(0.5 + tn, 0, 0.99)) * (1 + 0.06 * L.noise(0.05, beta=1.2))[..., None]
    gapm = np.maximum(1 - smoothstep(0.0, 0.2, np.minimum(fy, 1 - fy) * 2), 1 - smoothstep(0.0, 0.03, np.minimum(fxj, 1 - fxj)))
    L.put(np.ones_like(L.hgt), col * (1 - 0.55 * gapm)[..., None], 0.008 * (1 - gapm) + 0.004 * fy, 0.5, 1 - 0.3 * gapm)
    bed = smoothstep(0.062 + 0.012 * L.noise(0.15, beta=1.5), 0.045, L.Y)
    L.put(bed, np.asarray(rgb(206, 204, 194), np.float32) * (1 + 0.06 * L.noise(0.04, beta=1.2))[..., None], 0.004, 0.85)
    L.tint(smoothstep(0.5, 1.8, L.noise(0.2, beta=2.0)), LICHEN, 0.4)
    L.tint(smoothstep(1.0, 2.0, L.noise(0.25, beta=2.0)) * smoothstep(0.2, 0.0, L.Y), MOSS, 0.6)
    atl.add("mune", L)
    L = Layer(1.8, 0.27, 100, s + 5)  # the round cap tiles (ganburi), a collar at each one's end
    fxc = (L.X / 0.30) % 1.0
    collar = 1 - smoothstep(0.08, 0.11, fxc)
    L.put(np.ones_like(L.hgt), np.asarray(KAWARA[0], np.float32) * (1 + 0.1 * collar + 0.07 * L.noise(0.08, beta=1.4))[..., None], 0.008 * collar, 0.48)
    L.shade(np.exp(-((fxc - 0.125) / 0.015) ** 2), 0.5)
    L.tint(smoothstep(0.6, 1.8, L.noise(0.25, beta=2.0)), LICHEN, 0.45)
    atl.add("gan", L)
    # The onigawara, cut out: a plaque with a boss and a rolled rim, its feet astride the ridge.
    L = Layer(0.5, 0.5, 100, s + 6)
    body = np.maximum(L.discs([(0.25, 0.30, 0.175), (0.085, 0.10, 0.085), (0.415, 0.10, 0.085)]), L.rect(0.10, 0.06, 0.40, 0.30))
    body = body * (1 - L.discs([(0.25, -0.02, 0.10)]))
    dc = np.hypot(L.X - 0.25, L.Y - 0.30)
    rel = 0.018 * smoothstep(0.075, 0.055, dc) + 0.010 * smoothstep(0.02, 0.0, np.abs(dc - 0.14)) + 0.008 * L.discs([(0.085, 0.10, 0.05), (0.415, 0.10, 0.05)], 3.0)
    L.put(np.ones_like(L.hgt), np.asarray(KAWARA[2], np.float32) * (0.85 + 12 * rel + 0.08 * L.noise(0.06, beta=1.3))[..., None], rel, 0.5)
    L.tint(smoothstep(0.4, 1.6, L.noise(0.15, beta=2.0)), LICHEN, 0.4)
    L.a = body.astype(np.float32)
    atl.add("oni", L)
    # Stone: the platform's face of fitted field stones; a plain weathered face for the foundation stones and steps.
    L = Layer(3.0, FOOT + P0, 72, s + 7)
    mt, stone = stonework(L, 0.25, 0.42, FIELD, rgb(64, 58, 46), joint=0.02, r=0.06, bulge=0.03, jh=0.35, jw=0.5, wob=0.02, tone=0.16)
    L.mat(np.ones_like(L.hgt), mt)
    L.tint((1 - stone) * smoothstep(-0.5, 1.0, L.noise(0.4, beta=2.0)), MOSS, 0.6)
    L.tint(smoothstep(0.8, 1.9, L.noise(0.25, beta=2.0)) * stone, LICHEN, 0.35)
    L.tint(smoothstep(0.9, 1.8, L.noise(0.3, beta=2.0)) * smoothstep(0.3, FOOT + P0, L.Y), MOSS2, 0.4)
    L.shade(smoothstep(FOOT + P0 - 0.05, FOOT + P0, L.Y), 0.15)
    atl.add("ishi", L)
    L = Layer(1.2, 0.6, 84, s + 8)
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(150, 146, 134), rgb(118, 114, 106), feat=0.3, bump=0.008, wave=0.012))
    L.tint(smoothstep(1.0, 2.2, L.noise(0.01, beta=0.4)), rgb(70, 68, 66), 0.5)
    L.tint(smoothstep(0.7, 1.8, L.noise(0.2, beta=2.0)), LICHEN, 0.4)
    L.tint(smoothstep(1.0, 2.0, L.noise(0.3, beta=2.0)), MOSS, 0.4)
    atl.add("stone", L)
    L = Layer(2.4, 1.2, 48, s + 9)  # trodden earth, gravel in it
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(128, 108, 82), rgb(104, 88, 66), feat=0.6, bump=0.006, wave=0.004))
    gr = smoothstep(1.1, 1.8, L.noise(0.035, beta=0.6))
    L.put(gr * 0.55, palette(FIELD, np.clip(0.5 + 0.3 * L.noise(0.03, beta=0.3), 0, 0.99)), 0.008 * gr, 0.85)
    L.tint(smoothstep(1.0, 2.0, L.noise(0.5, beta=2.0)), MOSS, 0.35)
    atl.add("earth", L)
    # Timber: a beam's side and end, the veranda's boards, the boards under the eaves.
    L = Layer(2.4, 0.24, 84, s + 10)
    wd = wood(L, True, st["timber"])
    L.put(np.ones_like(L.hgt), wd[0], wd[1], wd[2])
    atl.add("beam", L)
    L = Layer(0.14, 0.14, 100, s + 11)
    end_grain(L, st["timber"][0] * 1.5, st["timber"][1] * 1.5, 9)
    atl.add("bend", L)
    L = Layer(1.96, 0.9, 84, s + 12)
    dk, lt, gy = st["deck"]
    mt, _ = boards(L, False, 0.14, dk, lt, 0.004, gy, rgb(150, 144, 132), 0.22)
    L.mat(np.ones_like(L.hgt), mt)
    L.tint(smoothstep(0.35, 0.0, L.Y) * (0.5 + 0.5 * L.noise(0.2, beta=2.0).clip(-1, 1)), rgb(150, 144, 132), 0.4)  # the rain greys its edge
    atl.add("deck", L)
    L = Layer(1.8, 0.9, 64, s + 13)
    mt, gap = boards(L, True, 0.18, st["timber"][0] * 0.9, st["timber"][1] * 0.9, 0.004, 0.0, None, 0.2)
    L.mat(np.ones_like(L.hgt), mt)
    L.ao *= 0.8
    atl.add("soffit", L)
    # Metal for the gutters (copper gone brown and green), the dark in them; the rain chain's cups, cut out.
    L = Layer(0.6, 0.2, 100, s + 14)
    L.put(np.ones_like(L.hgt), mix(rgb(84, 60, 44), rgb(112, 84, 60), np.clip(0.5 + 0.4 * L.noise(0.2, beta=2.0), 0, 1)), 0.0, 0.5)
    L.tint(smoothstep(0.2, 1.4, L.noise(0.15, beta=2.0)), rgb(92, 142, 124), 0.55)
    atl.add("iron", L)
    L = Layer(0.1, 0.1, 60, s + 15)
    L.put(np.ones_like(L.hgt), rgb(22, 21, 19), 0.0, 0.7, 0.5)
    atl.add("trough", L)
    L = Layer(0.6, 0.2, 100, s + 21)  # a stove pipe: galvanised, sooty, rusting at the joints
    L.put(np.ones_like(L.hgt), mix(rgb(96, 98, 98), rgb(138, 140, 138), np.clip(0.5 + 0.4 * L.noise(0.15, beta=2.0), 0, 1)), 0.0, 0.42)
    L.tint(smoothstep(0.3, 1.5, L.noise(0.12, beta=2.0)) + np.exp(-(((L.X % 0.3) - 0.15) / 0.012) ** 2), rgb(118, 70, 44), 0.6)
    L.tint(smoothstep(0.4, 0.6, L.X) * 0.8, rgb(40, 38, 36), 0.5)
    atl.add("tin", L)
    L = Layer(0.06, 0.42, 200, s + 16)
    fy = (L.Y / 0.07) % 1.0
    hw = 0.008 + 0.014 * smoothstep(0.15, 0.85, fy)
    cup = np.clip((hw - np.abs(L.X - 0.03)) * L.ppm + 0.5, 0, 1) * (fy > 0.12)
    link = np.clip((0.004 - np.abs(L.X - 0.03)) * L.ppm + 0.5, 0, 1)
    L.put(np.ones_like(L.hgt), mix(rgb(70, 52, 40), rgb(96, 136, 120), np.clip(0.4 + 0.4 * L.noise(0.05, beta=1.5), 0, 1)) * (0.75 + 0.5 * fy)[..., None], 0.0, 0.5)
    L.a = np.maximum(cup, link).astype(np.float32)
    atl.add("chain", L)
    # The lattice of bars before a window, cut out.
    L = Layer(0.72, 0.80, 100, s + 17)
    wd = wood(L, False, st["timber"])
    L.put(np.ones_like(L.hgt), wd[0] * 1.1, wd[1], wd[2])
    bars = ((L.X - 0.012) % 0.072 < 0.030).astype(np.float32)
    for yy in (0.2, 0.6):
        bars = np.maximum(bars, L.rect(0, yy - 0.016, 0.72, yy + 0.016, 0.5))
    L.a = np.maximum(bars, 1 - L.rect(0.012, 0.014, 0.708, 0.786, 0.5)).astype(np.float32)
    atl.add("lattice", L)
    # Firewood: the stack end on; billets from the side.
    L = Layer(1.7, 1.05, 84, s + 18)
    log_ends(L, 0.058, rgb(120, 86, 52), rgb(208, 174, 122), rgb(66, 54, 44), split=0.75)
    L.shade(smoothstep(0.95, 1.05, L.Y), 0.3)
    atl.add("logs", L)
    L = Layer(0.42, 1.05, 84, s + 19)
    mt, _ = boards(L, True, 0.095, rgb(58, 46, 36), rgb(128, 102, 74), 0.012, 0.25, rgb(140, 132, 120), 0.3, depth=0.02, cup=0.012)
    L.mat(np.ones_like(L.hgt), mt)
    atl.add("logside", L)
    L = Layer(0.56, 0.9, 84, s + 22)  # a tub's staves (they run along X), split-bamboo hoops round them
    mt, _ = boards(L, True, 0.075, rgb(86, 68, 52), rgb(140, 114, 86), 0.004, 0.3, rgb(146, 140, 130), 0.2)
    L.mat(np.ones_like(L.hgt), mt)
    L.tint(smoothstep(0.25, 0.0, L.X), rgb(60, 62, 44), 0.5)
    for x in (0.10, 0.40):
        hp_ = L.rect(x - 0.018, -1, x + 0.018, 2, 0.6)
        L.shade(np.clip(blur(hp_, 1.5) - hp_, 0, 1), 0.4)
        L.put(hp_, rgb(150, 138, 88), 0.008, 0.5)
    atl.add("tub", L)
    L = Layer(1.8, 0.1, 84, s + 20)  # bamboo: dried yellow-green, a dark ring at each node
    node = np.exp(-((((L.X + 0.02 * L.noise(0.3, 0.02)) % 0.32) - 0.16) / 0.006) ** 2)
    L.put(np.ones_like(L.hgt), mix(rgb(136, 140, 78), rgb(196, 182, 122), np.clip(0.5 + 0.35 * L.noise(0.5, 0.02, 1.5) + 0.2 * L.noise(0.4, beta=2.0), 0, 1)) * (1 - 0.5 * node)[..., None],
          0.003 * node, 0.45)
    atl.add("bamboo", L)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def band(m, reg, a0, a1, b0, b1, out, v0=None):
    """A four-sided sheet, a0 -> a1 its lower edge and b0 -> b1 its upper: laid along the region in lengths of the
    region's width and height, each the mirror of the last, so no seam shows and nothing is squeezed."""
    a0, a1, b0, b1 = (np.asarray(p, float) for p in (a0, a1, b0, b1))
    ln = max(np.linalg.norm(a1 - a0), np.linalg.norm(b1 - b0))
    ht = np.linalg.norm((b0 + b1) / 2 - (a0 + a1) / 2)
    nu, nv = max(1, int(math.ceil(ln / reg.wm - 1e-6))), max(1, int(math.ceil(ht / reg.hm - 1e-6)))
    lu, lv = ln / nu, ht / nv
    vb = (m.rng.uniform(0, reg.hm - lv) if v0 is None else v0) if nv == 1 else 0.0
    ub = m.rng.uniform(0, reg.wm - lu) if nu == 1 else 0.0
    P = lambda s, t: lerp(lerp(a0, a1, s), lerp(b0, b1, s), t)  # noqa: E731
    for i in range(nu):
        ua, uc = (ub, ub + lu) if i % 2 == 0 else (lu, 0.0)
        for j in range(nv):
            va, vc = (vb, vb + lv) if j % 2 == 0 else (lv, 0.0)
            m.poly([P(i / nu, j / nv), P((i + 1) / nu, j / nv), P((i + 1) / nu, (j + 1) / nv), P(i / nu, (j + 1) / nv)],
                   [reg.uv(ua, va), reg.uv(uc, va), reg.uv(uc, vc), reg.uv(ua, vc)], out)


def bar3(m, reg, a, b, w, h, end=None, up=UP):
    """A rafter from a to b (the middle of its top): its underside, its two sides, its far end."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit(b - a)
    s = unit(np.cross(t, up))
    u = np.cross(s, t)
    c = [-s * w / 2, s * w / 2, s * w / 2 - u * h, -s * w / 2 - u * h]
    for i, j, o in ((1, 2, s), (2, 3, -u), (3, 0, -s)):
        m.quad(reg, a + c[i], b + c[i], b + c[j], a + c[j], o)
    m.quad(end or reg, b + c[3], b + c[2], b + c[1], b + c[0], t, fit=end is not None)


def kawara_slope(m, R, O, A, U, Ls, xl, xr, full, step=1, lap=0.024, key="roof"):
    """A slope of pan tiles in courses, each standing a tile's thickness off the one below. O: a point of the
    eave's edge on the tiles' bed, A along the eave, U up the slope; the slope runs from xl(s) to xr(s) along
    A at s metres up it. The tiles' columns count from xl(0)."""
    rf, te = R[key], R["tedge"]
    O, A, U = V(*O), unit(A), unit(U)
    N = unit(np.cross(A, U))
    N = N if N[1] > 0 else -N
    W, Hm, t0 = rf.wm, rf.hm, 0.012
    nc = int(math.ceil(Ls / KAW_E - 1e-6))
    x00 = xl(0.0)
    for i in range(0, nc, step):
        s0, s1 = i * KAW_E, min((i + step) * KAW_E, Ls)
        poly = [(xl(s0), s0), (xr(s0), s0), (xr(s1), s1), (xl(s1), s1)]
        vb = (i * KAW_E) % Hm
        if vb + (s1 - s0) > Hm + 1e-6:
            vb = 0.0
        lift = (lambda s: t0 + lap * (s1 - s) / (s1 - s0)) if full else (lambda s: t0 + lap / 2)
        xa, xb = min(p[0] for p in poly), max(p[0] for p in poly)
        for k in range(int(math.floor((xa - x00) / W + 1e-9)), int(math.ceil((xb - x00) / W - 1e-9))):
            ca, cb = x00 + k * W, x00 + (k + 1) * W
            c = clip_convex(poly, [(ca, s0 - 1), (cb, s0 - 1), (cb, s1 + 1), (ca, s1 + 1)])
            if len(c) < 3:
                continue
            m.poly([O + A * x + U * s + N * lift(s) for x, s in c], [rf.uv(x - ca, vb + s - s0) for x, s in c], N)
            ea, eb = max(xl(s0), ca), min(xr(s0), cb)
            if full and eb - ea > 1e-4:
                lo = -0.02 if i == 0 else t0
                m.quad(te, O + A * ea + U * s0 + N * lo, O + A * eb + U * s0 + N * lo, O + A * eb + U * s0 + N * (t0 + lap), O + A * ea + U * s0 + N * (t0 + lap), -U)
    return N


def noki_run(m, R, a, b, out, top=0.05, drop=0.07):
    """The eave tiles' ends along the eave from a to b (on the tiles' bed), cut out of their strip."""
    nk = R["noki"]
    a, b, out = V(*a), V(*b), unit(out)
    ln = np.linalg.norm(b - a)
    t = (b - a) / ln
    x = 0.0
    while x < ln - 1e-6:
        x1 = min(x + nk.wm, ln)
        p, q = a + t * x + out * 0.012, a + t * x1 + out * 0.012
        m.poly([p - UP * drop, q - UP * drop, q + UP * top, p + UP * top], [nk.uv(0, 0), nk.uv(x1 - x, 0), nk.uv(x1 - x, nk.hm), nk.uv(0, nk.hm)], out)
        x = x1


def ridge_run(m, R, a, b, w=0.30, hs=0.20, capr=0.085, drop=0.05, full=True, ends=(True, True)):
    """A ridge from a to b (on the tiles): flat tiles stacked hs high, tapering, a round cap tile along the top."""
    mu, gn = R["mune"], R["gan"]
    a, b = V(*a), V(*b)
    ln = np.linalg.norm(b - a)
    t = (b - a) / ln
    sd = unit(np.cross(UP, t))
    up = np.cross(t, sd)
    wt = max(w - 0.08, 2 * capr + 0.01)
    n = max(1, int(math.ceil(ln / mu.wm - 1e-6)))
    l = ln / n
    nc = 4 if full else 2
    ths = [math.pi * j / nc for j in range(nc + 1)]
    arc = [(capr * math.cos(th), hs + capr * math.sin(th)) for th in ths]
    for k in range(n):
        pa, pb = a + t * l * k, a + t * l * (k + 1)
        ua, ub = (0.0, l) if k % 2 == 0 else (l, 0.0)
        for sg in (1, -1):
            m.poly([pa + sd * sg * w / 2 - up * drop, pb + sd * sg * w / 2 - up * drop, pb + sd * sg * wt / 2 + up * hs, pa + sd * sg * wt / 2 + up * hs],
                   [mu.uv(ua, 0), mu.uv(ub, 0), mu.uv(ub, hs + drop), mu.uv(ua, hs + drop)], sd * sg)
            if full:  # the stack's shoulder under the cap
                m.poly([pa + sd * sg * wt / 2 + up * hs, pb + sd * sg * wt / 2 + up * hs, pb + sd * sg * capr * 0.9 + up * hs, pa + sd * sg * capr * 0.9 + up * hs],
                       [mu.uv(ua, 0.24), mu.uv(ub, 0.24), mu.uv(ub, 0.26), mu.uv(ua, 0.26)], up)
        for j in range(nc):
            (x0, y0), (x1, y1) = arc[j], arc[j + 1]
            n0, n1 = sd * math.cos(ths[j]) + up * math.sin(ths[j]), sd * math.cos(ths[j + 1]) + up * math.sin(ths[j + 1])
            va, vb = gn.hm * j / nc, gn.hm * (j + 1) / nc
            m.poly([pa + sd * x0 + up * y0, pb + sd * x0 + up * y0, pb + sd * x1 + up * y1, pa + sd * x1 + up * y1],
                   [gn.uv(ua, va), gn.uv(ub, va), gn.uv(ub, vb), gn.uv(ua, vb)], n0 + n1, [n0, n0, n1, n1])
    out = [(w / 2, -drop), (wt / 2, hs)] + arc + [(-wt / 2, hs), (-w / 2, -drop)]
    for on, p, sg in ((ends[0], a, -1), (ends[1], b, 1)):
        if on:
            for (xa, ya), (xb, yb) in zip(out, out[1:] + out[:1]):
                m.poly([p + up * hs * 0.5, p + sd * xa + up * ya, p + sd * xb + up * yb],
                       [mu.uv(0.9, hs * 0.5 + drop), mu.uv(0.9 + xa, min(ya + drop, 0.295)), mu.uv(0.9 + xb, min(yb + drop, 0.295))], t * sg)


def oni(m, R, p, t, size=0.5, lift=0.0):
    """An onigawara closing a ridge's end at p, facing along t."""
    rg = R["oni"]
    p, t = V(*p), unit(V(t[0], 0, t[2]))
    sd = np.cross(UP, t)
    for o, sg in ((0.035, 1), (0.0, -1)):
        q = p + t * o + UP * (lift - 0.07)
        m.poly([q - sd * size / 2, q + sd * size / 2, q + sd * size / 2 + UP * size, q - sd * size / 2 + UP * size],
               [rg.uv(0, 0), rg.uv(rg.wm, 0), rg.uv(rg.wm, rg.hm), rg.uv(0, rg.hm)], t * sg)


def rock(m, reg, cx, y0, cz, rx, rz, h, n=7, seed=0, top=None, inset=0.82):
    """A natural stone with a flat top: its sides leaning in, no two the same."""
    r = np.random.default_rng(seed)
    ang = [2 * math.pi * (j + 0.3 * r.uniform(-1, 1)) / n for j in range(n)]
    k = [1 + 0.14 * r.uniform(-1, 1) for _ in range(n)]
    lo = [V(cx + rx * k[j] * math.cos(ang[j]), y0, cz + rz * k[j] * math.sin(ang[j])) for j in range(n)]
    hi = [V(cx + rx * k[j] * inset * math.cos(ang[j]), y0 + h * (1 + 0.06 * r.uniform(-1, 1)), cz + rz * k[j] * inset * math.sin(ang[j])) for j in range(n)]
    ctr = V(cx, y0 + h / 2, cz)
    for j in range(n):
        i = (j + 1) % n
        d = np.linalg.norm(lo[i] - lo[j])
        u0 = m.rng.uniform(0, max(0.0, reg.wm - d))
        v0 = m.rng.uniform(0, max(0.0, reg.hm - h * 1.1))
        na, nb = unit(lo[j] - ctr + UP * 0.2), unit(lo[i] - ctr + UP * 0.2)
        m.poly([lo[j], lo[i], hi[i], hi[j]], [reg.uv(u0, v0), reg.uv(u0 + d, v0), reg.uv(u0 + d, v0 + h), reg.uv(u0, v0 + h)], (lo[i] + lo[j]) / 2 - ctr, [na, nb, nb, na])
    tp = top or reg
    m.poly(hi, [tp.uv(tp.wm / 2 + (p[0] - cx) * min(1.0, 0.45 * tp.wm / rx), tp.hm / 2 + (p[2] - cz) * min(1.0, 0.45 * tp.hm / rz)) for p in hi], UP)


def sliding(w, rev, u0, v0, u1, v1, n, depth=0.10, panel=None):
    """Sliding doors in their opening: the reveals, and each leaf on its own track (every other one set back).
    panel: the height of the boarded panel at each leaf's foot, whose frame then stands off its glass."""
    m = w.m
    c = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    ctr = w.P((u0 + u1) / 2, (v0 + v1) / 2, -depth / 2)
    for i in range(4):
        p, q = c[i], c[(i + 1) % 4]
        m.quad(rev, w.P(*p, 0), w.P(*q, 0), w.P(*q, -depth), w.P(*p, -depth), ctr - (w.P(*p, 0) + w.P(*q, 0)) / 2)
    ds = [-depth + (0.045 if i % 2 == 0 else 0.0) for i in range(n)]
    for i in range(n):
        a, b = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
        w.face([(a, v0, ds[i]), (b, v0, ds[i]), (b, v1, ds[i]), (a, v1, ds[i])])
        if panel is not None:
            d, f = ds[i], 0.05
            w.ebox(a, v0, a + f, v1, d + 0.02, d, "r")
            w.ebox(b - f, v0, b, v1, d + 0.02, d, "l")
            w.ebox(a + f, v0, b - f, v0 + panel, d + 0.02, d, "t")
            w.ebox(a + f, v1 - f, b - f, v1, d + 0.02, d, "b")
        if i < n - 1:
            us = b - 0.02 if ds[i] > ds[i + 1] else b + 0.02
            m.poly([w.P(b, v0, ds[i]), w.P(b, v0, ds[i + 1]), w.P(b, v1, ds[i + 1]), w.P(b, v1, ds[i])], [w.T(us, v0), w.T(us, v0), w.T(us, v1), w.T(us, v1)],
                   w.ud * (1 if ds[i] > ds[i + 1] else -1))


def build_wall(m, R, reg, o, ud, nd, W, H, feats, full):
    """A wall from its elevation: in full its posts, beams and wainscot standing proud, its openings set back,
    lattices before the small windows, a foundation stone under each post."""
    w = Wall(m, reg, o, ud, nd)
    lay = wall_layout(W, H, feats)
    cuts = [f[1:] for f in feats if f[0] != "tobu"] if full else []
    w.fill([(0, 0), (W, 0), (W, H), (0, H)], cuts)
    bm = R["beam"]
    for f in feats:
        kind, u0, v0, u1, v1 = f
        if kind == "tobu":
            w.ebox(u0 - 0.045, v0, u1, v1, 0.17 if full else 0.12, sides="lrtb" if full else "rt")
        if not full:
            continue
        if kind in ("glass", "door", "plank"):
            sliding(w, bm, u0, v0, u1, v1, max(1, int(round((u1 - u0) / 0.88))) if kind != "door" else 2, panel={"glass": 0.42, "door": 0.56}.get(kind))
            if kind == "glass":  # the tracks the storm shutters run in, below and above
                w.ebox(u0 - 0.04, VSILL - 0.02, u1 + 0.04, v0, 0.085, sides="lrtb")
                w.ebox(u0 - 0.04, VK0, u1 + 0.04, VK1, 0.075, sides="lrtb")
        elif kind == "gwin":
            sliding(w, bm, u0, v0, u1, v1, max(1, int(round((u1 - u0) / 0.85))), 0.07, panel=0.04)
            w.ebox(u0 - 0.05, v0 - 0.05, u1 + 0.05, v0, 0.07, sides="lrtb")  # its sill
            w.ebox(u0 - 0.05, v1, u1 + 0.05, v1 + 0.05, 0.045, sides="lrtb")
        elif kind == "win":
            w.opening(u0, v0, u1, v1, 0.06, bm)
            for a, b, c, d in ((u0 - 0.05, v0 - 0.05, u1 + 0.05, v0), (u0 - 0.05, v1, u1 + 0.05, v1 + 0.05), (u0 - 0.05, v0, u0, v1), (u1, v0, u1 + 0.05, v1)):
                w.ebox(a, b, c, d, 0.11, sides="lrtb")
            m.quad(R["lattice"], w.P(u0, v0, 0.085), w.P(u1, v0, 0.085), w.P(u1, v1, 0.085), w.P(u0, v1, 0.085), nd, fit=True)
    if not full:
        return w
    for a, b in lay["sill"]:
        if b - a > 0.02:
            w.ebox(a - (0.055 if a == 0 else 0), VSTONE, b + (0.055 if b == W else 0), VSILL, 0.055, sides="tb" + ("l" if a > 0 else "") + ("r" if b < W else ""))
    for a, b in lay["wain"]:
        w.ebox(a, VSILL, b, VRAIL, 0.022, sides="t")
    w.ebox(-0.03, VK0, W + 0.03, VK1, 0.03, sides="tb")
    for a, b in lay["posts"]:
        w.ebox(a - (0.04 if a == 0 else 0), VSILL, b + (0.04 if b == W else 0), H - 0.2, 0.04, sides="lr")
        lo, hi = w.P((a + b) / 2 - 0.16, -0.04, -0.06), w.P((a + b) / 2 + 0.16, VSTONE, 0.13)
        m.box(R["stone"], np.minimum(lo, hi), np.maximum(lo, hi), None, end=R["stone"], skip="-y")
    w.ebox(-0.055, H - 0.2, W + 0.055, H, 0.055, sides="b")
    return w


def walls(m, R, hx, hz, H, feats, full):
    for key, o, ud, nd, wd in (("front", (-hx, P0, hz), (1, 0, 0), (0, 0, 1), 2 * hx), ("back", (hx, P0, -hz), (-1, 0, 0), (0, 0, -1), 2 * hx),
                               ("side", (hx, P0, hz), (0, 0, -1), (1, 0, 0), 2 * hz), ("side", (-hx, P0, -hz), (0, 0, 1), (-1, 0, 0), 2 * hz)):
        build_wall(m, R, R[key], o, ud, nd, wd, H, feats[key], full)


def platform(m, R, x0, x1, z0, z1, hx, hz, full):
    """The earth platform the house stands on: its face of fitted stones (running on below the ground), a kerb
    of stones along its edge, trodden earth and gravel inside that."""
    ish, ea = R["ishi"], R["earth"]
    c = [V(x0, 0, z1), V(x1, 0, z1), V(x1, 0, z0), V(x0, 0, z0)]
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        out = unit(np.cross(b - a, UP))
        band(m, ish, a - UP * FOOT, b - UP * FOOT, a + UP * P0, b + UP * P0, out, v0=0.0)
    k, y, e = 0.3, P0, 0.12
    T = lambda xa, za, xb, zb, reg: band(m, reg, (xa, y, zb), (xb, y, zb), (xa, y, za), (xb, y, za), UP)  # noqa: E731
    kv = FOOT + P0 - 0.53  # the kerb: a course of the face's stones, laid flat
    for a, b, o in ((c[0], c[1], V(0, 0, -k)), (c[1], c[2], V(-k, 0, 0)), (c[2], c[3], V(0, 0, k)), (c[3], c[0], V(k, 0, 0))):
        t = unit(b - a) * k
        band(m, ish, a + UP * y, b + UP * y, a + UP * y + o + t, b + UP * y + o - t, UP, v0=kv)
    T(x0 + k, hz - e, x1 - k, z1 - k, ea), T(x0 + k, z0 + k, x1 - k, -hz + e, ea), T(x0 + k, -hz + e, -hx + e, hz - e, ea), T(hx - e, -hz + e, x1 - k, hz - e, ea)


def engawa(m, R, x0, x1, z0, depth, yf, full, posts):
    """The veranda: boards on a beam along its edge, short posts on stones under that."""
    dk, bm = R["deck"], R["beam"]
    z1 = z0 + depth
    band(m, dk, (x0, yf, z1), (x1, yf, z1), (x0, yf, z0), (x1, yf, z0), UP, v0=0.0)
    band(m, bm, (x0, yf - 0.13, z1), (x1, yf - 0.13, z1), (x0, yf, z1), (x1, yf, z1), (0, 0, 1))
    for x, sg in ((x0, -1), (x1, 1)):
        m.quad(bm, (x, yf - 0.13, z0), (x, yf - 0.13, z1), (x, yf, z1), (x, yf, z0), (sg, 0, 0))
    m.quad(R["trough"], (x0, yf - 0.13, z0), (x1, yf - 0.13, z0), (x1, yf - 0.13, z1), (x0, yf - 0.13, z1), (0, -1, 0), fit=True)
    for x in posts:
        m.box(bm, (x - 0.045, P0 + 0.07, z1 - 0.12), (x + 0.045, yf - 0.13, z1 - 0.03), "y", skip="-y+y")
        if full:
            rock(m, R["stone"], x, P0 - 0.02, z1 - 0.075, 0.15, 0.13, 0.10, 6, seed=int(abs(x) * 100) + 3)


def rafters(m, R, a, b, out, over, tn, yt, sp, hips=(True, True), w=0.05, h=0.07, start=0.0):
    """Rafters under an eave whose wall runs from a to b (level), `over` beyond it; yt: their top at the wall.
    Past the wall's ends (a hipped corner) they run back only as far as the hip."""
    a, b, out = V(*a), V(*b), unit(out)
    ln = np.linalg.norm(b - a)
    t = (b - a) / ln
    lo, hi = (-over if hips[0] else 0.0), (ln + over if hips[1] else ln)
    n = int((hi - lo - 2 * start) / sp)
    off = (hi - lo - n * sp) / 2
    for i in range(n + 1):
        x = lo + off + i * sp
        d0 = max(0.0, -x, x - ln)
        if d0 > over - 0.25:
            continue
        p = V(a[0], yt, a[2]) + t * x
        bar3(m, R["beam"], p + out * d0 - UP * d0 * tn, p + out * (over - 0.012) - UP * (over - 0.012) * tn, w, h, R["bend"])


def firewood(m, R, a, b, out, depth, h, y0=P0):
    """Split logs stacked against a wall from a to b, end on to whoever looks; a board on top to keep the rain off."""
    a, b, out = V(a[0], y0, a[2]), V(b[0], y0, b[2]), unit(out)
    o = out * depth
    lg, sd = R["logs"], R["logside"]
    m.quad(lg, a + o, b + o, b + o + UP * h, a + o + UP * h, out, rnd=False, u0=0.0, v0=0.0)
    for p, q in ((a, b), (b, a)):
        m.quad(sd, p, p + o, p + o + UP * h, p + UP * h, p - q, fit=True)
    m.quad(sd, a + UP * h, a + o + UP * h, b + o + UP * h, b + UP * h, UP, fit=True)
    t = unit(b - a)
    lo, hi = a - t * 0.06 + UP * (h + 0.05), b + t * 0.06 + o * 1.25 + UP * (h + 0.075)
    c = [lo, V(hi[0], lo[1], hi[2]) if abs(t[0]) > 0.5 else V(hi[0], lo[1], hi[2])]
    m.box(R["deck"], np.minimum(c[0], hi), np.maximum(c[0], hi), "x" if abs(t[0]) > 0.5 else "z")


def chain(m, R, top, y1):
    """A rain chain hanging from a gutter's outlet down to y1: two cut-out cards crossed."""
    ch = R["chain"]
    top = V(*top)
    n = max(1, int(round((top[1] - y1) / ch.hm)))
    for d in (V(1, 0, 0), V(0, 0, 1)):
        for k in range(n):
            ya, yb = lerp(top[1], y1, (k + 1) / n), lerp(top[1], y1, k / n)
            p = V(top[0], 0, top[2])
            m.poly([p - d * 0.03 + UP * ya, p + d * 0.03 + UP * ya, p + d * 0.03 + UP * yb, p - d * 0.03 + UP * yb],
                   [ch.uv(0, 0), ch.uv(ch.wm, 0), ch.uv(ch.wm, ch.hm), ch.uv(0, ch.hm)], np.cross(d, UP))


def tub(m, R, x, z, full, r=0.3, h=0.52):
    """A rain-water tub: staves and hoops, the water dark in it."""
    m.cyl(R["tub"], (x, P0 - 0.02, z), (x, P0 + h, z), r * 0.86, r, 10 if full else 6, end=R["trough"], caps=(False, False), ref=(1, 0, 0))
    k = 10 if full else 6
    tr = R["trough"]
    m.poly([V(x + r * 0.93 * math.cos(2 * math.pi * j / k), P0 + h - 0.06, z + r * 0.93 * math.sin(2 * math.pi * j / k)) for j in range(k)], [tr.uv(0.05, 0.05)] * k, UP)


def bench(m, R, x0, x1, z0, z1, h=0.4):
    """A plank bench on four legs."""
    m.box(R["deck"], (x0, P0 + h - 0.045, z0), (x1, P0 + h, z1), "x", end=R["bend"])
    for x in (x0 + 0.1, x1 - 0.1):
        m.box(R["beam"], (x - 0.03, P0, z0 + 0.03), (x + 0.03, P0 + h - 0.045, z1 - 0.03), "y", skip="-y+y")


def broom(m, R, foot, top):
    """A bamboo broom leaning on the wall: the cane, the bundle of twigs bound to its foot."""
    foot, top = V(*foot), V(*top)
    t = unit(top - foot)
    m.cyl(R["bamboo"], foot + t * 0.35, top, 0.014, 0.012, 5, ref=(1, 0, 0))
    m.cyl(R["logside"], foot, foot + t * 0.55, 0.13, 0.03, 6, caps=(True, False), ref=(1, 0, 0))


def basin(m, R, x, z, full):
    """Where a rain chain lands: a hollowed stone, dark water in it."""
    rock(m, R["stone"], x, P0 - 0.02, z, 0.26, 0.24, 0.26, 7 if full else 5, seed=int(abs(x * 31 + z * 17)), top=R["trough"], inset=0.8)


# ----------------------------------------------------------------------------------------------
# minka_0: the tiled farmhouse under its irimoya roof
# ----------------------------------------------------------------------------------------------
M0 = dict(hx=4.05, hz=2.7, H=2.9, over=0.9, tn=0.6, nv=7, gin=0.42, px=5.05, pz0=-3.95, pz1=4.15, en=(0.0, 5.0, 0.82), yf=P0 + 0.42)
M0_FEATS = {
    "front": [("tobu", 0.0, VSILL, 0.96, VK0), ("glass", 0.96, 0.42, 4.44, VK0), ("win", 4.70, 1.28, 5.20, 1.96), ("door", 5.46, 0.06, 7.14, VK0)],
    "back": [("plank", 0.98, 0.06, 1.76, 1.96), ("win", 3.02, 1.32, 3.52, 1.96), ("gwin", 4.56, 1.24, 6.24, 2.12)],
    "side": [("gwin", 1.86, 1.24, 3.54, 2.12), ("win", 4.22, 1.40, 4.72, 1.98)],
}


def m0_dims(**kw):
    c = dict(M0, **kw)
    c["pitch"] = math.atan(c["tn"])
    cp = math.cos(c["pitch"])
    c["yt"] = P0 + c["H"] + 0.07  # the rafters' top at the wall
    c["xe"], c["ze"] = c["hx"] + c["over"], c["hz"] + c["over"]
    c["ye"] = c["yt"] + 0.02 - c["over"] * c["tn"]  # the tiles' bed at the eave's edge
    c["dv"] = c["nv"] * KAW_E * cp  # how far in (level) the hips run before the gable's verge begins
    c["dw"] = c["dv"] + c["gin"]  # ... and the gable's wall stands
    c["xv"], c["xw"] = c["xe"] - c["dv"], c["xe"] - c["dw"]
    c["yr"] = c["ye"] + c["ze"] * c["tn"]  # the bed at the ridge
    return c


def minka0_paint(atl):
    c, st = m0_dims(), ST["minka_0"]
    ppm = 84
    for key, W, seed in (("front", 2 * c["hx"], 11), ("back", 2 * c["hx"], 12), ("side", 2 * c["hz"], 13)):
        L = Layer(W, c["H"], ppm, seed)
        paint_wall(L, W, c["H"], st, M0_FEATS[key], seed)
        atl.add(key, L)
    paint_common(atl, "minka_0", st, roof=(20, 18, 76))
    # The gable under the upper roof: plaster, a lattice vent in the middle of it, grey where the rain drives in.
    hb, hg = c["ze"] - c["dw"], (c["ze"] - c["dw"]) * c["tn"]
    L = Layer(2 * hb, hg, 84, 21)
    L.mat(np.ones_like(L.hgt), plaster(L, st["pl"][0], st["pl"][1], feat=0.6, bump=0.002, wave=0.004))
    L.tint(smoothstep(0.0, 1.5, streaks(L)) * smoothstep(hg, 0.0, L.Y), rgb(150, 148, 136), 0.3)
    wv, wh = wood(L, False, st["timber"]), wood(L, True, st["timber"])
    vx0, vx1, vy0, vy1 = hb - 0.42, hb + 0.42, 0.14, 0.62
    frame = L.rect(vx0 - 0.05, vy0 - 0.05, vx1 + 0.05, vy1 + 0.05, 0.6)
    L.shade(blur(frame, 3.0), 0.3)
    put_wood(L, frame, wh, 0.014)
    inner = L.rect(vx0, vy0, vx1, vy1, 0.6)
    L.put(inner, rgb(20, 18, 16), -0.02, 0.9, 0.5)
    put_wood(L, inner * ((L.X - vx0) % 0.07 < 0.034), wv, 0.006, 1.1)
    put_wood(L, L.rect(-1, -1, 2 * hb + 1, 0.07, 0.6), wh, 0.012)
    L.shade(smoothstep(0.35, 0.0, (hb - np.abs(L.X - hb)) * c["tn"] - L.Y), 0.3, 0.5)  # under the verge
    atl.add("gable", L)


def m0_roof(m, R, c, full):
    """The irimoya roof of tiles over walls c describes (m0_dims): its slopes, eaves, gables, ridges and gutters."""
    hx, hz, over, tn, pitch = c["hx"], c["hz"], c["over"], c["tn"], c["pitch"]
    cp, sp = math.cos(pitch), math.sin(pitch)
    xe, ze, ye, yt, yr, dv, dw, xv, xw = c["xe"], c["ze"], c["ye"], c["yt"], c["yr"], c["dv"], c["dw"], c["xv"], c["xw"]
    bm, bend = R["beam"], R["bend"]
    # The roof. Front and back: hipped below, a gable's slope above; the ends: hips that die under the gables.
    lim = lambda s: xe - min(s * cp, dv)  # noqa: E731
    Lm, Le = ze / cp, dw / cp
    step = 1 if full else 6
    for sg in (1, -1):
        kawara_slope(m, R, (0, ye, sg * ze), (sg, 0, 0), (0, sp, -sg * cp), Lm, lambda s: -lim(s), lim, full, step)
        kawara_slope(m, R, (sg * xe, ye, 0), (0, 0, -sg), (-sg * cp, sp, 0), Le, lambda s: -(ze - s * cp), lambda s: ze - s * cp, full, step)
        noki_run(m, R, (-sg * xe, ye, sg * ze), (sg * xe, ye, sg * ze), (0, 0, sg))
        noki_run(m, R, (sg * xe, ye, sg * ze), (sg * xe, ye, -sg * ze), (sg, 0, 0))
    mark(m, "tiles")
    # Under the eaves: the boards the tiles lie on, a fascia along their edge, rafters, a hip rafter at each corner.
    yw, yo, sf = yt, ye - 0.02, R["soffit"]
    cw = [V(-hx, yw, hz), V(hx, yw, hz), V(hx, yw, -hz), V(-hx, yw, -hz)]
    ce = [V(-xe, yo, ze), V(xe, yo, ze), V(xe, yo, -ze), V(-xe, yo, -ze)]
    for i in range(4):
        j = (i + 1) % 4
        out = unit(np.cross(ce[j] - ce[i], UP))
        band(m, sf, ce[i], ce[j], cw[i], cw[j], -UP - out * 0.01)
        band(m, bm, ce[i] - UP * (0.0 if full else 0.07), ce[j] - UP * (0.0 if full else 0.07), ce[i] + UP * 0.035, ce[j] + UP * 0.035, out)  # (the rafters' ends show under it)
        if full:
            rafters(m, R, cw[i], cw[j], out, over, tn, yt, 0.30)
            d = unit(ce[i] - cw[i])
            bar3(m, bm, cw[i] - UP * 0.005, ce[i] - d * 0.03 - UP * 0.005, 0.08, 0.10, bend)
    mark(m, "eaves")
    # The gables: plaster in the triangle, barge boards under the verge, a pendant where they meet.
    hb = ze - dw
    yg = ye + dw * tn
    gb = R["gable"]
    for sg in (1, -1):
        m.poly([(sg * xw, yg, hb), (sg * xw, yg, -hb), (sg * xw, yr, 0)], [gb.uv(0 if sg > 0 else 2 * hb, 0), gb.uv(2 * hb if sg > 0 else 0, 0), gb.uv(hb, hb * tn)], (sg, 0, 0))
        zv = ze - dv
        yv = ye + dv * tn
        for s2 in (1, -1):
            # the verge: the tiles' edge, the boards under the overhang, the barge board
            a, b = V(sg * xv, yv, s2 * zv), V(sg * xv, yr, 0)
            ai, bi = V(sg * xw, yv, s2 * zv), V(sg * xw, yr, 0)
            m.quad(R["tedge"], a - UP * 0.03, b - UP * 0.03, b + UP * 0.05, a + UP * 0.05, (sg, 0, 0))
            m.quad(sf, a - UP * 0.03, b - UP * 0.03, bi - UP * 0.03, ai - UP * 0.03, (0, -1, 0))
            if full:
                d = unit(b - a)
                nrm = unit(np.cross(d, V(sg, 0, 0)))
                nrm = nrm if nrm[1] > 0 else -nrm
                p, q = a - V(sg * 0.07, 0, 0) - UP * 0.035, b - V(sg * 0.07, 0, 0) - UP * 0.035
                m.quad(bm, p - nrm * 0.20, q - nrm * 0.20 - d * 0.0, q, p, (sg, 0, 0))
                m.quad(bm, p - nrm * 0.20 - V(sg * 0.04, 0, 0), q - nrm * 0.20 - V(sg * 0.04, 0, 0), q - nrm * 0.20, p - nrm * 0.20, -nrm)
        if full:  # the pendant (gegyo)
            x = sg * (xv - 0.065)
            pts = [(0.0, -0.02), (0.17, -0.14), (0.12, -0.34), (0.0, -0.46), (-0.12, -0.34), (-0.17, -0.14)]
            m.poly([V(x, yr + q[1], q[0]) for q in pts], [bm.uv(1.0 + q[0], 0.01 + (q[1] + 0.46) * 0.48) for q in pts], (sg, 0, 0))
    mark(m, "gables")
    # The ridges, an onigawara closing each.
    lift = 0.03
    ridge_run(m, R, (-xv - 0.02, yr + lift, 0), (xv + 0.02, yr + lift, 0), 0.36, 0.25, 0.09, 0.08, full=full)
    for sg in (1, -1):
        oni(m, R, (sg * (xv + 0.02), yr + lift, 0), (sg, 0, 0), 0.62, 0.02)
        for s2 in (1, -1):  # a roll of cap tiles down each verge
            ridge_run(m, R, (sg * (xv - 0.10), ye + dv * tn + lift, s2 * (ze - dv)), (sg * (xv - 0.10), yr + lift, 0), 0.2, 0.03, 0.07, 0.04, full=full, ends=(True, False))
        for s2 in (1, -1):
            a = V(sg * (xe - 0.22), ye + 0.22 * tn + lift, s2 * (ze - 0.22))
            b = V(sg * xv, ye + dv * tn + lift, s2 * (ze - dv))
            ridge_run(m, R, a, b, 0.26, 0.11, 0.075, 0.07, full=full, ends=(True, False))
            oni(m, R, a, a - b, 0.36, 0.0)
    mark(m, "ridges")
    # Copper gutters along the front and back eaves, each emptying down rain chains into a stone basin.
    for sg in (1, -1):
        zg, yg_ = sg * (ze + 0.085), ye - 0.075
        ct_gutter(m, R, (-xe + 0.12, yg_, zg), (xe - 0.12, yg_, zg), (0, 0, sg), r=0.06, n=5 if full else 3, brackets=9 if full else 0)
        for x in ((-xe + 0.3, xe - 0.3) if sg > 0 else (xe - 0.3,)):
            if full:
                m.cyl(R["iron"], (x, yg_ - 0.05, zg), (x, yg_ - 0.13, zg), 0.035, 0.028, 6, caps=(False, False), ref=(1, 0, 0))
            chain(m, R, (x, yg_ - 0.1, zg), P0 + 0.26)
            basin(m, R, x, zg, full)
    mark(m, "gutters")


def minka0_build(R, mid=False):
    c = m0_dims()
    m = Mesh(41)
    full = not mid
    hx, hz, H, over, tn, pitch = c["hx"], c["hz"], c["H"], c["over"], c["tn"], c["pitch"]
    cp, sp = math.cos(pitch), math.sin(pitch)
    xe, ze, ye, yt, yr, dv, dw, xv, xw = c["xe"], c["ze"], c["ye"], c["yt"], c["yr"], c["dv"], c["dw"], c["xv"], c["xw"]
    bm, bend = R["beam"], R["bend"]
    platform(m, R, -c["px"], c["px"], c["pz0"], c["pz1"], hx, hz, full)
    mark(m, "platform")
    walls(m, R, hx, hz, H, M0_FEATS, full)
    mark(m, "walls")
    # The veranda before the glass doors, the stone to step up from; a slab at the entrance.
    e0, e1, ed = -hx + c["en"][0], -hx + c["en"][1], c["en"][2]
    engawa(m, R, e0, e1, hz, ed, c["yf"], full, [e0 + 0.08, e0 + 1.7, e0 + 3.3, e1 - 0.08] if full else [e0 + 0.08, e1 - 0.08])
    rock(m, R["stone"], -hx + 2.7, P0 - 0.02, hz + ed + 0.32, 0.62, 0.25, 0.24, 8 if full else 5, seed=5)
    dx0, dx1 = -hx + 5.46, -hx + 7.14
    m.box(R["stone"], (dx0 - 0.15, P0 - 0.05, hz - 0.08), (dx1 + 0.15, P0 + 0.06, hz + 0.62), None, end=R["stone"], skip="-y-z")
    mark(m, "veranda")
    m0_roof(m, R, c, full)
    # Firewood under the eaves along the side wall, towards the back.
    firewood(m, R, (hx + 0.06, 0, -0.6), (hx + 0.06, 0, -2.3), (1, 0, 0), 0.42, 1.02)
    if full:  # bamboo poles for drying the washing, kept on the back wall's pegs
        for k, y in enumerate((0.80, 0.92)):
            m.cyl(R["bamboo"], (-3.75 + 0.1 * k, P0 + y, -hz - 0.14 - 0.02 * k), (-0.3 + 0.15 * k, P0 + y + 0.02, -hz - 0.14 - 0.02 * k), 0.024, 0.02, 6, ref=(0, 1, 0))
        for x in (-3.3, -0.8):
            m.box(bm, (x - 0.02, P0 + 0.68, -hz - 0.24), (x + 0.02, P0 + 0.76, -hz - 0.03), "z", skip="+z")
        bench(m, R, hx - 0.86, hx - 0.06, hz + 0.1, hz + 0.38)
        broom(m, R, (hx - 1.05, P0, hz + 0.42), (hx - 0.98, P0 + 1.45, hz + 0.07))
        # The kitchen stove's pipe: out through the back wall, on past the eave, up, a cap on it.
        tin = R["tin"]
        px, y0_, z0_, z1_, y1_ = 1.2, P0 + 2.02, -hz, -ze - 0.22, ye + 1.25
        m.cyl(tin, (px, y0_, z0_), (px, y0_ + 0.08, z1_ + 0.03), 0.052, 0.052, 7, caps=(False, False), ref=(1, 0, 0))
        m.cyl(tin, (px, y0_ + 0.04, z1_), (px, y1_, z1_), 0.052, 0.052, 7, caps=(True, False), ref=(1, 0, 0))
        m.cyl(tin, (px - 0.17, y1_ + 0.03, z1_), (px + 0.17, y1_ + 0.03, z1_), 0.062, 0.062, 7, end=R["trough"], ref=(0, 1, 0))
        m.box(tin, (px - 0.012, ye - 0.04, -ze - 0.02), (px + 0.012, ye, z1_ + 0.02), "z", skip="+z")
    mark(m, "props")
    return m


def minka0_far(f):
    c = m0_dims()
    hx, hz, xe, ze, ye, yr, xv, tn = c["hx"], c["hz"], c["xe"], c["ze"], c["ye"], c["yr"], c["xv"], c["tn"]
    f.box(f.group("stone", f.colour((-9, -1, -9), (9, P0 - 0.02, 9))), (-c["px"], -FOOT, c["pz0"]), (c["px"], P0, c["pz1"]), "-y")
    f.box(f.group("wall", f.colour((-hx - 0.1, 0.4, -hz - 0.1), (hx + 0.1, 2.9, hz + 0.1))), (-hx, P0, -hz), (hx, c["yt"], hz), "-y+y")
    tl = f.group("tiles", f.colour(lo=(-9, ye, -9), ny=(0.5, 1)))
    ev = f.group("eaves", f.colour(lo=(-9, ye - 0.3, -9), hi=(9, c["yt"] + 0.1, 9), ny=(-1, -0.5)))
    yt_ = yr + 0.2
    for sg in (1, -1):
        f.poly(tl, [(-xe, ye, sg * ze), (xe, ye, sg * ze), (xv, yt_, 0), (-xv, yt_, 0)], (0, 1, sg))
        f.poly(tl, [(sg * xe, ye, ze), (sg * xe, ye, -ze), (sg * xv, yt_, 0)], (sg, 1, 0))
    f.poly(ev, [(-xe, ye - 0.05, -ze), (xe, ye - 0.05, -ze), (xe, ye - 0.05, ze), (-xe, ye - 0.05, ze)], (0, -1, 0))
    e0, e1, ed = -hx + c["en"][0], -hx + c["en"][1], c["en"][2]
    f.box(f.group("deck", f.colour((e0, c["yf"] - 0.2, hz + 0.05), (e1, c["yf"] + 0.05, hz + ed + 0.05), (-1, 1))), (e0, P0, hz), (e1, c["yf"], hz + ed), "-y-z")


# ----------------------------------------------------------------------------------------------
# minka_1: the thatched farmhouse
# ----------------------------------------------------------------------------------------------
M1 = dict(hx=3.6, hz=2.25, H=2.85, px=4.55, pz0=-3.2, pz1=4.2, en=(0.0, 4.5, 0.9), yf=P0 + 0.42, hd=1.45, htn=0.28, xr=1.75)
M1_FEATS = {
    "front": [("tobu", 0.0, VSILL, 0.96, VK0), ("glass", 0.96, 0.42, 4.44, VK0), ("plank", 4.56, 0.06, 6.24, VK0), ("win", 6.50, 1.30, 7.00, 1.92)],
    "back": [("win", 0.30, 1.36, 0.76, 1.94), ("gwin", 2.76, 1.24, 4.44, 2.12), ("plank", 5.48, 0.06, 6.22, 1.96)],
    "side": [("gwin", 1.86, 1.24, 3.54, 2.12)],
}
M1_RINGS = 12  # rings of the thatch from the eave's shoulder to the ridge


def m1_dims():
    c = dict(M1)
    c["yw"] = P0 + c["H"]  # the walls' top: the thatch's underside there
    c["yh"] = P0 + 2.46  # the pent roof's bed at the wall
    return c


def m1_ring(c, out, y, rc, nc):
    """A ring of the thatch: a rounded rectangle `out` beyond the walls at height y. [(point, t, u)]: t runs 0..8
    round it from the middle of the front (2 the middle of the right side...), the corners' middles at odd t; u is
    the way round it in metres from the middle of the front or the back, whichever is nearer."""
    return m1_ring_at(c["hx"] + out, c["hz"] + out, y, rc, nc=nc)


def m1_ring_at(ax, az, y, rc, i=0, wob=0.0, nc=4):
    rc = min(rc, ax - 0.02, az - 0.02)
    ua, ub = ax - rc, ax - rc + rc * math.pi / 2  # u: metres round the ring from the middle of the front (or back)
    q = [(0.0, az, 0.0, 0.0), (ua * 0.5, az, 0.5, ua * 0.5)]
    for k in range(nc + 1):
        th = math.pi / 2 * (1 - k / nc)
        q.append((ax - rc + rc * math.cos(th), az - rc + rc * math.sin(th), 0.84 + 0.32 * k / nc, ua + rc * math.pi / 2 * k / nc))
    q += [(ax, (az - rc) * 0.5, 1.5, ub + (az - rc) * 0.5), (ax, 0.0, 2.0, ub + az - rc)]
    pts = ([(x, z, t, u) for x, z, t, u in q[:-1]] + [(x, -z, 4 - t, u) for x, z, t, u in q[:0:-1]] +
           [(-x, -z, 4 + t, u) for x, z, t, u in q[:-1]] + [(-x, z, 8 - t, u) for x, z, t, u in q[:0:-1]])
    res = []
    for x, z, t, u in pts:
        k = 1 + wob * (0.5 * math.sin(2.3 * t + 1.1 * i) + 0.5 * math.sin(5.1 * t + 2.7 * i + 1.0)) / max(ax, az)
        res.append((V(x * k, y + wob * 0.4 * math.sin(3.7 * t + 0.9 * i), z * k), t, u))
    return res


def m1_profile(c):
    """The thatch from its shoulder (the top of the eave's cut edge) to the ridge: [(ax, az, y, rc)]."""
    hx, hz, yw = c["hx"], c["hz"], c["yw"]
    a0, z0, y0, r0 = hx + 0.64, hz + 0.64, yw + 0.10, 0.74
    zt = 0.24
    ytop = y0 + (z0 - zt) * 1.0
    prof = []
    for i in range(M1_RINGS + 1):
        f = i / M1_RINGS
        g = f ** 0.9
        prof.append((lerp(a0, c["xr"], g), lerp(z0, zt, g), y0 + (ytop - y0) * f + 0.16 * math.sin(math.pi * f) + (0.10 * (1 - f) ** 6), lerp(r0, 0.22, f)))
    return prof


def kaya(L):
    """Miscanthus thatch gone grey-brown, combed down the slope: (col, hgt, rough)."""
    stw, bun, big = L.noise(0.03, 0.7, 1.0), L.noise(0.08, 1.5, 1.6), L.noise(1.4, beta=2.2)
    t = np.clip(0.5 + 0.20 * stw + 0.14 * bun + 0.12 * big, 0, 1)
    col = mix(KAYA_D, KAYA_L, t)
    col = mix(col, np.asarray(KAYA_G, np.float32) * (0.7 + 0.5 * t)[..., None], np.clip(0.45 + 0.3 * L.noise(1.0, beta=2.4) + 0.15 * bun, 0, 1) * 0.6)
    return col, 0.004 * stw + 0.005 * bun + 0.006 * big, 0.92 + 0.04 * stw.clip(-1, 1)


def minka1_paint(atl):
    c, st = m1_dims(), ST["minka_1"]
    ppm = 86
    for key, W, seed in (("front", 2 * c["hx"], 31), ("back", 2 * c["hx"], 32), ("side", 2 * c["hz"], 33)):
        L = Layer(W, c["H"], ppm, seed)
        paint_wall(L, W, c["H"], st, M1_FEATS[key], seed)
        atl.add(key, L)
    paint_common(atl, "minka_1", st, roof=(12, 8, 80))
    # The thatch, a quarter of the way round at the eaves (it is laid mirrored): the eave at the bottom.
    L = Layer(4.4, 4.6, 64, 35)
    L.mat(np.ones_like(L.hgt), kaya(L))
    trim = 0.5 + 0.5 * np.sin((L.Y + 0.06 * L.noise(0.5, beta=2.0)) * 2 * math.pi / 0.55)  # the shears' passes
    L.col *= (0.95 + 0.07 * trim)[..., None]
    L.hgt += 0.006 * trim
    L.tint(smoothstep(1.2, 0.0, L.Y + 0.3 * L.noise(0.5, beta=2.0)), rgb(70, 62, 48), 0.4)  # the eaves stay wet longest
    L.tint(smoothstep(1.0, 2.0, L.noise(0.12, 2.2, 1.8)), rgb(52, 46, 38), 0.4)  # black runs where the rain has rotted it
    ms = smoothstep(0.3, 1.3, L.noise(0.9, beta=2.2) + 0.45 * L.noise(0.12, beta=1.6) + 0.5 * smoothstep(3.0, 0.3, L.Y) - 0.2)
    L.tint(ms, MOSS, 0.7)
    L.tint(ms * smoothstep(0.6, 1.6, L.noise(0.2, beta=1.8)), MOSS2, 0.6)
    L.hgt += 0.006 * ms * (1 + 0.5 * L.noise(0.05, beta=1.2))
    L.tint(smoothstep(2.6, 4.4, L.Y) * (0.6 + 0.4 * L.noise(0.8, beta=2.0).clip(-1, 1)), rgb(168, 150, 116), 0.25)
    atl.add("thatch", L)
    L = Layer(2.2, 0.5, 84, 36)  # the eave's cut edge: the butts end on, coat over coat; a layer of straw lowest
    sp_, cl = L.noise(0.008, beta=0.3), L.noise(0.3, 0.05, 1.6)
    L.put(np.ones_like(L.hgt), mix(rgb(40, 33, 24), rgb(150, 126, 88), np.clip(0.36 + 0.24 * sp_ + 0.16 * cl, 0, 1)), 0.004 * sp_ + 0.012 * cl, 0.94)
    lay = 0.5 + 0.5 * np.sin((L.Y + 0.02 * L.noise(0.4, 0.2)) * 2 * math.pi / 0.11)
    L.shade(smoothstep(0.6, 1.0, lay), 0.3)
    L.tint(smoothstep(0.09, 0.05, L.Y + 0.01 * L.noise(0.2, beta=1.5)), rgb(196, 172, 116), 0.6)
    L.tint(smoothstep(0.38, 0.5, L.Y + 0.04 * L.noise(0.3, beta=1.5)), MOSS, 0.5)
    L.shade(smoothstep(0.12, 0.0, L.Y), 0.3)
    atl.add("cut", L)
    L = Layer(2.2, 0.9, 64, 37)  # under the eaves: reed laid over bamboo poles, smoke-dark
    L.put(np.ones_like(L.hgt), mix(rgb(40, 32, 24), rgb(112, 92, 62), np.clip(0.5 + 0.3 * L.noise(0.008, 0.6, 0.8) + 0.2 * L.noise(0.5, beta=2.0), 0, 1)), 0.003 * L.noise(0.01, 0.6, 0.8), 0.9, 0.7)
    pole = np.exp(-((((L.X) % 0.44) - 0.22) / 0.03) ** 2)
    L.put(pole * 0.9, mix(rgb(70, 60, 40), rgb(150, 132, 88), np.clip(0.5 + 0.4 * L.noise(0.05, 0.6, 1.2), 0, 1)), 0.03 * pole, 0.6, 0.9)
    lath = np.exp(-(((L.Y % 0.3) - 0.15) / 0.014) ** 2)
    L.put(lath * 0.9, rgb(120, 104, 68), 0.016 * lath, 0.6, 0.9)
    atl.add("under", L)


def minka1_build(R, mid=False):
    c = m1_dims()
    m = Mesh(43)
    full = not mid
    hx, hz, H, yw = c["hx"], c["hz"], c["H"], c["yw"]
    bm, bend = R["beam"], R["bend"]
    platform(m, R, -c["px"], c["px"], c["pz0"], c["pz1"], hx, hz, full)
    mark(m, "platform")
    walls(m, R, hx, hz, H, M1_FEATS, full)
    mark(m, "walls")
    e0, e1, ed = -hx + c["en"][0], -hx + c["en"][1], c["en"][2]
    engawa(m, R, e0, e1, hz, ed, c["yf"], full, [e0 + 0.08, e0 + 1.55, e0 + 3.0, e1 - 0.08] if full else [e0 + 0.08, e1 - 0.08])
    rock(m, R["stone"], -hx + 2.7, P0 - 0.02, hz + ed + 0.36, 0.60, 0.26, 0.24, 8 if full else 5, seed=9)
    dx0, dx1 = -hx + 4.56, -hx + 6.24
    m.box(R["stone"], (dx0 - 0.15, P0 - 0.05, hz - 0.08), (dx1 + 0.15, P0 + 0.06, hz + 0.6), None, end=R["stone"], skip="-y-z")
    mark(m, "veranda")
    # The thatch. Under the eaves; the cut edge; then ring on ring to the ridge, round at the hips.
    th, cut, und = R["thatch"], R["cut"], R["under"]
    tri = lambda t: (t % 2.0) if (t % 2.0) <= 1.0 else 2.0 - (t % 2.0)  # noqa: E731
    nc = 10 if full else 2
    r_in, r_bot, r_top = m1_ring(c, 0.0, yw, 0.02, nc), m1_ring(c, 0.80, yw - 0.33, 0.78, nc), m1_ring(c, 0.70, yw + 0.10, 0.76, nc)
    ctr = V(0, yw + 1.0, 0)
    n = len(r_in)

    def hoop(lo, hi, reg, v0, v1, out_y):
        for j in range(n):
            k = (j + 1) % n
            ta, tb = lo[j][1], lo[k][1] if k else 8.0
            ua, ub = reg.wm * tri(2 * ta), reg.wm * tri(2 * tb)
            o = (lo[j][0] + lo[k][0]) / 2 - ctr
            m.poly([lo[j][0], lo[k][0], hi[k][0], hi[j][0]], [reg.uv(ua, v0), reg.uv(ub, v0), reg.uv(ub, v1), reg.uv(ua, v1)], V(o[0], out_y, o[2]))
    hoop(r_in, r_bot, und, 0.0, 0.86, -40.0)
    hoop(r_bot, r_top, cut, 0.0, 0.45, 0.0)
    prof = m1_profile(c)
    if mid:
        prof = prof[::4]
    rings = [r_top] + [m1_ring_at(ax, az, y, rc, i + 1, 0.035 if full else 0.0, nc) for i, (ax, az, y, rc) in enumerate(prof)]
    vs = [0.0]
    for a, b in zip(rings, rings[1:]):
        vs.append(vs[-1] + np.linalg.norm(b[0][0] - a[0][0]))
    G = [[q[0] for q in r] for r in rings]
    Uf = [[q[2] for q in r] for r in rings]  # the way round from the middle of the front or back...
    Ue = [[r[len(r) // 4][2] - q[2] for q in r] for r in rings]  # ... and from the middle of an end
    T = [q[1] for q in rings[0]]
    nr = len(G)

    def nrm(i, j):
        a, b = G[i][(j - 1) % n], G[i][(j + 1) % n]
        lo, hi = G[max(i - 1, 0)][j], G[min(i + 1, nr - 1)][j]
        v = np.cross(hi - lo, b - a)
        v = v if v[1] > 0 else -v
        return unit(v) if np.linalg.norm(v) > 1e-9 else UP
    for i in range(nr - 1):
        for j in range(n):
            k = (j + 1) % n
            Us = Ue if 1.0 <= ((T[j] + (T[k] if k else 8.0)) / 2) % 4.0 <= 3.0 else Uf  # (the straws run straight down each face; the two meet down the hip)
            m.poly([G[i][j], G[i][k], G[i + 1][k], G[i + 1][j]], [th.uv(Us[i][j], vs[i]), th.uv(Us[i][k], vs[i]), th.uv(Us[i + 1][k], vs[i + 1]), th.uv(Us[i + 1][j], vs[i + 1])],
                   nrm(i, j) + nrm(i, k), [nrm(i, j), nrm(i, k), nrm(i + 1, k), nrm(i + 1, j)])
    top = G[-1]
    ytop = max(p[1] for p in top)
    for j in range(n):
        a, b = top[j], top[(j + 1) % n]
        m.poly([V(0, ytop, 0), a, b], [th.uv(1.0, 4.2), th.uv(1.0 + a[0] * 0.3, 4.2 + a[2] * 0.3), th.uv(1.0 + b[0] * 0.3, 4.2 + b[2] * 0.3)], UP)
    mark(m, "thatch")
    # The ridge: a saddle of tiles bedded on the thatch, a stacked ridge along it, onigawara at its ends.
    xr = c["xr"] + 0.12
    i0 = nr - 3 if full else nr - 2
    assert G[-1][0][2] < G[i0][0][2]
    pa, pb = G[i0][0], G[-1][0]  # (the front's middle, two rings down and at the top)
    stn = (pb[1] - pa[1]) / (pa[2] - pb[2])
    spitch = math.atan(stn)
    zs = pa[2] + 0.05
    ybs = pa[1] + 0.07 - 0.05 * stn  # the saddle's bed at its tails
    yrs = ybs + zs * stn
    Lsd = zs / math.cos(spitch)
    for sg in (1, -1):
        kawara_slope(m, R, (0, ybs, sg * zs), (sg, 0, 0), (0, math.sin(spitch), -sg * math.cos(spitch)), Lsd, lambda s: -xr, lambda s: xr, full, 1 if full else 4)
        noki_run(m, R, (-sg * xr, ybs, sg * zs), (sg * xr, ybs, sg * zs), (0, 0, sg), 0.05, 0.06)
        band(m, R["tedge"], (-sg * xr, ybs - 0.05, sg * zs), (sg * xr, ybs - 0.05, sg * zs), (-sg * xr, ybs - 0.05, sg * (zs - 0.12)), (sg * xr, ybs - 0.05, sg * (zs - 0.12)), (0, -1, 0))
        m.poly([(sg * xr, ybs - 0.05, zs), (sg * xr, ybs - 0.05, -zs), (sg * xr, yrs + 0.03, 0)], [R["mune"].uv(0.1, 0.07), R["mune"].uv(1.7, 0.07), R["mune"].uv(0.9, 0.28)], (sg, 0, 0))
        oni(m, R, (sg * (xr + 0.03), yrs + 0.03, 0), (sg, 0, 0), 0.52, 0.0)
    ridge_run(m, R, (-xr - 0.03, yrs + 0.03, 0), (xr + 0.03, yrs + 0.03, 0), 0.30, 0.16, 0.085, 0.08, full=full)
    mark(m, "ridge")
    # The pent roof along the front: tiles on boards on rafters, a beam on posts that stand on stones.
    hd, htn, yh = c["hd"], c["htn"], c["yh"]
    hp = math.atan(htn)
    x0, x1 = -hx - 0.18, hx + 0.18
    zh, yhe = hz + hd, yh - hd * htn
    kawara_slope(m, R, (0, yhe, zh), (1, 0, 0), (0, math.sin(hp), -math.cos(hp)), hd / math.cos(hp), lambda s: x0, lambda s: x1, full, 1 if full else 4)
    noki_run(m, R, (x0, yhe, zh), (x1, yhe, zh), (0, 0, 1))
    ridge_run(m, R, (x0, yh + 0.0, hz + 0.10), (x1, yh + 0.0, hz + 0.10), 0.2, 0.05, 0.07, 0.04, full=full)
    sf = R["soffit"]
    band(m, sf, (x0, yhe - 0.02, zh), (x1, yhe - 0.02, zh), (x0, yh - 0.02, hz), (x1, yh - 0.02, hz), (0, -1, -0.1))
    band(m, bm, (x0, yhe - (0.02 if full else 0.09), zh), (x1, yhe - (0.02 if full else 0.09), zh), (x0, yhe + 0.035, zh), (x1, yhe + 0.035, zh), (0, 0, 1))
    for x, sg in ((x0, -1), (x1, 1)):
        m.poly([(x, yhe - 0.07, zh), (x, yhe + 0.04, zh), (x, yh + 0.04, hz), (x, yh - 0.07, hz)], [R["tedge"].uv(0, 0), R["tedge"].uv(0.05, 0.04), R["tedge"].uv(0.5, 0.04), R["tedge"].uv(0.5, 0)], (sg, 0, 0))
    zp = hz + hd - 0.22
    ypb = yh - 0.02 - (zp - hz) * htn - 0.07  # the beam's top: the rafters' underside there
    m.beam(bm, (x0 + 0.02, ypb - 0.07, zp), (x1 - 0.02, ypb - 0.07, zp), 0.11, 0.14, end=bend)
    for x in (-3.5, -1.3, 0.9, 2.7, 3.5):
        m.box(bm, (x - 0.055, P0 + 0.1, zp - 0.055), (x + 0.055, ypb - 0.14, zp + 0.055), "y", skip="-y+y")
        rock(m, R["stone"], x, P0 - 0.02, zp, 0.17, 0.16, 0.13, 6 if full else 4, seed=int(x * 10) + 50)
    if full:
        rafters(m, R, (x0, 0, hz), (x1, 0, hz), (0, 0, 1), hd, htn, yh - 0.02, 0.30, hips=(False, False), start=0.05)
    mark(m, "pent roof")
    # A bamboo gutter under the pent roof's eave, a rain chain from its end to a stone basin.
    yg, zg = yhe - 0.09, zh + 0.075
    ba = R["bamboo"]
    if full:
        prof_ = [(-0.055 * math.cos(math.pi * k / 4), -0.055 * math.sin(math.pi * k / 4)) for k in range(5)]
        ga, gb_ = V(x0 + 0.1, yg + 0.02, zg), V(x1 + 0.12, yg - 0.03, zg)
        for k in range(4):
            q0, q1 = prof_[k], prof_[k + 1]
            n0, n1 = V(0, q0[1], q0[0]), V(0, q1[1], q1[0])
            m.poly([ga + V(0, q0[1], q0[0]), gb_ + V(0, q0[1], q0[0]), gb_ + V(0, q1[1], q1[0]), ga + V(0, q1[1], q1[0])],
                   [ba.uv(0, 0.1 * k / 4), ba.uv(1.8, 0.1 * k / 4), ba.uv(1.8, 0.1 * (k + 1) / 4), ba.uv(0, 0.1 * (k + 1) / 4)], n0 + n1, [n0, n0, n1, n1])
        m.quad(R["trough"], ga + V(0, -0.02, -0.05), gb_ + V(0, -0.02, -0.05), gb_ + V(0, -0.02, 0.05), ga + V(0, -0.02, 0.05), UP, fit=True)
        for x in (-2.4, 0.0, 2.4):
            m.box(bm, (x - 0.015, yg - 0.07, zh - 0.02), (x + 0.015, yg + 0.02, zg + 0.07), "z", skip="-z")
    else:
        m.beam(ba, (x0 + 0.1, yg - 0.02, zg), (x1 + 0.12, yg - 0.05, zg), 0.1, 0.06, caps=(False, False))
    chain(m, R, (x1 + 0.08, yg - 0.05, zg), P0 + 0.52)
    tub(m, R, x1 + 0.08, zg, full)
    mark(m, "gutter")
    # Firewood under the pent roof beside the door; bamboo poles leaning in the corner at the back.
    firewood(m, R, (hx - 0.84, 0, hz + 0.06), (hx - 0.06, 0, hz + 0.06), (0, 0, 1), 0.42, 0.98)
    if full:
        for k, (dz, ln) in enumerate(((0.0, 3.3), (0.16, 3.6), (0.3, 3.1))):
            z = -hz + 0.5 + dz
            m.cyl(ba, (hx + 0.55 + 0.05 * k, P0, z), (hx + 0.09, P0 + ln * 0.75, z - 0.1 * k), 0.028, 0.02, 6, ref=(0, 0, 1))
        # A ladder kept along the side wall on two pegs.
        lx, la, lb = hx + 0.13, -0.95, 2.05
        for y in (P0 + 0.52, P0 + 0.88):
            m.beam(R["deck"], (lx, y, la), (lx, y, lb), 0.035, 0.06, end=bend)
        for k in range(10):
            z = la + 0.16 + k * 0.29
            m.beam(R["deck"], (lx, P0 + 0.52, z), (lx, P0 + 0.88, z), 0.03, 0.03, up=(1, 0, 0), caps=(False, False))
        for z in (la + 0.5, lb - 0.5):
            m.box(bm, (hx + 0.02, P0 + 0.44, z - 0.02), (hx + 0.2, P0 + 0.49, z + 0.02), "x", skip="-x")
    mark(m, "props")
    return m


def minka1_far(f):
    c = m1_dims()
    hx, hz, yw = c["hx"], c["hz"], c["yw"]
    f.box(f.group("stone", f.colour((-9, -1, -9), (9, P0 - 0.02, 9))), (-c["px"], -FOOT, c["pz0"]), (c["px"], P0, c["pz1"]), "-y")
    f.box(f.group("wall", f.colour((-hx - 0.1, 0.4, -hz - 0.1), (hx + 0.1, 2.4, hz + 0.1))), (-hx, P0, -hz), (hx, yw, hz), "-y+y")
    prof = m1_profile(c)
    ax, az, ye = hx + 0.8, hz + 0.8, yw - 0.33
    yt = prof[-1][2] + 0.45
    xr = c["xr"]
    th = f.group("thatch", f.colour(lo=(-9, yw + 0.3, -9), hi=(9, prof[-2][2], 9), ny=(0.2, 1)))
    cut = f.group("cut", f.colour(lo=(-9, ye - 0.1, -9), hi=(9, yw + 0.2, 9), ny=(-0.6, 0.3)))
    for sg in (1, -1):
        f.poly(th, [(-ax, yw + 0.1, sg * az), (ax, yw + 0.1, sg * az), (xr, yt, 0), (-xr, yt, 0)], (0, 1, sg))
        f.poly(th, [(sg * ax, yw + 0.1, az), (sg * ax, yw + 0.1, -az), (sg * xr, yt, 0)], (sg, 1, 0))
        f.poly(cut, [(-ax, ye, sg * az), (ax, ye, sg * az), (ax, yw + 0.1, sg * az), (-ax, yw + 0.1, sg * az)], (0, 0, sg))
        f.poly(cut, [(sg * ax, ye, -az), (sg * ax, ye, az), (sg * ax, yw + 0.1, az), (sg * ax, yw + 0.1, -az)], (sg, 0, 0))
    f.poly(cut, [(-ax, ye, -az), (ax, ye, -az), (ax, ye, az), (-ax, ye, az)], (0, -1, 0))
    hd, yh = c["hd"], c["yh"]
    f.poly(f.group("tiles", f.colour(lo=(-9, yh - hd * c["htn"], hz + 0.2), hi=(9, yh + 0.1, 9), ny=(0.5, 1))),
           [(-hx - 0.18, yh - hd * c["htn"], hz + hd), (hx + 0.18, yh - hd * c["htn"], hz + hd), (hx + 0.18, yh, hz), (-hx - 0.18, yh, hz)], (0, 1, 0.2))
    e0, e1, ed = -hx + c["en"][0], -hx + c["en"][1], c["en"][2]
    f.box(f.group("deck", f.colour((e0, c["yf"] - 0.2, hz + 0.05), (e1, c["yf"] + 0.05, hz + ed + 0.05), (-1, 1))), (e0, P0, hz), (e1, c["yf"], hz + ed), "-y-z")


# ----------------------------------------------------------------------------------------------
# The other plans (minka_2 on minka_0's atlas, minka_3 on minka_1's): a village is not one house over and over.
# No new paint: their walls are windows cut out of the two houses' elevations (cut at the posts, half a ken apart).
# ----------------------------------------------------------------------------------------------
def crop_wall(m, R, reg, o, ud, nd, W, H, feats, full, win=None, extra=(), top=None, poly=None, plain=False):
    """A wall that is the part (ua, ub, va, vb) of an elevation W x H with `feats`: o is where the part's lower
    left corner stands. Of the openings it has those wholly inside it, and `extra` (a door of one leaf where
    the elevation has two). top(u): the height of a wall under a sloping roof; poly: its outline, where that is
    not a rectangle; plain: no posts or beams standing proud (a gable, high up)."""
    ua, ub, va, vb = win or (0.0, W, 0.0, H)
    ud, e = unit(V(*ud)), 1e-6
    w = Wall(m, reg, V(*o) - ud * ua - UP * va, ud, nd)
    fs = [f for f in feats if f[1] >= ua - e and f[3] <= ub + e and f[2] >= (va - e if va > 0 else 0) and f[4] <= vb + e] + list(extra)
    tp = top or (lambda u: vb)
    cuts = [f[1:] for f in fs if f[0] != "tobu"] if full else []
    w.fill(poly or [(ua, va), (ub, va), (ub, tp(ub)), (ua, tp(ua))], cuts)
    bm = R["beam"]
    for kind, u0, v0, u1, v1 in fs:
        if kind == "tobu":
            w.ebox(u0 - 0.045, v0, u1, v1, 0.17 if full else 0.12, sides="lrtb" if full else "rt")
        if not full:
            continue
        if kind in ("glass", "door", "plank"):
            sliding(w, bm, u0, v0, u1, v1, max(1, int(round((u1 - u0) / 0.86))), panel={"glass": 0.42, "door": 0.56}.get(kind))
            if kind == "glass":
                w.ebox(u0 - 0.04, VSILL - 0.02, u1 + 0.04, v0, 0.085, sides="lrtb")
                w.ebox(u0 - 0.04, VK0, u1 + 0.04, VK1, 0.075, sides="lrtb")
        elif kind == "gwin":
            sliding(w, bm, u0, v0, u1, v1, max(1, int(round((u1 - u0) / 0.85))), 0.07, panel=0.04)
            w.ebox(u0 - 0.05, v0 - 0.05, u1 + 0.05, v0, 0.07, sides="lrtb")
            w.ebox(u0 - 0.05, v1, u1 + 0.05, v1 + 0.05, 0.045, sides="lrtb")
        elif kind == "win":
            w.opening(u0, v0, u1, v1, 0.06, bm)
            for a, b, c, d in ((u0 - 0.05, v0 - 0.05, u1 + 0.05, v0), (u0 - 0.05, v1, u1 + 0.05, v1 + 0.05), (u0 - 0.05, v0, u0, v1), (u1, v0, u1 + 0.05, v1)):
                w.ebox(a, b, c, d, 0.11, sides="lrtb")
            m.quad(R["lattice"], w.P(u0, v0, 0.085), w.P(u1, v0, 0.085), w.P(u1, v1, 0.085), w.P(u0, v1, 0.085), nd, fit=True)
    if not full or plain:
        return w
    lay = wall_layout(W, H, feats)
    clip = lambda sp: [(max(a, ua), min(b, ub)) for a, b in sp if min(b, ub) - max(a, ua) > 0.02]  # noqa: E731
    beam = top is None and vb >= H - e  # the wall plate is the elevation's own
    if va < VSILL:
        for a, b in clip(lay["sill"]):
            w.ebox(a - (0.055 if a <= ua + e else 0), VSTONE, b + (0.055 if b >= ub - e else 0), VSILL, 0.055, sides="tb" + ("l" if a > ua + e else "") + ("r" if b < ub - e else ""))
        for a, b in clip(lay["wain"]):
            w.ebox(a, VSILL, b, VRAIL, 0.022, sides="t")
    if va < VK0 and top is None and vb >= VK1:
        w.ebox(ua - 0.03, VK0, ub + 0.03, VK1, 0.03, sides="tb")
    for a, b in lay["posts"]:
        if a < ua - e or b > ub + e:
            continue
        v1 = H - 0.2 if beam else min(vb, tp(a), tp(b))
        w.ebox(a - (0.04 if a <= ua + e else 0), max(VSILL, va), b + (0.04 if b >= ub - e else 0), v1, 0.04, sides="lr" if beam else "lrt")
        if va < VSTONE:
            lo, hi = w.P((a + b) / 2 - 0.16, -0.04, -0.06), w.P((a + b) / 2 + 0.16, VSTONE, 0.13)
            m.box(R["stone"], np.minimum(lo, hi), np.maximum(lo, hi), None, end=R["stone"], skip="-y")
    if beam:
        w.ebox(ua - 0.055, H - 0.2, ub + 0.055, H, 0.055, sides="b")
    return w


def corner_post(m, R, x, z, sx, sz, y0, y1):
    """A post at a wall's corner (x, z), where the elevation was not cut at one: sx, sz the ways out of the house."""
    lo, hi = V(x - sx * 0.13, y0, z - sz * 0.13), V(x + sx * 0.05, y1, z + sz * 0.05)
    m.box(R["beam"], np.minimum(lo, hi), np.maximum(lo, hi), "y", skip="-y+y" + ("-x" if sx > 0 else "+x") + ("-z" if sz > 0 else "+z"))


def lean_to(m, R, x0, x1, zw, hd, htn, yh, full, posts=(), raft=None):
    """A pent roof of tiles against the wall z = zw, from x0 to x1 and hd deep; yh: its bed at the wall. posts: where
    the posts stand under a beam along its eave; raft: where its rafters start showing (a wall or the house's)."""
    bm, bend, sf = R["beam"], R["bend"], R["soffit"]
    hp = math.atan(htn)
    zh, yhe = zw + hd, yh - hd * htn
    kawara_slope(m, R, (0, yhe, zh), (1, 0, 0), (0, math.sin(hp), -math.cos(hp)), hd / math.cos(hp), lambda s: x0, lambda s: x1, full, 1 if full else 4)
    noki_run(m, R, (x0, yhe, zh), (x1, yhe, zh), (0, 0, 1))
    ridge_run(m, R, (x0, yh, zw + 0.10), (x1, yh, zw + 0.10), 0.2, 0.05, 0.07, 0.04, full=full)
    band(m, sf, (x0, yhe - 0.02, zh), (x1, yhe - 0.02, zh), (x0, yh - 0.02, zw), (x1, yh - 0.02, zw), (0, -1, -0.1))
    band(m, bm, (x0, yhe - (0.02 if full else 0.09), zh), (x1, yhe - (0.02 if full else 0.09), zh), (x0, yhe + 0.035, zh), (x1, yhe + 0.035, zh), (0, 0, 1))
    te = R["tedge"]
    for x, sg in ((x0, -1), (x1, 1)):
        m.poly([(x, yhe - 0.07, zh), (x, yhe + 0.04, zh), (x, yh + 0.04, zw), (x, yh - 0.07, zw)], [te.uv(0, 0), te.uv(0.05, 0.04), te.uv(0.5, 0.04), te.uv(0.5, 0)], (sg, 0, 0))
    if posts:
        zp = zh - 0.22
        ypb = yh - 0.02 - (zp - zw) * htn - 0.07  # the beam's top: the rafters' underside there
        m.beam(bm, (x0 + 0.02, ypb - 0.07, zp), (x1 - 0.02, ypb - 0.07, zp), 0.11, 0.14, end=bend)
        for x in posts:
            m.box(bm, (x - 0.055, P0 + 0.1, zp - 0.055), (x + 0.055, ypb - 0.14, zp + 0.055), "y", skip="-y+y")
            rock(m, R["stone"], x, P0 - 0.02, zp, 0.17, 0.16, 0.13, 6 if full else 4, seed=int(x * 10) + 50)
    if full and raft is not None:
        rafters(m, R, (x0, 0, raft), (x1, 0, raft), (0, 0, 1), zh - raft, htn, yh - 0.02 - (raft - zw) * htn, 0.30, hips=(False, False), start=0.05)
    return zh, yhe


def graft(m, sub, pos, turn):
    """Take another mesh's triangles, moved by pos(p) and their normals turned by turn(n)."""
    base = len(m.verts)
    m.verts += [tuple(float(v) for v in pos(np.array(p))) for p in sub.verts]
    for t, uv, n in zip(sub.tris, sub.uvs, sub.nrm):
        m.tris.append(tuple(i + base for i in t))
        m.uvs.append(uv)
        m.nrm.append([tuple(float(v) for v in turn(np.array(q))) for q in n])


# ----------------------------------------------------------------------------------------------
# minka_2 (minka_0's atlas): the two-storey farmhouse of the silk years (Meiji and after): shorter along the road
# and a storey higher, the upper floor low under the same irimoya roof, its small windows over a tiled pent roof
# (hisashi) that runs along the front on posts above the veranda.
# ----------------------------------------------------------------------------------------------
M2 = dict(hx=3.21, H=2.9 + 1.72, px=4.21, pz1=4.4, hd=1.25, htn=0.28, yh=P0 + 2.74)
M2_W, M2_H, M2_UP = 2 * M0["hx"], M0["H"], VRAIL  # the elevations'; an upper wall is an elevation from its wainscot's rail up
M2_DOOR = ("door", 5.46, 0.06, 6.30, VK0)  # one leaf of the lattice door's two


def m2_dims():
    return m0_dims(**M2)


def minka2_build(R, mid=False):
    c = m2_dims()
    m = Mesh(45)
    full = not mid
    hx, hz, H0, xe, ze, ye = c["hx"], c["hz"], M2_H, c["xe"], c["ze"], c["ye"]
    bm = R["beam"]
    platform(m, R, -c["px"], c["px"], c["pz0"], c["pz1"], hx, hz, full)
    mark(m, "platform")
    cut = M2_W - 2 * hx  # what the house is shorter by
    y1 = P0 + H0
    # The ground floor: the front as far as the door's first leaf; the back and the upper walls from the back's elevation.
    crop_wall(m, R, R["front"], (-hx, P0, hz), (1, 0, 0), (0, 0, 1), M2_W, H0, M0_FEATS["front"], full, (0, 2 * hx, 0, H0), extra=[M2_DOOR])
    crop_wall(m, R, R["back"], (hx, P0, -hz), (-1, 0, 0), (0, 0, -1), M2_W, H0, M0_FEATS["back"], full, (cut, M2_W, 0, H0))
    crop_wall(m, R, R["back"], (-hx, y1, hz), (1, 0, 0), (0, 0, 1), M2_W, H0, M0_FEATS["back"], full, (cut, M2_W, M2_UP, H0))
    crop_wall(m, R, R["back"], (hx, y1, -hz), (-1, 0, 0), (0, 0, -1), M2_W, H0, M0_FEATS["back"], full, (cut, M2_W, M2_UP, H0))
    for o, ud, nd in (((hx, 0, hz), (0, 0, -1), (1, 0, 0)), ((-hx, 0, -hz), (0, 0, 1), (-1, 0, 0))):
        build_wall(m, R, R["side"], (o[0], P0, o[2]), ud, nd, 2 * hz, H0, M0_FEATS["side"], full)
        crop_wall(m, R, R["side"], (o[0], y1, o[2]), ud, nd, 2 * hz, H0, M0_FEATS["side"], full, (0, 2 * hz, M2_UP, H0))
    corner_post(m, R, hx, hz, 1, 1, P0 + VSTONE, y1 - 0.2)
    corner_post(m, R, hx, -hz, 1, -1, P0 + VSTONE, y1 - 0.2)
    corner_post(m, R, -hx, hz, -1, 1, y1, y1 + H0 - M2_UP - 0.2)
    corner_post(m, R, hx, -hz, 1, -1, y1, y1 + H0 - M2_UP - 0.2)
    mark(m, "walls")
    e0, e1, ed = -hx + c["en"][0], -hx + c["en"][1], c["en"][2]
    engawa(m, R, e0, e1, hz, ed, c["yf"], full, [e0 + 0.08, e0 + 1.7, e0 + 3.3, e1 - 0.08] if full else [e0 + 0.08, e1 - 0.08])
    rock(m, R["stone"], -hx + 2.7, P0 - 0.02, hz + ed + 0.32, 0.62, 0.25, 0.24, 8 if full else 5, seed=5)
    dx0, dx1 = -hx + M2_DOOR[1], -hx + M2_DOOR[3]
    m.box(R["stone"], (dx0 - 0.15, P0 - 0.05, hz - 0.08), (dx1 + 0.15, P0 + 0.06, hz + 0.62), None, end=R["stone"], skip="-y-z")
    mark(m, "veranda")
    lean_to(m, R, -hx - 0.18, hx + 0.18, hz, c["hd"], c["htn"], c["yh"], full, posts=(-3.12, -1.4, 0.35, 2.0, 3.12), raft=hz)
    mark(m, "pent roof")
    m0_roof(m, R, c, full)
    # Firewood under the pent roof by the door's far side, a bench; poles on the back wall's pegs.
    firewood(m, R, (hx + 0.06, 0, -0.6), (hx + 0.06, 0, -2.3), (1, 0, 0), 0.42, 1.02)
    if full:
        for k, y in enumerate((0.80, 0.92)):
            m.cyl(R["bamboo"], (-2.9 + 0.1 * k, P0 + y, -hz - 0.14 - 0.02 * k), (0.3 + 0.15 * k, P0 + y + 0.02, -hz - 0.14 - 0.02 * k), 0.024, 0.02, 6, ref=(0, 1, 0))
        for x in (-2.5, -0.2):
            m.box(bm, (x - 0.02, P0 + 0.68, -hz - 0.24), (x + 0.02, P0 + 0.76, -hz - 0.03), "z", skip="+z")
        bench(m, R, -hx - 0.95, -hx - 0.15, hz - 1.6, hz - 1.32)
        broom(m, R, (hx + 0.42, P0, 1.85), (hx + 0.07, P0 + 1.45, 1.92))
    mark(m, "props")
    return m


def minka2_far(f):
    c = m2_dims()
    hx, hz, xe, ze, ye, yr, xv = c["hx"], c["hz"], c["xe"], c["ze"], c["ye"], c["yr"], c["xv"]
    f.box(f.group("stone", f.colour((-9, -1, -9), (9, P0 - 0.02, 9))), (-c["px"], -FOOT, c["pz0"]), (c["px"], P0, c["pz1"]), "-y")
    f.box(f.group("wall", f.colour((-hx - 0.1, 0.4, -hz - 0.1), (hx + 0.1, 4.4, hz + 0.1))), (-hx, P0, -hz), (hx, c["yt"], hz), "-y+y")
    tl = f.group("tiles", f.colour(lo=(-9, ye, -9), ny=(0.5, 1)))
    ev = f.group("eaves", f.colour(lo=(-9, ye - 0.3, -9), hi=(9, c["yt"] + 0.1, 9), ny=(-1, -0.5)))
    yt_ = yr + 0.2
    for sg in (1, -1):
        f.poly(tl, [(-xe, ye, sg * ze), (xe, ye, sg * ze), (xv, yt_, 0), (-xv, yt_, 0)], (0, 1, sg))
        f.poly(tl, [(sg * xe, ye, ze), (sg * xe, ye, -ze), (sg * xv, yt_, 0)], (sg, 1, 0))
    f.poly(ev, [(-xe, ye - 0.05, -ze), (xe, ye - 0.05, -ze), (xe, ye - 0.05, ze), (-xe, ye - 0.05, ze)], (0, -1, 0))
    hd, yh, yhe = c["hd"], c["yh"], c["yh"] - c["hd"] * c["htn"]
    f.poly(tl, [(-hx - 0.18, yhe, hz + hd), (hx + 0.18, yhe, hz + hd), (hx + 0.18, yh, hz), (-hx - 0.18, yh, hz)], (0, 1, 0.2))
    e0, e1, ed = -hx + c["en"][0], -hx + c["en"][1], c["en"][2]
    f.box(f.group("deck", f.colour((e0, c["yf"] - 0.2, hz + 0.05), (e1, c["yf"] + 0.05, hz + ed + 0.05), (-1, 1))), (e0, P0, hz), (e1, c["yf"], hz + ed), "-y-z")


# ----------------------------------------------------------------------------------------------
# minka_3 (minka_1's atlas): a steep thatched gable, as the mountain villages build (a gassho roof, in small): the
# living rooms under it, the timber frame of its two gables showing to the top with a window to the loft where the
# silkworms were kept; the thatch's cut edge all the way up each verge, a tiled saddle on the ridge. The earth-floored
# kitchen with the door stands apart at one end, set back, under a tiled lean-to (geya) against the gable.
# ----------------------------------------------------------------------------------------------
M3 = dict(hx=3.6, hz=2.25, H=2.85, x1=0.96, px=4.55, pz0=-3.2, pz1=4.2, en=(0.0, 4.5, 0.9), yf=P0 + 0.42, tn=1.25, ov=0.4, thick=0.5,
          wz=1.8, wover=0.4, wtn=0.19, wyh=P0 + 2.77)
M3_W = 2 * M1["hx"]
M3_GAB = (1.74, 5.46, VRAIL, M1["H"])  # the back's elevation about its window: a gable's lower part


def m3_dims():
    c = dict(M3)
    c["yw"] = P0 + c["H"]
    c["x0"] = -c["hx"]
    c["xc"] = (c["x0"] + c["x1"]) / 2
    c["xa"], c["xb"] = c["x0"] - c["ov"], c["x1"] + c["ov"]
    c["ytop"] = c["yw"] + 0.10 + (c["hz"] + 0.64 - 0.24) * c["tn"]  # the thatch at the ridge
    c["ya"] = c["ytop"] - c["thick"] - c["yw"]  # a gable's height: the thatch's underside at the ridge
    return c


def m3_profile(c, n):
    """The thatch from the top of its cut edge at the eave to the ridge: [(z, y)]."""
    hz, yw = c["hz"], c["yw"]
    z0, y0, zt = hz + 0.64, yw + 0.10, 0.24
    prof = [(hz + 0.70, yw + 0.10)]
    for i in range(n + 1):
        f = i / n
        prof.append((lerp(z0, zt, f ** 0.9), y0 + (c["ytop"] - y0) * f + 0.16 * math.sin(math.pi * f) + 0.10 * (1 - f) ** 6))
    return prof


def m3_thatch(m, R, c, full):
    th, cut, und = R["thatch"], R["cut"], R["under"]
    hz, yw, xa, xb, xc, ytop = c["hz"], c["yw"], c["xa"], c["xb"], c["xc"], c["ytop"]
    n = M1_RINGS if full else 3
    prof = m3_profile(c, n)
    nr = len(prof)
    xs = [lerp(xa, xb, j / 6) for j in range(7)] if full else [xa, xc, xb]
    vs = [0.0]
    for a, b in zip(prof, prof[1:]):
        vs.append(vs[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    assert vs[-1] <= th.hm and max(abs(x - xc) for x in xs) <= th.wm
    fold = lambda d, wm: d if d <= wm else 2 * wm - d  # noqa: E731
    xk = sorted({xa, xb, xc, xc - und.wm, xc + und.wm})
    for sg in (1, -1):
        def T(i, j):
            wob = 0.03 * (math.sin(2.3 * xs[j] + 1.1 * i + sg) + math.sin(5.1 * xs[j] + 2.7 * i)) / 2 if full and i > 0 else 0.0
            return V(xs[j], prof[i][1] + wob, sg * prof[i][0])

        def N(i):
            a, b = prof[max(i - 1, 0)], prof[min(i + 1, nr - 1)]
            return unit(V(0, a[0] - b[0], sg * (b[1] - a[1])))
        for i in range(nr - 1):
            for j in range(len(xs) - 1):
                m.poly([T(i, j), T(i, j + 1), T(i + 1, j + 1), T(i + 1, j)],
                       [th.uv(abs(xs[j] - xc), vs[i]), th.uv(abs(xs[j + 1] - xc), vs[i]), th.uv(abs(xs[j + 1] - xc), vs[i + 1]), th.uv(abs(xs[j] - xc), vs[i + 1])],
                       N(i) + N(i + 1), [N(i), N(i), N(i + 1), N(i + 1)])
        # under the eave, and its cut edge
        for a, b in zip(xk, xk[1:]):
            ua, ub = fold(abs(a - xc), und.wm), fold(abs(b - xc), und.wm)
            m.poly([(a, yw, sg * hz), (b, yw, sg * hz), (b, yw - 0.33, sg * (hz + 0.8)), (a, yw - 0.33, sg * (hz + 0.8))], [und.uv(ua, 0), und.uv(ub, 0), und.uv(ub, 0.86), und.uv(ua, 0.86)], (0, -1, 0))
            m.poly([(a, yw - 0.33, sg * (hz + 0.8)), (b, yw - 0.33, sg * (hz + 0.8)), (b, yw + 0.10, sg * (hz + 0.7)), (a, yw + 0.10, sg * (hz + 0.7))], [cut.uv(ua, 0), cut.uv(ub, 0), cut.uv(ub, 0.45), cut.uv(ua, 0.45)], (0, 0, sg))
        # the verges: the thatch's cut edge from the eave to the ridge, the reed under it out from the gable
        U = [V(0, yw, sg * hz)] + [V(0, lerp(yw, ytop - c["thick"], k / n), sg * lerp(hz, 0.0, k / n)) for k in range(n + 1)]  # (under each ring of the thatch)
        tri = lambda t: cut.wm * (1 - abs(1 - 2 * t)) if full else cut.wm * t  # noqa: E731
        for x, j, sx in ((xa, 0, -1), (xb, len(xs) - 1, 1)):
            X = V(x, 0, 0)
            m.poly([V(x, yw - 0.33, sg * (hz + 0.8)), T(0, j), T(1, j), X + U[1]], [cut.uv(0, 0.03), cut.uv(0, 0.45), cut.uv(tri(vs[1] / vs[-1]), 0.45), cut.uv(0.6, 0.03)], (sx, 0, 0))
            for i in range(1, nr - 1):
                ua, ub = tri(vs[i] / vs[-1]), tri(vs[i + 1] / vs[-1])
                m.poly([X + U[i], T(i, j), T(i + 1, j), X + U[i + 1]], [cut.uv(ua, 0.03), cut.uv(ua, 0.45), cut.uv(ub, 0.45), cut.uv(ub, 0.03)], (sx, 0, 0))
            if sg > 0:
                m.poly([T(nr - 1, j), V(x, prof[-1][1], -prof[-1][0]), X + U[-1]], [cut.uv(0.2, 0.45), cut.uv(0.2 + 2 * prof[-1][0], 0.45), cut.uv(0.2 + prof[-1][0], 0.03)], (sx, 0, 0))
            xw = c["x0"] if sx < 0 else c["x1"]
            ln = np.linalg.norm(U[-1] - U[1])
            for k in range(2):
                p, q = lerp(U[1], U[-1], k / 2), lerp(U[1], U[-1], (k + 1) / 2)
                ua, ub = (0.0, ln / 2) if k == 0 else (ln / 2, 0.0)
                m.poly([V(xw, 0, 0) + p, X + p, X + q, V(xw, 0, 0) + q], [und.uv(ua, 0.02), und.uv(ua, 0.02 + c["ov"]), und.uv(ub, 0.02 + c["ov"]), und.uv(ub, 0.02)], (0, -1, -sg * 0.5))
        if sg > 0:  # along the top, under the saddle
            for j in range(len(xs) - 1):
                m.poly([T(nr - 1, j), T(nr - 1, j + 1), V(xs[j + 1], prof[-1][1], -prof[-1][0]), V(xs[j], prof[-1][1], -prof[-1][0])],
                       [th.uv(abs(xs[j] - xc), 4.0), th.uv(abs(xs[j + 1] - xc), 4.0), th.uv(abs(xs[j + 1] - xc), 4.4), th.uv(abs(xs[j] - xc), 4.4)], UP)
    mark(m, "thatch")
    # The ridge: a saddle of tiles bedded on the thatch, a stacked ridge along it, onigawara at its ends.
    P = m3_profile(c, M1_RINGS)
    pa, pb = P[-3], P[-1]
    stn = (pb[1] - pa[1]) / (pa[0] - pb[0])
    spitch = math.atan(stn)
    zs = pa[0] + 0.05
    ybs = pa[1] + 0.07 - 0.05 * stn
    yrs = ybs + zs * stn
    Lr = (xb - xa) / 2 + 0.06
    for sg in (1, -1):
        kawara_slope(m, R, (xc, ybs, sg * zs), (sg, 0, 0), (0, math.sin(spitch), -sg * math.cos(spitch)), zs / math.cos(spitch), lambda s: -Lr, lambda s: Lr, full, 1 if full else 4)
        noki_run(m, R, (xc - sg * Lr, ybs, sg * zs), (xc + sg * Lr, ybs, sg * zs), (0, 0, sg), 0.05, 0.06)
        band(m, R["tedge"], (xc - sg * Lr, ybs - 0.05, sg * zs), (xc + sg * Lr, ybs - 0.05, sg * zs), (xc - sg * Lr, ybs - 0.05, sg * (zs - 0.12)), (xc + sg * Lr, ybs - 0.05, sg * (zs - 0.12)), (0, -1, 0))
        m.poly([(xc + sg * Lr, ybs - 0.05, zs), (xc + sg * Lr, ybs - 0.05, -zs), (xc + sg * Lr, yrs + 0.03, 0)], [R["mune"].uv(0.1, 0.07), R["mune"].uv(1.7, 0.07), R["mune"].uv(0.9, 0.28)], (sg, 0, 0))
        oni(m, R, (xc + sg * (Lr + 0.03), yrs + 0.03, 0), (sg, 0, 0), 0.52, 0.0)
    ridge_run(m, R, (xc - Lr - 0.03, yrs + 0.03, 0), (xc + Lr + 0.03, yrs + 0.03, 0), 0.30, 0.16, 0.085, 0.08, full=full)
    mark(m, "ridge")


def m3_gable(m, R, c, x, sx, full):
    """A gable of the thatched roof at x, looking along sx: the frame and the loft's window from the back's
    elevation, plaster beside that, and the same frame again (without a window) in the peak."""
    bk, hz, yw, ya = R["back"], c["hz"], c["yw"], c["ya"]
    ua, ub, va, vb = M3_GAB
    uc, hw = (ua + ub) / 2, (ub - ua) / 2
    G = lambda d: ya * (1 - d / hz)  # noqa: E731  (the gable's height d from its middle)
    d1 = hz * (1 - (vb - va) / ya)
    poly = [(ua, va), (ub, va), (ub, va + G(hw)), (uc + d1, vb), (uc - d1, vb), (ua, va + G(hw))]
    crop_wall(m, R, bk, (x, yw, sx * hw), (0, 0, -sx), (sx, 0, 0), M3_W, M1["H"], M1_FEATS["back"], full, M3_GAB, poly=poly, plain=True)
    for sg in (1, -1):  # plaster out to the corners (a bay of the same elevation)
        m.poly([(x, yw, sg * hw), (x, yw, sg * hz), (x, yw + G(hw), sg * hw)], [bk.uv(1.92, va), bk.uv(1.92 + hz - hw, va), bk.uv(1.92, va + G(hw))], (sx, 0, 0))
    k = 1.76 / (2 * d1) if 2 * d1 > 1.76 else 1.0  # the peak: the bays about the post at 1.8 m, drawn in a little
    m.poly([(x, yw + vb - va, d1), (x, yw + vb - va, -d1), (x, yw + ya, 0)], [bk.uv(1.8 - d1 * k, va), bk.uv(1.8 + d1 * k, va), bk.uv(1.8, va + G(0) - (vb - va))], (sx, 0, 0))
    if full:  # the tie beam between the two, its ends showing
        m.box(R["beam"], (x - 0.02 if sx > 0 else x - 0.05, yw + vb - va - 0.2, -d1 - 0.12), (x + 0.05 if sx > 0 else x + 0.02, yw + vb - va, d1 + 0.12), "z", end=R["bend"], skip="-x" if sx > 0 else "+x")


def minka3_build(R, mid=False):
    c = m3_dims()
    m = Mesh(47)
    full = not mid
    hx, hz, H, yw, x0, x1 = c["hx"], c["hz"], c["H"], c["yw"], c["x0"], c["x1"]
    bm = R["beam"]
    platform(m, R, -c["px"], c["px"], c["pz0"], c["pz1"], hx, hz, full)
    for sg in (1, -1):  # the ground where the kitchen stands back from the house's line
        band(m, R["earth"], (x1, P0, sg * (hz - 0.12)), (hx - 0.12, P0, sg * (hz - 0.12)), (x1, P0, sg * (c["wz"] - 0.12)), (hx - 0.12, P0, sg * (c["wz"] - 0.12)), UP)
    mark(m, "platform")
    # The house under the thatch: the front's glass doors, the back from its window on, the end wall; of the wall
    # towards the kitchen only what shows beside it.
    F = M1_FEATS
    crop_wall(m, R, R["front"], (x0, P0, hz), (1, 0, 0), (0, 0, 1), M3_W, H, F["front"], full, (0, x1 - x0, 0, H))
    crop_wall(m, R, R["back"], (x1, P0, -hz), (-1, 0, 0), (0, 0, -1), M3_W, H, F["back"], full, (hx - x1, M3_W, 0, H))
    build_wall(m, R, R["side"], (x0, P0, -hz), (0, 0, 1), (-1, 0, 0), 2 * hz, H, F["side"], full)
    wz = c["wz"]
    crop_wall(m, R, R["side"], (x1, P0, hz), (0, 0, -1), (1, 0, 0), 2 * hz, H, F["side"], full, (0, hz - wz, 0, H))
    crop_wall(m, R, R["side"], (x1, P0, -wz), (0, 0, -1), (1, 0, 0), 2 * hz, H, F["side"], full, (hz + wz, 2 * hz, 0, H))
    m3_gable(m, R, c, x0, -1, full)
    m3_gable(m, R, c, x1, 1, full)
    mark(m, "walls")
    # The kitchen: built as if it stood before a wall (z out from the gable), then turned to the house's end.
    k = Mesh(48)
    wl, htn, yhl = hx - x1, c["wtn"], c["wyh"] - 0.02 - P0  # its length; its walls stop under the lean-to's boards
    vt = yhl - wl * htn
    crop_wall(k, R, R["side"], (-wz, P0, wl), (1, 0, 0), (0, 0, 1), 2 * hz, H, F["side"], full, (hz - wz, hz + wz, 0, vt))
    crop_wall(k, R, R["front"], (-wz, P0, 0), (0, 0, 1), (-1, 0, 0), M3_W, H, F["front"], full, (M3_W - wl, M3_W, 0, H), top=lambda u: yhl - (u - (M3_W - wl)) * htn)
    crop_wall(k, R, R["back"], (wz, P0, wl), (0, 0, -1), (1, 0, 0), M3_W, H, F["back"], full, (0, wl, 0, H), top=lambda u: yhl - (wl - u) * htn)
    corner_post(k, R, -wz, wl, -1, 1, P0 + VSTONE, P0 + vt)
    corner_post(k, R, wz, wl, 1, 1, P0 + VSTONE, P0 + vt)
    lean_to(k, R, -wz - 0.18, wz + 0.18, 0.0, wl + c["wover"], htn, c["wyh"], full, raft=wl)
    dz0, dz1 = 0.0, 1.68  # the door's slab
    k.box(R["stone"], (-wz - 0.6, P0 - 0.05, dz0 - 0.02), (-wz + 0.08, P0 + 0.06, dz1 + 0.15), None, end=R["stone"], skip="-y+x")
    graft(m, k, lambda p: V(x1 + p[2], p[1], -p[0]), lambda q: V(q[2], q[1], -q[0]))
    mark(m, "kitchen")
    e0, e1, ed = x0 + c["en"][0], x0 + c["en"][1], c["en"][2]
    engawa(m, R, e0, e1, hz, ed, c["yf"], full, [e0 + 0.08, e0 + 1.55, e0 + 3.0, e1 - 0.08] if full else [e0 + 0.08, e1 - 0.08])
    rock(m, R["stone"], x0 + 2.7, P0 - 0.02, hz + ed + 0.36, 0.60, 0.26, 0.24, 8 if full else 5, seed=9)
    mark(m, "veranda")
    m3_thatch(m, R, c, full)
    # Firewood against the end wall under the verge, a tub at the kitchen's corner, bamboo poles leaning at the back.
    firewood(m, R, (x0 - 0.06, 0, -2.0), (x0 - 0.06, 0, -0.75), (-1, 0, 0), 0.42, 0.98)
    tub(m, R, hx + 0.1, wz + 0.45, full)
    if full:
        ba = R["bamboo"]
        for i, (dz, ln) in enumerate(((0.0, 3.3), (0.16, 3.6), (0.3, 3.1))):
            x = x1 + 0.45 + dz
            m.cyl(ba, (x, P0, -wz - 0.55 - 0.05 * i), (x - 0.08 * i, P0 + (ln - 0.4) * 0.75, -wz - 0.09), 0.028, 0.02, 6, ref=(1, 0, 0))
        bench(m, R, hx - 0.92, hx - 0.12, wz + 0.06, wz + 0.34)
    mark(m, "props")
    return m


def minka3_far(f):
    c = m3_dims()
    hx, hz, yw, x0, x1, xa, xb, wz = c["hx"], c["hz"], c["yw"], c["x0"], c["x1"], c["xa"], c["xb"], c["wz"]
    f.box(f.group("stone", f.colour((-9, -1, -9), (9, P0 - 0.02, 9))), (-c["px"], -FOOT, c["pz0"]), (c["px"], P0, c["pz1"]), "-y")
    wall = f.group("wall", f.colour((x0 - 0.1, 0.4, -hz - 0.1), (x1 + 0.1, 2.4, hz + 0.1)))
    f.box(wall, (x0, P0, -hz), (x1, yw, hz), "-y+y")
    yt, ye = c["ytop"] + 0.4, yw - 0.33
    az = hz + 0.8
    th = f.group("thatch", f.colour(lo=(-9, yw + 0.3, -9), hi=(9, c["ytop"], 9), ny=(0.2, 1)))
    cut = f.group("cut", f.colour(lo=(-9, ye - 0.1, -9), hi=(9, yw + 0.2, 9), ny=(-0.6, 0.3)))
    for sg in (1, -1):
        f.poly(th, [(xa, yw + 0.1, sg * az), (xb, yw + 0.1, sg * az), (xb, yt, 0), (xa, yt, 0)], (0, 1, sg))
        f.poly(cut, [(xa, ye, sg * az), (xb, ye, sg * az), (xb, yw + 0.1, sg * az), (xa, yw + 0.1, sg * az)], (0, 0, sg))
    for x, sx in ((x0, -1), (x1, 1)):
        f.poly(wall, [(x, yw, -hz), (x, yw, hz), (x, yw + c["ya"], 0)], (sx, 0, 0))
    for x, sx in ((xa, -1), (xb, 1)):  # the verges' cut edge, down to the eaves
        f.poly(cut, [(x, ye, -az), (x, ye, az), (x, yt, 0)], (sx, 0, 0))
    f.poly(cut, [(xa, ye, -az), (xb, ye, -az), (xb, ye, az), (xa, ye, az)], (0, -1, 0))
    wl, yh = hx - x1, c["wyh"]
    xo = hx + c["wover"]
    f.box(wall, (x1, P0, -wz), (hx, yh - wl * c["wtn"], wz), "-y+y-x")
    f.poly(f.group("tiles", f.colour(lo=(x1 + 0.2, yh - 1.0, -9), hi=(9, yh + 0.1, 9), ny=(0.5, 1))),
           [(x1, yh, -wz - 0.18), (x1, yh, wz + 0.18), (xo, yh - (xo - x1) * c["wtn"], wz + 0.18), (xo, yh - (xo - x1) * c["wtn"], -wz - 0.18)], (0.2, 1, 0))
    e0, e1, ed = x0 + c["en"][0], x0 + c["en"][1], c["en"][2]
    f.box(f.group("deck", f.colour((e0, c["yf"] - 0.2, hz + 0.05), (e1, c["yf"] + 0.05, hz + ed + 0.05), (-1, 1))), (e0, P0, hz), (e1, c["yf"], hz + ed), "-y-z")


# ----------------------------------------------------------------------------------------------
HOUSES = {"minka_0": (minka0_paint, minka0_build, minka0_far), "minka_1": (minka1_paint, minka1_build, minka1_far),
          "minka_2": (minka0_paint, minka2_build, minka2_far), "minka_3": (minka1_paint, minka3_build, minka3_far)}
ATLAS = {"minka_2": "minka_0", "minka_3": "minka_1"}  # the plans that share another house's atlas
GROUND = (0.11, 0.17, 0.05)
CLOSE = {  # suffix, az, el, dist, target (Blender's: x, -z, y), lens
    "minka_0": [("_front", -90, 4, 13.0, (0, 0, 1.6), 50), ("_engawa", -75, 6, 6.5, (-1.2, -3.0, 1.2), 50), ("_door", -100, 5, 6.0, (2.2, -2.8, 1.3), 50),
                ("_eaves", -60, -8, 6.0, (4.0, -3.2, 2.6), 50), ("_under", -70, -22, 5.0, (3.6, -3.0, 2.6), 35), ("_roof", -50, 28, 13.0, (2.0, 0, 4.2), 50), ("_foot", -55, 8, 5.0, (4.3, -2.4, 0.5), 50),
                ("_back", 120, 8, 20.0, (0, 0, 2.2), 50), ("_side", -5, 6, 14.0, (0, 0, 2.2), 50)],
    "minka_1": [("_front", -90, 4, 13.0, (0, 0, 1.6), 50), ("_engawa", -75, 6, 6.5, (-1.0, -3.0, 1.2), 50), ("_door", -100, 5, 6.0, (2.0, -2.8, 1.3), 50),
                ("_eaves", -60, -6, 6.5, (3.8, -3.0, 2.5), 50), ("_under", -70, -22, 5.0, (3.2, -3.0, 2.3), 35), ("_roof", -50, 28, 14.0, (1.5, 0, 5.0), 50), ("_foot", -55, 8, 5.0, (3.6, -3.2, 0.6), 50),
                ("_back", 120, 8, 20.0, (0, 0, 2.5), 50), ("_side", -5, 6, 14.0, (0, 0, 2.5), 50)],
}


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "previews", "close", "check", "street")] or ["textures", "models", "previews", "check"]
    names = [a for a in args if a in HOUSES] or list(HOUSES)
    os.makedirs(TEX, exist_ok=True)
    os.makedirs(PREV, exist_ok=True)
    bb.GROUND["minka"] = GROUND
    for name in HOUSES:
        if name in ATLAS:
            bb.ATLAS[name] = ATLAS[name]
        bb.GROUND[name] = GROUND
        bb.BUILDINGS[name], bb.LIMIT[name], bb.FOOTING[name], bb.MIDS[name] = HOUSES[name][:2], LIMIT, FOOT, HOUSES[name][1]
    for name in names:
        paint, build, far = HOUSES[name]
        atlas = ATLAS.get(name, name)
        if "textures" not in steps and "models" not in steps:
            continue
        if name != atlas and "models" not in steps:
            continue
        atl = Atlas(atlas)
        paint(atl)
        regs = atl.pack()
        if "textures" in steps and name == atlas:
            atl.write()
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
            bb.render_one(name, dist=22.0)
    if "close" in steps:
        bb.PREV = os.environ.get("CLOSE_DIR", "/tmp/prev-japan")
        os.makedirs(bb.PREV, exist_ok=True)
        for name in names:
            for suffix, az, el, dist, target, lens in CLOSE.get(name, CLOSE["minka_0"]):
                if not os.environ.get("VIEWS") or suffix[1:] in os.environ["VIEWS"].split(","):
                    bb.render_one(name, suffix, az=az, el=el, dist=dist, target=target, lens=lens)
            if not os.environ.get("VIEWS") or "mid" in os.environ["VIEWS"].split(","):
                bb.render_one(name, "_midtwin", twin="_mid", dist=22.0)
        bb.PREV = PREV
    if "street" in steps:  # the four plans along a lane: /tmp/prev-variants/street-minka.png
        bb.render_street("minka", "/tmp/prev-variants")
    if "check" in steps and not bb.check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
