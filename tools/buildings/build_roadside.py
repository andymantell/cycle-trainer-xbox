# build_roadside.py - what stands along the road and is passed at arm's length, textured (these were the first game's
# flat-coloured models; the game sets them down by name, so each keeps its name, origin, facing and footprint):
#
#     barrier         a European crash barrier, one 4.1 m panel along X, joining end to end: a galvanised W-beam on each
#                     face of C-section posts, on spacers, a bolted splice, reflectors in the valley.
#     barrier_end     its ramped end: joins a panel at x = 0 and goes down into the ground by x = 4.
#     barrier_1, barrier_1_end   the American ones: weathering steel on square timber posts and blocks.
#     marker_1 .. 9   French kilometre stones, yellow-topped (a D road), the number and "km" on the face (+Z).
#     colsign         the sign at a col, on two galvanised posts, facing +Z.
#     delineator, milemarker, sign_fall   a US reflector post, mile 47, a falling-rocks diamond; facing +Z.
#     cattleguard     rails over a pit in a concrete frame, wings beside it. The road runs over it along Z.
#     fencepost       4 m of range fence along +X from x = 0: a juniper post, a T-post, four barbed wires, a stay.
#     stall_0, _1     market stalls, the front to +Z: fruit and vegetables; bread, cheese, jars and flowers.
#     fountain, well  a village fountain; a stone well with its pulley and bucket, and a trough.
#     camper          a coachbuilt motorhome, its cab to +X, the awning out over a table and chairs to +Z.
#     cairn, cross    piled fieldstone; a timber summit cross stayed with wire.
#     lookout         a timber viewing platform, its steps to +Z.
#     fishingboat_0, _1   a small crabber with a wheelhouse, an open clinker boat with an outboard: the bow to +X, afloat,
#                     the water at y = 0.
#     vent            a fumarole: sulphur-crusted rubble round a hole.
#     cordyline_0, _1   the cabbage palms (Cordyline australis) of a British seafront: grey forking trunks, each fork
#                     ending in a round head of sword leaves over a skirt of dead ones. 5.4 m and 4.2 m.
#
# One atlas, "roadside", every surface painted here (nothing from a photograph; the reference photographs were looked at
# for how these things look and weather, no more). No brands, no names but the col's. Every model has a "_far" twin on the
# same atlas; the stalls, the fountain, the well, the camper, the lookout, the boats and the cabbage palms have "_mid" twins too.
# Built with build_buildings.py's kit and the helpers of build_trailprops.py and build_farmprops.py, with the same
# conventions: Y up, metres, origin at the base centre on the ground; one mesh / one primitive per .glb with POSITION,
# NORMAL, TEXCOORD_0, material "plant:roadside", no images embedded; DirectX normal maps; baseColorFactor = the mean
# linear colour of the atlas. Thin things are two faces back to back. What stands in the ground runs on 0.3 m below y = 0
# (the barriers' ends 0.4 m; the boats have no foot).
#
# The atlas is packed from the list of regions: whenever a region is added or its size changed, build ALL the models again.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_roadside.py              # textures + models + check
#     python3 -I tools/buildings/build_roadside.py textures     # only the atlas
#     python3 -I tools/buildings/build_roadside.py models       # only the .glb files
#     python3 -I tools/buildings/build_roadside.py check        # verify the written files
#     python3 -I tools/buildings/build_roadside.py lineup [out.jpg]   # daylight views at eye height, labelled
#     python3 -I tools/buildings/build_roadside.py lineup sheet out.jpg   # the sheet again, from the views already drawn
#     python3 -I tools/buildings/build_roadside.py barrier ...  # any step, only for those models (or those views)
#
# Output (relative to the repo root):
#     game/assets/models/{the names above}.glb, _far.glb, and _mid.glb for those that have one
#     game/assets/plants/textures/roadside_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#
# Everything is procedural with fixed seeds, so the build is deterministic.
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
import build_buildings as bb  # noqa: E402
import build_farmprops as fp  # noqa: E402
from build_buildings import Atlas, Layer, Mesh, V, mix  # noqa: E402
from build_farmprops import card, catmull, drystone, galv, into, pole, rot_x, rot_y, rot_z, sheet, strokes  # noqa: E402
from build_plants import blur, rgb, smoothstep, unit  # noqa: E402
from build_trailprops import ONE, UP, bar, cap, checks, colonies, font, loft, poly_mask, read_glb, ref_post, softwood  # noqa: E402

TEX, MODEL_DIR, S = bp.TEX, bp.MODEL_DIR, bb.S
ATLAS = "roadside"
FOOT = 0.3
PI2 = 2 * math.pi

RUST, RUST_D = rgb(124, 70, 38), rgb(74, 44, 30)
ZINC = rgb(150, 153, 154)
DIRT, SOIL = rgb(104, 94, 78), rgb(62, 54, 42)
ALGAE, MOSS = rgb(82, 96, 52), rgb(74, 88, 36)
LICHEN, LICHEN_Y, LICHEN_W = rgb(160, 164, 144), rgb(186, 148, 54), rgb(200, 200, 188)


# ----------------------------------------------------------------------------------------------
# painting: the atlas is a list of regions, each with its painter, so the models can be built without painting it
# ----------------------------------------------------------------------------------------------
REGIONS = []  # (key, width m, height m, texels a metre, seed, painter(L))
K = 1.0  # every region's texels per metre are this times the figure given


def region(key, wm, hm, ppm, fn):
    REGIONS.append((key, wm, hm, ppm, 9100 + 17 * len(REGIONS), fn))


def atlas(painted=True):
    atl = Atlas(ATLAS)
    for key, wm, hm, ppm, seed, fn in REGIONS:
        L = Layer(wm, hm, ppm * K, seed)
        if painted:
            fn(L)
        atl.add(key, L)
    return atl


def ss(a, b, x):
    return smoothstep(a, b, x)


FONTFILE = [None]


def lettering(px, wght=600):
    """Inter, from Blender's own data files (a plain grotesque, near enough to the roads' alphabets)."""
    if FONTFILE[0] is None:
        import bpy
        FONTFILE[0] = os.path.join(bpy.utils.resource_path("LOCAL"), "datafiles", "fonts", "Inter.woff2")
        if not os.path.exists(FONTFILE[0]):
            FONTFILE[0] = os.path.join(os.path.dirname(bpy.__file__), "datafiles", "fonts", "Inter.woff2")
    f = ImageFont.truetype(FONTFILE[0], max(4, int(px)))
    try:
        f.set_variation_by_axes([14, wght])
    except Exception:
        pass
    return f


def words(L, s, cx, cy, h, xs=1.0, wght=600, f=6):
    """A mask of the words centred at (cx, cy), capitals h metres tall, their width scaled by xs."""
    ft = lettering(h * L.ppm * f / 0.727, wght)
    x0, y0, x1, y1 = ft.getbbox(s, anchor="ls")
    W = x1 - x0
    im = Image.new("L", (W + 8, int(h * L.ppm * f * 1.9)), 0)
    base = int(h * L.ppm * f * 1.4)
    ImageDraw.Draw(im).text((4 - x0, base), s, fill=255, font=ft, anchor="ls")
    im = im.resize((max(1, int(im.width * xs)), im.height), Image.LANCZOS)
    big = Image.new("L", (L.w * f, L.h * f), 0)
    big.paste(im, (int(cx * L.ppm * f - im.width / 2), int((L.hm - cy + h / 2) * L.ppm * f - base)))
    return np.asarray(big.resize((L.w, L.h), Image.BOX), np.float32) / 255.0


def drips(L, pts, c, k, length=0.12, width=0.006):
    """Runs going down from the points, wandering a little and fading out."""
    m = np.zeros_like(L.hgt)
    wob = 0.004 * L.noise(0.05, 0.08, 2.0)
    for x, y in pts:
        ln = length * L.rng.uniform(0.5, 1.3)
        m = np.maximum(m, ss(width, width * 0.2, np.abs(L.X + wob - x)) * ss(-0.004, 0.004, y - L.Y) * ss(ln, 0.0, y - L.Y))
    L.tint(m, c, k)


def edge(L, k=0.3, w=0.012):
    d = np.minimum(np.minimum(L.X, L.wm - L.X), np.minimum(L.Y, L.hm - L.Y))
    L.shade(ss(w, 0.0, d), k)


# --- the crash barrier: a W-beam's own section, from its foot: (height, how far it stands out)
WB = [(0.0, 0.012), (0.046, 0.074), (0.075, 0.083), (0.104, 0.074), (0.146, 0.003), (0.166, 0.003), (0.208, 0.074), (0.237, 0.083), (0.266, 0.074), (0.312, 0.012)]
WBI = [(0.002, 0.007), (0.075, 0.074), (0.156, -0.014), (0.237, 0.074), (0.310, 0.007)]  # its back, simpler, inside it
WV = [0.0]
for _a, _b in zip(WB, WB[1:]):
    WV.append(WV[-1] + math.hypot(_b[0] - _a[0], _b[1] - _a[1]))
BY0 = 0.42  # the beam's foot above the ground
BL, BSP = 2.05, 0.32  # half a panel's length; the splice's


def wb_field(L, vals):
    """A value given at each point of the W's section, spread over the region."""
    return np.interp(L.Y[:, 0], WV, vals)[:, None] * np.ones_like(L.hgt)


def beam_metal(L, kind):
    if kind == "zinc":
        galv(L, 0.06)
        L.col = mix(L.col, np.asarray(ZINC, np.float32), 0.62)
        L.tint(ss(-0.4, 1.6, L.noise(0.6, 0.05, 2.0)), rgb(112, 112, 108), 0.35)
        L.tint(ss(0.5, 1.8, L.noise(0.02, 0.2, 1.6)), rgb(104, 98, 86), 0.4)  # the rain's dirty runs
        L.tint(ss(0.9, 2.0, L.noise(0.12, 0.05, 1.8)), rgb(190, 192, 190), 0.35)  # white bloom
        rs = ss(1.7, 2.5, L.noise(0.07, 0.05, 1.6) + 0.4 * L.noise(0.015, beta=1.0))
        L.tint(rs, RUST, 0.7)
        L.rough = np.clip(L.rough + 0.12 + 0.3 * rs, 0, 1)
    else:
        big, mid, fine = L.noise(0.5, 0.2, 2.0), L.noise(0.05, beta=1.6), L.noise(0.008, beta=0.6)
        c = mix(rgb(66, 40, 30), rgb(122, 72, 44), np.clip(0.5 + 0.22 * big + 0.16 * mid + 0.06 * fine, 0, 1))
        L.put(ONE(L), c, 0.0004 * fine, 0.86, 1.0)
        L.tint(ss(0.4, 1.7, L.noise(0.02, 0.25, 1.6)), rgb(48, 32, 27), 0.5)
        L.tint(ss(0.9, 1.9, L.noise(0.06, beta=1.4)), rgb(158, 96, 52), 0.5)
    # what the section does to the weather: dust in the valley, the crests' tops rained clean, their undersides dark
    L.tint(wb_field(L, [0.6, 0.35, 0.1, 0.0, 0.7, 1.0, 0.35, 0.1, 0.0, 0.0]) * (0.6 + 0.4 * ss(-1, 1, L.noise(0.15, 0.03, 1.6))), DIRT if kind == "zinc" else rgb(96, 66, 46), 0.5)
    L.shade(wb_field(L, [0.9, 0.55, 0.0, 0.0, 0.35, 0.8, 0.5, 0.0, 0.0, 0.0]), 0.16, 0.45)
    # scrapes along the crests, where something has leant on it
    sc = strokes(L, 22 * L.wm, 0.0, 0.05, 0.08, 0.5, 0.004, 0.4) * wb_field(L, [0, 0.4, 1, 0.4, 0, 0, 0.4, 1, 0.4, 0])
    L.tint(sc, rgb(84, 82, 80) if kind == "zinc" else rgb(56, 38, 32), 0.6)
    ed = np.minimum(L.Y, L.hm - L.Y)
    L.tint(ss(0.012, 0.002, ed) * ss(-0.6, 0.8, L.noise(0.06, beta=1.5)), RUST if kind == "zinc" else RUST_D, 0.65)  # the cut edges


def bolt(L, x, y, r, kind="zinc", weep=0.7):
    c = (rgb(134, 130, 124) if kind == "zinc" else rgb(84, 52, 38))
    drips(L, [(x + 0.001, y - r * 0.6)], RUST if kind == "zinc" else rgb(44, 30, 26), weep, 0.07, r * 0.8)
    d = np.hypot(L.X - x, L.Y - y)
    L.shade(ss(r * 1.9, r * 0.9, np.hypot(L.X - x, L.Y - y + r * 0.35)), 0.5, 0.5)
    k = ss(r * 1.1, r * 0.85, d)
    L.put(k, np.asarray(c, np.float32) * (0.72 + 0.5 * ss(-r, r, L.Y - y))[..., None], L.hgt + 0.006 * ss(r * 1.1, r * 0.5, d), 0.5)
    L.tint(ss(r * 1.25, r, d) * (1 - ss(r, r * 0.7, d)), RUST, 0.5 * weep)


def paint_wbeam(kind):
    def f(L):
        beam_metal(L, kind)
        bolt(L, 1.0, WV[4] + 0.010, 0.015, kind)
        L.hgt = L.hgt + 0.003 * L.noise(0.7, 0.25, 3.4) * wb_field(L, [1, 1, 1, .6, .3, .3, .6, 1, 1, 1])  # dents and waves
    return f


def paint_splice(kind):
    def f(L):
        beam_metal(L, kind)
        for x in (0.09, 0.23):
            for v in (0.5 * (WV[0] + WV[1]), 0.5 * (WV[3] + WV[4]), 0.5 * (WV[5] + WV[6]), 0.5 * (WV[8] + WV[9])):
                bolt(L, x, v, 0.0135, kind, 0.75)
        cut = ss(0.012, 0.001, L.X)
        L.tint(cut * ss(-1.0, 0.6, L.noise(0.04, beta=1.4)), RUST if kind == "zinc" else RUST_D, 0.75)
        L.tint(ss(0.05, 0.0, L.X) * ss(0.2, 1.4, L.noise(0.02, 0.06, 1.4)), RUST, 0.4)
    return f


def paint_farbeam(kind):
    """A whole panel seen from far off: the beam with the light on its folds, the posts under it, cut out."""
    def f(L):
        y = L.Y - FOOT  # (the region starts 0.3 m under the ground)
        c = ZINC * 0.93 if kind == "zinc" else rgb(100, 60, 40)
        sh = np.interp((y - BY0)[:, 0], [p[0] for p in WB], [0.55, 0.62, 0.86, 1.08, 0.86, 0.6, 0.62, 0.88, 1.1, 1.06])[:, None]
        L.put(ONE(L), np.asarray(c, np.float32) * (1 + 0.06 * L.noise(0.4, 0.1, 1.8))[..., None] * sh[..., None], 0.0, 0.6, 1.0)
        L.tint(ss(0.8, 1.8, L.noise(0.2, 0.1, 1.8)), RUST if kind == "zinc" else RUST_D, 0.3)
        beam = (y > BY0)
        w = 0.05 if kind == "zinc" else 0.10
        px = np.minimum(np.abs(L.X - BL + 1.0), np.abs(L.X - BL - 1.0))
        post = (px < w)
        pc = rgb(120, 122, 120) if kind == "zinc" else rgb(104, 92, 76)
        L.put(post & ~beam, np.asarray(pc, np.float32) * (0.62 + 0.3 * ss(0.0, BY0, y))[..., None], 0.0, 0.7)
        L.a = (beam | post).astype(np.float32)
    return f


def paint_steel(rust, dirt=0.8):
    """Plain galvanised section, upright: dull, streaked, dirty and rusting at the foot (the ground 0.3 m up)."""
    def f(L):
        galv(L, rust)
        L.col = mix(L.col, np.asarray(ZINC, np.float32) * 0.92, 0.4)
        L.tint(ss(0.2, 1.6, L.noise(0.02, 0.3, 1.6)), rgb(100, 98, 92), 0.4)
        L.tint(ss(0.35, 0.0, L.Y - FOOT) * ss(-1.0, 1.0, L.noise(0.05, 0.1, 1.6)), DIRT, dirt)
        L.tint(ss(0.12, 0.0, L.Y - FOOT) * ss(-0.6, 0.8, L.noise(0.03, beta=1.4)), RUST, 0.6)
        L.rough = np.clip(L.rough + 0.12, 0, 1)
    return f


def paint_corten(L):
    beam = L.noise(0.3, beta=2.0)
    c = mix(rgb(62, 38, 29), rgb(128, 76, 46), np.clip(0.5 + 0.25 * beam + 0.2 * L.noise(0.04, beta=1.4), 0, 1))
    L.put(ONE(L), c, 0.0008 * L.noise(0.01, beta=0.8), 0.88, 1.0)
    L.tint(ss(0.4, 1.6, L.noise(0.02, 0.25, 1.6)), rgb(44, 30, 26), 0.5)


def paint_postwood(L):
    """A treated softwood guard-rail post, sun-greyed over brown (the ground 0.3 m up)."""
    softwood(L, False, rgb(84, 66, 46), rgb(156, 134, 102), 0.35, 9, 2)
    L.tint(ss(0.3, 1.6, L.noise(0.1, 0.8, 1.8)), rgb(150, 142, 126), 0.45)
    L.tint(ss(0.25, 0.0, L.Y - FOOT) * ss(-1, 0.8, L.noise(0.08, beta=1.6)), rgb(128, 74, 46), 0.5)  # red dust


def paint_reflector(L):
    """Two small reflectors: the left half a white one, the right half red."""
    L.put(ONE(L), rgb(44, 44, 44), 0.0, 0.5, 1.0)
    for x0, c in ((0.0, rgb(216, 218, 214)), (L.wm / 2, rgb(176, 40, 30))):
        m = L.rect(x0 + 0.006, 0.006, x0 + L.wm / 2 - 0.006, L.hm - 0.006, 0.6)
        hexa = 0.5 + 0.25 * np.sin(L.X * PI2 / 0.012) + 0.25 * np.sin((L.X * 0.5 + L.Y * 0.87) * PI2 / 0.012)
        L.put(m, np.asarray(c, np.float32) * (0.78 + 0.3 * hexa)[..., None], 0.001, 0.22)
    L.tint(ss(0.2, 1.5, L.noise(0.03, beta=1.6)), DIRT, 0.4)


region("wbeam0", 2.05, WV[-1], 150, paint_wbeam("zinc"))
region("wbeam1", 2.05, WV[-1], 120, paint_wbeam("corten"))
region("splice0", BSP, WV[-1], 230, paint_splice("zinc"))
region("splice1", BSP, WV[-1], 200, paint_splice("corten"))
region("bfar0", 2 * BL, FOOT + BY0 + 0.312, 26, paint_farbeam("zinc"))
region("bfar1", 2 * BL, FOOT + BY0 + 0.312, 26, paint_farbeam("corten"))
region("zpost", 0.24, 1.1, 130, paint_steel(0.25))
region("galv", 0.24, 1.3, 120, paint_steel(0.12, 0.3))
region("corten", 0.3, 0.6, 110, paint_corten)
region("postwood", 0.42, 1.15, 130, paint_postwood)
region("reflect", 0.12, 0.09, 220, paint_reflector)


# ----------------------------------------------------------------------------------------------
# the barrier
# ----------------------------------------------------------------------------------------------
def wb_side(m, R, k, s, zb, xs, us, dy, out, dent=None, bottom=True):
    """One W-beam on the side s of the posts: its front smooth along the columns xs (their u in the region us, how far
    each is shifted up dy and out `out`), its simpler back, its top and bottom edges."""
    reg = R["wbeam%d" % k]
    n = len(xs)
    G = [[V(xs[i], BY0 + y + dy[i], s * (zb + d + out[i] - (dent[i] * (0.3 + 0.7 * (d > 0.05)) if dent else 0.0))) for i in range(n)] for y, d in WB]
    sheet(m, reg, G, us, WV, V(0, 0, s))
    B = [[V(xs[i], BY0 + y + dy[i], s * (zb + d - (dent[i] if dent else 0.0))) for i in range(0, n)] for y, d in WBI]
    ends = (0, n - 1)
    cols = list(range(n)) if any(abs(a) > 1e-6 for a in dy) else list(ends)
    BB = [[row[i] for i in cols] for row in B]
    back = R["zpost" if k == 0 else "corten"]
    for j in range(len(WBI) - 1):
        for c in range(len(cols) - 1):
            p = [BB[j][c], BB[j][c + 1], BB[j + 1][c + 1], BB[j + 1][c]]
            u0, u1 = 0.02 + 0.03 * j, 0.10 + 0.03 * j
            m.poly(p, [back.uv(u0, 0.45), back.uv(u0, back.hm), back.uv(u1, back.hm), back.uv(u1, 0.45)], V(0, WBI[j][1] - WBI[j + 1][1], -s * 0.05))
    for row, brow, o, vv in ((G[-1], BB[-1], 1, WV[-1]), (G[0], BB[0], -1, 0.0)):
        if o < 0 and not bottom:
            continue
        for c in range(len(cols) - 1):
            i0, i1 = cols[c], cols[c + 1]
            m.poly([row[i0], row[i1], brow[c + 1], brow[c]], [reg.uv(us[0], vv - 0.004 * o), reg.uv(us[0] + 0.9 * (1 if us[0] < 1 else -1), vv - 0.004 * o)] * 1 + [reg.uv(us[0] + 0.9 * (1 if us[0] < 1 else -1), vv - 0.012 * o), reg.uv(us[0], vv - 0.012 * o)], V(0, o, 0))
    return G


def c_post(m, R, k, x, top, y0=-FOOT, dz=0.05, wx=0.06, th=0.006, inner=True):
    """A C-section post, its open side to +X; or (k = 1) a squared timber one."""
    if k == 1:
        reg, h = R["postwood"], 0.09
        for a, (nx, nz) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
            t = V(-nz, 0, nx) * h
            c = V(x + nx * h, 0, nz * h)
            u = 0.02 + 0.2 * (a % 2)
            m.poly([c - t + UP * y0, c + t + UP * y0, c + t + UP * top, c - t + UP * top], [reg.uv(u, y0 + FOOT), reg.uv(u + 0.18, y0 + FOOT), reg.uv(u + 0.18, top + FOOT), reg.uv(u, top + FOOT)], V(nx, 0, nz))
        m.poly([V(x - h, top, h), V(x + h, top, h), V(x + h, top, -h), V(x - h, top, -h)], [reg.uv(0.02, 0.9), reg.uv(0.2, 0.9), reg.uv(0.2, 1.08), reg.uv(0.02, 1.08)], UP)
        return
    reg = R["zpost"]
    xa, xb = x - wx / 2, x + wx / 2

    def up(p, q, out, u0, u1):
        m.poly([V(p[0], y0, p[1]), V(q[0], y0, q[1]), V(q[0], top, q[1]), V(p[0], top, p[1])], [reg.uv(u0, y0 + FOOT), reg.uv(u1, y0 + FOOT), reg.uv(u1, top + FOOT), reg.uv(u0, top + FOOT)], out)
    up((xa, -dz), (xa, dz), V(-1, 0, 0), 0.01, 0.11)
    for s in (-1, 1):
        up((xa, s * dz), (xb, s * dz), V(0, 0, s), 0.12, 0.18)
        up((xb, s * dz), (xb, s * (dz - th * 2)), V(1, 0, 0), 0.18, 0.195)
        if inner:
            up((xa + th, s * (dz - th)), (xb, s * (dz - th)), V(0, 0, -s), 0.12, 0.18)
    if inner:
        up((xa + th, -dz), (xa + th, dz), V(1, 0, 0), 0.01, 0.11)


ZB = (0.095, 0.185)  # where the beams' backs stand from the middle of the posts: on steel spacers, on timber blocks


def spacer(m, R, k, x, s, dy=0.0):
    reg = R["zpost" if k == 0 else "postwood"]
    z0, z1 = (0.05, ZB[0] - 0.005) if k == 0 else (0.09, ZB[1] - 0.005)
    w = 0.035 if k == 0 else 0.075
    y0, y1 = (BY0 + 0.07, BY0 + 0.24) if k == 0 else (BY0 - 0.02, BY0 + 0.332)
    for a in (-1, 1):
        m.poly([V(x + a * w, y0 + dy, s * z0), V(x + a * w, y0 + dy, s * z1), V(x + a * w, y1 + dy, s * z1), V(x + a * w, y1 + dy, s * z0)],
               [reg.uv(0.03, 0.7), reg.uv(0.03 + z1 - z0, 0.7), reg.uv(0.03 + z1 - z0, 0.7 + y1 - y0), reg.uv(0.03, 0.7 + y1 - y0)], V(a, 0, 0))
    for y, o in ((y1, 1),) + (((y0, -1),) if k == 1 else ()):
        m.poly([V(x - w, y + dy, s * z0), V(x + w, y + dy, s * z0), V(x + w, y + dy, s * z1), V(x - w, y + dy, s * z1)],
               [reg.uv(0.02, 0.8), reg.uv(0.02 + 2 * w, 0.8), reg.uv(0.02 + 2 * w, 0.8 + z1 - z0), reg.uv(0.02, 0.8 + z1 - z0)], V(0, o, 0))


def reflector(m, R, x, y, z, s, red):
    reg = R["reflect"]
    w, h, t = 0.03, 0.04, 0.018
    u0 = 0.06 if red else 0.0
    f = [V(x - w, y - h, z + s * t), V(x + w, y - h, z + s * t), V(x + w, y + h, z + s * t), V(x - w, y + h, z + s * t)]
    m.poly(f, [reg.uv(u0, 0), reg.uv(u0 + 0.06, 0), reg.uv(u0 + 0.06, 0.09), reg.uv(u0, 0.09)], V(0, 0, s))
    b = [p - V(0, 0, s * (t + 0.002)) for p in f]
    for i in range(4):
        j = (i + 1) % 4
        o = (f[i] + f[j]) / 2 - V(x, y, z + s * t)
        m.poly([f[i], f[j], b[j], b[i]], [reg.uv(u0 + 0.001, 0.001), reg.uv(u0 + 0.004, 0.001), reg.uv(u0 + 0.004, 0.004), reg.uv(u0 + 0.001, 0.004)], o)


LAP = 0.005  # the splice stands this proud of the panel under it


def barrier_build(R, k, far=False):
    m = Mesh(9000 + k)
    zb = ZB[k]
    if far:
        reg = R["bfar%d" % k]
        z, h = zb + 0.06, 2 * BL
        for s in (-1, 1):
            m.poly([V(-BL, BY0, s * z), V(BL, BY0, s * z), V(BL, BY0 + 0.312, s * z), V(-BL, BY0 + 0.312, s * z)], [reg.uv(0, FOOT + BY0 + 0.004), reg.uv(h, FOOT + BY0 + 0.004), reg.uv(h, reg.hm), reg.uv(0, reg.hm)], V(0, 0, s))
        yt = BY0 + 0.312
        m.poly([V(-BL, yt, z), V(BL, yt, z), V(BL, yt, -z), V(-BL, yt, -z)], [reg.uv(0, reg.hm - 0.03), reg.uv(h, reg.hm - 0.03), reg.uv(h, reg.hm), reg.uv(0, reg.hm)], UP)
        for s in (-1, 1):  # the posts, cut out
            card(m, reg, V(-s * BL, -FOOT, s * 0.03), V(s * BL, -FOOT, s * 0.03), V(s * BL, BY0 + 0.02, s * 0.03), V(-s * BL, BY0 + 0.02, s * 0.03), (0, 0, 1, (FOOT + BY0) / reg.hm), two=False)
        return m
    x1 = BL - BSP
    for s in (-1, 1):
        # each panel lies over the next one's start: flush where it begins, a step down where it goes under its own end's lap
        xs, us = [-BL, 0.0, x1], [BL, 0.0, x1]
        G = wb_side(m, R, k, s, zb, xs, us, [0, 0, 0], [LAP, LAP * 0.45, 0.0], [0, 0.012 if s > 0 else 0.003, 0], bottom=(k == 0))
        sp = R["splice%d" % k]
        A = [[V(x, BY0 + y, s * (zb + d + LAP)) for x in (x1, BL)] for y, d in WB]
        sheet(m, sp, A, [0.0, BSP], WV, V(0, 0, s))
        for j in range(len(WB) - 1):  # the lap's cut edge
            m.poly([G[j][-1], A[j][0], A[j + 1][0], G[j + 1][-1]], [sp.uv(0.0, WV[j]), sp.uv(0.004, WV[j]), sp.uv(0.004, WV[j + 1]), sp.uv(0.0, WV[j + 1])], V(-1, 0, 0))
        m.poly([A[-1][0], A[-1][1], V(BL, BY0 + 0.310, s * (zb + 0.007)), V(x1, BY0 + 0.310, s * (zb + 0.007))], [sp.uv(0, WV[-1] - 0.004), sp.uv(BSP, WV[-1] - 0.004), sp.uv(BSP, WV[-1] - 0.012), sp.uv(0, WV[-1] - 0.012)], UP)
        for x in (-1.0, 1.0):
            spacer(m, R, k, x, s)
        if k == 0:
            reflector(m, R, -0.5, BY0 + 0.156, s * (zb + 0.003), s, s < 0)
    for x in (-1.0, 1.0):
        c_post(m, R, k, x, BY0 + (0.275 if k == 0 else 0.37))
    return m


def barrier_end_build(R, k, far=False):
    """The run's last panel, bent down into the ground: from x = 0, where it meets a panel, to x = 4."""
    m = Mesh(9010 + k)
    zb = ZB[k]
    dyf = lambda x: -0.80 * float(ss(0.35, 4.2, x)) ** 1.0  # noqa: E731
    if far:
        reg = R["bfar%d" % k]
        z = zb + 0.06
        xs = [0.0, 1.6, 4.0]
        for a, b in zip(xs, xs[1:]):
            for s in (-1, 1):
                P = [V(a, BY0 + dyf(a), s * z), V(b, -0.4 if b == 4.0 else BY0 + dyf(b), s * z), V(b, BY0 + 0.312 + dyf(b), s * z), V(a, BY0 + 0.312 + dyf(a), s * z)]
                m.poly(P, [reg.uv(a, FOOT + BY0 + 0.004), reg.uv(b, FOOT + BY0 + 0.004), reg.uv(b, reg.hm), reg.uv(a, reg.hm)], V(0, 0, s))
        return m
    xs = [0.0, 1.0, 2.0, 3.0, 4.0]
    dy = [dyf(x) for x in xs]
    for s in (-1, 1):
        wb_side(m, R, k, s, zb, xs, [2.05, 1.05, 0.05, 1.05, 2.05], dy, [LAP] + [0.0] * 4, bottom=False)
        spacer(m, R, k, 1.0, s, dyf(1.0))
    c_post(m, R, k, 1.0, BY0 + (0.275 if k == 0 else 0.37) + dyf(1.0), y0=-0.4, inner=False)
    c_post(m, R, k, 2.4, BY0 + 0.2 + dyf(2.4), y0=-0.4, inner=False)
    return m
# ----------------------------------------------------------------------------------------------
# the kilometre stones
# ----------------------------------------------------------------------------------------------
def masonry_paint(L, c, bare, wear, low):
    """Limewash or road paint on cast concrete: dirty, flaked back to the concrete at the arrises and low down.
    Returns where it has gone."""
    big, mid, fine = L.noise(0.35, beta=2.2), L.noise(0.05, beta=1.7), L.noise(0.007, beta=0.7)
    bc = np.asarray(bare, np.float32) * (1 + 0.10 * big + 0.09 * mid + 0.07 * fine)[..., None]
    L.put(ONE(L), bc, 0.0012 * mid + 0.0007 * fine, 0.93, 1.0)
    agg = ss(1.2, 2.0, L.noise(0.010, beta=0.4))
    L.tint(agg, rgb(96, 90, 80), 0.6)  # the gravel in it
    wc, wh = L.col.copy(), L.hgt.copy()
    pc = np.asarray(c, np.float32) * (1 + 0.05 * big + 0.03 * mid)[..., None]
    n = 0.95 * L.noise(0.16, beta=2.6) + 0.10 * L.noise(0.02, beta=1.4)
    d = np.minimum(L.X, L.wm - L.X)
    gone = ss(0.0, 0.08, n + 1.9 * wear - 2.35 + low * ss(0.22, 0.0, L.Y) + 0.8 * ss(0.03, 0.0, d))
    L.put(1 - gone, pc, wh * 0.5 + 0.0012, 0.72, 1.0)
    L.put(gone, wc, wh, 0.94)
    L.shade(np.clip(blur(gone, 1.2) - gone, 0, 1), 0.35, 0.3)
    return gone


def paint_mface(L):
    """A stone's face (the region's first 0.40 m) and its side (the rest), from the foot up."""
    masonry_paint(L, rgb(208, 204, 190), rgb(146, 140, 126), 0.22, 1.0)
    L.tint(ss(0.2, 1.7, L.noise(0.03, 0.4, 1.7)), rgb(124, 118, 100), 0.42)  # the rain's streaks from under the cap
    L.tint(ss(0.16, 0.0, L.hm - L.Y) * ss(-0.6, 1.0, L.noise(0.03, 0.3, 1.6)), rgb(96, 92, 80), 0.4)
    n = L.noise(0.12, beta=1.9)
    L.tint(ss(0.26 + 0.07 * n, 0.03, L.Y), rgb(112, 100, 78), 0.6)  # mud splashed up it
    L.tint(ss(0.20 + 0.08 * n, 0.03, L.Y) * ss(-0.6, 0.9, L.noise(0.05, beta=1.5)), MOSS, 0.75)
    li, _ = colonies(L, 10, 0.006, 0.018)
    L.tint(li, LICHEN, 0.7)
    ly, _ = colonies(L, 5, 0.005, 0.012)
    L.tint(ly, LICHEN_Y, 0.7)


def paint_mcap(L):
    """The yellow top of a departmental road's stone, sun-bleached and flaking, lichen on its crown."""
    masonry_paint(L, rgb(206, 160, 42), rgb(150, 144, 130), 0.24, 0.0)
    L.tint(ss(-0.4, 1.6, L.noise(0.2, beta=2.0)), rgb(212, 184, 104), 0.5)
    L.tint(ss(0.5, 1.8, L.noise(0.03, 0.3, 1.9)), rgb(120, 100, 56), 0.35)
    li, lm = colonies(L, 16, 0.006, 0.02)
    L.tint(li * ss(0.1, 0.4, L.Y), mix(rgb(142, 148, 128), LICHEN_W, lm), 0.75)
    L.tint(ss(0.02, 0.0, L.Y), rgb(90, 82, 62), 0.5)


def paint_concrete(L):
    big, mid, fine = L.noise(0.4, beta=2.2), L.noise(0.05, beta=1.7), L.noise(0.008, beta=0.7)
    L.put(ONE(L), rgb(140, 135, 124) * (1 + 0.12 * big + 0.1 * mid + 0.07 * fine)[..., None], 0.002 * mid + 0.0008 * fine, 0.94, 1.0)
    L.tint(ss(1.2, 2.0, L.noise(0.012, beta=0.4)), rgb(92, 88, 80), 0.55)
    L.shade(bb.cracks(L, 3, 0.2, 0.003, 0.4), 0.5, 0.4)
    L.tint(ss(0.0, 1.4, L.noise(0.2, beta=2.0)), rgb(110, 104, 84), 0.5)
    mo = ss(0.6, 1.3, L.noise(0.12, beta=1.7))
    L.tint(mo, MOSS, 0.7)
    li, lm = colonies(L, 18, 0.008, 0.025)
    L.tint(li * (1 - mo), mix(LICHEN, LICHEN_W, lm), 0.6)


def paint_number(s, km=False):
    """A numeral in black road paint, worn: cut out of its card."""
    def f(L):
        L.put(ONE(L), rgb(34, 33, 33) * (1 + 0.15 * L.noise(0.05, beta=1.5))[..., None], 0.0, 0.7, 1.0)
        m = words(L, s, L.wm / 2, L.hm / 2 + (0.006 if km else 0), L.hm * (0.62 if km else 0.88), 0.92, 700)
        if km:
            m = words(L, s, L.wm / 2, L.hm / 2 - 0.004, L.hm * 0.72, 0.95, 650)
        wearn = 0.7 * L.noise(0.03, beta=1.5) + 0.5 * L.noise(0.008, beta=1.0)
        L.a = np.clip(m * 1.15, 0, 1) * (1 - ss(1.25, 1.45, wearn))
        L.tint(ss(0.4, 1.4, wearn), rgb(120, 116, 106), 0.5)
    return f


def paint_blades(L):
    """Rough grass and weeds standing at a post's foot, cut out."""
    fp.paint_wisps(L, 20, 0.08, 0.28, 0.32, cols=(rgb(104, 118, 54), rgb(76, 96, 40), rgb(158, 150, 92), rgb(56, 74, 32)), width=0.006)


region("mface", 0.62, 0.64, 220, paint_mface)
region("mcap", 0.60, 0.46, 200, paint_mcap)
region("conc", 0.7, 0.5, 120, paint_concrete)
for _k in range(1, 10):
    region("num%d" % _k, 0.17, 0.25, 170, paint_number(str(_k)))
region("numkm", 0.17, 0.085, 210, paint_number("km", True))
region("blades", 0.5, 0.28, 130, paint_blades)

MK = dict(hw=0.20, hz=0.11, y1=0.625, ch=0.21, cz=0.12, spring=0.80)


def marker_build(R, k, far=False):
    m = Mesh(9100 + k)
    rng = np.random.default_rng(9120 + k)
    c = MK
    fc, cp, cn, num, km = R["mface"], R["mcap"], R["conc"], R["num%d" % k], R["numkm"]
    n = 4 if far else 12
    arch = [V(c["ch"], c["y1"], 0), V(c["ch"], c["spring"], 0)] + [V(c["ch"] * math.cos(math.pi * i / n), c["spring"] + 0.21 * math.sin(math.pi * i / n), 0) for i in range(1, n)] + [V(-c["ch"], c["spring"], 0), V(-c["ch"], c["y1"], 0)]
    Tc = lambda p, s: cp.uv(cp.wm / 2 + s * p[0], p[1] - c["y1"] + 0.01)  # noqa: E731
    hw, hz, y0, y1 = c["hw"], c["hz"], (-FOOT if far else 0.02), c["y1"]
    for s in (-1, 1):  # front and back
        for hx in ((hw,) if far else (hw,)):
            P = [V(-s * hx, y0, s * hz), V(s * hx, y0, s * hz), V(s * hx, y1, s * hz), V(-s * hx, y1, s * hz)]
        b = 0.0 if far else 0.016
        P = [V(-s * (hw - b), y0, s * hz), V(s * (hw - b), y0, s * hz), V(s * (hw - b), y1, s * hz), V(-s * (hw - b), y1, s * hz)]
        m.poly(P, [fc.uv(b, max(y0, 0)), fc.uv(0.4 - b, max(y0, 0)), fc.uv(0.4 - b, y1), fc.uv(b, y1)], V(0, 0, s), None if far else [unit(V(-s * 0.12, 0, s)), unit(V(s * 0.12, 0, s)), unit(V(s * 0.12, 0, s)), unit(V(-s * 0.12, 0, s))])
        m.poly([V(s * hw, y0, hz - b), V(s * hw, y0, -hz + b), V(s * hw, y1, -hz + b), V(s * hw, y1, hz - b)], [fc.uv(0.4 + b, max(y0, 0)), fc.uv(0.62 - b, max(y0, 0)), fc.uv(0.62 - b, y1), fc.uv(0.4 + b, y1)], V(s, 0, 0))
        if not far:
            for t in (-1, 1):  # the worn arrises
                j = rng.uniform(-0.004, 0.006, 2)
                m.poly([V(s * (hw - b), y0, t * hz), V(s * hw, y0, t * (hz - b)), V(s * hw, y1, t * (hz - b)), V(s * (hw - b), y1, t * hz)],
                       [fc.uv(0.385, 0.02), fc.uv(0.405, 0.02), fc.uv(0.405, y1), fc.uv(0.385, y1)], V(s, 0, t), [unit(V(s * 0.4, 0, t)), unit(V(s, 0, t * 0.4)), unit(V(s, 0, t * 0.4)), unit(V(s * 0.4, 0, t))])
                del j
        # the cap's face, its arris taken off
        z, bv = c["cz"], (0.0 if far else 0.02)
        cen = V(0, 0.80, 0)
        inner = [cen + (p - cen) * (1 - bv / 0.21) * V(1, 1, 0) + V(0, 0 if 0 < i < len(arch) - 1 else (c["y1"] - (cen + (p - cen) * (1 - bv / 0.21))[1]), s * z) for i, p in enumerate(arch)]
        m.poly(inner, [Tc(p, s) for p in inner], V(0, 0, s), None if far else [unit(V(0, 0, s) + 0.25 * unit((p - cen) * V(1, 1, 0) + V(0, 1e-6, 0))) for p in inner])
        if not far:
            outer = [p * V(1, 1, 0) + V(0, 0, s * (z - bv)) for p in arch]
            for i in range(len(arch) - 1):
                r0, r1 = (unit((q - cen) * V(1, 1 if q[1] > 0.8 else 0, 0)) for q in (arch[i], arch[i + 1]))
                nn = [unit(r0 + V(0, 0, s * 0.35)), unit(r1 + V(0, 0, s * 0.35)), unit(V(0, 0, s) + 0.35 * r1), unit(V(0, 0, s) + 0.35 * r0)]
                m.poly([outer[i], outer[i + 1], inner[i + 1], inner[i]], [Tc(outer[i], s), Tc(outer[i + 1], s), Tc(inner[i + 1], s), Tc(inner[i], s)], nn[0] + nn[1] + nn[2] + nn[3], nn)
    zz = c["cz"] - (0.0 if far else 0.02)
    ln = 0.0
    for i in range(len(arch) - 1):  # over the top
        p, q = arch[i], arch[i + 1]
        r0, r1 = (unit((x - V(0, 0.80, 0)) * V(1, 1 if x[1] > 0.8 else 0, 0)) for x in (p, q))
        d = float(np.linalg.norm(q - p))
        a0, a1 = 0.02 + (ln % 0.4), 0.02 + (ln % 0.4) + d
        m.poly([p + V(0, 0, zz), p - V(0, 0, zz), q - V(0, 0, zz), q + V(0, 0, zz)], [cp.uv(0.05, a0), cp.uv(0.05 + 2 * zz, a0), cp.uv(0.05 + 2 * zz, a1), cp.uv(0.05, a1)], r0 + r1, None if far else [r0, r0, r1, r1])
        ln += d
    for s in (-1, 1):  # the figures, painted on both faces
        z = s * (hz + 0.003)
        for reg, yb in ((num, 0.27), (km, 0.155)):
            w, h = reg.wm, reg.hm
            m.poly([V(-s * w / 2, yb, z), V(s * w / 2, yb, z), V(s * w / 2, yb + h, z), V(-s * w / 2, yb + h, z)], [reg.uv(0, 0), reg.uv(w, 0), reg.uv(w, h), reg.uv(0, h)], V(0, 0, s))
    # the underside of the cap's overhang, and the plinth
    if far:
        return m
    for s in (-1, 1):
        m.poly([V(-0.21, y1, s * 0.10), V(0.21, y1, s * 0.10), V(0.21, y1, s * 0.12), V(-0.21, y1, s * 0.12)], [cn.uv(0.1, 0.1), cn.uv(0.4, 0.1), cn.uv(0.4, 0.12), cn.uv(0.1, 0.12)], V(0, -1, 0))
    a, b2, bev = 0.26, 0.17, 0.02
    top = [V(-a + bev, 0.08, b2 - bev), V(a - bev, 0.08, b2 - bev), V(a - bev, 0.08, -b2 + bev), V(-a + bev, 0.08, -b2 + bev)]
    top = [p + V(rng.uniform(-0.008, 0.008), rng.uniform(-0.016, 0.004), rng.uniform(-0.008, 0.008)) for p in top]
    mid = [V(-a, 0.055, b2), V(a, 0.055, b2), V(a, 0.055, -b2), V(-a, 0.055, -b2)]
    mid = [p + V(0, rng.uniform(-0.015, 0.0), 0) for p in mid]
    low = [p * V(1, 0, 1) - UP * FOOT for p in mid]
    m.poly(top, [cn.uv(0.05, 0.05), cn.uv(0.57, 0.05), cn.uv(0.57, 0.39), cn.uv(0.05, 0.39)], UP)
    for i in range(4):
        j = (i + 1) % 4
        o = unit((mid[i] + mid[j]) * V(1, 0, 1))
        w = float(np.linalg.norm(mid[i] - mid[j]))
        for lo, hi, v0, v1, nn in ((low, mid, 0.0, 0.33, (o, o)), (mid, top, 0.33, 0.36, (o, unit(o + UP)))):
            m.poly([lo[i], lo[j], hi[j], hi[i]], [cn.uv(0.05, v0), cn.uv(0.05 + w, v0), cn.uv(0.05 + w, v1), cn.uv(0.05, v1)], o + nn[1], [nn[0], nn[0], nn[1], nn[1]])
    lean = rot_z(rng.uniform(-0.02, 0.02)) @ rot_x(rng.uniform(-0.025, 0.02))
    m.verts = [tuple(float(q) for q in (lean @ np.array(v) if v[1] > -FOOT + 1e-6 else np.array(v))) for v in m.verts]
    m.nrm = [[tuple(float(q) for q in lean @ np.array(k_)) for k_ in t] for t in m.nrm]
    for x, z, w in ((-0.2, 0.185, 0.2), (0.17, 0.19, 0.24), (0.275, -0.05, 0.2), (-0.28, 0.02, 0.22), (0.05, -0.19, 0.26)):  # grass the mower leaves
        d = V(1, 0, rng.uniform(-0.3, 0.3)) if abs(z) > 0.15 else V(rng.uniform(-0.3, 0.3), 0, 1)
        h = rng.uniform(0.13, 0.2)
        o = unit(V(x, 0, z)) * 0.04
        u0 = rng.uniform(0, 0.5)
        card(m, R["blades"], V(x, -0.02, z) - d * w / 2, V(x, -0.02, z) + d * w / 2, V(x, h, z) + d * w / 2 + o, V(x, h, z) - d * w / 2 + o, (u0, 0, u0 + 0.5, 1))
    return m


# ----------------------------------------------------------------------------------------------
# the market stalls
# ----------------------------------------------------------------------------------------------
def paint_canvas(c, stripe=None, sw=0.16):
    """Awning canvas, a stretch of it that repeats by mirroring: faded, creased, rain-marked, mildewed at the hem."""
    def f(L):
        big, mid = L.noise(0.6, beta=2.2), L.noise(0.12, beta=1.8)
        weave = np.sin(L.X * PI2 / 0.012) * np.sin(L.Y * PI2 / 0.012)
        col = np.asarray(c, np.float32) * (1 + 0.05 * big + 0.03 * mid)[..., None]
        L.put(ONE(L), col, 0.004 * L.noise(0.3, 0.6, 2.6) + 0.0002 * weave, 0.88, 1.0)
        if stripe is not None:
            x = (L.X + 0.001 * mid + sw / 2) % (2 * sw)
            st = ss(0.004, 0.0, np.abs(x - sw / 2) - sw / 2 + 0.002)
            L.tint(st, np.asarray(stripe, np.float32), 0.92)
            L.tint(st * ss(-0.5, 1.4, L.noise(0.4, 0.7, 2.0)), rgb(206, 200, 184), 0.3)  # bleached
        L.tint(ss(0.5, 2.0, L.noise(0.08, 0.9, 2.0)), rgb(122, 114, 94), 0.26)
        L.tint(ss(1.0, 2.2, L.noise(0.3, beta=2.4)), rgb(112, 108, 88), 0.25)
        cr = L.lines([((L.rng.uniform(0, L.wm), L.rng.uniform(0, L.hm)), (L.rng.uniform(0, L.wm), L.rng.uniform(0, L.hm))) for _ in range(9)], 0.006, 1.2)
        L.shade(cr, 0.12)
        L.hgt = L.hgt - 0.001 * cr
        seam = ss(0.006, 0.002, np.abs(L.Y - 0.02))
        L.shade(seam, 0.25)
    return f


def paint_tablecloth(c, check=None):
    """A cloth hanging to near the ground (the region's foot its hem): folds painted soft, the hem muddy."""
    def f(L):
        col = np.asarray(c, np.float32) * (1 + 0.05 * L.noise(0.4, beta=2.0))[..., None]
        L.put(ONE(L), col, 0.0, 0.92, 1.0)
        if check is not None:
            g = 0.10
            a, b = ((L.X / g) % 1.0 < 0.5), ((L.Y / g) % 1.0 < 0.5)
            L.tint(0.5 * a + 0.5 * b, np.asarray(check, np.float32), 0.8)
        fold = L.noise(0.12, 1.4, 2.0)
        L.hgt = L.hgt + 0.006 * fold
        L.col = L.col * (1 + 0.06 * fold)[..., None]
        L.tint(ss(0.2, 0.0, L.Y + 0.05 * L.noise(0.15, beta=1.8)), rgb(98, 88, 70), 0.55)
        L.tint(ss(0.9, 2.2, L.noise(0.3, beta=2.4)), rgb(130, 118, 96), 0.2)
        L.shade(ss(0.012, 0.0, np.abs(L.Y - 0.03)), 0.12)
    return f


def paint_crate(L):
    """A slatted wooden crate's side: three thin slats, stained and rubbed, dark between them (0.5 x 0.16)."""
    softwood(L, True, rgb(128, 98, 62), rgb(196, 166, 116), 0.12, 1, 2)
    for y in (0.05, 0.106):
        gp = ss(0.0075, 0.005, np.abs(L.Y - y))
        L.put(gp, rgb(26, 21, 16), -0.008, 0.9, 0.4)
    for x in (0.02, L.wm - 0.02):
        L.put(ss(0.017, 0.013, np.abs(L.X - x)), rgb(150, 122, 82) * (1 + 0.1 * L.noise(0.01, 0.1, 1.4))[..., None], 0.004, 0.85, 1.0)
        L.put(L.discs([(x, y, 0.0035) for y in (0.025, 0.08, 0.135)], 0.6), rgb(70, 62, 54), 0.004, 0.6)
    L.tint(ss(0.3, 1.6, L.noise(0.1, beta=1.8)), rgb(92, 74, 52), 0.4)
    st = L.rect(0.17, 0.062, 0.33, 0.096, 1.0) * ss(-0.4, 0.8, L.noise(0.02, beta=1.4))
    L.tint(st * (np.sin(L.X * PI2 / 0.022) > -0.2), rgb(70, 78, 96), 0.35)  # a grower's stamp, long unreadable


def paint_plastic(L):
    """A stacking crate of moulded plastic, blue-black gone chalky, its sides pierced in rows."""
    L.put(ONE(L), rgb(44, 78, 70) * (1 + 0.08 * L.noise(0.1, beta=1.8))[..., None], 0.0, 0.55, 1.0)
    hx, hy = (L.X % 0.032) - 0.016, ((L.Y - 0.02) % 0.032) - 0.016
    hole = ss(0.012, 0.010, np.maximum(np.abs(hx), np.abs(hy))) * (L.Y > 0.02) * (L.Y < 0.116)
    L.put(hole, rgb(14, 18, 16), -0.006, 0.9, 0.4)
    L.shade(ss(0.004, 0.0, np.abs(L.Y - 0.13)), 0.4)
    L.tint(ss(0.0, 1.6, L.noise(0.06, beta=1.6)), rgb(130, 142, 134), 0.3)
    L.tint(ss(0.03, 0.0, L.Y), rgb(110, 100, 80), 0.4)


FRUIT = {  # name -> (its colours, dark to light, its radius, how it is drawn)
    "apple": ((rgb(126, 26, 24), rgb(178, 48, 34), rgb(198, 138, 62)), 0.038, "ball"),
    "orange": ((rgb(196, 96, 16), rgb(226, 128, 30), rgb(236, 158, 58)), 0.040, "ball"),
    "tomato": ((rgb(150, 26, 16), rgb(196, 44, 24), rgb(212, 84, 40)), 0.036, "tomato"),
    "lemon": ((rgb(200, 162, 28), rgb(228, 196, 50), rgb(236, 214, 98)), 0.034, "ball"),
    "lettuce": ((rgb(58, 92, 28), rgb(116, 154, 54), rgb(176, 200, 106)), 0.11, "leaf"),
    "potato": ((rgb(132, 102, 62), rgb(172, 138, 88), rgb(196, 166, 116)), 0.034, "ball"),
    "aubergine": ((rgb(30, 18, 32), rgb(52, 28, 52), rgb(84, 52, 78)), 0.05, "long"),
    "courgette": ((rgb(34, 58, 24), rgb(62, 92, 38), rgb(112, 138, 66)), 0.042, "long"),
    "carrot": ((rgb(188, 84, 18), rgb(220, 112, 30), rgb(232, 146, 66)), 0.03, "long"),
    "onion": ((rgb(150, 92, 44), rgb(192, 132, 70), rgb(216, 170, 112)), 0.037, "ball"),
}
FRUITS = list(FRUIT)


def one_fruit(L, x, y, r, cols, kind, ang=0.0):
    """One of them, lit from above, over what is there."""
    ca, sa = math.cos(ang), math.sin(ang)
    dx, dy = L.X - x, L.Y - y
    if kind == "long":
        a, b = (dx * ca + dy * sa) / (r * 2.1), (-dx * sa + dy * ca) / (r * 0.62)
        d = np.sqrt(np.abs(a) ** 3 + np.abs(b) ** 2.2)
    else:
        a, b = dx / r, dy / r
        d = np.hypot(a, b)
    m = ss(1.03, 0.95, d)
    L.shade(ss(1.25, 0.98, d) * (1 - m), 0.38, 0.5)
    h = np.sqrt(np.clip(1 - d * d, 0, 1))
    t = np.clip(0.15 + 0.6 * h + 0.25 * b + L.rng.uniform(-0.12, 0.12), 0, 1)
    c = np.where((t < 0.6)[..., None], mix(cols[0], cols[1], t / 0.6), mix(cols[1], cols[2], (t - 0.6) / 0.4))
    c = c * L.rng.uniform(0.86, 1.1)
    L.put(m, c, L.hgt * 0 + r * 0.28 * h, 0.42 if kind != "leaf" else 0.7, 0.55 + 0.45 * h)
    if kind == "tomato":
        for k in range(5):
            q = k * PI2 / 5 + ang
            L.tint(L.lines([((x, y), (x + r * 0.5 * math.cos(q), y + r * 0.5 * math.sin(q)))], 0.005, 0.4), rgb(70, 96, 40), 0.9)
    elif kind == "ball":
        L.shade(ss(0.18, 0.05, np.hypot(a - 0.1, b - 0.15)), 0.5)


def paint_heap(name):
    """A crate's worth of one kind seen from above, 0.44 x 0.34; the region's right-hand strip one alone, close."""
    cols, r, kind = FRUIT[name]

    def f(L):
        L.put(ONE(L), cols[0] * 0.3, 0.0, 0.9, 0.5)
        if kind == "leaf":
            leafy(L, cols)
            return
        rr = r * (1.0 if kind != "long" else 0.8)
        step = rr * (1.75 if kind != "long" else 1.5)
        pts = []
        for j in range(int(L.hm / step) + 2):
            for i in range(int(L.wm / step) + 2):
                pts.append(((i + 0.5 * (j % 2)) * step + L.rng.normal(0, 0.15 * rr), j * step * 0.88 + L.rng.normal(0, 0.15 * rr)))
        L.rng.shuffle(pts)
        base = L.rng.uniform(-0.3, 0.3)
        for x, y in pts:
            one_fruit(L, x, y, rr * L.rng.uniform(0.88, 1.08), cols, kind, base + L.rng.normal(0, 0.25) if kind == "long" else L.rng.uniform(0, 6))
        L.tint(ss(0.9, 1.8, L.noise(0.03, beta=1.4)), cols[0] * 0.6, 0.35)
        if name in ("carrot",):
            L.tint(ss(0.08, 0.0, L.Y) * ss(-0.5, 0.6, L.noise(0.012, 0.06, 1.2)), rgb(70, 104, 40), 0.85)
        if name == "potato":
            L.tint(ss(0.0, 1.3, L.noise(0.03, beta=1.5)), rgb(96, 78, 54), 0.5)
    return f


def paint_skins(L):
    """A patch of each fruit's own skin, 0.06 m, in the order of FRUITS."""
    mid, fine = L.noise(0.03, beta=1.6), L.noise(0.008, beta=1.0)
    for i, f_ in enumerate(FRUITS):
        cols = FRUIT[f_][0]
        d = np.hypot(L.X - (i + 0.5) * 0.06, L.Y - 0.03) / 0.03
        t = np.clip(0.38 - 0.3 * d + 0.12 * mid, 0, 1)
        L.put((L.X >= i * 0.06) & (L.X < (i + 1) * 0.06), mix(cols[1], cols[2], t) * (1 + 0.05 * fine)[..., None], 0.0006 * mid, 0.42, 1.0)
        L.tint(ss(0.16, 0.06, d), cols[0] * 0.5 if f_ != "tomato" else rgb(70, 96, 40), 0.8)


def leafy(L, cols):
    """Lettuces packed heads up: frilled leaves round pale hearts."""
    for cx, cy in ((0.1, 0.09), (0.32, 0.08), (0.21, 0.25), (0.02, 0.27), (0.42, 0.26)):
        for ring_, (rr, n) in enumerate(((0.12, 11), (0.085, 9), (0.05, 6))):
            for k in range(n):
                a = k * PI2 / n + L.rng.uniform(-0.2, 0.2) + ring_
                x, y = cx + rr * 0.55 * math.cos(a), cy + rr * 0.55 * math.sin(a)
                dx, dy = L.X - x, L.Y - y
                u, v = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
                wob = 0.12 * np.sin(np.arctan2(v, u) * 9 + L.rng.uniform(0, 6))
                d = np.hypot(u / (rr * 0.55), v / (rr * 0.42)) + wob
                m = ss(1.05, 0.95, d)
                L.shade(ss(1.35, 1.0, d) * (1 - m), 0.35, 0.4)
                t = np.clip(0.2 + 0.28 * ring_ + 0.35 * d + L.rng.uniform(-0.1, 0.1), 0, 1)
                c = mix(cols[0], cols[2], t) * L.rng.uniform(0.9, 1.08)
                L.put(m, c, 0.012 * ring_ + 0.01 * d, 0.62, 0.7 + 0.3 * d.clip(0, 1))
                L.tint(ss(0.004, 0.001, np.abs(v)) * m, cols[2] * 1.05, 0.5)


def paint_loaf(L):
    """Bread: the crust of a country loaf (the left 0.3 m) and of a baton (the rest), floured and slashed."""
    big, mid = L.noise(0.12, beta=2.0), L.noise(0.02, beta=1.4)
    L.put(ONE(L), mix(rgb(108, 62, 26), rgb(196, 136, 72), np.clip(0.5 + 0.22 * big + 0.14 * mid, 0, 1)), 0.002 * big + 0.0006 * mid, 0.8, 1.0)
    cut = L.lines([((0.07, 0.15), (0.23, 0.15)), ((0.15, 0.07), (0.15, 0.23))], 0.013, 0.8)
    cut = np.maximum(cut, L.lines([((0.32 + 0.0 + 0.10 * k, 0.03), (0.38 + 0.10 * k, 0.27)) for k in range(4)], 0.014, 0.8))
    L.tint(cut, rgb(226, 190, 132), 0.8)
    L.hgt = L.hgt - 0.004 * cut
    L.tint(ss(-0.1, 1.2, L.noise(0.03, beta=1.3)) * (1 - cut), rgb(232, 220, 196), 0.5)


def paint_cheese(L):
    """Cheeses: three rinds side by side (grey mould, ochre washed, pale tomme), 0.2 m each; then a cut face."""
    for k, (a, b) in enumerate(((rgb(120, 112, 98), rgb(176, 168, 150)), (rgb(170, 112, 50), rgb(210, 160, 88)), (rgb(196, 176, 130), rgb(224, 210, 172)), (rgb(226, 204, 142), rgb(238, 222, 170)))):
        m = ((L.X >= k * 0.2) & (L.X < (k + 1) * 0.2)).astype(np.float32)
        t = np.clip(0.5 + 0.25 * L.noise(0.08, beta=1.8) + 0.15 * L.noise(0.012, beta=1.0), 0, 1)
        L.put(m, mix(a, b, t), 0.001 * L.noise(0.02, beta=1.4), 0.75, 1.0)
        if k == 3:
            L.shade(L.discs([(0.6 + L.rng.uniform(0.01, 0.19), L.rng.uniform(0, L.hm), L.rng.uniform(0.002, 0.006)) for _ in range(26)], 0.8) * m, 0.45, 0.4)
        else:
            L.tint(ss(0.9, 1.8, L.noise(0.03, beta=1.4)) * m, rgb(226, 220, 204), 0.4)


def paint_jars(L):
    """Jars stood side by side, six kinds: honey, jam, olives; their glass, plain labels and lids (0.09 m each)."""
    w = L.wm / 6
    for k, c in enumerate((rgb(176, 104, 22), rgb(108, 20, 26), rgb(88, 92, 40), rgb(206, 156, 60), rgb(60, 24, 48), rgb(170, 70, 24))):
        m = ((L.X >= k * w) & (L.X < (k + 1) * w)).astype(np.float32)
        x = (L.X - k * w) / w
        lit_ = 0.55 + 0.75 * ss(0.3, 0.1, np.abs(x - 0.3)) + 0.2 * ss(0.12, 0.02, np.abs(x - 0.85))
        L.put(m, np.asarray(c, np.float32) * lit_[..., None], 0.0, 0.14, 1.0)
        lab = m * ss(0.034, 0.031, np.abs(L.Y - 0.042) + 0.012)
        L.put(lab, rgb(226, 216, 190) * (0.92 + 0.1 * L.noise(0.03, beta=1.5))[..., None], 0.0005, 0.8)
        L.tint(lab * (np.abs((L.Y / 0.008) % 1.0 - 0.5) < 0.18) * (np.abs(x - 0.5) < 0.3), rgb(80, 70, 60), 0.55)
        L.put(m * (L.Y > 0.092), (rgb(196, 160, 74), rgb(190, 186, 176), rgb(150, 44, 36))[k % 3] * (0.75 + 0.4 * ss(0.35, 0.1, np.abs(x - 0.35)))[..., None], 0.002, 0.35)
        L.shade(m * ss(0.004, 0.0, np.abs(L.Y - 0.092)), 0.5)


def paint_flowers(L):
    """Three bunches of cut flowers on their stems, cut out (each a third of the region)."""
    L.put(ONE(L), rgb(70, 96, 42), 0.0, 0.8, 1.0)
    L.a[:] = 0
    third = L.wm / 3
    for k, pal in enumerate(((rgb(206, 168, 40), rgb(232, 204, 90)), (rgb(168, 60, 96), rgb(214, 132, 158)), (rgb(120, 92, 158), rgb(226, 222, 214)))):
        cx = third * (k + 0.5)
        segs = []
        heads = []
        for _ in range(26):
            a, r = L.rng.uniform(0, PI2), math.sqrt(L.rng.uniform(0, 1))
            x, y = cx + 0.4 * third * r * math.cos(a), 0.66 * L.hm + 0.27 * L.hm * r * math.sin(a)
            segs.append(((cx + 0.12 * (x - cx), -0.01), (x, y)))
            heads.append((x, y))
        st = L.lines(segs, 0.006, 0.4)
        L.a = np.maximum(L.a, np.clip(st * 1.8, 0, 1))
        for _ in range(60):  # leaves
            t = L.rng.uniform(0.4, 1.0)
            s = segs[L.rng.integers(len(segs))]
            x, y = s[0][0] + (s[1][0] - s[0][0]) * t, s[0][1] + (s[1][1] - s[0][1]) * t
            q = L.rng.uniform(0, PI2)
            lf = L.lines([((x, y), (x + 0.04 * math.cos(q), y + 0.04 * math.sin(q)))], 0.014, 0.4)
            L.put(np.clip(lf * 1.5, 0, 1), rgb(64, 92, 38) * L.rng.uniform(0.7, 1.4), 0.001, 0.8)
            L.a = np.maximum(L.a, np.clip(lf * 1.8, 0, 1))
        for i, (x, y) in enumerate(sorted(heads, key=lambda p: -p[1])):
            r = L.rng.uniform(0.018, 0.03)
            d = np.hypot(L.X - x, L.Y - y) / r + 0.15 * np.sin(np.arctan2(L.Y - y, L.X - x) * 8)
            m = ss(1.05, 0.9, d)
            L.shade(ss(1.5, 1.0, d) * (1 - m), 0.35)
            L.put(m, mix(pal[0], pal[1], np.clip(d + L.rng.uniform(-0.3, 0.3), 0, 1)) * L.rng.uniform(0.85, 1.05), 0.004, 0.75)
            L.tint(ss(0.35, 0.2, d), rgb(150, 116, 40), 0.8)
            L.a = np.maximum(L.a, m)


def paint_tag(L):
    """A price slate: chalk scribble, not writing."""
    L.put(ONE(L), rgb(44, 46, 46) * (1 + 0.2 * L.noise(0.04, beta=1.6))[..., None], 0.0, 0.8, 1.0)
    segs = []
    for y, x1 in ((0.062, 0.10), (0.036, 0.07)):
        x, p = 0.022, None
        while x < x1:
            q = (x, y + L.rng.uniform(-0.008, 0.008))
            if p:
                segs.append((p, q))
            p, x = q, x + 0.006
    L.tint(L.lines(segs, 0.004, 0.4), rgb(214, 212, 204), 0.7)
    edge(L, 0.5, 0.006)


AWN = [((184, 178, 158), (58, 92, 70)), ((198, 188, 164), None)]  # the awnings' canvas and stripes: green on ecru, plain ecru
for _k, (_c, _s) in enumerate(AWN):
    region("canvas%d" % _k, 1.28, 1.36, 96 if _k == 0 else 84, paint_canvas(rgb(*_c), rgb(*_s) if _s else None))
region("cloth0", 1.45, 0.72, 90, paint_tablecloth(rgb(92, 40, 38)))
region("cloth1", 1.45, 0.72, 90, paint_tablecloth(rgb(190, 184, 168), rgb(84, 104, 132)))
region("crate", 0.5, 0.16, 190, paint_crate)
region("plastic", 0.5, 0.16, 150, paint_plastic)
for _f in FRUITS:
    region("heap_" + _f, 0.44, 0.34, 170, paint_heap(_f))
region("skins", 0.6, 0.06, 170, paint_skins)
region("loaf", 0.7, 0.3, 120, paint_loaf)
region("cheese", 0.8, 0.2, 110, paint_cheese)
region("jars", 0.54, 0.11, 230, paint_jars)
region("flowers", 0.96, 0.42, 150, paint_flowers)
region("tag", 0.12, 0.09, 200, paint_tag)


def mirror(x, w):
    x = abs(x) % (2 * w)
    return x if x <= w else 2 * w - x


def cuts(a, b, w, n):
    """n or so steps from a to b with a step at every multiple of w (where a mirrored region turns round)."""
    xs = [a] + [w * k for k in range(math.ceil(a / w), math.floor(b / w) + 1) if a + 1e-6 < w * k < b - 1e-6] + [b]
    st = (b - a) / n
    out = [xs[0]]
    for p, q in zip(xs, xs[1:]):
        k = max(1, int(round((q - p) / st)))
        out += [p + (q - p) * (i + 1) / k for i in range(k)]
    return out


ST = dict(hx=1.64, zb=-1.14, zf=1.14, yb=2.27, yf=1.86, ax=1.75, az0=-1.2, az1=1.4)


def awning(m, R, k, lod):
    """The canvas over the frame: sagging between the bars, a valance hanging on all four sides."""
    c = ST
    reg = R["canvas%d" % k]
    nx, nz = ((12, 5), (4, 2), (1, 1))[lod]
    xs = cuts(-c["ax"], c["ax"], reg.wm, nx) if lod < 2 else [-c["ax"], 0.0, c["ax"]]
    if lod == 1:
        xs = [-c["ax"], -1.28, 0.0, 1.28, c["ax"]]
    zs = [c["az0"] + (c["az1"] - c["az0"]) * i / nz for i in range(nz + 1)]
    rng = np.random.default_rng(9200 + k)
    ph = rng.uniform(0, 6, 4)

    def Y(x, z):
        t = (z - c["az0"]) / (c["az1"] - c["az0"])
        y = c["yb"] + 0.06 + (c["yf"] - c["yb"]) * min(1.0, t * 1.02)
        if lod < 2:
            bay = math.sin(math.pi * min(1.0, abs(x) / 1.64)) ** 2  # two bays, a bar down the middle
            y -= (0.055 + 0.02 * math.sin(ph[0])) * bay * math.sin(math.pi * t)
            y += 0.010 * math.sin(7 * x + ph[1]) * math.sin(math.pi * t) + 0.006 * math.sin(11 * x + 5 * z + ph[2])
        return y
    G = [[V(x, Y(x, z), z) for x in xs] for z in zs]
    U = [mirror(x, reg.wm) for x in xs]
    vlen = math.hypot(c["az1"] - c["az0"], c["yb"] - c["yf"])
    Vv = [mirror(0.02 + vlen * i / nz, reg.hm) for i in range(nz + 1)]
    if lod == 2:
        sheet(m, reg, G, U, [0.0, reg.hm], UP, two=True)
    elif lod == 1:
        sheet(m, reg, G, U, [0.0, reg.hm, 0.1], UP, two=True)
    else:
        # (rows that end where the region turns round)
        sheet(m, reg, G, U, Vv, UP, two=True)
    # the valance: a hem of canvas hanging, moved by the wind
    sides = [(G[-1], V(0, 0, 1), xs), (G[0], V(0, 0, -1), xs), ([g[0] for g in G], V(-1, 0, 0), zs), ([g[-1] for g in G], V(1, 0, 0), zs)]
    for i, (row, out, along) in enumerate(sides[:1] if lod == 2 else sides):
        pts, us = [], []
        nsub = 3 if (lod == 0 and i == 0) else 1
        for a in range(len(row) - 1):
            for b in range(nsub):
                t = b / nsub
                pts.append(row[a] * (1 - t) + row[a + 1] * t)
                us.append(mirror(along[a] * (1 - t) + along[a + 1] * t, reg.wm))
        pts.append(row[-1])
        us.append(mirror(along[-1], reg.wm))
        drop = 0.20 if i == 0 else 0.16
        low = [p - UP * (drop + (0.012 * math.sin(9 * j + i) if lod == 0 else 0)) + out * ((0.018 * math.sin(2.1 * j + i) - 0.012) if lod == 0 else 0.0) for j, p in enumerate(pts)]
        sheet(m, reg, [low, pts], us, [0.0, drop], out, two=True)


def heap_uv(reg, fx, fz):
    return reg.uv(reg.wm * fx, reg.hm * (1 - fz))


def crate_box(m, R, key, w, d, h, fill, lod, rng, tag=True, n=11):
    """An open crate w x d x h full of `fill`: its middle at the origin's foot."""
    reg = R[key]
    t = 0.014
    sides = ((V(-w / 2, 0, d / 2), V(w / 2, 0, d / 2)), (V(w / 2, 0, d / 2), V(w / 2, 0, -d / 2)), (V(w / 2, 0, -d / 2), V(-w / 2, 0, -d / 2)), (V(-w / 2, 0, -d / 2), V(-w / 2, 0, d / 2)))
    for i, (a, b) in enumerate(sides):
        o = unit(np.cross(b - a, UP)) * -1.0
        o = o if np.dot(o, a + b) > 0 else -o
        ln = float(np.linalg.norm(b - a))
        u0, u1 = (0.0, reg.wm) if i % 2 == 0 else (0.5 * (reg.wm - ln), 0.5 * (reg.wm + ln))
        if lod == 0 or i != 2:
            m.poly([a, b, b + UP * h, a + UP * h], [reg.uv(u0, 0), reg.uv(u1, 0), reg.uv(u1, reg.hm), reg.uv(u0, reg.hm)], o)
        if lod == 0:
            ia, ib = a * (1 - 2 * t / w) - o * 0, b * (1 - 2 * t / w)
            ia, ib = ia * V(1, 0, 1), ib * V(1, 0, 1)
            m.poly([a + UP * h, b + UP * h, ib + UP * h, ia + UP * h], [reg.uv(u0, reg.hm - 0.012), reg.uv(u1, reg.hm - 0.012), reg.uv(u1, reg.hm - 0.002), reg.uv(u0, reg.hm - 0.002)], UP)
            m.poly([ia + UP * (h - 0.05), ib + UP * (h - 0.05), ib + UP * h, ia + UP * h], [reg.uv(u0, reg.hm - 0.05), reg.uv(u1, reg.hm - 0.05), reg.uv(u1, reg.hm), reg.uv(u0, reg.hm)], -o)
    if fill is None:
        return
    hp = R["heap_" + fill]
    _, r, kind = FRUIT[fill]
    ih = 0.04 if kind != "leaf" else 0.06
    iw, idp = w / 2 - t, d / 2 - t
    if lod == 0:
        gx, gz = [-1, -0.5, 0.5, 1], [-1, -0.4, 0.4, 1]
    else:
        gx, gz = [-1, 0.1, 1], [-1, 1]
    H = lambda fx, fz: h - 0.035 + ih * (1 - fx * fx) ** 0.5 * (1 - fz * fz) ** 0.5 + (rng.uniform(-0.006, 0.006) if abs(fx) < 1 else 0)  # noqa: E731
    G = [[V(fx * iw, H(fx, fz) + (0.012 if lod else 0.0), fz * idp) for fx in gx] for fz in gz[::-1]]
    sheet(m, hp, G, [hp.wm * (0.5 + 0.5 * f) for f in gx], [hp.hm * (0.5 + 0.5 * f) for f in gz], UP)
    if lod:
        return
    # some of them standing out of the heap, whole
    if kind == "leaf":
        for cx, cz in ((-0.5, 0.45), (0.45, 0.5), (0.0, -0.45)):
            head(m, hp, V(cx * iw, H(0.3, 0.3) - 0.01, cz * idp), 0.095, rng)
        return
    k = 0
    tries = 0
    done = []
    while k < n and tries < 300:
        tries += 1
        fx, fz = rng.uniform(-0.85, 0.85), rng.uniform(-0.82, 0.82)
        p = V(fx * iw, H(fx, fz) - r * 0.12, fz * idp)
        if any(np.linalg.norm(p - q) < r * (1.75 if kind != "long" else 1.3) for q in done):
            continue
        done.append(p)
        k += 1
        ball(m, R, fill, p, r * rng.uniform(0.92, 1.08), rng, long=(kind == "long"))


def ball(m, R, fruit, c, r, rng, long=False, n=5):
    """The upper half of a fruit showing out of the heap, its skin a patch of the heap's own region."""
    a = rng.uniform(0, PI2)
    if long:
        a = rng.normal(0, 0.25)
        e1, e2 = V(math.cos(a), rng.uniform(-0.1, 0.15), math.sin(a)) * 2.0, V(-math.sin(a), 0, math.cos(a)) * 0.62
        n = 6
    else:
        e1, e2 = V(math.cos(a), 0, math.sin(a)), V(-math.sin(a), 0, math.cos(a))
    reg = R["skins"]
    u0, v0, kk = 0.03 + 0.06 * FRUITS.index(fruit), 0.03, 0.027
    rg = []
    for rr, y in ((1.0, 0.1), (0.62, 0.74)):
        rg.append([(c + r * rr * (e1 * math.cos(PI2 * j / n) + e2 * math.sin(PI2 * j / n)) + UP * r * y * (0.62 if long else 1.0), rr, PI2 * j / n, y) for j in range(n)])
    nr = lambda q, y: unit((q - c) * V(1, 0, 1) / (np.linalg.norm((q - c) * V(1, 0, 1)) + 1e-9) * math.cos(y * 1.3) + UP * (0.15 + math.sin(y * 1.3)))  # noqa: E731
    T = lambda rr, t: reg.uv(u0 + kk * rr * math.cos(t), v0 + kk * rr * math.sin(t))  # noqa: E731
    for j in range(n):
        q = (j + 1) % n
        A, B_, C, D_ = rg[0][j], rg[0][q], rg[1][q], rg[1][j]
        nn = [nr(A[0], 0), nr(B_[0], 0), nr(C[0], 0.74), nr(D_[0], 0.74)]
        m.poly([A[0], B_[0], C[0], D_[0]], [T(1, A[2]), T(1, B_[2] if q else PI2), T(0.6, C[2] if q else PI2), T(0.6, D_[2])], nn[0] + nn[1] + nn[2] + nn[3], nn)
    m.poly([q[0] for q in rg[1]], [T(0.6, q[2]) for q in rg[1]], UP, [unit(nr(q[0], 0.74) + 0.8 * UP) for q in rg[1]])


def head(m, reg, c, r, rng):
    """A lettuce: a low frilled dome."""
    n = 7
    a0 = rng.uniform(0, 6)
    secs = []
    for rr, y in ((1.0, 0.02), (0.86, 0.42), (0.4, 0.5)):
        secs.append([c + V(r * rr * (1 + 0.12 * rng.normal()) * math.cos(a0 + PI2 * j / n), r * (y + 0.12 * rng.normal()), r * rr * math.sin(a0 + PI2 * j / n)) for j in range(n)])
    cu, cv = (0.1, 0.09) if rng.uniform() < 0.5 else (0.21, 0.25)
    T = lambda p: reg.uv(cu + (p[0] - c[0]) * 1.0, cv + (p[2] - c[2]) * 0.95)  # noqa: E731
    for A, B_ in zip(secs, secs[1:]):
        for j in range(n):
            q = (j + 1) % n
            P = [A[j], A[q], B_[q], B_[j]]
            nn = [unit((p - c) + UP * r * 0.4) for p in P]
            m.poly(P, [T(p) for p in P], nn[0] + nn[1] + nn[2] + nn[3], nn)
    m.poly(secs[-1], [T(p) for p in secs[-1]], UP)


def tag_at(m, R, p, yaw=0.0):
    e = V(math.cos(yaw), 0, -math.sin(yaw)) * 0.05
    b = V(math.sin(yaw), 0, math.cos(yaw))
    card(m, R["tag"], p - e, p + e, p + e + UP * 0.075 - b * 0.02, p - e + UP * 0.075 - b * 0.02)


def bowed(p0, p1, dn, n):
    return [p0 + (p1 - p0) * i / n - UP * dn * 4 * (i / n) * (1 - i / n) for i in range(n + 1)]


def stall_build(R, k, lod=0):
    m = Mesh(9200 + k)
    rng = np.random.default_rng(9210 + k)
    c = ST
    awning(m, R, k, lod)
    gv = R["galv"]
    ty, tx, z0, z1 = 0.86, 1.45, -0.35, 0.75
    cl = R["cloth%d" % k]
    if lod == 2:
        for x in (-c["hx"], c["hx"]):
            for z, y in ((c["zb"], c["yb"]), (c["zf"], c["yf"])):
                card(m, gv, V(x - 0.03, -FOOT, z), V(x + 0.03, -FOOT, z), V(x + 0.03, y, z), V(x - 0.03, y, z), (0.1, 0.1, 0.4, 1))
        for s, z in ((1, z1), (-1, z0)):
            m.poly([V(-s * tx, 0.14, z), V(s * tx, 0.14, z), V(s * tx, ty, z), V(-s * tx, ty, z)], [cl.uv(0, 0), cl.uv(cl.wm, 0), cl.uv(cl.wm, cl.hm), cl.uv(0, cl.hm)], V(0, 0, s))
        ks = ("tomato", "lettuce")
        for i, f in enumerate(ks):
            hp = R["heap_" + f] if k == 0 else (R["loaf"], R["cheese"])[i]
            xa, xb = -1.3 + 1.3 * i, -1.3 + 1.3 * (i + 1)
            m.poly([V(xa, ty + 0.06, 0.62), V(xb, ty + 0.06, 0.62), V(xb, ty + 0.3, -0.25), V(xa, ty + 0.3, -0.25)], [hp.uv(0, 0), hp.uv(hp.wm, 0), hp.uv(hp.wm, hp.hm), hp.uv(0, hp.hm)], UP)
        return m
    # the frame: square steel tube, the front legs shorter, bars along and across, feet
    for x in (-c["hx"], c["hx"]):
        for z, y in ((c["zb"], c["yb"]), (c["zf"], c["yf"])):
            bar(m, gv, V(x, -FOOT, z), V(x, y + 0.02, z), 0.04, 0.04, up=V(0, 0, 1), bev=0, caps=(False, False), vert=True, l0=0.0)
    if lod == 0:
        for z, y in ((c["zb"], c["yb"]), (c["zf"], c["yf"])):
            bar(m, gv, V(-c["hx"], y, z), V(c["hx"], y, z), 0.035, 0.035, bev=0, caps=(False, False), vert=True)
        for x in (-c["hx"], 0.0, c["hx"]):
            bar(m, gv, V(x, c["yb"] - 0.005, c["zb"]), V(x, c["yf"] - 0.005, c["zf"]), 0.03, 0.03, bev=0, caps=(False, False), vert=True)
        for sx in (-1, 1):  # knee braces
            for z, y, dz in ((c["zf"], c["yf"], -0.4), (c["zb"], c["yb"], 0.4)):
                pole(m, gv, V(sx * c["hx"], y - 0.45, z), V(sx * c["hx"], y - 0.06, z + dz), 0.011, 4)
            for z in (c["zb"], c["zf"]):  # a paving slab on each foot
                m.box(R["conc"], (sx * c["hx"] - 0.15, -0.02, z - 0.15), (sx * c["hx"] + 0.15, 0.045, z + 0.15), grain=None, end=R["conc"], skip="-y")
    # the table: boards on trestles under a cloth that hangs in folds
    nf = 22 if lod == 0 else 2
    xs = [-tx + 2 * tx * i / nf for i in range(nf + 1)]
    F = lambda x, a: a * (0.016 * math.sin(9.5 * x + 0.7 * k) + 0.012 * math.sin(17 * x + 1.3) + 0.012)  # noqa: E731
    G = [[V(x, 0.13 + (0.012 * math.sin(5 * x) if lod == 0 else 0), z1 + 0.035 + F(x, 1.5)) for x in xs], [V(x, ty - 0.04, z1 + 0.014 + F(x, 0.35)) for x in xs], [V(x, ty, z1) for x in xs]]
    if lod:
        G = [G[0], G[2]]
    U = [mirror(x + tx, cl.wm) for x in xs]
    sheet(m, cl, G, U, [0.0, 0.67, 0.70] if lod == 0 else [0.0, 0.70], V(0, 0, 1), two=(lod == 0))
    m.poly([V(-tx, ty, z1), V(0, ty, z1), V(0, ty, z0), V(-tx, ty, z0)], [cl.uv(0, 0.2), cl.uv(cl.wm, 0.2), cl.uv(cl.wm, cl.hm), cl.uv(0, cl.hm)], UP)
    m.poly([V(0, ty, z1), V(tx, ty, z1), V(tx, ty, z0), V(0, ty, z0)], [cl.uv(cl.wm, 0.2), cl.uv(0, 0.2), cl.uv(0, cl.hm), cl.uv(cl.wm, cl.hm)], UP)
    for s in (-1, 1):
        zs = [z1, z1 - 0.28, z1 - 0.55, z1 - 0.8, z0] if lod == 0 else [z1, z0]
        G = [[V(s * (tx + 0.03 + (0.02 * math.sin(3.7 * i + s) if lod == 0 and 0 < i < 4 else 0)), 0.14, z + (0.035 if i == 0 else 0)) for i, z in enumerate(zs)], [V(s * tx, ty, z) for z in zs]]
        sheet(m, cl, G, [z1 - z for z in zs], [0.0, 0.70], V(s, 0, 0), two=(lod == 0))
    pw = R["crate"]
    if lod == 0:
        m.box(pw, (-tx, ty - 0.035, z0 - 0.004), (tx, ty - 0.004, z0 + 0.03), grain="x", skip="+y+z-x+x")
        for x in (-1.1, 0.0, 1.1):  # the trestles behind
            for dx in (-0.18, 0.18):
                bar(m, R["postwood"], V(x + dx * 1.3, 0.0, z0 + 0.12), V(x + dx * 0.3, ty - 0.04, z0 + 0.12), 0.05, 0.03, up=V(0, 0, 1), bev=0, caps=(False, False), vert=True)
    if k == 0:
        front = ("tomato", "lettuce", "orange", "aubergine", "apple")
        back = ("potato", "carrot", "courgette", "lemon", "onion")
        for i in range(5):
            x = -1.14 + 0.57 * i
            for row, (f, z, y, tl) in enumerate(((front[i], 0.50, ty + 0.045, 0.20), (back[i], 0.075, ty + 0.17, 0.24))):
                t = Mesh(9220 + 10 * i + row)
                crate_box(t, R, "plastic" if (i + 2 * row) % 3 == 1 else "crate", 0.50, 0.38, 0.13, f, lod, rng, n=12 if row == 0 else 4)
                into(m, t, rot_y(rng.uniform(-0.05, 0.05)) @ rot_x(tl), (x + rng.uniform(-0.015, 0.015), y, z))
            if lod == 0 and i != 2:
                tag_at(m, R, V(x + rng.uniform(-0.1, 0.1), ty + 0.19, 0.60), rng.uniform(-0.2, 0.2))
        for x in (-0.57 * 2, 0.0, 0.57 * 2) if lod == 0 else ():  # what the back row stands on
            m.box(pw, (x - 0.25, ty, -0.12), (x + 0.25, ty + 0.1, 0.24), grain="x", skip="-y")
        if lod == 0:  # empties and a full one on the ground beside it
            for i, (x, y, z, a, f) in enumerate(((1.12, 0.0, -0.75, 0.2, "potato"), (0.5, 0.0, -0.8, -0.1, "onion"))):
                t = Mesh(9280 + i)
                crate_box(t, R, "crate", 0.50, 0.36, 0.13, f, 0, rng, n=0)
                into(m, t, rot_y(a), (x, y, z))
    else:
        goods_bread(m, R, lod, rng, ty)
    return m


def disc_cheese(m, R, c, r, h, kind, n, cut=False):
    reg = R["cheese"]
    a0 = 0.6
    ang = [a0 + (PI2 - (0.9 if cut else 0.0)) * j / n for j in range(n + 1)]
    P = [V(r * math.sin(a), 0, r * math.cos(a)) for a in ang]
    u0 = 0.2 * kind + 0.005
    for j in range(n):
        ua, ub = u0 + 0.19 * (j % 3) / 3, u0 + 0.19 * ((j % 3) + 1) / 3
        na, nb = unit(P[j]), unit(P[j + 1])
        m.poly([c + P[j], c + P[j + 1], c + P[j + 1] + UP * h, c + P[j] + UP * h], [reg.uv(ua, 0.02), reg.uv(ub, 0.02), reg.uv(ub, 0.02 + h), reg.uv(ua, 0.02 + h)], na + nb, [na, nb, unit(nb + UP * 0.5), unit(na + UP * 0.5)])
    T = lambda p: reg.uv(u0 + 0.095 + 0.09 * p[0] / r, 0.1 + 0.09 * p[2] / r)  # noqa: E731
    for j in range(n):
        m.poly([c + UP * h, c + P[j] + UP * h, c + P[j + 1] + UP * h], [T(V(0, 0, 0)), T(P[j]), T(P[j + 1])], UP)
    if cut:
        for q, o in ((P[0], 1), (P[-1], -1)):
            m.poly([c, c + q, c + q + UP * h, c + UP * h], [reg.uv(0.605, 0.02), reg.uv(0.605 + min(r, 0.19), 0.02), reg.uv(0.605 + min(r, 0.19), 0.02 + h), reg.uv(0.605, 0.02 + h)], np.cross(UP, q) * o * -1)


def loaf(m, R, c, rx, rz, h, yaw, baton, n=8):
    reg = R["loaf"]
    M = rot_y(yaw)
    secs = []
    for f, y in ((0.94, 0.0), (1.0, 0.35), (0.72, 0.82)):
        secs.append([V(rx * f * math.cos(PI2 * j / n), h * y, rz * f * math.sin(PI2 * j / n)) for j in range(n)])
    sq = lambda p: 1.0 - 0.45 * p[1] / h  # noqa: E731
    T = (lambda p: reg.uv(0.5 + 0.18 * sq(p) * p[0] / rx, 0.15 + 0.13 * sq(p) * p[2] / rz)) if baton else (lambda p: reg.uv(0.15 + 0.135 * sq(p) * p[0] / rx, 0.15 + 0.135 * sq(p) * p[2] / rz))
    N = lambda p: unit(p / V(rx * rx, h * h * 1.2, rz * rz) + V(0, 0.15 / h, 0))  # noqa: E731
    for A, B_ in zip(secs, secs[1:]):
        for j in range(n):
            q = (j + 1) % n
            P = [A[j], A[q], B_[q], B_[j]]
            nn = [M @ N(p) for p in P]
            m.poly([c + M @ p for p in P], [T(p) for p in P], nn[0] + nn[1] + nn[2] + nn[3], nn)
    top = V(0, h, 0)
    for j in range(n):
        q = (j + 1) % n
        m.poly([c + M @ secs[2][j], c + M @ secs[2][q], c + M @ top], [T(secs[2][j]), T(secs[2][q]), T(top)], UP, [M @ N(secs[2][j]), M @ N(secs[2][q]), UP])


def goods_bread(m, R, lod, rng, ty):
    """Bread, cheeses, jars and flowers."""
    if lod == 0:
        # country loaves on a board, batons standing in a crate and lying on the cloth
        m.box(R["crate"], (-1.40, ty, 0.02), (-0.52, ty + 0.022, 0.70), grain="x", skip="-y")
        for i, (x, z) in enumerate(((-1.24, 0.53), (-0.96, 0.54), (-0.70, 0.50), (-1.11, 0.24), (-0.82, 0.25))):
            loaf(m, R, V(x, ty + 0.022, z), 0.125 * rng.uniform(0.95, 1.1), 0.11, 0.085, rng.uniform(-0.6, 0.6), False)
        for i, (x, z) in enumerate(((-1.0, 0.40), (-0.74, 0.37))):
            loaf(m, R, V(x, ty + 0.10, z), 0.12, 0.105, 0.08, rng.uniform(-0.6, 0.6), False)
        t = Mesh(9291)
        crate_box(t, R, "crate", 0.62, 0.26, 0.17, None, 0, rng)
        for j in range(7):
            loaf(t, R, V(-0.02 + rng.uniform(-0.01, 0.01), 0.10 + 0.042 * (j % 2), -0.085 + 0.028 * j), 0.29, 0.034, 0.05, rng.normal(0, 0.03), True, 6)
        into(m, t, rot_y(0.05), (-1.02, ty + 0.0, -0.17))
        # cheeses, some stacked, one cut
        for x, z, y, r, h, kd, ct in ((-0.27, 0.52, 0, 0.14, 0.075, 0, True), (0.05, 0.50, 0, 0.11, 0.06, 1, False), (0.05, 0.50, 0.06, 0.105, 0.055, 1, False), (-0.22, 0.17, 0, 0.17, 0.10, 2, False), (-0.22, 0.17, 0.10, 0.155, 0.09, 0, False),
                                      (0.16, 0.20, 0, 0.13, 0.09, 1, True)):
            disc_cheese(m, R, V(x, ty + y, z), r, h, kd, 10, ct)
        # jars in ranks on a step
        m.box(R["crate"], (0.40, ty, -0.02), (0.98, ty + 0.10, 0.28), grain="x", skip="-y")
        jr = R["jars"]
        for row, (y, z) in enumerate(((ty, 0.55), (ty, 0.43), (ty + 0.10, 0.20), (ty + 0.10, 0.08))):
            for i in range(5):
                kd = (i // 2 + row) % 6
                x, r, h = 0.47 + 0.11 * i + rng.uniform(-0.006, 0.006), 0.041, 0.105
                q0 = rng.uniform(-0.3, 0.3)
                pts = [V(x + r * math.sin(q0 + PI2 * j / 6), y, z + r * math.cos(q0 + PI2 * j / 6)) for j in range(6)]
                for j in range(6):
                    if row in (1, 3) and j in (2, 3):  # (never seen: another row behind, or the seller's side)
                        pass
                    a, b = pts[j], pts[(j + 1) % 6]
                    na, nb = unit((a - V(x, y, z))), unit((b - V(x, y, z)))
                    ua, ub = 0.09 * kd + 0.045 * (j % 2), 0.09 * kd + 0.045 * (j % 2 + 1)
                    m.poly([a, b, b + UP * h, a + UP * h], [jr.uv(ua + 0.001, 0.0), jr.uv(ub - 0.001, 0.0), jr.uv(ub - 0.001, 0.11), jr.uv(ua + 0.001, 0.11)], na + nb, [na, nb, nb, na])
                m.poly([p + UP * h for p in pts], [jr.uv(0.09 * kd + 0.03 + 0.4 * (p[0] - x), 0.102) for p in pts], UP)
        for x, z in ((-0.96, 0.68), (0.05, 0.64), (0.7, 0.66), (-0.3, 0.69)):
            tag_at(m, R, V(x, ty + 0.002, z), rng.uniform(-0.2, 0.2))
        spots = [(1.18, 0.55, ty, 0, 0.1), (1.27, 0.20, ty, 1, 0.1), (1.12, -0.12, ty, 2, 0.1), (0.75, 1.02, 0.0, 1, 0.13), (1.05, 1.0, 0.0, 0, 0.13), (1.32, 0.98, 0.0, 2, 0.13)]
    else:
        lf, ch, jr = R["loaf"], R["cheese"], R["jars"]
        for reg, xa, xb, y0, y1, fr in ((lf, -1.40, -0.52, 0.06, 0.13, (0, 0, 0.43, 1)), (ch, -0.42, 0.30, 0.09, 0.15, (0.0, 0, 1, 1))):
            m.poly([V(xa, ty + y0, 0.68), V(xb, ty + y0, 0.68), V(xb, ty + y1, 0.0), V(xa, ty + y1, 0.0)], [reg.uv(fr[0] * reg.wm, 0), reg.uv(fr[2] * reg.wm, 0), reg.uv(fr[2] * reg.wm, reg.hm), reg.uv(fr[0] * reg.wm, reg.hm)], UP)
            for s in (1, -1):
                z = 0.68 if s > 0 else 0.0
                m.poly([V(xa, ty, z), V(xb, ty, z), V(xb, ty + (y0 if s > 0 else y1), z), V(xa, ty + (y0 if s > 0 else y1), z)], [reg.uv(0, 0), reg.uv(fr[2] * reg.wm, 0), reg.uv(fr[2] * reg.wm, 0.08), reg.uv(0, 0.08)], V(0, 0, s))
        for z, y in ((0.55, 0.0), (0.20, 0.10)):
            card(m, jr, V(0.42, ty + y, z), V(0.96, ty + y, z), V(0.96, ty + y + 0.105, z), V(0.42, ty + y + 0.105, z))
        spots = [(1.18, 0.45, ty, 0, 0.1), (1.2, -0.05, ty, 1, 0.1), (0.8, 1.02, 0.0, 1, 0.13), (1.2, 1.0, 0.0, 2, 0.13)]
    fl = R["flowers"]
    for x, z, y, kd, r in spots:  # galvanised buckets of cut flowers
        n = 8 if lod == 0 else 4
        h = 0.2 if y > 0 else 0.27
        gv = R["galv"]
        y = y - (0.02 if y == 0 else 0)
        for j in range(n):
            a, b = PI2 * j / n, PI2 * (j + 1) / n
            na, nb = V(math.sin(a), -0.2, math.cos(a)), V(math.sin(b), -0.2, math.cos(b))
            m.poly([V(x, y, z) + r * 0.78 * na * V(1, 0, 1), V(x, y, z) + r * 0.78 * nb * V(1, 0, 1), V(x, y + h, z) + r * nb * V(1, 0, 1), V(x, y + h, z) + r * na * V(1, 0, 1)],
                   [gv.uv(0.24 * j / n, 0.6), gv.uv(0.24 * (j + 1) / n, 0.6), gv.uv(0.24 * (j + 1) / n, 0.6 + h), gv.uv(0.24 * j / n, 0.6 + h)], unit(na) + unit(nb), [unit(na), unit(nb), unit(nb), unit(na)])
        for q in range(3 if lod == 0 else 1):
            a = q * math.pi / 3 + 0.2 + x
            e = V(math.cos(a), 0, math.sin(a)) * 0.17 * (r / 0.11)
            b, tp = V(x, y + h * 0.55, z), V(x, y + h * 0.55 + 0.4 * (r / 0.11), z)
            u0 = kd / 3
            card(m, fl, b - e, b + e, tp + e, tp - e, (u0 if q % 2 == 0 else u0 + 1 / 3, 0, u0 + 1 / 3 if q % 2 == 0 else u0, 1))
# ----------------------------------------------------------------------------------------------
# signs: the col's, and Utah's
# ----------------------------------------------------------------------------------------------
def paint_alu(L):
    """The back of a road sign: dull rolled aluminium, water marks, a dusty film."""
    g = L.noise(0.01, 0.4, 1.0)
    L.put(ONE(L), rgb(148, 151, 152) * (1 + 0.035 * g + 0.05 * L.noise(0.3, beta=2.2))[..., None], 0.0, 0.5, 1.0)
    L.tint(ss(0.3, 1.7, L.noise(0.04, 0.4, 1.7)), rgb(116, 112, 104), 0.4)
    L.tint(ss(1.0, 1.9, L.noise(0.1, beta=1.8)), rgb(188, 190, 188), 0.4)


def sticker(L, x, y, r, cols, k):
    """A club's round sticker years on: a ring and a field gone pale, torn here and there, nothing left to read."""
    d = np.hypot(L.X - x, L.Y - y) / r
    tear = ss(1.1, 1.3, L.noise(0.03, beta=1.6))
    m = ss(1.03, 0.97, d) * (1 - tear)
    L.shade(ss(1.12, 1.0, d) * (1 - m) * 0.6, 0.3)
    a, b = (mix(np.asarray(c, np.float32), rgb(206, 204, 194), 0.35) for c in cols)
    c = np.where((d > 0.72)[..., None], a, b)
    ang = L.rng.uniform(0, 3)
    blob = ss(0.2, 0.9, L.noise(0.03, 0.02, 2.0)) * (d < 0.6)
    c = mix(c, a * 0.8, 0.5 * blob) if k % 2 else mix(c, a, 0.7 * (np.abs((L.X - x) * math.cos(ang) + (L.Y - y) * math.sin(ang)) < 0.22 * r) * (d < 0.72))
    L.put(m, c, L.hgt + 0.0003, 0.5)


def paint_col(L):
    """The board at the top of the pass: brown, a white line round it, the name and the height; years of sun, and of
    cycling clubs' stickers."""
    big = L.noise(0.6, beta=2.2)
    L.put(ONE(L), rgb(94, 58, 38) * (1 + 0.05 * big)[..., None], 0.0, 0.42, 1.0)
    L.tint(ss(-0.5, 1.6, L.noise(0.5, 0.3, 2.2)), rgb(134, 100, 76), 0.35)  # chalked by the sun
    w = rgb(222, 218, 206)
    rim = L.rect(0.022, 0.022, L.wm - 0.022, L.hm - 0.022, 0.8) * (1 - L.rect(0.040, 0.040, L.wm - 0.040, L.hm - 0.040, 0.8))
    m = np.maximum(rim, np.maximum(words(L, "Col des Marmottes", L.wm / 2, 0.505, 0.112, 0.90, 600), words(L, "alt. 1846 m", L.wm / 2, 0.245, 0.092, 0.96, 560)))
    L.put(m * (1 - 0.8 * ss(1.7, 2.1, L.noise(0.02, beta=1.4))), w * (1 + 0.04 * big)[..., None], 0.0002, 0.45)
    pal = [(rgb(40, 74, 130), rgb(212, 196, 90)), (rgb(168, 44, 40), rgb(224, 220, 210)), (rgb(46, 104, 62), rgb(222, 222, 214)), (rgb(210, 130, 40), rgb(60, 60, 66)), (rgb(224, 222, 214), rgb(176, 60, 60)),
           (rgb(36, 40, 52), rgb(120, 150, 190)), (rgb(206, 186, 60), rgb(50, 80, 120)), (rgb(150, 60, 110), rgb(226, 220, 212))]
    for k, (x, y, rr) in enumerate(((0.13, 0.13, 0.042), (0.235, 0.115, 0.036), (0.17, 0.225, 0.034), (1.36, 0.14, 0.045), (1.27, 0.10, 0.030), (1.375, 0.255, 0.034), (1.21, 0.185, 0.032), (0.105, 0.665, 0.036), (1.30, 0.675, 0.033))):
        sticker(L, x, y, rr, pal[k % len(pal)], k)
    L.tint(ss(0.4, 1.8, L.noise(0.03, 0.4, 1.7)), rgb(120, 106, 88), 0.3)
    L.tint(ss(0.12, 0.0, L.Y) * ss(-0.5, 1.0, L.noise(0.08, beta=1.6)), DIRT, 0.35)
    for x in (0.25, 1.25):
        for y in (0.13 + 0.05, 0.62):
            L.put(L.discs([(x, y, 0.009)], 0.8), rgb(160, 160, 156), 0.002, 0.4)
    edge(L, 0.3, 0.008)


def paint_mile(L):
    """MILE 47: white on green sheeting."""
    L.put(ONE(L), rgb(14, 98, 66) * (1 + 0.04 * L.noise(0.2, beta=2.0))[..., None], 0.0, 0.32, 1.0)
    w = rgb(226, 228, 220)
    rim = L.rect(0.008, 0.008, L.wm - 0.008, L.hm - 0.008, 0.7) * (1 - L.rect(0.017, 0.017, L.wm - 0.017, L.hm - 0.017, 0.7))
    m = np.maximum(rim, np.maximum(words(L, "MILE", L.wm / 2, 0.615, 0.075, 0.82, 600), np.maximum(words(L, "4", L.wm / 2, 0.42, 0.19, 0.9, 560), words(L, "7", L.wm / 2, 0.165, 0.19, 0.9, 560))))
    L.put(m, w, 0.0002, 0.35)
    L.tint(ss(-0.4, 1.6, L.noise(0.3, beta=2.0)), rgb(96, 140, 116), 0.22)
    L.tint(ss(0.2, 0.0, L.Y) * ss(-0.6, 1.0, L.noise(0.06, beta=1.6)), rgb(150, 96, 66), 0.4)  # red dust
    for y in (0.075, L.hm - 0.045):
        L.put(L.discs([(L.wm / 2, y - 0.028, 0.008)], 0.8), rgb(168, 168, 164), 0.002, 0.4)
    L.shade(L.discs([(0.052, 0.31, 0.007)], 1.0), 0.6)  # (somebody's .22)
    edge(L, 0.25, 0.005)


SF = 0.72  # the diamond's side


def paint_fall(L):
    """The falling-rocks warning, drawn upright on its diamond (the region is the diamond's square, turned 45 degrees)."""
    L.put(ONE(L), rgb(222, 164, 22) * (1 + 0.035 * L.noise(0.3, beta=2.0))[..., None], 0.0, 0.32, 1.0)
    q = math.sqrt(0.5)
    T = lambda x, y: (L.wm / 2 + (x + y) * q, L.hm / 2 + (y - x) * q)  # the sign's own right and up into the region  # noqa: E731
    blk = L.rect(0.014, 0.014, L.wm - 0.014, L.hm - 0.014, 0.7) * (1 - L.rect(0.028, 0.028, L.wm - 0.028, L.hm - 0.028, 0.7))
    cliff = [(-0.27, -0.15), (-0.27, 0.10), (-0.21, 0.20), (-0.15, 0.225), (-0.115, 0.15), (-0.12, 0.09), (-0.06, 0.05), (-0.055, -0.02), (-0.015, -0.06), (0.0, -0.11), (0.05, -0.15)]
    blk = np.maximum(blk, poly_mask(L, [T(*p) for p in cliff]))
    rng = np.random.default_rng(5)
    for x, y, rr in ((-0.03, 0.19, 0.035), (0.035, 0.115, 0.045), (0.06, 0.02, 0.032), (0.13, 0.055, 0.026), (0.115, -0.06, 0.042), (0.19, -0.115, 0.030), (0.045, 0.21, 0.018), (0.24, -0.05, 0.018)):
        n = 7
        blk = np.maximum(blk, poly_mask(L, [T(x + rr * rng.uniform(0.8, 1.15) * math.cos(PI2 * k / n), y + rr * rng.uniform(0.8, 1.15) * math.sin(PI2 * k / n)) for k in range(n)]))
    blk = np.maximum(blk, poly_mask(L, [T(-0.27, -0.185), T(0.27, -0.185), T(0.27, -0.165), T(-0.27, -0.165)]))
    L.put(blk, rgb(26, 26, 27), 0.0002, 0.4)
    L.tint(ss(-0.4, 1.6, L.noise(0.35, beta=2.0)), rgb(222, 190, 104), 0.3)
    up = (L.X + L.Y - L.wm) * q  # height on the sign
    L.tint(ss(-0.15, -0.5, up) * ss(-0.8, 0.8, L.noise(0.1, beta=1.6)), rgb(160, 100, 66), 0.4)
    for y in (0.40, -0.40):
        x_, y_ = T(0, y)
        L.put(L.discs([(x_, y_, 0.010)], 0.8), rgb(150, 150, 146), 0.002, 0.4)
    for x, y in ((0.21, 0.13), (-0.05, -0.31)):  # shot at
        x_, y_ = T(x, y)
        L.shade(L.discs([(x_, y_, 0.013)], 1.2), 0.4)
        L.put(L.discs([(x_, y_, 0.006)], 0.8), rgb(40, 34, 30), -0.003, 0.8)
    edge(L, 0.25, 0.006)


def paint_uchannel(L):
    """A rolled-steel U-channel sign post: weathered green-grey, holed every inch up its web (the ground 0.3 m up)."""
    galv(L, 0.2)
    L.col = mix(L.col, rgb(116, 118, 110), 0.6)
    L.tint(ss(0.6, 1.8, L.noise(0.03, 0.3, 1.6)), RUST, 0.55)
    hole = L.discs([(L.wm / 2, 0.0254 * (i + 0.5), 0.0055) for i in range(int(L.hm / 0.0254))], 0.8)
    L.put(hole, rgb(24, 20, 18), -0.003, 0.9, 0.5)
    L.tint(ss(0.35, 0.0, L.Y - FOOT), rgb(140, 86, 58), 0.5)


def paint_perf(L):
    """Perforated square steel tube, 50 mm: one face, holed every 25 mm (the ground 0.3 m up)."""
    galv(L, 0.15)
    L.col = mix(L.col, ZINC * 0.9, 0.5)
    hole = L.discs([(L.wm / 2, 0.0254 * (i + 0.5), 0.0062) for i in range(int(L.hm / 0.0254))], 0.8)
    L.put(hole, rgb(22, 21, 20), -0.003, 0.9, 0.4)
    L.tint(ss(0.4, 1.8, L.noise(0.02, 0.3, 1.6)), rgb(110, 88, 70), 0.35)
    L.tint(ss(0.4, 0.0, L.Y - FOOT), rgb(146, 92, 62), 0.5)


def paint_delin(L):
    """A flexible white delineator post: chalky plastic, a strip of silver sheeting at the top, scuffed and dusty below."""
    L.put(ONE(L), rgb(212, 209, 198) * (1 + 0.04 * L.noise(0.3, beta=2.0))[..., None], 0.0, 0.6, 1.0)
    y = L.Y - FOOT
    ref = L.rect(0.012, FOOT + 0.92, L.wm - 0.012, FOOT + 1.14, 0.7)
    hx = 0.5 + 0.25 * np.sin(L.X * PI2 / 0.011) + 0.25 * np.sin((0.5 * L.X + 0.87 * L.Y) * PI2 / 0.011)
    L.put(ref, rgb(182, 188, 190) * (0.75 + 0.35 * hx)[..., None], 0.0005, 0.2)
    L.shade((1 - ref) * L.rect(0.008, FOOT + 0.915, L.wm - 0.008, FOOT + 1.145, 0.7), 0.3)
    L.tint(ss(0.55, 0.0, y + 0.15 * L.noise(0.06, 0.15, 1.8)), rgb(168, 116, 82), 0.65)
    L.tint(ss(0.8, 1.8, L.noise(0.03, 0.12, 1.6)), rgb(120, 112, 102), 0.2)
    edge(L, 0.2, 0.006)


region("alu", 0.75, 0.75, 70, paint_alu)
region("col", 1.5, 0.8, 196, paint_col)
region("mile", 0.254, 0.69, 210, paint_mile)
region("fall", SF, SF, 165, paint_fall)
region("uchan", 0.06, 1.8, 130, paint_uchannel)
region("perf", 0.05, 2.5, 120, paint_perf)
region("delin", 0.096, 1.5, 150, paint_delin)


def plate(m, face, back, pts, uvs, z, t, rim=0.006):
    """A sheet-metal sign: its face at z (towards +Z), its back t behind it, the sheet's edge between. pts: (x, y)."""
    F = [V(x, y, z) for x, y in pts]
    B_ = [V(x, y, z - t) for x, y in pts]
    m.poly(F, uvs, V(0, 0, 1))
    lo = np.min(pts, 0)
    sc = min(1.0, back.wm / (np.max(pts, 0)[0] - lo[0]), back.hm / (np.max(pts, 0)[1] - lo[1]))
    m.poly(B_, [back.uv((x - lo[0]) * sc, (y - lo[1]) * sc) for x, y in pts], V(0, 0, -1))
    c = sum(F) / len(F)
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        ln = min(back.wm, float(np.linalg.norm(F[i] - F[j])))
        m.poly([F[i], F[j], B_[j], B_[i]], [back.uv(0, 0.3), back.uv(ln, 0.3), back.uv(ln, 0.3 + rim), back.uv(0, 0.3 + rim)], (F[i] + F[j]) / 2 - c)


def hexbolt(m, reg, p, s, r=0.011, h=0.008):
    pts = [p + V(r * math.cos(PI2 * i / 6), r * math.sin(PI2 * i / 6), 0) for i in range(6)]
    top = [q + V(0, 0, s * h) for q in pts]
    m.poly(top, [reg.uv(0.1 + 0.2 * (q[0] - p[0]), 0.6 + 0.2 * (q[1] - p[1])) for q in top], V(0, 0, s))
    for i in range(6):
        j = (i + 1) % 6
        m.poly([pts[i], pts[j], top[j], top[i]], [reg.uv(0.1, 0.6), reg.uv(0.105, 0.6), reg.uv(0.105, 0.605), reg.uv(0.1, 0.605)], pts[i] + pts[j] - 2 * p)


def strip_post(m, reg, prof, y0, y1, closed, v0=0.0, two=False, top=None):
    """An upright section: the points (x, z) of its outline, each side taking the region's whole width."""
    n = len(prof)
    c = np.mean(np.array(prof), 0)
    for i in range(n if closed else n - 1):
        a, b, u0, u1 = prof[i], prof[(i + 1) % n], *((0.0, reg.wm) if closed else (reg.wm * i / (n - 1), reg.wm * (i + 1) / (n - 1)))
        d = V(b[1] - a[1], 0, a[0] - b[0])
        if closed and np.dot(d, V((a[0] + b[0]) / 2 - c[0], 0, (a[1] + b[1]) / 2 - c[1])) < 0:
            d = -d
        P = [V(a[0], y0, a[1]), V(b[0], y0, b[1]), V(b[0], y1, b[1]), V(a[0], y1, a[1])]
        uv = [reg.uv(u0, v0), reg.uv(u1, v0), reg.uv(u1, v0 + y1 - y0), reg.uv(u0, v0 + y1 - y0)]
        m.poly(P, uv, d)
        if two:
            m.poly(P, uv, -d)
    if closed:
        m.poly([V(x, y1, z) for x, z in prof], [reg.uv(0.01 + 0.02 * (i in (1, 2)), 0.8 + 0.02 * (i > 1)) for i in range(n)], UP)


def colsign_build(R, far=False):
    m = Mesh(9300)
    face, back, gv = R["col"], R["alu"], R["galv"]
    y0, y1, hx, z = 1.05, 1.85, 0.75, 0.045
    pts = [(-hx, y0), (hx, y0), (hx, y1), (-hx, y1)]
    uv = [face.uv(0, 0), face.uv(1.5, 0), face.uv(1.5, 0.8), face.uv(0, 0.8)]
    if far:
        m.poly([V(x, y, z) for x, y in pts], uv, V(0, 0, 1))
        m.poly([V(x, y, z - 0.03) for x, y in pts], [back.uv(0, 0), back.uv(0.75, 0), back.uv(0.75, 0.4), back.uv(0, 0.4)], V(0, 0, -1))
        for x in (-0.5, 0.5):
            card(m, gv, V(x - 0.035, -FOOT, 0), V(x + 0.035, -FOOT, 0), V(x + 0.035, y1, 0), V(x - 0.035, y1, 0), (0.1, 0, 0.4, 1))
        return m
    r = 0.03  # the corners cut round
    P = []
    for cx, cy, a0 in ((hx - r, y0 + r, -90), (hx - r, y1 - r, 0), (-hx + r, y1 - r, 90), (-hx + r, y0 + r, 180)):
        P += [(cx + r * math.cos(math.radians(a0 + 45 * k)), cy + r * math.sin(math.radians(a0 + 45 * k))) for k in range(3)]
    plate(m, face, back, P, [face.uv(x + hx, y - y0) for x, y in P], z, 0.022)
    for y in (1.23, 1.67):  # the rails it is clamped to its posts by
        bar(m, gv, V(-0.68, y, 0.012), V(0.68, y, 0.012), 0.022, 0.04, bev=0, caps=(True, True), vert=True)
    for x in (-0.5, 0.5):
        n = 8
        q = [V(x + 0.03 * math.cos(PI2 * (j + 0.5) / n), 0, -0.03 + 0.03 * math.sin(PI2 * (j + 0.5) / n)) for j in range(n)]
        c = V(x, 0, -0.03)
        for j in range(n):
            a, b = q[j], q[(j + 1) % n]
            na, nb = unit(a - c), unit(b - c)
            u0, u1 = gv.wm * j / n, gv.wm * (j + 1) / n
            zp = R["zpost"]
            m.poly([a - UP * FOOT, b - UP * FOOT, b + UP * 0.75, a + UP * 0.75], [zp.uv(u0, 0), zp.uv(u1, 0), zp.uv(u1, 1.05), zp.uv(u0, 1.05)], na + nb, [na, nb, nb, na])
            m.poly([a + UP * 0.75, b + UP * 0.75, b + UP * 1.92, a + UP * 1.92], [gv.uv(u0, 0.62), gv.uv(u1, 0.62), gv.uv(u1, 1.29), gv.uv(u0, 1.29)], na + nb, [na, nb, nb, na])
        m.poly([p + UP * 1.92 for p in q], [gv.uv(0.05 + p[0] - x, 0.7 + p[2]) for p in q], UP)
        for y in (1.23, 1.67):  # the clamps round the back
            pts_ = [V(x - 0.045, y, -0.0), V(x - 0.036, y, -0.05), V(x, y, -0.066), V(x + 0.036, y, -0.05), V(x + 0.045, y, -0.0)]
            for a, b in zip(pts_, pts_[1:]):
                o = unit((a + b) / 2 - V(x, y, -0.02))
                m.poly([a - UP * 0.018, b - UP * 0.018, b + UP * 0.018, a + UP * 0.018], [gv.uv(0.1, 0.5), gv.uv(0.13, 0.5), gv.uv(0.13, 0.536), gv.uv(0.1, 0.536)], o)
    return m


def delineator_build(R, far=False):
    m = Mesh(9310)
    reg = R["delin"]
    if far:
        card(m, reg, V(-0.048, -FOOT, 0), V(0.048, -FOOT, 0), V(0.048, 1.2, 0), V(-0.048, 1.2, 0))
        return m
    xs = [-0.048, -0.030, 0.0, 0.030, 0.048]
    zf = [-0.004, 0.006, 0.010, 0.006, -0.004]
    ys = [-FOOT, 0.3, 0.75, 1.17, 1.2]
    lean = lambda y: 0.035 * max(0.0, y) ** 2  # it never springs quite back  # noqa: E731
    for s in (1, -1):
        G = []
        for y in ys:
            k = 0.8 if y == 1.2 else 1.0
            G.append([V(x * k, y, z + (0.0 if s > 0 else -0.005) - lean(y)) for x, z in zip(xs, zf)])
        sheet(m, reg, G, [x + 0.048 for x in xs], [y + FOOT for y in ys], V(0, 0, s))
    for i in (0, -1):  # its edges
        o = V(-1 if i == 0 else 1, 0, 0)
        for a, b in zip(ys, ys[1:]):
            ka, kb = (0.8 if y == 1.2 else 1.0 for y in (a, b))
            m.poly([V(xs[i] * ka, a, zf[i] - lean(a)), V(xs[i] * ka, a, zf[i] - 0.005 - lean(a)), V(xs[i] * kb, b, zf[i] - 0.005 - lean(b)), V(xs[i] * kb, b, zf[i] - lean(b))],
                   [reg.uv(0.004, a + FOOT), reg.uv(0.008, a + FOOT), reg.uv(0.008, b + FOOT), reg.uv(0.004, b + FOOT)], o)
    top = [V(x * 0.8, 1.2, z - lean(1.2)) for x, z in zip(xs, zf)]
    for a, b in zip(top, top[1:]):
        m.poly([a, b, b - V(0, 0, 0.005), a - V(0, 0, 0.005)], [reg.uv(0.04, 1.47), reg.uv(0.05, 1.47), reg.uv(0.05, 1.475), reg.uv(0.04, 1.475)], UP)
    return m


def uchannel(m, R, y1, zf):
    """The U-channel post, its flanges against the sign at zf, its web behind."""
    prof = [(-0.040, zf), (-0.024, zf), (-0.014, zf - 0.032), (0.014, zf - 0.032), (0.024, zf), (0.040, zf)]
    strip_post(m, R["uchan"], prof, -FOOT, y1, False, two=True)


def milemarker_build(R, far=False):
    m = Mesh(9320)
    face, back = R["mile"], R["alu"]
    y0, y1, hx = 0.83, 1.52, 0.127
    if far:
        pts = [(-hx, y0), (hx, y0), (hx, y1), (-hx, y1)]
        m.poly([V(x, y, 0.008) for x, y in pts], [face.uv(x + hx, y - y0) for x, y in pts], V(0, 0, 1))
        m.poly([V(x, y, -0.002) for x, y in pts], [back.uv(x + hx, y - y0) for x, y in pts], V(0, 0, -1))
        card(m, R["uchan"], V(-0.036, -FOOT, -0.01), V(0.036, -FOOT, -0.01), V(0.036, 1.48, -0.01), V(-0.036, 1.48, -0.01))
        return m
    r = 0.022
    P = []
    for cx, cy, a0 in ((hx - r, y0 + r, -90), (hx - r, y1 - r, 0), (-hx + r, y1 - r, 90), (-hx + r, y0 + r, 180)):
        P += [(cx + r * math.cos(math.radians(a0 + 45 * k)), cy + r * math.sin(math.radians(a0 + 45 * k))) for k in range(3)]
    plate(m, face, back, P, [face.uv(x + hx, y - y0) for x, y in P], 0.008, 0.004)
    uchannel(m, R, 1.48, 0.002)
    for y in (0.877, 1.447):
        hexbolt(m, R["galv"], V(0, y, 0.008), 1)
        hexbolt(m, R["galv"], V(0, y, -0.030), -1, 0.010, 0.012)
    return m


def sign_fall_build(R, far=False):
    m = Mesh(9330)
    face, back = R["fall"], R["alu"]
    cy, h, z = 1.86, 0.508, 0.033
    q = math.sqrt(0.5)
    T = lambda x, y: face.uv(SF / 2 + (x + y - cy) * q, SF / 2 + (y - cy - x) * q)  # noqa: E731
    c = 0.0 if far else 0.035  # the corners cut round
    P = [(0, cy - h), (h, cy), (0, cy + h), (-h, cy)] if far else [(-c, cy - h + c), (0, cy - h + 0.012), (c, cy - h + c), (h - c, cy - c), (h - 0.012, cy), (h - c, cy + c), (c, cy + h - c), (0, cy + h - 0.012), (-c, cy + h - c), (-h + c, cy + c), (-h + 0.012, cy), (-h + c, cy - c)]
    if far:
        m.poly([V(x, y, z) for x, y in P], [T(x, y) for x, y in P], V(0, 0, 1))
        m.poly([V(x, y, z - 0.012) for x, y in P], [back.uv(0.37 + x * 0.7, 0.37 + (y - cy) * 0.7) for x, y in P], V(0, 0, -1))
        card(m, R["perf"], V(-0.028, -FOOT, 0), V(0.028, -FOOT, 0), V(0.028, 2.16, 0), V(-0.028, 2.16, 0))
        return m
    plate(m, face, back, P, [T(x, y) for x, y in P], z, 0.004)
    a = 0.0255
    strip_post(m, R["perf"], [(-a, -a), (a, -a), (a, a), (-a, a)], -FOOT, 2.16, True)
    b = 0.033  # the sleeve it stands in
    strip_post(m, R["perf"], [(-b, -b), (b, -b), (b, b), (-b, b)], -FOOT, 0.10, True)
    for y in (cy - 0.40, cy + 0.27):
        hexbolt(m, R["galv"], V(0, y, z), 1, 0.013)
        hexbolt(m, R["galv"], V(0, y, -a), -1, 0.012, 0.014)
    return m


# ----------------------------------------------------------------------------------------------
# the range: a cattle guard and a wire fence
# ----------------------------------------------------------------------------------------------
def paint_pipe(L):
    """A rail of old drill pipe: its crown (the region's middle) polished by wheels, rust down its flanks."""
    t = np.abs(L.Y / L.hm - 0.5) * 2
    n = L.noise(0.3, 0.03, 1.8)
    L.put(ONE(L), mix(rgb(70, 44, 32), rgb(118, 74, 50), np.clip(0.5 + 0.25 * n + 0.15 * L.noise(0.03, beta=1.3), 0, 1)), 0.0008 * L.noise(0.02, beta=1.4), 0.85, 1.0)
    k = ss(0.55, 0.2, t + 0.12 * n)
    L.put(k, rgb(136, 130, 124) * (1 + 0.08 * n)[..., None], 0.0, 0.4)
    L.shade(ss(0.65, 1.0, t), 0.55, 0.6)


def paint_pit(L):
    """What shows between the rails: the pit's dark, the cross beams that carry them, dirt and blown weeds."""
    n = L.noise(0.3, beta=2.0)
    L.put(ONE(L), rgb(20, 16, 14) * (1 + 0.25 * n)[..., None], 0.0, 0.95, 0.4)
    L.tint(ss(0.6, 1.8, L.noise(0.12, beta=1.7)), rgb(58, 42, 32), 0.6)
    for x in (0.38, 1.14, 1.90):
        bm = ss(0.055, 0.048, np.abs(L.X - x))
        L.put(bm, rgb(60, 42, 34) * (1 + 0.15 * L.noise(0.05, 0.2, 1.5))[..., None], 0.004, 0.85, 0.6)
        L.shade(ss(0.09, 0.05, np.abs(L.X - x - 0.02)) * (1 - bm), 0.5)
    ed = np.minimum(L.Y, L.hm - L.Y)
    L.shade(ss(0.2, 0.0, ed), 0.5)


def paint_rustpipe(L):
    """Welded pipe painted yellow once: mostly rust now."""
    paint_corten(L)
    wc = L.col.copy()
    keep = ss(0.35, 0.55, 0.8 * L.noise(0.12, 0.3, 2.2) + 0.4 * L.noise(0.02, beta=1.4))
    L.put(keep, rgb(186, 146, 60) * (1 + 0.06 * L.noise(0.1, beta=1.8))[..., None], 0.0004, 0.6)
    del wc
    L.tint(keep * ss(0.0, 1.2, L.noise(0.03, 0.1, 1.5)), rgb(150, 104, 58), 0.5)


def paint_juniper(L):
    """A juniper fence post: grey stringy wood, deep furrows spiralling, shreds of brown bark."""
    fur = L.noise(0.02, 0.7, 1.5)
    tw = np.sin((L.X + 0.12 * L.Y + 0.01 * L.noise(0.1, 0.5, 2.0)) * PI2 / (L.wm / 9) + 1.5 * L.noise(0.1, 0.6, 2.0))
    t = np.clip(0.5 + 0.2 * fur + 0.18 * tw + 0.1 * L.noise(0.3, beta=2.0), 0, 1)
    L.put(ONE(L), mix(rgb(84, 74, 62), rgb(182, 172, 156), t), 0.004 * tw + 0.0025 * fur, 0.92, 0.6 + 0.4 * t)
    L.tint(ss(0.4, 1.0, L.noise(0.06, 0.6, 2.0)), rgb(104, 66, 44), 0.6)
    checks(L, 9, False, 0.6, 0.004, 0.7)
    L.tint(ss(0.25, 0.0, L.Y - FOOT), rgb(136, 86, 58), 0.5)


def paint_tpost(L):
    """A steel T-post: green paint over rust, studs up its face, a white top (the ground 0.3 m up)."""
    paint_corten(L)
    keep = ss(-0.5, 0.0, 0.9 * L.noise(0.06, 0.3, 2.0) + 0.3 * L.noise(0.02, beta=1.4))
    L.put(keep, rgb(44, 70, 54) * (1 + 0.08 * L.noise(0.05, beta=1.6))[..., None], 0.0005, 0.6)
    L.put((L.Y - FOOT > 1.06) * ss(-1.2, -0.7, L.noise(0.03, beta=1.4)), rgb(208, 204, 192), 0.0006, 0.65)
    for i in range(int(L.hm / 0.054)):
        b = L.rect(L.wm * 0.32, i * 0.054, L.wm * 0.68, i * 0.054 + 0.017, 0.8)
        L.shade(ss(0.0, 1.0, np.roll(b, 2, 0)) * (1 - b), 0.4)
        L.hgt = L.hgt + 0.003 * b
        L.tint(b, rgb(120, 80, 56), 0.35)


def paint_wire(L):
    """Barbed wire: two strands twisted, zinc gone to brown."""
    tw = np.sin((L.Y + L.X * 2.0) * PI2 / 0.05)
    L.put(ONE(L), mix(rgb(84, 62, 50), rgb(150, 140, 130), np.clip(0.4 + 0.35 * tw + 0.2 * L.noise(0.2, beta=1.6), 0, 1)), 0.0006 * tw, 0.6, 1.0)


region("pipe", 2.30, 0.10, 100, paint_pipe)
region("pit", 2.30, 2.28, 50, paint_pit)
region("rustpipe", 0.24, 1.2, 120, paint_rustpipe)
region("juniper", 0.46, 1.55, 120, paint_juniper)
region("tpost", 0.05, 1.5, 150, paint_tpost)
region("wire", 0.02, 1.0, 100, paint_wire)


def rod(m, reg, a, b, r, n=6, v0=0.0, caps=(False, False)):
    """A round bar from a to b, the region's height along it (from v0), its width round it."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit(b - a)
    e1 = np.cross(t, (0, 0, 1))
    e1 = unit(e1 if np.linalg.norm(e1) > 0.1 else np.cross(t, (1, 0, 0)))
    e2 = np.cross(t, e1)
    d = [e1 * math.cos(PI2 * j / n) + e2 * math.sin(PI2 * j / n) for j in range(n)]
    v1 = min(reg.hm, v0 + float(np.linalg.norm(b - a)))
    for j in range(n):
        p, q = d[j], d[(j + 1) % n]
        m.poly([a + p * r, a + q * r, b + q * r, b + p * r], [reg.uv(reg.wm * j / n, v0), reg.uv(reg.wm * (j + 1) / n, v0), reg.uv(reg.wm * (j + 1) / n, v1), reg.uv(reg.wm * j / n, v1)], p + q, [p, q, q, p])
    for on, c, s in ((caps[0], a, -1), (caps[1], b, 1)):
        if on:
            m.poly([c + p * r for p in d], [reg.uv(reg.wm / 2 + r * math.cos(PI2 * j / n) * 0.7, v1 - 0.06 + r * math.sin(PI2 * j / n) * 0.7) for j in range(n)], t * s)


CG = dict(L=7.0, W=2.4, road=-0.03)  # (the game sets it 3 cm proud: the asphalt runs through it at y = -0.03)


def cattleguard_build(R, far=False):
    m = Mesh(9400)
    pi, pt, rp, cn = R["pipe"], R["pit"], R["rustpipe"], R["conc"]
    xa, hz = 3.44, 1.14
    ypit, r = -0.019, 0.05
    if far:
        for i in range(2):
            m.poly([V(-xa + xa * i, ypit + 0.012, hz), V(-xa + xa * (i + 1), ypit + 0.012, hz), V(-xa + xa * (i + 1), ypit + 0.012, -hz), V(-xa + xa * i, ypit + 0.012, -hz)], [pi.uv(0, 0.03), pi.uv(2.3, 0.03), pi.uv(2.3, 0.012), pi.uv(0, 0.012)], UP)
        for s in (-1, 1):
            x = s * 3.57
            for z in (-1.14, 1.14):
                card(m, rp, V(x, -FOOT, z - 0.04), V(x, -FOOT, z + 0.04), V(x, 1.15, z + 0.04), V(x, 1.15, z - 0.04))
            for y in (0.30, 0.68, 1.06):
                x_ = x - s * 0.02
                P = [V(x_, y - 0.03, 1.14), V(x_, y + 0.03, 1.14), V(x_, y + 0.03, -1.14), V(x_, y - 0.03, -1.14)]
                P = P if s > 0 else P[::-1]
                card(m, rp, *P, two=(y != 0.68))
        return m
    n = 3
    for i in range(n):  # the dark under the rails
        a, b = -xa + 2 * xa * i / n, -xa + 2 * xa * (i + 1) / n
        fl = i % 2
        m.poly([V(a, ypit, hz), V(b, ypit, hz), V(b, ypit, -hz), V(a, ypit, -hz)], [pt.uv(2.3 * fl, 0), pt.uv(2.3 * (1 - fl), 0), pt.uv(2.3 * (1 - fl), pt.hm), pt.uv(2.3 * fl, pt.hm)], UP)
    amax = math.acos((r + ypit - 0.001) / r)  # how far round from the crown a rail shows above the dark
    angs = [-amax, -amax * 0.42, amax * 0.42, amax]
    for k in range(12):
        z = -1.1 + 0.2 * k
        for i in range(n):
            a, b = -xa + 2 * xa * i / n, -xa + 2 * xa * (i + 1) / n
            ua, ub = (2.3, 0.0) if (i + k) % 2 else (0.0, 2.3)
            for p, q in zip(angs, angs[1:]):
                P, Q = V(0, r * math.cos(p) - r, r * math.sin(p) + z), V(0, r * math.cos(q) - r, r * math.sin(q) + z)
                np_, nq = V(0, math.cos(p), math.sin(p)), V(0, math.cos(q), math.sin(q))
                vp, vq = 0.05 + 0.05 * p / amax, 0.05 + 0.05 * q / amax
                m.poly([V(a, 0, 0) + P, V(b, 0, 0) + P, V(b, 0, 0) + Q, V(a, 0, 0) + Q], [pi.uv(ua, vp), pi.uv(ub, vp), pi.uv(ub, vq), pi.uv(ua, vq)], np_ + nq, [np_, np_, nq, nq])
    for s in (-1, 1):  # the frame: steel angle along the road's two edges, concrete sills at the ends
        for i in range(4):
            a, b = -3.44 + 1.72 * i, -3.44 + 1.72 * (i + 1)
            zi, zo = s * hz, s * 1.2
            sg = 1 if i % 2 else -1
            T = lambda x, v: pi.uv(1.15 + sg * (x - (a + b) / 2), v)  # noqa: E731
            m.poly([V(a, 0.0, zi), V(b, 0.0, zi), V(b, 0.0, zo), V(a, 0.0, zo)], [T(a, 0.02), T(b, 0.02), T(b, 0.06), T(a, 0.06)], UP)
            m.poly([V(a, -FOOT, zo), V(b, -FOOT, zo), V(b, 0.0, zo), V(a, 0.0, zo)], [T(a, 0.0), T(b, 0.0), T(b, 0.03), T(a, 0.03)], V(0, 0, s))
        for i in range(4):
            z0, z1 = -1.2 + 0.6 * i, -1.2 + 0.6 * (i + 1)
            fa, fb = (0.02, 0.62) if i % 2 else (0.62, 0.02)
            xi, xo, y = s * 3.44, s * 3.68, 0.02
            for P, o, vv in (([V(xi, y, z0), V(xi, y, z1), V(xo, y, z1), V(xo, y, z0)], UP, (0.0, 0.24)), ([V(xo, -FOOT, z0), V(xo, -FOOT, z1), V(xo, y, z1), V(xo, y, z0)], V(s, 0, 0), (0.1, 0.42)),
                             ([V(xi, ypit, z0), V(xi, ypit, z1), V(xi, y, z1), V(xi, y, z0)], V(-s, 0, 0), (0.0, 0.04))):
                m.poly(P, [cn.uv(fa, vv[0]), cn.uv(fb, vv[0]), cn.uv(fb, vv[1]), cn.uv(fa, vv[1])], o)
            if i in (0, 3):
                z = z0 if i == 0 else z1
                m.poly([V(xi, -FOOT, z), V(xo, -FOOT, z), V(xo, y, z), V(xi, y, z)], [cn.uv(0.1, 0), cn.uv(0.34, 0), cn.uv(0.34, 0.32), cn.uv(0.1, 0.32)], V(0, 0, z))
        x = s * 3.57  # the wings
        for z in (-1.14, 1.14):
            rod(m, rp, V(x, 0.02, z), V(x + s * 0.0, 1.15, z), 0.038, 7, 0.0, (False, True))
        for y, bend in ((0.30, 0.0), (0.68, -0.015), (1.06, -0.03 if s > 0 else 0.0)):
            for a, b in ((-1.14, 0.0), (0.0, 1.14)):
                ya, yb = (y, y + bend) if a < -0.5 else (y + bend, y)
                rod(m, rp, V(x, ya, a), V(x, yb, b), 0.026, 6, 0.0)
        rod(m, rp, V(x - s * 0.028, 0.10, -1.10), V(x - s * 0.028, 1.06, 1.06), 0.016, 5, 0.0)
    return m


def fencepost_build(R, far=False):
    m = Mesh(9410)
    rng = np.random.default_rng(9411)
    ju, tp_, wi = R["juniper"], R["tpost"], R["wire"]
    ys = (0.40, 0.66, 0.90, 1.12)
    if far:
        for s in (-1, 1):
            z = 0.02 * s
            card(m, ju, V(-0.06 * s, -FOOT, z), V(0.06 * s, -FOOT, z), V(0.05 * s, 1.22, z), V(-0.05 * s, 1.22, z), (0, 0, 0.35, 1), two=False)
            card(m, tp_, V(2 - 0.02 * s, -FOOT, z), V(2 + 0.02 * s, -FOOT, z), V(2 + 0.02 * s, 1.2, z), V(2 - 0.02 * s, 1.2, z), two=False)
        for y in ys:
            card(m, wi, V(0, y - 0.006, 0.03), V(4.0, y - 0.006, 0.03), V(4.0, y + 0.006, 0.03), V(0, y + 0.006, 0.03))
        return m
    n = 8
    jit = rng.uniform(0.82, 1.18, n)
    secs = []
    for y, r, dx, dz in ((-FOOT, 0.078, 0, 0), (0.12, 0.074, 0.004, 0.0), (0.5, 0.064, 0.018, -0.008), (0.85, 0.060, 0.004, -0.014), (1.17, 0.053, -0.012, 0.0), (1.23, 0.040, -0.014, 0.002)):
        secs.append([V(dx + r * jit[j] * (1 + 0.06 * rng.normal()) * math.sin(PI2 * j / n), y + (0.02 * rng.normal() if y > 1.2 else 0), dz + r * jit[j] * math.cos(PI2 * j / n)) for j in range(n)])
    loft(m, ju, secs, True)
    cap(m, ju, secs[-1], UP)
    # the T-post: its face to +Z, the stem behind
    x = 2.0
    for P, u0, u1, o in (([(x - 0.019, 0.0), (x + 0.019, 0.0)], 0.0, 0.05, V(0, 0, 1)), ([(x - 0.019, -0.004), (x + 0.019, -0.004)], 0.0, 0.05, V(0, 0, -1)), ([(x - 0.002, -0.004), (x - 0.002, -0.036)], 0.0, 0.03, V(-1, 0, 0)), ([(x + 0.002, -0.004), (x + 0.002, -0.036)], 0.0, 0.03, V(1, 0, 0)),
                         ([(x - 0.019, 0.0), (x - 0.019, -0.004)], 0.0, 0.004, V(-1, 0, 0)), ([(x + 0.019, 0.0), (x + 0.019, -0.004)], 0.0, 0.004, V(1, 0, 0)), ([(x - 0.002, -0.036), (x + 0.002, -0.036)], 0.0, 0.004, V(0, 0, -1))):
        (a, b) = P
        m.poly([V(a[0], -FOOT, a[1]), V(b[0], -FOOT, b[1]), V(b[0], 1.2, b[1]), V(a[0], 1.2, a[1])], [tp_.uv(u0, 0), tp_.uv(u1, 0), tp_.uv(u1, 1.5), tp_.uv(u0, 1.5)], o)
    m.poly([V(x - 0.019, 1.2, 0.0), V(x + 0.019, 1.2, 0.0), V(x + 0.019, 1.2, -0.004), V(x - 0.019, 1.2, -0.004)], [tp_.uv(0.01, 1.48), tp_.uv(0.03, 1.48), tp_.uv(0.03, 1.485), tp_.uv(0.01, 1.485)], UP)
    # four strands, stapled to the post's side and clipped to the T-post, sagging a little between
    sg = [[0.022, 0.030], [0.014, 0.020], [0.026, 0.012], [0.010, 0.016]]
    zp = [0.066, 0.063, 0.056, 0.055]
    W = lambda i, xx: V(xx, ys[i] - sg[i][int(xx >= 2)] * math.sin(math.pi * (xx % 2.0) / 2) ** 2 * (1 if xx < 4 else 0), (zp[i] + (0.008 - zp[i]) * min(1, xx / 2.0)) if xx <= 2 else 0.008 + (zp[i] - 0.008) * (xx - 2) / 2)  # noqa: E731
    for i in range(4):
        pts = [W(i, xx) for xx in (0.0, 0.7, 1.3, 2.0, 2.7, 3.3, 4.0)]
        for a, b in zip(pts, pts[1:]):
            rod(m, wi, a, b, 0.0032, 3, 0.1)
        for k in range(12):  # the barbs
            xx = 0.17 + 0.333 * k + 0.08 * i % 0.3
            c = W(i, xx)
            a0 = rng.uniform(0, math.pi)
            d = V(0.35, math.cos(a0), math.sin(a0)) * 0.017
            for q in ((d, V(0.004, 0, 0)),):
                e, w = q
                f = np.cross(unit(e), (1, 0, 0))
                for tri_ in ([c - w + f * 0.003, c + w - f * 0.003, c + e], [c - w - f * 0.003, c + w + f * 0.003, c - e]):
                    nn = np.cross(tri_[1] - tri_[0], tri_[2] - tri_[0])
                    uv = [wi.uv(0.005, 0.5), wi.uv(0.01, 0.5), wi.uv(0.008, 0.52)]
                    m.poly(tri_, uv, nn)
                    m.poly(tri_, uv, -nn)
    for xx in (1.02, 3.0):  # twisted stays keep them apart
        pts = [W(i, xx) + V(0.006 * (-1) ** i, 0, 0.0065) for i in range(4)]
        pts = [pts[0] - UP * 0.04] + pts[1:3] + [pts[3] + UP * 0.04]
        for a, b in zip(pts, pts[1:]):
            rod(m, wi, a, b, 0.0032, 3, 0.2)
    return m
# ----------------------------------------------------------------------------------------------
# stone: the fountain, the well, the cairn, the summit cross, the fumarole
# ----------------------------------------------------------------------------------------------
LIMEST = [rgb(188, 176, 150), rgb(172, 160, 134), rgb(200, 190, 166), rgb(160, 150, 128)]
WARM = [rgb(172, 150, 114), rgb(154, 134, 102), rgb(190, 168, 130), rgb(138, 122, 96), rgb(166, 138, 100)]


def damp(L, y0, y1, k=0.6, c=ALGAE):
    """Green and black where water runs down from y1 and lies at y0."""
    n = L.noise(0.05, 0.4, 1.7)
    L.tint(ss(y0, y1, L.Y) * ss(-0.1, 1.2, n), c, k)
    L.tint(ss(y0, y1, L.Y) * ss(0.7, 1.7, L.noise(0.03, 0.3, 1.6)), rgb(46, 46, 38), k * 0.8)


def paint_basin(L):
    """The basin's wall: big limestone blocks, worn at their arrises, streaked green where it brims over."""
    st = drystone(L, 0.36, 0.95, LIMEST, rgb(128, 118, 98), joint=0.006, r=0.018, bulge=0.004, jh=0.1, jw=0.25, wob=0.003, tone=0.06, deep=0.008)
    L.tint(ss(-0.2, 1.6, L.noise(0.4, beta=2.2)), rgb(134, 126, 106), 0.45)
    pit = ss(1.6, 2.3, L.noise(0.02, beta=1.3))
    L.shade(pit * st, 0.28, 0.4)
    L.hgt = L.hgt - 0.0015 * pit
    damp(L, 0.1, L.hm, 0.65)
    n = L.noise(0.15, beta=1.8)
    L.tint(ss(0.20 + 0.05 * n, 0.02, L.Y), MOSS * 0.9, 0.6)
    L.tint(ss(0.10 + 0.03 * n, 0.0, L.Y), SOIL, 0.5)
    fp.crusts(L, 0.5)


def paint_coping(L):
    """The rim's slabs, seen from above: hollowed and polished by buckets, moss along the water's side (the top)."""
    n, mid = L.noise(0.3, beta=2.2), L.noise(0.04, beta=1.6)
    L.put(ONE(L), mix(LIMEST[1], LIMEST[2], np.clip(0.5 + 0.22 * n + 0.12 * mid, 0, 1)), 0.003 * L.noise(0.12, beta=2.4) + 0.001 * mid, 0.8, 1.0)
    pit = ss(1.6, 2.3, L.noise(0.02, beta=1.3))
    L.shade(pit, 0.28, 0.4)
    L.hgt = L.hgt - 0.0012 * pit
    L.shade(ss(0.008, 0.002, np.minimum(L.X, L.wm - L.X)), 0.55, 0.5)
    L.shade(bb.cracks(L, 2, 0.3, 0.004, 0.3), 0.5, 0.5)
    mo = ss(0.15, 0.7, 0.8 * L.noise(0.10, beta=1.8) + 1.4 * ss(0.55 * L.hm, L.hm, L.Y) - 0.4)
    fz = L.noise(0.012, beta=1.0)
    L.put(mo, mix(rgb(52, 66, 28), rgb(98, 112, 48), np.clip(0.5 + 0.3 * fz, 0, 1)), L.hgt + 0.006 + 0.003 * fz, 0.95)
    L.tint(ss(-0.2, 1.5, L.noise(0.2, beta=2.0)) * (1 - mo), rgb(126, 118, 98), 0.4)
    li, lm = colonies(L, int(60 * L.wm * L.hm), 0.01, 0.035)
    L.tint(li * (1 - mo), mix(LICHEN, LICHEN_W, lm), 0.6)


def paint_column(L):
    """The fountain's pillar: fine limestone, black and green below its spouts, pale above."""
    n, mid = L.noise(0.4, beta=2.2), L.noise(0.03, beta=1.5)
    L.put(ONE(L), mix(LIMEST[1], LIMEST[2], np.clip(0.55 + 0.2 * n + 0.1 * mid, 0, 1)), 0.001 * mid, 0.86, 1.0)
    pit = ss(1.4, 2.1, L.noise(0.012, beta=1.0))
    L.shade(pit, 0.3, 0.3)
    damp(L, L.hm, 0.0, 0.8)
    L.tint(ss(0.35 * L.hm, 0.0, L.Y) * ss(-0.6, 0.8, L.noise(0.08, 0.2, 1.7)), MOSS, 0.7)
    L.tint(ss(0.3, 1.6, L.noise(0.03, 0.4, 1.7)), rgb(92, 86, 70), 0.5)
    fp.crusts(L, 0.5, top=0.6)


def paint_water(L):
    """Water in a stone trough: dark green-brown, the sky in patches, leaves and scum at its edge."""
    n = L.noise(0.5, beta=2.4)
    L.put(ONE(L), mix(rgb(34, 48, 40), rgb(72, 92, 84), ss(-1.2, 1.4, n)), 0.0012 * L.noise(0.12, beta=2.6), 0.06, 1.0)
    L.tint(ss(1.0, 1.8, L.noise(0.08, beta=1.6)), rgb(94, 104, 54), 0.5)
    for _ in range(16):
        x, y, a = L.rng.uniform(0, L.wm), L.rng.uniform(0, L.hm), L.rng.uniform(0, 3)
        m = L.lines([((x, y), (x + 0.03 * math.cos(a), y + 0.03 * math.sin(a)))], 0.018, 0.4)
        L.put(m, (rgb(146, 112, 50), rgb(116, 84, 40), rgb(150, 138, 66))[L.rng.integers(3)], 0.001, 0.7)


def paint_jet(L):
    """A thread of falling water, cut out."""
    t = L.Y / L.hm
    x = np.abs(L.X - L.wm / 2 - 0.004 * L.noise(0.02, 0.15, 1.6))
    w = 0.008 + 0.006 * (1 - t)
    n = L.noise(0.008, 0.06, 1.3)
    L.put(ONE(L), mix(rgb(150, 172, 180), rgb(236, 242, 244), np.clip(0.5 + 0.35 * n, 0, 1)), 0.001 * n, 0.1, 1.0)
    L.a = (x < w * (1 + 0.35 * n)).astype(np.float32)


def paint_rubble(L):
    """The well's wall: rounded field limestone in crumbling mortar."""
    st = drystone(L, 0.16, 0.27, WARM, rgb(134, 118, 92), joint=0.016, r=0.05, bulge=0.018, jh=0.4, jw=0.5, wob=0.014, tone=0.16, deep=0.02)
    L.tint(ss(-0.3, 1.5, L.noise(0.4, beta=2.2)) * st, rgb(134, 124, 104), 0.35)
    L.tint(ss(0.25, 0.0, L.Y - 0.0) * ss(-0.8, 0.8, L.noise(0.12, beta=1.7)), MOSS, 0.5)
    fp.crusts(L, 0.7)


def paint_field(L):
    """One field stone's skin: grey, pitted, patched with lichen."""
    n, mid, fine = L.noise(0.4, beta=2.2), L.noise(0.05, beta=1.7), L.noise(0.007, beta=0.7)
    c = mix(rgb(122, 117, 107), rgb(164, 158, 145), np.clip(0.5 + 0.22 * n + 0.14 * mid, 0, 1)) * (1 + 0.06 * fine)[..., None]
    band = np.sin((L.Y + 0.3 * L.X) * PI2 / 0.06 + 2.5 * L.noise(0.3, beta=2.2))
    L.put(ONE(L), c * (1 + 0.05 * band)[..., None], 0.004 * mid + 0.001 * fine + 0.0015 * band, 0.92, 1.0)
    L.tint(ss(0.5, 1.6, L.noise(0.15, beta=2.0)), rgb(150, 124, 92), 0.4)  # iron stain
    L.shade(bb.cracks(L, 4, 0.2, 0.004, 0.3), 0.5, 0.5)
    li, lm = colonies(L, int(80 * L.wm * L.hm), 0.010, 0.035)
    L.tint(li, mix(rgb(140, 146, 126), rgb(180, 184, 166), lm), 0.6)
    ly, _ = colonies(L, int(40 * L.wm * L.hm), 0.008, 0.024)
    L.tint(ly, LICHEN_Y, 0.75)
    dk, _ = colonies(L, int(26 * L.wm * L.hm), 0.006, 0.02)
    L.tint(dk, rgb(64, 63, 57), 0.45)
    L.hgt = L.hgt + 0.001 * li


def paint_timber(L):
    """Larch out of doors for thirty years: silver grey, brown in the lee, checked (the grain up the region)."""
    softwood(L, False, rgb(72, 58, 44), rgb(150, 130, 104), 0.55, 7, 3)
    L.tint(ss(0.0, 1.5, L.noise(0.12, 0.9, 1.9)), rgb(158, 154, 144), 0.5)
    L.tint(ss(0.7, 1.8, L.noise(0.06, 0.6, 1.8)), rgb(54, 46, 38), 0.5)
    L.tint(ss(0.9, 1.8, L.noise(0.1, beta=1.8)), ALGAE, 0.25)


def paint_iron(L):
    """Forged iron, painted once, rusting."""
    n = L.noise(0.05, beta=1.7)
    L.put(ONE(L), mix(rgb(38, 35, 33), rgb(74, 62, 54), np.clip(0.5 + 0.25 * n, 0, 1)), 0.0008 * n, 0.6, 1.0)
    L.tint(ss(0.2, 1.4, L.noise(0.06, 0.12, 1.7)), RUST, 0.75)


def paint_heapstone(L):
    """The stones behind the stones of a cairn: seen in the gaps, in shadow."""
    drystone(L, 0.17, 0.24, [rgb(120, 116, 107), rgb(104, 100, 92), rgb(138, 132, 121), rgb(92, 88, 82)], rgb(58, 54, 48), joint=0.009, r=0.05, bulge=0.022, jh=0.5, jw=0.6, wob=0.02, tone=0.12, deep=0.018)
    fp.crusts(L, 0.5)
    L.ao = 0.4 + 0.6 * L.ao
    L.tint(ss(0.3, 1.6, L.noise(0.12, beta=1.9)), rgb(170, 166, 150), 0.35)


SIN = (2.9, 2.6)  # the fumarole's ground, seen from above


def paint_sinter(L):
    """The crust round a fumarole from above, its hole in the middle: broken grey-brown andesite and sinter, leached
    white nearer in, then sulphur in stains and needles, ochre between."""
    d = np.hypot((L.X - L.wm / 2) / 0.96, (L.Y - L.hm / 2) / 0.90)
    n = 0.7 * L.noise(0.6, beta=2.1) + 0.35 * L.noise(0.10, beta=1.6)
    drystone(L, 0.17, 0.22, [rgb(128, 116, 104), rgb(114, 104, 94), rgb(146, 134, 118), rgb(104, 96, 90), rgb(136, 114, 94)], rgb(88, 78, 68), joint=0.007, r=0.05, bulge=0.016, jh=0.7, jw=0.8, wob=0.03, tone=0.10, deep=0.010)
    gr = L.noise(0.03, beta=1.4)
    L.col = mix(L.col, rgb(118, 106, 94), 0.45) * (1 + 0.05 * gr)[..., None]
    L.hgt = L.hgt + 0.002 * gr
    L.tint(ss(1.15, 0.6, d + 0.18 * n), rgb(202, 190, 168), 0.62)
    L.tint(ss(0.3, 1.3, L.noise(0.25, beta=1.9)) * ss(1.2, 0.7, d), rgb(172, 112, 58), 0.6)
    su = ss(0.80, 0.56, d + 0.17 * n)
    fz = L.noise(0.05, beta=1.5)
    L.tint(su, mix(rgb(186, 158, 50), rgb(228, 214, 112), np.clip(0.5 + 0.28 * fz + 0.2 * n, 0, 1)), 0.82)
    L.hgt = L.hgt + su * 0.004 * fz
    k = ss(0.32, 0.18, d + 0.03 * n)
    L.tint(k, rgb(30, 25, 22), 0.95)
    L.ao = L.ao * (1 - 0.6 * k)


region("basin", 3.6, 0.80, 98, paint_basin)
region("coping", 0.9, 0.42, 150, paint_coping)
region("column", 0.9, 1.35, 108, paint_column)
region("water", 1.0, 1.0, 60, paint_water)
region("jet", 0.05, 0.7, 130, paint_jet)
region("rubble", 2.1, 0.80, 105, paint_rubble)
region("field", 0.75, 0.6, 170, paint_field)
region("timber", 0.42, 2.4, 130, paint_timber)
region("iron", 0.25, 0.4, 110, paint_iron)
region("sinter", SIN[0], SIN[1], 80, paint_sinter)
region("heap", 1.2, 0.8, 90, paint_heapstone)
region("dark", 0.1, 0.1, 60, lambda L: L.put(ONE(L), rgb(10, 9, 8), 0.0, 0.95, 0.4))


def octo(r, y, n, sub, rng=None, j=0.0, jy=0.0):
    """A ring of n flat sides, each cut in `sub`, its corners at the odd eighths (flats to the axes)."""
    c = [V(r / math.cos(math.pi / n) * math.sin(PI2 * (k + 0.5) / n), y, r / math.cos(math.pi / n) * math.cos(PI2 * (k + 0.5) / n)) for k in range(n)]
    out = []
    for k in range(n):
        a, b = c[k], c[(k + 1) % n]
        for i in range(sub):
            p = a + (b - a) * i / sub
            if rng is not None:
                q = unit(p * V(1, 0, 1))
                p = p + q * rng.uniform(-j, j) + UP * rng.uniform(-jy, jy)
            out.append(p)
    return out


def rings(m, reg, A, B_, u, va, vb, na=None, nb=None, out=None):
    """A band between two rings of points; u(k) the texture's u at the k-th point's left and right."""
    n = len(A)
    for k in range(n):
        q = (k + 1) % n
        u0, u1 = u(k)
        P = [A[k], A[q], B_[q], B_[k]]
        o = out if out is not None else unit((A[k] + A[q] + B_[k] + B_[q]) * V(1, 0, 1))
        nn = None
        if na is not None:
            nn = [na(A[k]), na(A[q]), nb(B_[q]), nb(B_[k])]
        m.poly(P, [reg.uv(u0, va), reg.uv(u1, va), reg.uv(u1, vb), reg.uv(u0, vb)], o, nn)


def fountain_build(R, lod=0):
    m = Mesh(9500)
    rng = np.random.default_rng(9501)
    bs, cp, co, wa, ir, jt = R["basin"], R["coping"], R["column"], R["water"], R["iron"], R["jet"]
    ro, ri, h, wl = 2.02, 1.72, 0.84, 0.73
    rc = lambda r: r * math.cos(math.pi / 8)  # (the radii are the corners')  # noqa: E731
    if lod == 2:
        A, B_, C = (octo(rc(r), y, 8, 1) for r, y in ((ro + 0.12, -FOOT), (ro + 0.05, h), (ri, h)))
        rings(m, bs, A, B_, lambda k: (0.0, 1.8) if k % 2 else (1.8, 0.0), 0.0, 0.8)
        m.poly(B_, [cp.uv(0.45 + 0.21 * p[0], 0.21 + 0.10 * p[2]) for p in B_], UP)
        W = [p + UP * 0.012 for p in C]
        m.poly(W, [wa.uv(0.5 + 0.25 * p[0], 0.5 + 0.25 * p[2]) for p in W], UP)
        for a in range(3):
            q0, q1 = PI2 * a / 3, PI2 * (a + 1) / 3
            p = [V(0.36 * math.sin(q), 0, 0.36 * math.cos(q)) for q in (q0, q1)]
            m.poly([p[0] + UP * wl, p[1] + UP * wl, p[1] * 0.7 + UP * 3.1, p[0] * 0.7 + UP * 3.1], [co.uv(0.0, 0.0), co.uv(0.6, 0.0), co.uv(0.5, 1.35), co.uv(0.1, 1.35)], p[0] + p[1])
        return m
    sub = 2 if lod == 0 else 1
    ub = lambda k: (1.8 / sub * (k % (2 * sub)), 1.8 / sub * (k % (2 * sub) + 1))  # noqa: E731
    # the step it stands on, the wall, the rim with its nosing, the inner face and the water
    R0 = [octo(rc(2.5) if y < 0.2 and i < 3 else 0, y, 8, sub, rng, 0.012, 0.006 if y > 0 else 0.0) for i, (r, y) in enumerate(((2.5, -FOOT), (2.5, 0.13), (2.5, 0.16)))]
    R0[2] = [p * V(0.985, 1, 0.985) for p in R0[2]]
    rings(m, bs, R0[0], R0[1], ub, 0.0, 0.40)
    S1 = octo(rc(ro + 0.03), 0.15, 8, sub, rng, 0.004)
    uc = lambda k: (0.0, 0.9) if k % 2 else (0.9, 0.0)  # noqa: E731
    if lod == 0:
        rings(m, cp, R0[1], R0[2], uc, 0.0, 0.03)
    rings(m, cp, R0[2] if lod == 0 else R0[1], S1, uc, 0.03, 0.40, out=UP)
    S2 = octo(rc(ro), 0.70, 8, sub, rng, 0.004)
    rings(m, bs, S1, S2, ub, 0.12, 0.80)
    prof = ((ro, 0.70), (ro + 0.07, 0.715), (ro + 0.085, 0.76), (ro + 0.07, h - 0.015), (ro + 0.03, h), (ri + 0.03, h), (ri, h - 0.03), (ri, wl - 0.04))
    if lod:
        prof = ((ro, 0.70), (ro + 0.085, 0.76), (ro + 0.03, h), (ri, h), (ri, wl - 0.04))
    rn = [octo(rc(r), y, 8, sub, rng, 0.006 if i not in (0, len(prof) - 1) else 0.0, 0.007 if i not in (0, len(prof) - 1) else 0.0) for i, (r, y) in enumerate(prof)]
    v = 0.0
    for i in range(len(prof) - 1):
        d = math.hypot(prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1])
        va, vb = v, min(cp.hm, v + d)
        if i == len(prof) - 2:  # down inside to the water: green
            va, vb = cp.hm - 0.02, cp.hm - 0.12
        v = vb
        dr, dy = prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1]
        nr, ny = dy, -dr
        ln = math.hypot(nr, ny)
        rings(m, cp, rn[i], rn[i + 1], uc, va, vb, out=None, na=None) if abs(nr) > abs(ny) and nr > 0 else \
            [m.poly([rn[i][k], rn[i][(k + 1) % len(rn[i])], rn[i + 1][(k + 1) % len(rn[i])], rn[i + 1][k]], [cp.uv(uc(k)[0], va), cp.uv(uc(k)[1], va), cp.uv(uc(k)[1], vb), cp.uv(uc(k)[0], vb)],
                    unit(rn[i][k] + rn[i][(k + 1) % len(rn[i])]) * V(1, 0, 1) * (nr / ln) + UP * (ny / ln)) for k in range(len(rn[i]))]
    W = octo(rc(ri), wl, 8, 1)
    for k in range(4):
        q = [W[(2 * k + i) % 8] for i in range(3)]
        P = [V(0, wl, 0)] + q
        m.poly(P, [wa.uv(0.05 + 0.5 * abs(p[0]), 0.05 + 0.5 * abs(p[2])) for p in P], UP)
    # the pillar: a square-set pedestal, the shaft, a moulded head, a stone ball
    n = 8
    prof = [(0.40, wl - 0.1), (0.40, 1.02), (0.44, 1.05), (0.44, 1.13), (0.36, 1.18), (0.30, 1.24), (0.265, 2.18), (0.30, 2.21), (0.31, 2.27), (0.40, 2.36), (0.42, 2.40), (0.42, 2.50), (0.36, 2.55), (0.18, 2.66), (0.13, 2.72)]
    if lod:
        prof = [(0.40, wl - 0.05), (0.42, 1.13), (0.30, 1.24), (0.265, 2.2), (0.42, 2.38), (0.42, 2.50), (0.14, 2.70)]
    rg = [octo(rr * 0.96, y, n, 1, rng, 0.004 if lod == 0 else 0, 0.003 if lod == 0 else 0) for rr, y in prof]
    s = 0.0
    for i in range(len(prof) - 1):
        d = math.hypot(prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1])
        va = min(s * 0.62, co.hm - 0.02)
        vb = min((s + d) * 0.62, co.hm)
        s += d
        dr, dy = prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1]
        ln = math.hypot(dr, dy)
        for k in range(n):
            q = (k + 1) % n
            o = unit((rg[i][k] + rg[i][q]) * V(1, 0, 1)) * (dy / ln) - UP * (dr / ln)
            u0 = 0.225 * (k % 4)
            m.poly([rg[i][k], rg[i][q], rg[i + 1][q], rg[i + 1][k]], [co.uv(u0, va), co.uv(u0 + 0.225, va), co.uv(u0 + 0.225, vb), co.uv(u0, vb)], o)
    c, r = V(0, 2.95, 0), 0.27
    nb, nr_ = (12, 7) if lod == 0 else (7, 4)
    secs = [[c + r * V(math.sin(t) * math.sin(PI2 * j / nb), -math.cos(t), math.sin(t) * math.cos(PI2 * j / nb)) for j in range(nb)] for t in [0.45 + (math.pi - 0.45) * i / nr_ for i in range(nr_)]]
    secs.append([c + UP * r] * nb)
    for i in range(len(secs) - 1):
        for j in range(nb):
            q = (j + 1) % nb
            P = [secs[i][j], secs[i][q], secs[i + 1][q], secs[i + 1][j]]
            nn = [unit(p - c) for p in P]
            va, vb = 0.75 + 0.55 * i / nr_, 0.75 + 0.55 * (i + 1) / nr_
            m.poly(P if i < len(secs) - 2 else P[:3], [co.uv(0.9 * j / nb, va), co.uv(0.9 * (j + 1) / nb, va), co.uv(0.9 * (j + 1) / nb, vb), co.uv(0.9 * j / nb, vb)][:4 if i < len(secs) - 2 else 3], sum(nn), nn if i < len(secs) - 2 else nn[:3])
    for k in range(4):  # the spouts, each out of a boss, and the water falling
        a = math.pi / 2 * k
        o, sd = V(math.sin(a), 0, math.cos(a)), V(math.cos(a), 0, -math.sin(a))
        p0, p1, p2 = o * 0.27 + UP * 1.62, o * 0.52 + UP * 1.645, o * 0.62 + UP * 1.60
        if lod == 0:
            bossr = [o * 0.27 + UP * 1.62 + 0.085 * (sd * math.cos(PI2 * i / 8) + UP * math.sin(PI2 * i / 8)) for i in range(8)]
            bosst = [o * 0.05 + (q - o * 0.27 - UP * 1.62) * 0.6 + o * 0.27 + UP * 1.62 for q in bossr]
            for i in range(8):
                j = (i + 1) % 8
                m.poly([bossr[i], bossr[j], bosst[j], bosst[i]], [co.uv(0.4, 0.5), co.uv(0.45, 0.5), co.uv(0.45, 0.55), co.uv(0.4, 0.55)], (bossr[i] + bossr[j]) / 2 - (o * 0.27 + UP * 1.62) + o * 0.08)
            m.poly(bosst, [co.uv(0.4 + 0.01 * i, 0.55) if i % 2 else co.uv(0.44, 0.5 + 0.01 * i) for i in range(8)], o)
            rod(m, ir, p0 + o * 0.03, p1, 0.022, 6)
            rod(m, ir, p1, p2, 0.022, 6, 0.0, (False, True))
        else:
            rod(m, ir, p0, p2, 0.024, 4)
        fall = [p2 - UP * 0.01, p2 + o * 0.09 - UP * 0.16, p2 + o * 0.17 - UP * 0.47, p2 + o * 0.21 - UP * (1.60 - wl - 0.005)]
        for e in ((sd,) if lod else (sd, o)):
            for i in range(3):
                v0, v1 = 0.7 * (1 - i / 3), 0.7 * (1 - (i + 1) / 3)
                P = [fall[i] - e * 0.03, fall[i] + e * 0.03, fall[i + 1] + e * 0.03, fall[i + 1] - e * 0.03]
                nn = np.cross(P[1] - P[0], P[3] - P[0])
                uv = [jt.uv(0, v0), jt.uv(0.05, v0), jt.uv(0.05, v1), jt.uv(0, v1)]
                m.poly(P, uv, nn)
                m.poly(P, uv, -nn)
    return m


def boulder(m, reg, c, size, M, rng, n=5, away=None, smooth=0.5):
    """A field stone: a lumpy, flat-bedded, many-sided block about size (x, y, z), turned by M. No two alike."""
    a0 = rng.uniform(0, PI2)
    an = [a0 + PI2 * (j + rng.uniform(-0.28, 0.28)) / n for j in range(n)]
    rr = rng.uniform(0.82, 1.12, n)
    lo = [V(rr[j] * 0.90 * math.sin(an[j]), -0.5 + rng.uniform(-0.05, 0.12), rr[j] * 0.90 * math.cos(an[j])) for j in range(n)]
    hi = [V(rr[j] * rng.uniform(0.80, 1.0) * math.sin(an[j] + 0.1), 0.38 + rng.uniform(-0.22, 0.12), rr[j] * rng.uniform(0.80, 1.0) * math.cos(an[j] + 0.1)) for j in range(n)]
    tp0 = V(rng.uniform(-0.25, 0.25), 0.55 + rng.uniform(-0.05, 0.1), rng.uniform(-0.25, 0.25))
    sz = V(size[0] / 2, size[1], size[2] / 2)
    lo, hi, tp0 = [M @ (p * sz) + c for p in lo], [M @ (p * sz) + c for p in hi], M @ (tp0 * sz) + c
    u0, v0 = rng.uniform(0, max(0.01, reg.wm - size[0] * 0.8)), rng.uniform(0, max(0.01, reg.hm - max(size[1], size[2]) * 0.8))
    e1, e2, e3 = M @ V(1, 0, 0), M @ V(0, 1, 0), M @ V(0, 0, 1)
    lay = lambda p, ax, ay: reg.uv(u0 + 0.8 * (float(np.dot(p - c, ax)) + size[0] / 2), v0 + 0.8 * (float(np.dot(p - c, ay)) + max(size[1], size[2]) / 2))  # noqa: E731
    for j in range(n):
        q = (j + 1) % n
        o = (lo[j] + lo[q] + hi[j] + hi[q]) / 4 - c
        ax = e1 if abs(np.dot(unit(o), e3)) > 0.7 else e3
        P = [lo[j], lo[q], hi[q], hi[j]]
        fn = np.cross(P[1] - P[0], P[3] - P[0])
        fn = unit(fn if np.dot(fn, o) > 0 else -fn)
        if away is not None and np.dot(fn, away) < -0.12:  # (against the heap: never seen)
            continue
        for t in ([0, 1, 2], [0, 2, 3]):  # (its sides are seldom flat)
            m.poly([P[i] for i in t], [lay(P[i], ax, e2) for i in t], fn, [unit(fn + smooth * unit(P[i] - c)) for i in t])
        m.poly([hi[j], hi[q], tp0], [lay(p, e1, e3) for p in (hi[j], hi[q], tp0)], (hi[j] + hi[q] + tp0) / 3 - c)
    return hi


def pile(m, R, at, rad, h, rng, big=(0.34, 0.16, 0.26), prof=None, layers=7, gap=0.92, n=5, lean=0.45, vary=(0.82, 1.18)):
    """Stones heaped over a core that is itself painted as more of them: laid flat, round after round, the biggest at
    the foot, each leaning on those inside it. prof(t): the heap's radius at the height t (0..1), as a part of rad."""
    reg, hp = R["field"], R["heap"]
    prof = prof or (lambda t: 1 - 0.88 * t)
    for i in range(layers):
        t = i / (layers - 0.35)
        s_ = 1.12 - 0.45 * t
        rr0 = max(0.0, rad * prof(t) - big[2] * s_ * 0.36)
        cnt = max(1, int(round(PI2 * (rr0 + 0.04) / (big[0] * s_ * gap))))
        for j in range(cnt):
            a = PI2 * (j + rng.uniform(-0.18, 0.18)) / cnt + i * 1.3
            q = s_ * rng.uniform(*vary)
            sz = V(big[0] * q * rng.uniform(0.9, 1.25), big[1] * q * rng.uniform(0.75, 1.35), big[2] * q * rng.uniform(0.9, 1.2))
            rr = rr0 * rng.uniform(0.90, 1.06)
            M = rot_y(a) @ rot_x(rng.uniform(0.0, lean)) @ rot_z(rng.uniform(-0.22, 0.22))
            o = V(math.sin(a), 0, math.cos(a))
            boulder(m, reg, V(at[0], h * t + sz[1] * 0.40 + rng.uniform(-0.03, 0.03) - (0.06 if i == 0 else 0), at[1]) + o * rr, sz, M, rng, n, away=(o + UP * 0.35) if rr0 > 0.12 else None)
    nn = 8
    ts = (-FOOT / h, 0.0, 0.5, 0.92)
    rg = [[V(at[0], max(-FOOT, h * t), at[1]) + (rad * prof(max(0.0, t)) - big[2] * (1.12 - 0.45 * max(0, t)) * 0.42) * V(math.sin(PI2 * j / nn), 0, math.cos(PI2 * j / nn)) for j in range(nn)] for t in ts]
    rg = [[p if (p - V(at[0], p[1], at[1])) @ V(math.sin(PI2 * j / nn), 0, math.cos(PI2 * j / nn)) > 0.03 else V(at[0], p[1], at[1]) + 0.03 * V(math.sin(PI2 * j / nn), 0, math.cos(PI2 * j / nn)) for j, p in enumerate(row)] for row in rg]
    for k in range(len(ts) - 1):
        for j in range(nn):
            q = (j + 1) % nn
            u0, u1 = hp.wm * (j % 4) / 4, hp.wm * (j % 4 + 1) / 4
            v0, v1 = (0.0, 0.2) if k == 0 else (hp.hm * (0.25 + 0.36 * (k - 1)), hp.hm * (0.25 + 0.36 * k))
            m.poly([rg[k][j], rg[k][q], rg[k + 1][q], rg[k + 1][j]], [hp.uv(u0, v0), hp.uv(u1, v0), hp.uv(u1, v1), hp.uv(u0, v1)], (rg[k][j] + rg[k][q]) / 2 - V(at[0], rg[k][j][1], at[1]) + UP * 0.05)


def cairn_build(R, far=False):
    m = Mesh(9520)
    rng = np.random.default_rng(9524)
    fl = R["field"]
    if far:
        n = 6
        jit = rng.uniform(0.85, 1.12, (4, n))
        secs = [[V(r * jit[i][j] * math.sin(PI2 * j / n + i * 0.3), y + (0.05 * (jit[i][j] - 1) if i else 0), r * jit[i][j] * math.cos(PI2 * j / n + i * 0.3)) for j in range(n)] for i, (r, y) in enumerate(((0.78, -FOOT), (0.66, 0.35), (0.38, 0.95), (0.12, 1.42)))]
        loft(m, R["heap"], secs, True, crease="all", vcrease="all", rep=1, fit=True)
        cap(m, fl, secs[-1], UP)
        return m
    # Slabs of every size picked off the hill and laid flat, one on the joint of two; the last ones thrown on top.
    pile(m, R, (0.0, 0.0), 0.92, 1.24, rng, big=(0.34, 0.125, 0.30), prof=lambda t: 1 - 0.86 * t, layers=11, gap=0.80, lean=0.30, vary=(0.62, 1.38))
    for x, y, z, s_, w_ in ((0.02, 1.25, 0.0, 0.30, 0.6), (-0.03, 1.33, 0.02, 0.22, 1.9)):
        boulder(m, fl, V(x, y, z), V(s_, 0.09, s_ * 0.8), rot_y(w_) @ rot_z(0.10), rng)
    for x, z, s_ in ((1.02, 0.40, 0.24), (-0.98, 0.55, 0.30), (-0.45, -1.02, 0.26), (0.55, -0.95, 0.18), (0.30, 1.08, 0.22)):  # some have slid off
        boulder(m, fl, V(x, 0.03, z), V(s_ * 1.2, s_ * 0.42, s_), rot_y(x * 5) @ rot_x(0.1), rng)
    return m


def cross_build(R, far=False):
    m = Mesh(9530)
    rng = np.random.default_rng(9533)
    fl, tm, ir, eg = R["field"], R["timber"], R["iron"], R["galv"]
    w, yb, yt, ya, az = 0.18, -FOOT, 5.1, 4.10, 1.15
    if far:
        for a in (0, 1):
            e, o = (V(w / 2, 0, 0), V(0, 0, w / 2)) if a == 0 else (V(0, 0, w / 2), V(w / 2, 0, 0))
            for sg in (-1, 1):
                m.poly([-e + UP * yb + o * sg, e + UP * yb + o * sg, e + UP * yt + o * sg, -e + UP * yt + o * sg], [tm.uv(0.02, 0), tm.uv(0.2, 0), tm.uv(0.2, 2.4), tm.uv(0.02, 2.4)], o * sg)
        for sg in (-0.92, 0.92):
            m.poly([V(sg * w / 2, ya - w / 2, -az), V(sg * w / 2, ya - w / 2, az), V(sg * w / 2, ya + w / 2, az), V(sg * w / 2, ya + w / 2, -az)], [tm.uv(0.22, 0), tm.uv(0.22, 2.3), tm.uv(0.4, 2.3), tm.uv(0.4, 0)], V(sg, 0, 0))
        n = 5
        A = [V(1.0 * math.sin(PI2 * j / n), -FOOT, 0.95 * math.cos(PI2 * j / n)) for j in range(n)]
        B_ = [V(0.5 * math.sin(PI2 * j / n + 0.4), 0.62 + 0.1 * (j % 2), 0.45 * math.cos(PI2 * j / n + 0.4)) for j in range(n)]
        loft(m, R["heap"], [A, B_], True, crease="all", vcrease="all", fit=True)
        cap(m, fl, B_, UP)
        return m
    # the upright in two lengths of the timber's region, the arm let into it
    for a, b in ((yb, 2.1), (2.1, ya - w / 2 - 0.0), (ya + w / 2 - 0.18, yt)):
        bar(m, tm, V(0, a, 0), V(0, b, 0), w, w, up=V(0, 0, 1), bev=0.012, caps=(False, b == yt), vert=True, l0=0.0 if a == yb else 0.05)
    for sg in (-1, 1):
        bar(m, tm, V(0, ya, sg * (w / 2 - 0.09)), V(0, ya, sg * az), w * 0.97, w * 0.97, bev=0.012, caps=(False, True), vert=True, l0=0.1)
    for sg in (-1, 1):  # iron plates across the joint, bolted through
        x = sg * (w / 2 + 0.006)
        for P in ([V(x, ya - 0.035, -0.30), V(x, ya - 0.035, 0.30), V(x, ya + 0.035, 0.30), V(x, ya + 0.035, -0.30)], [V(x + sg * 0.004, ya - 0.34, -0.035), V(x + sg * 0.004, ya - 0.34, 0.035), V(x + sg * 0.004, ya + 0.34, 0.035), V(x + sg * 0.004, ya + 0.34, -0.035)]):
            lng = np.linalg.norm(P[1] - P[0]) > 0.2
            m.poly(P, [ir.uv(0.02, 0.0), ir.uv(0.02, 0.4), ir.uv(0.09, 0.4), ir.uv(0.09, 0.0)] if lng else [ir.uv(0.02, 0.0), ir.uv(0.09, 0.0), ir.uv(0.09, 0.4), ir.uv(0.02, 0.4)], V(sg, 0, 0))
            for i in range(4):
                a, b = P[i], P[(i + 1) % 4]
                bk = V(sg * -0.012, 0, 0)
                m.poly([a, b, b + bk, a + bk], [ir.uv(0.1, 0.0), ir.uv(0.1, 0.2), ir.uv(0.11, 0.2), ir.uv(0.11, 0.0)], (a + b) / 2 - sum(P) / 4)
        for y, z in ((ya, 0.24), (ya, -0.24), (ya + 0.27, 0), (ya - 0.27, 0)):
            p = V(x + sg * 0.004, y, z)
            hb = [p + 0.018 * V(0, math.cos(PI2 * i / 6), math.sin(PI2 * i / 6)) for i in range(6)]
            ht = [q + V(sg * 0.014, 0, 0) for q in hb]
            m.poly(ht, [ir.uv(0.15 + 0.01 * (i % 2), 0.1 + 0.01 * (i // 3)) for i in range(6)], V(sg, 0, 0))
            for i in range(6):
                j = (i + 1) % 6
                m.poly([hb[i], hb[j], ht[j], ht[i]], [ir.uv(0.15, 0.1), ir.uv(0.16, 0.1), ir.uv(0.16, 0.11), ir.uv(0.15, 0.11)], hb[i] + hb[j] - 2 * p)
    yc = 3.55  # the collar the stays are shackled to
    q = [V(sx * (w / 2 + 0.008), 0, sz * (w / 2 + 0.008)) for sx, sz in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        m.poly([a + UP * (yc - 0.03), b + UP * (yc - 0.03), b + UP * (yc + 0.03), a + UP * (yc + 0.03)], [ir.uv(0.02, 0), ir.uv(0.02, 0.2), ir.uv(0.08, 0.2), ir.uv(0.08, 0)], a + b)
        m.poly([a + UP * (yc + 0.03), b + UP * (yc + 0.03), b * 0.9 + UP * (yc + 0.03), a * 0.9 + UP * (yc + 0.03)], [ir.uv(0.02, 0), ir.uv(0.02, 0.2), ir.uv(0.03, 0.2), ir.uv(0.03, 0)], UP)
    for sx, sz in ((1, 1), (1, -1), (-1, -1), (-1, 1)):  # stay cables to eye bolts in the rock
        a, b = V(sx * 0.10, yc, sz * 0.10), V(sx * 1.05, 0.06, sz * 1.10)
        rod(m, eg, a, a + (b - a) * 0.93, 0.006, 3)
        rod(m, eg, a + (b - a) * 0.93, b, 0.014, 5)
        boulder(m, fl, b - UP * 0.03, V(0.26, 0.14, 0.22), rot_y(sx + sz * 2.0), rng)
    pile(m, R, (0.0, 0.0), 0.95, 0.80, rng, big=(0.42, 0.18, 0.36), prof=lambda t: 1 - 0.78 * t ** 1.2, layers=7, gap=0.86, lean=0.3, vary=(0.65, 1.3))
    # the tin box with the summit book in it
    m.box(eg, (-0.13, 1.35, 0.092), (0.13, 1.63, 0.20), grain="y", end=eg)
    bar(m, eg, V(0, 1.64, 0.085), V(0, 1.625, 0.225), 0.29, 0.012, bev=0, end=eg)
    return m


def vent_build(R, far=False):
    m = Mesh(9540)
    rng = np.random.default_rng(9543)
    si, dk = R["sinter"], R["dark"]
    n = 6 if far else 17
    prof = [(1.30, -FOOT), (1.16, -0.03), (0.88, 0.09), (0.60, 0.19), (0.40, 0.25), (0.27, 0.10), (0.13, -0.16)] if not far else [(1.30, -FOOT), (0.80, 0.18), (0.36, 0.36), (0.16, -0.05)]
    G = np.zeros((len(prof), n, 3))
    lob = [rng.uniform(0, PI2) for _ in range(4)]
    shape = lambda a: (1 + 0.10 * math.sin(2 * a + lob[0]) + 0.07 * math.sin(3 * a + lob[1]), 1 + 0.40 * math.sin(a + lob[2]) + 0.2 * math.sin(3 * a + lob[3]))  # noqa: E731
    for i, (rr, y) in enumerate(prof):
        for j in range(n):
            a = PI2 * (j + (0 if far else 0.5 * (i % 2))) / n
            w_, h_ = shape(a)
            w_ += 0 if far else rng.normal(0, 0.05)
            h_ += 0 if far else rng.normal(0, 0.16)
            G[i, j] = (rr * w_ * math.sin(a) * 0.94, y * h_ if y > 0.05 else y, rr * w_ * math.cos(a) * 0.88)
    T = lambda p: si.uv(SIN[0] / 2 + p[0], SIN[1] / 2 - p[2])  # noqa: E731
    for i in range(len(prof) - 1):
        for j in range(n):
            q = (j + 1) % n
            a, b, c, d = G[i, j], G[i, q], G[i + 1, q], G[i + 1, j]
            inner = i >= len(prof) - (3 if not far else 2)
            o = unit((a + b) * V(1, 0, 1)) * (-1.0 if inner else 0.6) + UP * (0.3 if inner else 1.0)
            tris = ([a, b, c], [a, c, d]) if (i + j) % 2 else ([a, b, d], [b, c, d])
            for t in tris:
                m.poly(t, [T(p) for p in t], o)
    mid = G[-1].mean(0)
    for j in range(n):
        if far:
            break
        m.poly([V(*G[-1, j]), V(*G[-1, (j + 1) % n]), mid], [dk.uv(0.03, 0.03), dk.uv(0.07, 0.03), dk.uv(0.05, 0.07)], UP)
    if far:
        m.poly([V(*G[-1, j]) for j in range(n)], [dk.uv(0.03, 0.03 + 0.04 * (j % 2)) for j in range(n)], UP)
        return m
    for k in range(46):  # lumps of the crust lying round it, bedded in it, thickest at the lip
        near = k < 20
        a = PI2 * (k + rng.uniform(-0.4, 0.4)) / 20 if near else rng.uniform(0, PI2)
        rr = rng.uniform(0.40, 0.58) if near else (rng.uniform(1.0, 1.25) if k % 2 else rng.uniform(0.62, 1.0))
        s_ = rng.uniform(0.12, 0.24) if near else rng.uniform(0.09, 0.26)
        w_, h_ = shape(a)
        y = np.interp(rr, [0.3, 0.40, 0.60, 0.88, 1.16], [0.20, 0.25, 0.19, 0.09, -0.03]) * h_
        o = V(math.sin(a), 0, math.cos(a))
        M = rot_y(rng.uniform(0, PI2)) @ rot_x(rng.uniform(-0.2, 0.2)) @ rot_z(rng.uniform(-0.2, 0.2))
        c = V(rr * w_ * o[0] * 0.94, y + s_ * 0.10, rr * w_ * o[2] * 0.88)
        wd = _Sub(si, min(max(SIN[0] / 2 + c[0] - 0.2, 0), SIN[0] - 0.4), min(max(SIN[1] / 2 - c[2] - 0.17, 0), SIN[1] - 0.35), 0.4, 0.35)
        boulder(m, wd, c, V(s_ * rng.uniform(1.0, 1.4), s_ * rng.uniform(0.5, 0.8), s_), M, rng, 5, smooth=0.9)
    return m


class _Sub:
    """A window on a region, that a stone can take for its own."""
    def __init__(self, reg, u, v, w, h):
        self.reg, self.u, self.v, self.wm, self.hm = reg, u, v, w, h

    def uv(self, a, b):
        return self.reg.uv(self.u + min(max(a, 0.0), self.wm), self.v + min(max(b, 0.0), self.hm))


def well_build(R, lod=0):
    m = Mesh(9550)
    rng = np.random.default_rng(9551)
    ru, cp, wa, tm, ir, dk = R["rubble"], R["coping"], R["water"], R["timber"], R["iron"], R["dark"]
    n = (16, 10, 5)[lod]
    ro, ri, h = 1.0, 0.70, 0.62
    pt = lambda r, y, k: V(r * math.sin(PI2 * k / n), y, r * math.cos(PI2 * k / n))  # noqa: E731
    rn = lambda k: V(math.sin(PI2 * k / n), 0, math.cos(PI2 * k / n))  # noqa: E731
    jr = rng.uniform(-0.012, 0.012, (3, n)) if lod == 0 else np.zeros((3, n))
    hh = h if lod < 2 else 0.72
    for k in range(n):
        q = (k + 1) % n
        if n == 16:
            u0, u1 = ru.wm * (k % 4) / 4 * 0.8, ru.wm * ((k % 4) + 1) / 4 * 0.8
        elif n == 10:
            u0, u1 = ru.wm * (k % 3) / 3, ru.wm * ((k % 3) + 1) / 3
        else:
            u0, u1 = (0.0, 1.05) if k % 2 else (1.05, 0.0)
        a, b, c, d = pt(ro + 0.06, -FOOT, k), pt(ro + 0.06, -FOOT, k + 1), pt(ro + jr[0][q], hh, k + 1), pt(ro + jr[0][k], hh, k)
        m.poly([a, b, c, d], [ru.uv(u0, 0), ru.uv(u1, 0), ru.uv(u1, 0.8), ru.uv(u0, 0.8)], rn(k) + rn(k + 1), [rn(k), rn(k + 1), rn(k + 1), rn(k)])
        if lod < 2:
            a, b, c, d = pt(ri, 0.12, k), pt(ri, 0.12, k + 1), pt(ri, hh, k + 1), pt(ri, hh, k)
            m.poly([a, b, c, d], [ru.uv(u0, 0.15), ru.uv(u1, 0.15), ru.uv(u1, 0.65), ru.uv(u0, 0.65)], -(rn(k) + rn(k + 1)), [-rn(k), -rn(k + 1), -rn(k + 1), -rn(k)])
    if lod == 2:
        m.poly([pt(ro, hh, k) for k in range(n)], [cp.uv(0.45 + 0.4 * math.sin(PI2 * k / n), 0.2 + 0.2 * math.cos(PI2 * k / n)) for k in range(n)], UP)
        W = [pt(ri, hh + 0.015, k) for k in range(n)]
        m.poly(W, [dk.uv(0.03, 0.03 + 0.04 * (k % 2)) for k in range(n)], UP)
    else:
        W = [pt(ri, 0.14, k) for k in range(n)]
        m.poly(W, [wa.uv(0.5 + 0.6 * p[0], 0.5 + 0.6 * p[2]) for p in W], UP)
        nc = 9 if lod == 0 else 10  # the coping: slabs, not quite level, worn round
        for k in range(nc):
            gp = 0.012 if lod == 0 else 0.0
            a0, a1 = PI2 * k / nc + gp * 0.6 + (rng.uniform(-0.006, 0.006) if lod == 0 else 0), PI2 * (k + 1) / nc - gp * 0.6
            dy, tl = (rng.uniform(-0.012, 0.012), rng.uniform(-0.02, 0.02)) if lod == 0 else (0.0, 0.0)
            r0, r1 = ri - 0.03 + rng.uniform(-0.01, 0.01) * (lod == 0), ro + 0.04 + rng.uniform(-0.02, 0.02) * (lod == 0)
            y0, y1 = h, h + 0.10 + dy
            as_ = [a0, (a0 + a1) / 2, a1] if lod == 0 else [a0, a1]
            bv = 0.022
            Q = lambda a, r_, y: V(r_ * math.sin(a), y, r_ * math.cos(a))  # noqa: E731
            fl_ = k % 2
            U = lambda i: cp.wm * ((i / (len(as_) - 1)) if fl_ else (1 - i / (len(as_) - 1)))  # noqa: E731
            for i in range(len(as_) - 1):
                p, q = as_[i], as_[i + 1]
                o = V(math.sin((p + q) / 2), 0, math.cos((p + q) / 2))
                bands = (((r1, y0), (r1, y1 - bv), 0.0, 0.07, o), ((r1, y1 - bv), (r1 - bv, y1 + tl), 0.07, 0.10, o + UP), ((r1 - bv, y1 + tl), (r0 + bv, y1 - tl), 0.10, 0.36, UP), ((r0 + bv, y1 - tl), (r0, y1 - bv), 0.36, 0.39, UP - o), ((r0, y1 - bv), (r0, y0), 0.39, 0.42, -o)) if lod == 0 else \
                        (((r1, y0), (r1, y1), 0.0, 0.10, o), ((r1, y1), (r0, y1), 0.10, 0.38, UP), ((r0, y1), (r0, y0), 0.38, 0.42, -o))
                for (ra, ya), (rb, yb), va, vb, out in bands:
                    m.poly([Q(p, ra, ya), Q(q, ra, ya), Q(q, rb, yb), Q(p, rb, yb)], [cp.uv(U(i), va), cp.uv(U(i + 1), va), cp.uv(U(i + 1), vb), cp.uv(U(i), vb)], out)
            if lod == 0:  # the joints between them
                for a, sg in ((a0, -1), (a1, 1)):
                    o = V(math.cos(a), 0, -math.sin(a)) * sg
                    m.poly([Q(a, r1, y0), Q(a, r0, y0), Q(a, r0, y1 - bv), Q(a, r1, y1 - bv)], [cp.uv(0.1, 0.0), cp.uv(0.4, 0.0), cp.uv(0.4, 0.07), cp.uv(0.1, 0.07)], o)
    # the frame: two leaning posts, a beam across, the pulley on its iron, the rope and bucket
    for sx in (-1, 1):
        a, b = V(sx * 1.25, -FOOT, 0), V(sx * 1.0, 2.28, 0)
        if lod == 2:
            card(m, tm, a - V(0.06, 0, 0), a + V(0.06, 0, 0), b + V(0.06, 0, 0), b - V(0.06, 0, 0), (0.1, 0, 0.4, 1))
        else:
            bar(m, tm, a, b, 0.12, 0.13, up=V(0, 0, 1), bev=0.012 if lod == 0 else 0, caps=(False, True), vert=True, l0=0.0)
    if lod == 2:
        card(m, tm, V(-1.2, 2.10, 0.02), V(-1.2, 2.24, 0.02), V(1.2, 2.24, 0.02), V(1.2, 2.10, 0.02), (0.4, 0, 0.75, 1))
    else:
        bar(m, tm, V(-1.24, 2.17, 0.0), V(1.24, 2.17, 0.0), 0.145, 0.15, bev=0.012 if lod == 0 else 0, caps=(True, True), vert=True, l0=0.0)
    # the trough: a block hollowed out
    x0, x1, z0, z1, ht = -0.95, 1.55, 1.46, 2.34, 0.46
    st = R["basin"]
    P4 = lambda i, y: [V(x0 + i, y, z1 - i), V(x1 - i, y, z1 - i), V(x1 - i, y, z0 + i), V(x0 + i, y, z0 + i)]  # noqa: E731
    lv = [(P4(0.0, -FOOT), 0.0), (P4(0.02, ht - 0.03), 0.62), (P4(0.045, ht), 0.65)]
    if lod:
        lv = [lv[0], (P4(0.02, ht), 0.65)]
    lens_ = [2.5, 0.88, 2.5, 0.88]
    for (A, va), (B_, vb) in zip(lv, lv[1:]):
        if lod == 0:
            B_[:] = [p + V(rng.uniform(-0.008, 0.008), rng.uniform(-0.01, 0.01), rng.uniform(-0.008, 0.008)) for p in B_]
        for i in range(4):
            j = (i + 1) % 4
            m.poly([A[i], A[j], B_[j], B_[i]], [st.uv(0.2 + 0.9 * i % 0.8, va), st.uv(0.2 + 0.9 * i % 0.8 + lens_[i], va), st.uv(0.2 + 0.9 * i % 0.8 + lens_[i], vb), st.uv(0.2 + 0.9 * i % 0.8, vb)], (A[i] + A[j]) / 2 - V(0.3, 0, 1.9) + UP * 0.05)
    top, inn = lv[-1][0], P4(0.16, ht - 0.01)
    for i in range(4):
        j = (i + 1) % 4
        if lod == 2:
            break
        k_ = 3 if i % 2 == 0 else 1
        for a in range(k_):
            f0, f1 = a / k_, (a + 1) / k_
            m.poly([top[i] + (top[j] - top[i]) * f0, top[i] + (top[j] - top[i]) * f1, inn[i] + (inn[j] - inn[i]) * f1, inn[i] + (inn[j] - inn[i]) * f0], [cp.uv(0.03, 0.22), cp.uv(0.87, 0.22), cp.uv(0.87, 0.36), cp.uv(0.03, 0.36)], UP)
        lo = [p - UP * 0.07 for p in inn]
        if lod < 2:
            m.poly([inn[i], inn[j], lo[j], lo[i]], [cp.uv(0.03, 0.36), cp.uv(0.87, 0.36), cp.uv(0.87, 0.42), cp.uv(0.03, 0.42)], V(0.3, 0, 1.9) - (inn[i] + inn[j]) / 2 * V(1, 0, 1))
    wy = ht - 0.055 if lod < 2 else ht + 0.012
    if lod == 2:
        m.poly(lv[-1][0], [cp.uv(0.03, 0.05), cp.uv(0.87, 0.05), cp.uv(0.87, 0.3), cp.uv(0.03, 0.3)], UP)
        m.poly([V(-0.79, wy, 2.18), V(1.39, wy, 2.18), V(1.39, wy, 1.62), V(-0.79, wy, 1.62)], [wa.uv(0, 0.1), wa.uv(1, 0.1), wa.uv(1, 0.6), wa.uv(0, 0.6)], UP)
    for a in range(2 if lod < 2 else 0):
        xa, xb = x0 + 0.16 + 1.09 * a, x0 + 0.16 + 1.09 * (a + 1)
        m.poly([V(xa, wy, z1 - 0.16), V(xb, wy, z1 - 0.16), V(xb, wy, z0 + 0.16), V(xa, wy, z0 + 0.16)], [wa.uv(0.98 * a, 0.1), wa.uv(0.98 * (1 - a), 0.1), wa.uv(0.98 * (1 - a), 0.66), wa.uv(0.98 * a, 0.66)], UP)
    if lod == 2:
        return m
    # the pulley, wheel and fork
    cx, cy, r = 0.10, 1.90, 0.15
    np_ = 12 if lod == 0 else 6
    if lod == 0:
        for z in (-0.045, 0.045):
            rod(m, ir, V(cx, 2.10, z), V(cx, cy - 0.03, z), 0.010, 4)
        rod(m, ir, V(cx, cy, -0.06), V(cx, cy, 0.06), 0.014, 6, 0.0, (True, True))
    for j in range(np_):
        a, b = PI2 * j / np_, PI2 * (j + 1) / np_
        A, B_ = V(math.cos(a), math.sin(a), 0), V(math.cos(b), math.sin(b), 0)
        c = V(cx, cy, 0)
        for za, ra, zb_, rb in ((-0.028, r, 0.0, r - 0.025), (0.0, r - 0.025, 0.028, r)):
            m.poly([c + A * ra + V(0, 0, za), c + B_ * ra + V(0, 0, za), c + B_ * rb + V(0, 0, zb_), c + A * rb + V(0, 0, zb_)], [ir.uv(0.02, 0.05), ir.uv(0.02, 0.12), ir.uv(0.05, 0.12), ir.uv(0.05, 0.05)], A + B_)
        for z in (-0.028, 0.028):
            for ra, rb in ((r, r - 0.035), (0.045, 0.0)) if lod == 0 else ((r, 0.0),):
                P = [c + A * ra + V(0, 0, z), c + B_ * ra + V(0, 0, z), c + B_ * rb + V(0, 0, z), c + A * rb + V(0, 0, z)]
                P = P if rb else P[:3]
                m.poly(P, [ir.uv(0.1, 0.05), ir.uv(0.1, 0.12), ir.uv(0.13, 0.12), ir.uv(0.13, 0.05)][:len(P)], V(0, 0, z))
        if lod == 0:
            for z in (0.028, -0.028):
                m.poly([c + A * (r - 0.035) + V(0, 0, z), c + B_ * (r - 0.035) + V(0, 0, z), c + B_ * (r - 0.035), c + A * (r - 0.035)], [ir.uv(0.1, 0.05), ir.uv(0.1, 0.12), ir.uv(0.12, 0.12), ir.uv(0.12, 0.05)], -(A + B_))
    if lod == 0:
        for j in range(4):  # spokes
            a = PI2 * j / 4 + 0.3
            d = V(math.cos(a), math.sin(a), 0)
            rod(m, ir, V(cx, cy, 0) + d * 0.03, V(cx, cy, 0) + d * (r - 0.03), 0.009, 4)
    rope = R["rope"]
    bx, by = cx + r - 0.008, 1.02
    rod(m, rope, V(bx, cy, 0), V(bx, by + 0.42, 0), 0.010, 5 if lod == 0 else 3)
    a, b = V(cx - r + 0.008, cy, 0), V(-0.93, 0.95, 0.30)
    pts = [a, a + (b - a) * 0.33 - UP * 0.10, a + (b - a) * 0.66 - UP * 0.10, b] if lod == 0 else [a, b]
    for p, q in zip(pts, pts[1:]):
        rod(m, rope, p, q, 0.010, 5 if lod == 0 else 3)
    if lod == 0:
        rod(m, ir, V(-1.10, 0.95, 0.0), V(-0.92, 0.95, 0.31), 0.012, 5, 0.0, (True, True))  # the peg it is made fast to
    # the bucket: staves and hoops, a bail
    nb = 12 if lod == 0 else 6
    c = V(bx, by, 0)
    sec = [(0.125, 0.0), (0.158, 0.25)]
    for j in range(nb):
        A, B_ = V(math.sin(PI2 * j / nb), 0, math.cos(PI2 * j / nb)), V(math.sin(PI2 * (j + 1) / nb), 0, math.cos(PI2 * (j + 1) / nb))
        uv = [tm.uv(0.42 * j / nb, 0.5), tm.uv(0.42 * (j + 1) / nb, 0.5), tm.uv(0.42 * (j + 1) / nb, 0.75), tm.uv(0.42 * j / nb, 0.75)]
        P = lambda K_, i, k_=1.0: c + K_ * sec[i][0] * k_ + UP * sec[i][1]  # noqa: E731
        m.poly([P(A, 0), P(B_, 0), P(B_, 1), P(A, 1)], uv, A + B_, [A, B_, B_, A])
        m.poly([P(A, 0, 0.9), P(B_, 0, 0.9), P(B_, 1, 0.9), P(A, 1, 0.9)], uv, -(A + B_), [-A, -B_, -B_, -A])
        if lod == 0:
            m.poly([P(A, 1), P(B_, 1), P(B_, 1, 0.9), P(A, 1, 0.9)], [uv[3], uv[2], tm.uv(0.42 * (j + 1) / nb, 0.77), tm.uv(0.42 * j / nb, 0.77)], UP)
            for y in (0.04, 0.185):
                rr = 0.125 + 0.033 * y / 0.25 + 0.004
                m.poly([c + A * rr + UP * y, c + B_ * rr + UP * y, c + B_ * (rr + 0.004) + UP * (y + 0.028), c + A * (rr + 0.004) + UP * (y + 0.028)], [ir.uv(0.02, 0.1), ir.uv(0.02, 0.17), ir.uv(0.05, 0.17), ir.uv(0.05, 0.1)], A + B_, [A, B_, B_, A])
    D_ = [c + V(0.12 * math.sin(PI2 * j / nb), 0.02, 0.12 * math.cos(PI2 * j / nb)) for j in range(nb)]
    m.poly(D_, [wa.uv(0.4 + p[0] - c[0], 0.4 + p[2]) for p in D_], UP)
    m.poly([p - UP * 0.02 for p in D_], [tm.uv(0.1 + p[0] - c[0], 1.0 + p[2]) for p in D_], -UP)
    if lod == 0:
        bl = [c + V(0, 0.24, 0.155), c + V(0, 0.36, 0.11), c + V(0, 0.42, 0.0), c + V(0, 0.36, -0.11), c + V(0, 0.24, -0.155)]
        for p, q in zip(bl, bl[1:]):
            rod(m, ir, p, q, 0.006, 4)
        for sx in (-1, 1):  # iron straps where the beam sits on its posts
            xx = sx * 1.0
            m.box(ir, (xx - 0.03, 2.08, -0.082), (xx + 0.03, 2.256, 0.082), grain="y", skip="-y")
    return m


def paint_rope(L):
    tw = np.sin((L.Y + 0.8 * L.X) * PI2 / 0.022)
    L.put(ONE(L), mix(rgb(118, 102, 74), rgb(188, 172, 134), 0.5 + 0.5 * tw), 0.002 * tw, 0.9, 1.0)
    L.tint(ss(0.4, 1.6, L.noise(0.03, 0.2, 1.6)), rgb(96, 90, 72), 0.4)


region("rope", 0.06, 0.9, 130, paint_rope)
# ----------------------------------------------------------------------------------------------
# the motorhome
# ----------------------------------------------------------------------------------------------
CB = dict(x0=-2.40, y0=0.45, xb=-2.35, xf=1.60, z=1.08, yr=2.85, sill=0.50, wx=(-1.50, 2.52), wr=0.35, ar=0.43)
CWIN = [(-1.98, -1.02, 1.42, 2.02), (-0.62, 0.24, 1.42, 2.02)]  # the windows in its sides: x0, x1, y0, y1


def grp(L, c, dirt=1.0):
    """Gel coat on glass fibre, twenty summers old: chalky, yellowed a little, grey runs down it."""
    big, mid = L.noise(0.9, beta=2.3), L.noise(0.08, beta=1.8)
    L.put(ONE(L), np.asarray(c, np.float32) * (1 + 0.022 * big + 0.012 * mid)[..., None], 0.0002 * mid, 0.42, 1.0)
    L.tint(ss(0.4, 1.8, L.noise(0.05, 0.9, 1.7)), rgb(166, 160, 142), 0.12 * dirt)
    L.tint(ss(0.7, 2.0, L.noise(0.6, beta=2.0)), rgb(188, 178, 152), 0.18 * dirt)
    L.rough = np.clip(L.rough + 0.12 * ss(0.2, 1.6, mid), 0, 1)


OFFW = rgb(216, 212, 200)


def seam(L, d, k=0.6, w=0.006):
    s = ss(w, w * 0.3, np.abs(d))
    L.shade(s, k)
    L.hgt = L.hgt - 0.003 * s


def boxline(L, x0, y0, x1, y1):
    """How far a point is from the outline of a rectangle (inside it: less than nothing)."""
    return np.maximum(np.maximum(x0 - L.X, L.X - x1), np.maximum(y0 - L.Y, L.Y - y1))


def paint_cbody(L):
    """The living box's side, both of them (x from CB.x0, y from CB.y0): panels, a faded stripe, hatches, vents."""
    grp(L, OFFW)
    x, y = L.X + CB["x0"], L.Y + CB["y0"]
    wob = 0.003 * L.noise(0.3, beta=2.0)
    for ya, yb, c, k in ((1.02, 1.17, rgb(96, 104, 112), 0.85), (1.20, 1.235, rgb(122, 74, 58), 0.8)):
        L.tint(ss(ya, ya + 0.008, y) * ss(yb, yb - 0.008, y) * (1 - 0.35 * ss(0.4, 1.6, L.noise(0.4, 0.08, 1.7))), c, k)
    L.tint(ss(0.80, 0.78, y + wob), rgb(168, 168, 164), 0.9)  # the skirt, a grey of its own
    for q in (y - 0.80, y - 2.80):
        seam(L, q, 0.45)
    L.tint(ss(0.0, 0.03, y - 2.76), rgb(168, 170, 170), 0.7)  # the roof's alloy trim
    seam(L, x - 1.60, 0.5)
    for a, b, c, d in ((-0.95, 0.88, -0.35, 1.30), (0.35, 0.55, 1.0, 0.77), (-2.2, 0.55, -1.98, 0.77)):  # hatches
        q = boxline(L, a - CB["x0"], b - CB["y0"], c - CB["x0"], d - CB["y0"])
        seam(L, q, 0.55)
        for xx in (a + 0.09, c - 0.09):
            L.tint(L.rect(xx - 0.02 - CB["x0"], d - 0.05 - CB["y0"], xx + 0.02 - CB["x0"], d - 0.03 - CB["y0"]), rgb(60, 60, 60), 0.8)
    for a, b in ((0.38, 1.40), (0.38, 1.80)):  # the fridge's two vents
        q = boxline(L, a - CB["x0"], b - CB["y0"], a + 0.42 - CB["x0"], b + 0.22 - CB["y0"])
        seam(L, q, 0.4)
        inn = ss(-0.02, -0.03, q)
        L.shade(inn * ((y % 0.03) < 0.014), 0.62)
    pts = []
    for a, b, c, d in CWIN:  # (under the windows of the near model: what the far one shows)
        q = boxline(L, a - CB["x0"], c - CB["y0"], b - CB["x0"], d - CB["y0"])
        L.put(ss(0.012, 0.0, q), rgb(44, 46, 48), 0.0, 0.5)
        L.put(ss(-0.03, -0.045, q), rgb(50, 58, 62), 0.0, 0.2)
        pts += [(a - CB["x0"] + 0.03, c - CB["y0"]), (b - CB["x0"] - 0.03, c - CB["y0"])]
    pts += [(L.rng.uniform(0, L.wm), 2.80 - CB["y0"]) for _ in range(16)]
    drips(L, pts, rgb(112, 108, 94), 0.32, 0.45, 0.012)
    L.tint(ss(0.42, 0.0, y - 0.48) * ss(-0.8, 1.2, L.noise(0.1, 0.25, 1.7)), rgb(122, 110, 90), 0.55)  # the road's dirt
    for wx in CB["wx"][:1]:
        L.tint(ss(0.62, 0.42, np.hypot(x - wx, y - 0.36)), rgb(108, 98, 82), 0.5)


def paint_cabside(L):
    """The cab's side: the door, its window, its handle, a black arch and sill (x from 1.60, y from 0.30)."""
    grp(L, OFFW)
    x, y = L.X + 1.60, L.Y + 0.30
    L.tint(ss(0.62, 0.60, y), rgb(62, 63, 64), 0.92)
    win = poly_mask(L, [(0.10, 0.98), (0.10, 1.66), (0.46, 1.66), (0.92, 1.05), (0.92, 0.98)], 0.6)
    L.put(win, rgb(36, 38, 40), 0.0, 0.5)
    inn = poly_mask(L, [(0.13, 1.01), (0.13, 1.63), (0.445, 1.63), (0.865, 1.07), (0.865, 1.01)], 0.6)
    L.put(inn, mix(rgb(46, 54, 58), rgb(96, 108, 114), ss(1.25, 1.95, y + 0.1 * x)), -0.003, 0.12)
    for s_ in ([(0.05, 0.36), (0.05, 1.70)], [(0.05, 0.36), (0.58, 0.36)], [(0.99, 0.86), (0.99, 1.0)], [(0.62, 0.66), (0.99, 0.86)]):
        k = L.lines([tuple(s_)], 0.007, 0.5)
        L.shade(k, 0.6)
        L.hgt = L.hgt - 0.003 * k
    L.put(L.rect(0.10, 0.80, 0.26, 0.835), rgb(40, 41, 42), 0.006, 0.6)  # the handle
    L.put(L.rect(1.12, 0.72, 1.20, 0.75), rgb(190, 104, 36), 0.004, 0.3)  # the side repeater
    L.shade(ss(0.012, 0.0, np.abs(y - 0.93 - 0.05 * x)) * (y < 1.2), 0.12)  # a crease in the panel
    d = np.hypot(x - CB["wx"][1], y - 0.36)
    L.tint(ss(0.50, 0.485, d), rgb(52, 53, 54), 0.95)
    L.tint(ss(0.35, 0.0, y - 0.38) * ss(-0.8, 1.2, L.noise(0.1, 0.2, 1.7)), rgb(122, 110, 90), 0.5)


def cab_front():
    """The cab's front from the bumper's foot to the roof, down its middle: (x, y)."""
    return [[(3.40, 0.30), (3.49, 0.36), (3.51, 0.58), (3.46, 0.645)], [(3.45, 0.65), (3.42, 0.90), (3.35, 1.04), (3.22, 1.12)], [(3.21, 1.125), (2.90, 1.28)], [(2.88, 1.285), (2.60, 1.66), (2.32, 2.03)]]


def paint_cface(L):
    """Half the cab's front, unrolled (x: out from the middle; y: up over the bumper, the nose, the bonnet and the
    windscreen, as cab_v() measures it). The other half is its mirror image; no maker's badge."""
    grp(L, OFFW)
    v = cab_v()
    n0, h0, s0, s1 = v[1][0], v[2][0], v[3][0], v[3][-1]
    y, x = L.Y, L.X
    L.put(ss(n0, n0 - 0.01, y), rgb(66, 67, 68) * (1 + 0.05 * L.noise(0.05, beta=1.6))[..., None], 0.0, 0.7)  # the bumper, plain plastic
    L.shade(L.rect(0.0, 0.07, 0.42, 0.14) * ((y % 0.02) < 0.01), 0.6)
    q = boxline(L, -0.3, 0.17, 0.26, 0.28)  # the plate: blank
    L.put(ss(0.006, 0.0, q), rgb(196, 194, 182), 0.004, 0.4)
    gr = L.rect(0.0, n0 + 0.06, 0.52, n0 + 0.24)  # the grille
    L.put(gr, rgb(34, 35, 36), -0.004, 0.6)
    L.tint(gr * ((y % 0.036) < 0.014), rgb(92, 93, 94), 0.8)
    hl = poly_mask(L, [(0.57, n0 + 0.05), (0.57, n0 + 0.25), (0.90, n0 + 0.31), (0.96, n0 + 0.14), (0.86, n0 + 0.04)], 0.6)
    L.put(hl, rgb(148, 154, 158), 0.004, 0.12)
    L.shade(ss(0.012, 0.003, np.abs(np.hypot(x - 0.70, y - n0 - 0.15) - 0.075)) * hl, 0.5)
    L.shade(ss(0.055, 0.02, np.hypot(x - 0.70, y - n0 - 0.15)) * hl, 0.45)
    L.tint(L.rect(0.86, n0 + 0.10, 0.93, n0 + 0.27) * hl, rgb(196, 112, 44), 0.8)
    L.shade(np.clip(blur(hl, 1.5) - hl, 0, 1) * 1.6, 0.5)
    seam(L, y - h0 - 0.0, 0.6)
    seam(L, np.where(y > h0, x - 0.80, 1.0), 0.5)
    L.put(ss(s0 - 0.10, s0 - 0.09, y) * (x < 0.86), rgb(40, 41, 42), 0.0, 0.7)  # the scuttle
    gl = boxline(L, -1.0, s0 + 0.03, 0.80, s1 - 0.05)
    L.put(ss(0.03, 0.02, gl), rgb(30, 31, 32), 0.0, 0.5)
    ins = ss(-0.01, -0.02, gl)
    L.put(ins, mix(rgb(40, 47, 50), rgb(104, 116, 122), ss(s0 + 0.1, s1, y + 0.08 * L.noise(0.6, beta=2.2))), 0.0, 0.1)
    L.tint(ins * ss(s1 - 0.17, s1 - 0.15, y), rgb(150, 152, 150), 0.7)  # the blind folded up inside
    L.tint(ins * L.rect(0.18, s0, 0.60, s0 + 0.20), rgb(24, 25, 26), 0.6)  # the wheel and dash
    w = L.lines([((0.62, s0 - 0.02), (0.06, s0 + 0.10))], 0.018, 0.4)
    L.put(w, rgb(20, 20, 21), 0.01, 0.6)
    fly = L.discs([(L.rng.uniform(0, 1), L.rng.uniform(0, s1), L.rng.uniform(0.002, 0.005)) for _ in range(70)])
    L.tint(fly, rgb(64, 56, 44), 0.6)
    L.tint(ss(0.35, 0.0, y) * ss(-0.8, 1.2, L.noise(0.1, 0.2, 1.7)), rgb(122, 110, 90), 0.4)


def cab_v():
    out, s = [], 0.0
    last = None
    for seg in cab_front():
        row = []
        for p in seg:
            if last is not None:
                s += math.hypot(p[0] - last[0], p[1] - last[1])
            row.append(s)
            last = p
        out.append(row)
    return out


def paint_glass(L):
    """An acrylic caravan window: a grey rubbery frame, tinted glass, a pleated blind half drawn down inside it."""
    L.put(ONE(L), mix(rgb(46, 54, 58), rgb(84, 96, 102), ss(0.0, 1.0, L.Y / L.hm + 0.15 * L.noise(0.5, beta=2.2))), 0.0, 0.12, 1.0)
    bl = ss(0.36, 0.355, L.Y - L.hm + 0.62)
    L.tint(1 - bl, rgb(150, 148, 138) * (1 - 0.14 * ((L.Y % 0.02) < 0.008))[..., None], 0.62)
    cu = ss(0.15, 0.13, np.minimum(L.X, L.wm - L.X) + 0.01 * np.sin(L.Y * 9))
    L.tint(cu, rgb(168, 152, 124) * (0.86 + 0.16 * np.sin(L.X * PI2 / 0.032))[..., None], 0.66)
    edge(L, 0.4, 0.03)
    fr = ss(0.022, 0.018, np.minimum(np.minimum(L.X, L.wm - L.X), np.minimum(L.Y, L.hm - L.Y)))
    L.put(fr, rgb(50, 52, 54), 0.0, 0.6)
    L.tint(ss(0.6, 1.9, L.noise(0.05, 0.4, 1.7)), rgb(150, 146, 132), 0.22)


def paint_cdoor(L):
    """The living-room door, in its frame: a moulded panel, a window at the top, a lock."""
    grp(L, OFFW * 0.985, 0.8)
    for d, k in ((0.010, 0.55), (0.05, 0.22)):
        seam(L, boxline(L, d, d, L.wm - d, L.hm - d), k)
    q = boxline(L, 0.14, 1.08, L.wm - 0.14, 1.60)
    L.put(ss(0.012, 0.0, q), rgb(48, 50, 52), 0.0, 0.5)
    L.put(ss(-0.02, -0.032, q), mix(rgb(56, 64, 68), rgb(104, 116, 120), ss(1.1, 1.6, L.Y)), -0.002, 0.15)
    seam(L, boxline(L, 0.12, 0.16, L.wm - 0.12, 0.86), 0.25, 0.012)
    L.put(L.rect(0.05, 0.92, 0.10, 1.06), rgb(44, 45, 46), 0.006, 0.5)
    L.tint(ss(0.3, 0.0, L.Y) * ss(-0.8, 1.2, L.noise(0.1, 0.2, 1.7)), rgb(122, 110, 90), 0.5)


def paint_wheel(L):
    """A van's wheel, square on: the tyre's wall, a dull steel rim with its slots, the nuts."""
    x, y = L.X - L.wm / 2, L.Y - L.hm / 2
    r, a = np.hypot(x, y), np.arctan2(y, x)
    L.put(ONE(L), rgb(40, 39, 38) * (1 + 0.06 * L.noise(0.04, beta=1.6))[..., None], 0.001 * np.sin(r * PI2 / 0.02), 0.88, 1.0)
    L.tint(ss(0.24, 0.35, r) * ss(-0.8, 1.2, L.noise(0.08, beta=1.8)), rgb(112, 100, 82), 0.5)
    rim = ss(0.222, 0.218, r)
    L.put(rim, rgb(142, 143, 142) * (1 + 0.05 * L.noise(0.1, beta=1.8))[..., None], 0.0, 0.5)
    L.shade(ss(0.012, 0.0, np.abs(r - 0.222)), 0.6)
    L.shade(ss(0.012, 0.0, np.abs(r - 0.185)), 0.35)
    sl = ss(0.022, 0.018, np.abs(r - 0.148)) * ss(0.12, 0.09, np.abs((a / PI2 * 12) % 1.0 - 0.5) - 0.12)
    L.put(sl, rgb(18, 18, 18), -0.01, 0.9)
    L.put(ss(0.062, 0.058, r), rgb(92, 93, 93), 0.004, 0.5)
    nt = L.discs([(L.wm / 2 + 0.085 * math.cos(PI2 * i / 5), L.hm / 2 + 0.085 * math.sin(PI2 * i / 5), 0.011) for i in range(5)])
    L.put(nt, rgb(88, 80, 72), 0.006, 0.5)
    L.tint(rim * ss(0.3, 1.6, L.noise(0.05, beta=1.7)), rgb(112, 92, 70), 0.45)


def paint_tread(L):
    L.put(ONE(L), rgb(46, 44, 42), 0.0, 0.92, 1.0)
    for x in (0.05, 0.10, 0.15):
        L.shade(ss(0.007, 0.004, np.abs(L.X - x)), 0.6)
    L.shade(((L.Y % 0.03) < 0.008) * ss(0.03, 0.04, np.abs(L.X - 0.10)), 0.5)
    L.tint(ss(-0.2, 1.4, L.noise(0.06, beta=1.8)), rgb(112, 100, 82), 0.4)


PAINTS = [rgb(118, 40, 34), rgb(206, 203, 192), rgb(44, 84, 118), rgb(204, 92, 36), rgb(34, 34, 34), rgb(150, 153, 154), rgb(196, 164, 64), rgb(66, 92, 74)]
RED_, WHT_, BLU_, ORG_, BLK_, ALU_, YEL_, GRN_ = range(8)


def paint_paints(L):
    """Eight small patches of plain things: enamel, plastic, rubber, alloy."""
    i = np.clip((L.X / 0.1).astype(int), 0, 7)
    c = np.array(PAINTS, np.float32)[i]
    n = L.noise(0.05, beta=1.7)
    L.put(ONE(L), c * (1 + 0.06 * n)[..., None], 0.0004 * n, 0.5, 1.0)
    L.tint(ss(0.4, 1.8, L.noise(0.03, 0.12, 1.7)), rgb(120, 110, 94), 0.35)


def paint_lamps(L):
    """The back lamp: red, amber and clear, one above another; a red reflector; a black vent (the last tenth)."""
    L.put(ONE(L), rgb(130, 26, 22), 0.0, 0.2, 1.0)
    L.put(ss(0.20, 0.196, L.Y) * ss(0.10, 0.104, L.Y), rgb(196, 106, 36), 0.0, 0.2)
    L.put(ss(0.10, 0.096, L.Y), rgb(186, 184, 176), 0.0, 0.2)
    L.shade(np.abs(np.sin(L.X * PI2 / 0.016)) * 0.6 + 0.4 * np.abs(np.sin(L.Y * PI2 / 0.016)), 0.22)
    for y in (0.10, 0.20):
        L.shade(ss(0.005, 0.002, np.abs(L.Y - y)), 0.7)
    edge(L, 0.55, 0.008)


def paint_chair(L):
    """The sling of a camp chair: faded blue-green cloth, sewn hems."""
    w = np.sin(L.X * PI2 / 0.02) * np.sin(L.Y * PI2 / 0.02)
    L.put(ONE(L), rgb(74, 96, 98) * (1 + 0.05 * L.noise(0.2, beta=2.1) + 0.03 * w)[..., None], 0.0003 * w, 0.9, 1.0)
    L.tint(ss(0.0, 1.6, L.noise(0.2, 0.3, 2.0)), rgb(128, 138, 130), 0.4)
    for d in (0.03, L.wm - 0.03):
        L.shade(ss(0.004, 0.002, np.abs(L.X - d)), 0.4)
    edge(L, 0.3, 0.02)


region("cbody", 5.24, 2.42, 66, paint_cbody)
region("cabside", 1.72, 1.78, 85, paint_cabside)
region("cface", 1.0, cab_v()[-1][-1], 112, paint_cface)
region("glass", 0.96, 0.60, 95, paint_glass)
region("cdoor", 0.62, 1.74, 95, paint_cdoor)
region("wheel", 0.72, 0.72, 130, paint_wheel)
region("tread", 0.20, 0.55, 100, paint_tread)
region("paints", 0.8, 0.4, 80, paint_paints)
region("lamps", 0.10, 0.30, 140, paint_lamps)
region("chair", 0.48, 0.55, 90, paint_chair)
region("cwhite", 0.8, 0.8, 60, lambda L: grp(L, OFFW * 0.97, 1.6))


def swatch(R, k):
    return _Sub(R["paints"], 0.1 * k + 0.02, 0.02, 0.06, 0.36)


def window_ring(m, frame, glass, pts, at, t=0.022, rim=0.028, uv=None):
    """A framed window standing `t` proud of a wall, its glass set back in the frame. pts: (a, b) round it, convex;
    at(a, b, d): the point d out from the wall."""
    P = np.array(pts, float)
    c = P.mean(0)
    q = np.array([p + (c - p) / np.linalg.norm(c - p) * rim * 1.25 for p in P])
    lo, hi = q.min(0), q.max(0)
    out = unit(at(c[0], c[1], 1.0) - at(c[0], c[1], 0.0))
    n = len(P)
    f = lambda i, j: frame.uv(0.03 + 0.01 * i, 0.05 + 0.01 * j)  # noqa: E731
    for i in range(n):
        j = (i + 1) % n
        A, B_, C, D_ = P[i], P[j], q[j], q[i]
        e = at(*((A + B_) / 2), 0) - at(*c, 0)
        m.poly([at(*A, 0.0), at(*B_, 0.0), at(*(B_ + (c - B_) * 0.01), t), at(*(A + (c - A) * 0.01), t)], [f(0, 0), f(1, 0), f(1, 1), f(0, 1)], e)
        m.poly([at(*(A + (c - A) * 0.01), t), at(*(B_ + (c - B_) * 0.01), t), at(*C, t * 0.95), at(*D_, t * 0.95)], [f(0, 0), f(1, 0), f(1, 1), f(0, 1)], out)
        m.poly([at(*D_, t * 0.95), at(*C, t * 0.95), at(*C, 0.004), at(*D_, 0.004)], [f(0, 0), f(1, 0), f(1, 1), f(0, 1)], -e)
    if uv is None:
        uv = lambda p: ((p[0] - lo[0]) / (hi[0] - lo[0]) * glass.wm, (p[1] - lo[1]) / (hi[1] - lo[1]) * glass.hm)  # noqa: E731
    m.poly([at(*p, 0.004) for p in q], [glass.uv(*uv(p)) for p in q], out)


def octagon(x0, x1, y0, y1, c=0.06):
    return [(x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1 - c), (x1 - c, y1), (x0 + c, y1), (x0, y1 - c), (x0, y0 + c)]


def van_wheel(m, R, c, s, r, n, w=0.20, lod=0):
    """A wheel on the axis Z at c (its middle), its outside towards s."""
    tr, wh = R["tread"], R["wheel"]
    k = 0.35 / r
    prof = [(r * 0.90, -w * 0.5), (r * 0.985, -w * 0.38), (r, 0.0), (r * 0.985, w * 0.38), (r * 0.90, w * 0.5), (r * 0.68, w * 0.53), (r * 0.62, w * 0.44), (r * 0.52, w * 0.22), (r * 0.20, w * 0.36), (r * 0.17, w * 0.50)]
    if lod:
        prof = [(r, -w * 0.4), (r, w * 0.4), (r * 0.66, w * 0.52), (r * 0.55, w * 0.25), (r * 0.17, w * 0.4)]
    P = lambda i, a: c + V(prof[i][0] * math.cos(a), prof[i][0] * math.sin(a), s * prof[i][1])  # noqa: E731
    nt = 4 if not lod else 1  # (so many bands of it are tread)
    for i in range(len(prof) - 1):
        for j in range(n):
            a, b = PI2 * j / n, PI2 * (j + 1) / n
            d = V(math.cos((a + b) / 2), math.sin((a + b) / 2), 0)
            if i < nt:
                v0, v1 = 0.27 * (j % 2), 0.27 * (j % 2) + 0.27
                u0, u1 = 0.2 * i / nt, 0.2 * (i + 1) / nt
                uv = [tr.uv(u0, v0), tr.uv(u0, v1), tr.uv(u1, v1), tr.uv(u1, v0)]
                sl = (i - (nt - 1) / 2) / nt * 1.6 if not lod else 0
                na, nb = [unit(V(math.cos(q), math.sin(q), s * sl)) for q in (a, b)]
                m.poly([P(i, a), P(i, b), P(i + 1, b), P(i + 1, a)], uv, d + V(0, 0, s * sl), [na, nb, nb, na])
            else:
                T = lambda i_, a_: wh.uv(0.36 + prof[i_][0] * k * math.cos(a_), 0.36 + prof[i_][0] * k * math.sin(a_))  # noqa: E731
                out = V(0, 0, s) + (d * (0.6 if i == nt else (-0.8 if prof[i + 1][1] < prof[i][1] else 0.4)))
                m.poly([P(i, a), P(i, b), P(i + 1, b), P(i + 1, a)], [T(i, a), T(i, b), T(i + 1, b), T(i + 1, a)], out)
    e = len(prof) - 1
    m.poly([P(e, PI2 * j / n) for j in range(n)], [wh.uv(0.36 + prof[e][0] * k * math.cos(PI2 * j / n), 0.36 + prof[e][0] * k * math.sin(PI2 * j / n)) for j in range(n)], V(0, 0, s))


def ring_tube(m, reg, c, e1, e2, R_, r, n, sides):
    """A hoop of round section: a tyre, a coil's turn."""
    ax = np.cross(e1, e2)
    P = lambda j, i: c + (e1 * math.cos(PI2 * j / n) + e2 * math.sin(PI2 * j / n)) * (R_ + r * math.cos(PI2 * i / sides)) + ax * r * math.sin(PI2 * i / sides)  # noqa: E731
    N = lambda j, i: unit((e1 * math.cos(PI2 * j / n) + e2 * math.sin(PI2 * j / n)) * math.cos(PI2 * i / sides) + ax * math.sin(PI2 * i / sides))  # noqa: E731
    sg = min(reg.hm, PI2 * R_ / n)
    for j in range(n):
        for i in range(sides):
            m.poly([P(j, i), P(j + 1, i), P(j + 1, i + 1), P(j, i + 1)], [reg.uv(reg.wm * i / sides, 0), reg.uv(reg.wm * i / sides, sg), reg.uv(reg.wm * (i + 1) / sides, sg), reg.uv(reg.wm * (i + 1) / sides, 0)],
                   N(j, i) + N(j + 1, i + 1), [N(j, i), N(j + 1, i), N(j + 1, i + 1), N(j, i + 1)])


def bicycle(m, R, x, y, s, col, lod):
    """A bicycle standing on the carrier, across the camper's back; s: which way it looks."""
    P = lambda z, h, d=0.0: V(x + d, y + h, s * z)  # noqa: E731
    pa, bk, al = swatch(R, col), swatch(R, BLK_), swatch(R, ALU_)
    n = 12 if lod == 0 else 6
    hr, hf, bb_, st, hd, ht = (-0.50, 0.34), (0.52, 0.34), (-0.07, 0.29), (-0.21, 0.76), (0.37, 0.62), (0.34, 0.74)
    for h in (hr, hf):
        ring_tube(m, bk, P(*h), V(0, 0, 1), V(0, 1, 0), 0.32, 0.016, n, 4 if lod == 0 else 3)
        if lod == 0:
            for k in range(4):
                a = math.pi * k / 4 + 0.2
                d = V(0, math.sin(a), math.cos(a)) * 0.31
                rod(m, al, P(*h) - d, P(*h) + d, 0.0025, 3)
            rod(m, al, P(*h, -0.05), P(*h, 0.05), 0.016, 5, 0.0, (True, True))
    q = 5 if lod == 0 else 3
    off = (0.0, 0.0, 0.003, -0.003, 0.003, 0.006, 0.005)  # (a hair apart, where they run into one another)
    for i, (a, b, r) in enumerate(((bb_, st, 0.015), (bb_, hd, 0.018), (st, ht, 0.015), (hd, ht, 0.02), (bb_, hr, 0.010), (st, hr, 0.009), (hd, hf, 0.013))):
        rod(m, pa, P(*a, off[i]), P(*b, off[i]), r, q)
    rod(m, al, P(*st, 0.004), P(st[0] - 0.05, 0.90, 0.004), 0.012, q)
    m.box(bk, tuple(np.minimum(P(-0.38, 0.90, -0.05), P(-0.12, 0.94, 0.05))), tuple(np.maximum(P(-0.38, 0.90, -0.05), P(-0.12, 0.94, 0.05))), skip="")
    rod(m, al, P(*ht), P(0.38, 0.86), 0.012, q)
    rod(m, bk, P(0.38, 0.86) - V(0.09, 0, s * 0.24), P(0.38, 0.86) + V(0.09, 0, s * 0.24), 0.012, q, 0.0, (True, True))
    if lod == 0:
        rod(m, bk, P(*bb_, -0.06), P(*bb_, 0.02), 0.012, 5)
        ring_tube(m, al, P(*bb_, -0.04), V(0, 0, 1), V(0, 1, 0), 0.085, 0.006, 10, 3)
        rod(m, al, P(-0.07, 0.29, -0.06), P(0.06, 0.18, -0.06), 0.009, 4)
        rod(m, al, P(-0.07, 0.29, 0.03), P(-0.20, 0.40, 0.03), 0.009, 4)


def camp_chair(m, R, at, yaw, lod):
    t = Mesh(9601)
    al, ch = swatch(R, ALU_), R["chair"]
    q = 5 if lod == 0 else 3
    w = 0.25
    for sx in (-1, 1):
        rod(t, al, V(sx * w, 0.0, 0.24), V(sx * w, 0.62, -0.16), 0.011, q)
        rod(t, al, V(sx * w, 0.0, -0.24), V(sx * w, 0.62, 0.22), 0.011, q)
        rod(t, al, V(sx * w, 0.44, -0.18), V(sx * w, 0.92, -0.34), 0.011, q, 0.0, (False, True))
        if lod == 0:
            t.box(swatch(R, BLK_), (sx * w - 0.022, 0.615, -0.20), (sx * w + 0.022, 0.64, 0.25))
    for z0, z1, y0, y1, sg in ((-0.19, 0.20, 0.42, 0.44, 0.03), (-0.20, -0.335, 0.48, 0.90, 0.02)):
        nn = V(0, 1, 0) if z1 > 0 else unit(V(0, 0.3, 1))
        ks = [0.0, 0.5, 1.0] if lod == 0 else [0.0, 1.0]
        G = [[V(x * w, y0 + (y1 - y0) * k, z0 + (z1 - z0) * k) - nn * sg * (1 - x * x) for x in ((-1, -0.5, 0, 0.5, 1) if lod == 0 else (-1, 0, 1))] for k in ks]
        nc = len(G[0])
        sheet(t, ch, G, [ch.wm * i / (nc - 1) for i in range(nc)], [ch.hm * 0.8 * k for k in ks], nn, two=True)
    into(m, t, rot_y(yaw), at)


def camper_far(R):
    m = Mesh(9600)
    bd, cs, cf, cw, cv, tr = R["cbody"], R["cabside"], R["cface"], R["cwhite"], R["canvas1"], swatch(R, BLK_)
    z, vv = CB["z"], cab_v()
    for s in (-1, 1):
        for pts in ([(-2.35, 0.2), (1.6, 0.2), (1.6, 2.85), (-2.35, 2.85)], [(1.6, 2.02), (2.70, 2.06), (2.58, 2.85), (1.6, 2.85)]):
            m.poly([V(x, y, s * z) for x, y in pts], [bd.uv(x - CB["x0"], y - CB["y0"]) for x, y in pts], V(0, 0, s))
        for pts in ([(1.6, 0.25), (3.44, 0.25), (3.36, 1.05), (2.86, 1.29), (1.6, 1.29)], [(1.6, 1.29), (2.86, 1.29), (2.3, 2.03), (1.6, 2.03)]):
            m.poly([V(x, y, s * 0.95) for x, y in pts], [cs.uv((x - 1.6) * 0.93, y - 0.30) for x, y in pts], V(0, 0, s))
        for wx in CB["wx"]:
            m.poly([V(wx + a, b, s * 1.085) for a, b in ((-0.3, -FOOT), (0.3, -FOOT), (0.0, 0.76))], [tr.uv(0, 0), tr.uv(0.05, 0), tr.uv(0.03, 0.1)], V(0, 0, s))
    mid = [(3.44, 0.25, 0.0), (3.36, 1.05, vv[1][2]), (2.86, 1.29, vv[2][1]), (2.3, 2.03, vv[3][2])]
    for a, b in zip(mid, mid[1:]):
        m.poly([V(a[0], a[1], -0.95), V(a[0], a[1], 0.95), V(b[0], b[1], 0.95), V(b[0], b[1], -0.95)], [cf.uv(0.3, a[2]), cf.uv(0.95, a[2]), cf.uv(0.95, b[2]), cf.uv(0.3, b[2])], V(1, 0.5, 0))
    for a, b, o in (((-2.35, 0.2), (-2.35, 2.85), V(-1, 0, 0)), ((-2.35, 2.85), (2.58, 2.85), UP), ((2.58, 2.85), (2.70, 2.06), V(1, 0, 0))):
        m.poly([V(*a, -z), V(*a, z), V(*b, z), V(*b, -z)], [cw.uv(0, 0), cw.uv(0.8, 0), cw.uv(0.8, 0.8), cw.uv(0, 0.8)], o)
    A = [V(-2.0, 2.72, z), V(1.6, 2.72, z), V(1.6, 2.30, 2.94), V(-2.0, 2.30, 2.94)]
    for o in (UP, -UP):
        m.poly(A, [cv.uv(0, 0), cv.uv(cv.wm, 0), cv.uv(cv.wm, cv.hm), cv.uv(0, cv.hm)], o)
    return m


def camper_build(R, lod=0):
    if lod == 2:
        return camper_far(R)
    m = Mesh(9600)
    bd, cs, cf, gl, dr, cw, lp, cv, bk, al = R["cbody"], R["cabside"], R["cface"], R["glass"], R["cdoor"], R["cwhite"], R["lamps"], R["canvas1"], swatch(R, BLK_), swatch(R, ALU_)
    x0, xf, z, yr, sl = CB["xb"], CB["xf"], CB["z"], CB["yr"], CB["sill"]
    # the living box: its outline from the back's foot over the roof and the bed above the cab, to the cab's roof
    O = [(x0, sl), (x0, 2.66), (x0 + 0.05, 2.79), (x0 + 0.17, yr), (2.30, yr), (2.60, 2.77), (2.78, 2.52), (2.79, 2.30), (2.68, 2.12), (2.40, 2.03), (xf, 2.03)]
    I = [(x0 + 0.05, sl), (x0 + 0.05, 2.65), (x0 + 0.09, 2.75), (x0 + 0.18, 2.80), (2.29, 2.80), (2.565, 2.73), (2.73, 2.505), (2.74, 2.31), (2.65, 2.165), (2.39, 2.08), (xf, 2.08)]
    if lod:
        O, I = [[q[i] for i in (0, 1, 3, 4, 6, 7, 9, 10)] for q in (O, I)]
    T = lambda p: bd.uv(p[0] - CB["x0"], p[1] - CB["y0"])  # noqa: E731
    top = [p for p in I[1:] if p[1] > 2.4]
    low = [p for p in I if p[0] > xf - 0.01 and p[1] < 2.4][::-1]
    up_y = lambda x: float(np.interp(x, [p[0] for p in top], [p[1] for p in top]))  # noqa: E731
    lo_y = lambda x: float(np.interp(x, [p[0] for p in low], [p[1] for p in low]))  # noqa: E731
    wx, ar = CB["wx"], CB["ar"]
    na = 8 if lod == 0 else 4
    arch = lambda c: [(c - math.cos(math.pi * i / na) * ar, 0.34 + math.sin(math.pi * i / na) * ar) for i in range(na + 1)]  # noqa: E731
    AR = [(x, max(y, sl)) for x, y in arch(wx[0])]
    xs = sorted({I[0][0], xf} | {p[0] for p in top if p[0] < xf} | {p[0] for p in AR})
    bot = lambda x: float(np.interp(x, [p[0] for p in AR], [p[1] for p in AR])) if AR[0][0] < x < AR[-1][0] else sl  # noqa: E731
    for s in (-1, 1):
        for a, b in zip(xs, xs[1:]):
            P = [(a, bot(a)), (b, bot(b)), (b, up_y(b)), (a, up_y(a))]
            m.poly([V(*p, s * z) for p in P], [T(p) for p in P], V(0, 0, s))
        lx = sorted({p[0] for p in low + top if p[0] >= xf - 1e-6} | {xf})
        for a, b in zip(lx, lx[1:]):
            P = [(a, lo_y(a)), (b, lo_y(b)), (b, up_y(b)), (a, up_y(a))]
            P = P if P[1][1] < P[2][1] - 1e-4 else [P[0], P[1], P[3]]
            m.poly([V(*p, s * z) for p in P], [T(p) for p in P], V(0, 0, s))
        for i in range(len(O) - 1):  # the rounded edge
            a, b, c, d = I[i], I[i + 1], O[i + 1], O[i]
            nn = V((c[1] - d[1]), -(c[0] - d[0]), 0)
            nn = unit(nn if np.dot(nn, V(d[0] - a[0], d[1] - a[1], 0) + V(c[0] - b[0], c[1] - b[1], 0)) > 0 else -nn)
            m.poly([V(*a, s * z), V(*b, s * z), V(*c, s * (z - 0.05)), V(*d, s * (z - 0.05))], [T(a), T(b), T(c), T(d)], nn + V(0, 0, s))
        # the wheel arch turned in, and the box's face beside the cab
        for a, b in zip(AR, AR[1:]):
            m.poly([V(*a, s * z), V(*b, s * z), V(*b, s * 0.74), V(*a, s * 0.74)], [bk.uv(0, 0), bk.uv(0.05, 0), bk.uv(0.05, 0.3), bk.uv(0, 0.3)], V(wx[0] - (a[0] + b[0]) / 2, 0.34 - (a[1] + b[1]) / 2, 0))
        m.poly([V(xf, sl, s * 0.7), V(xf, sl, s * z), V(xf, 2.08, s * z), V(xf, 2.08, s * 0.7)], [cw.uv(0, 0), cw.uv(0.4, 0), cw.uv(0.4, 0.8), cw.uv(0, 0.8)], V(1, 0, 0))
    zz = z - 0.05
    sn = [unit(V(-(b[1] - a[1]), b[0] - a[0], 0)) for a, b in zip(O, O[1:])]
    sl_ = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(O, O[1:])]

    def vn(i):  # the outline's normal at its corner i: that of the longer side, or between two short ones
        if i in (0, len(O) - 1):
            return sn[min(i, len(sn) - 1)]
        a, b = sl_[i - 1], sl_[i]
        return sn[i - 1] if a > 0.75 else sn[i] if b > 0.75 else unit(sn[i - 1] + sn[i])
    for i in range(len(O) - 1):  # the skin across: back, roof, brow, the bed's floor
        a, b = O[i], O[i + 1]
        nn = V(-(b[1] - a[1]), (b[0] - a[0]), 0)
        ln = min(0.8, math.hypot(b[0] - a[0], b[1] - a[1]))
        k = 2 if i in (0, 3 if lod == 0 else 2) and lod == 0 else 1
        for q in range(k):
            f0, f1 = q / k, (q + 1) / k
            A, B_ = V(a[0] + (b[0] - a[0]) * f0, a[1] + (b[1] - a[1]) * f0, 0), V(a[0] + (b[0] - a[0]) * f1, a[1] + (b[1] - a[1]) * f1, 0)
            m.poly([A - V(0, 0, zz), A + V(0, 0, zz), B_ + V(0, 0, zz), B_ - V(0, 0, zz)], [cw.uv(0, 0), cw.uv(0.8, 0), cw.uv(0.8, ln), cw.uv(0, ln)], nn, [vn(i), vn(i), vn(i + 1), vn(i + 1)])
    m.poly([V(x0, sl - 0.02, -0.74), V(xf, sl - 0.02, -0.74), V(xf, sl - 0.02, 0.74), V(x0, sl - 0.02, 0.74)], [bk.uv(0, 0), bk.uv(0.05, 0), bk.uv(0.05, 0.3), bk.uv(0, 0.3)], -UP)
    # the cab
    zc = lambda y: 0.98 - 0.17 * max(0.0, y - 1.15)  # noqa: E731
    F, vv = cab_front(), cab_v()
    cols = (-1.0, -0.88, -0.5, 0.0, 0.5, 0.88, 1.0) if lod == 0 else (-1.0, -0.8, 0.0, 0.8, 1.0)
    bend = lambda c, y: -0.24 * abs(c) ** 3.2 * (0.75 if y > 1.2 else 1.0)  # noqa: E731
    for si, (seg, row) in enumerate(zip(F, vv)):
        ids = range(len(seg)) if lod == 0 else (0, len(seg) - 1) if si else (1, 3)
        G = [[V(seg[i][0] + bend(c, seg[i][1]), seg[i][1], c * zc(seg[i][1])) for c in cols] for i in ids]
        G = np.array(G)
        N = np.zeros_like(G)
        for i in range(len(G)):
            for j in range(len(cols)):
                k = np.cross(G[i, min(j + 1, len(cols) - 1)] - G[i, max(j - 1, 0)], G[min(i + 1, len(G) - 1), j] - G[max(i - 1, 0), j])
                N[i, j] = unit(k if k @ V(1, 0.4, 0) > 0 else -k)
        vs = [row[i] for i in ids]
        for i in range(len(G) - 1):
            for j in range(len(cols) - 1):
                idx = ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
                m.poly([G[a] for a in idx], [cf.uv(abs(cols[b]), vs[a]) for a, b in idx], V(1, 0.4, 0), [N[a] for a in idx])
    ed = [(p[0] + bend(1.0, p[1]), p[1]) for seg in F for p in seg]
    ed = [ed[i] for i in ((2, 5, 6, 7, 9, 12) if lod == 0 else (3, 7, 9, 12))]
    ux, uy = [xf] + [p[0] for p in ed[::-1]], [2.03] + [p[1] for p in ed[::-1]]
    AF = [(x, max(y, 0.42)) for x, y in arch(wx[1])]
    cx = sorted({xf} | {p[0] for p in ed} | {p[0] for p in AF})
    lower = lambda x: float(np.interp(x, [p[0] for p in AF], [p[1] for p in AF])) if AF[0][0] < x < AF[-1][0] else (0.42 if x < 2.5 else 0.36)  # noqa: E731
    upper = lambda x: float(np.interp(x, ux, uy))  # noqa: E731
    U = lambda p: cs.uv(p[0] - 1.60, p[1] - 0.30)  # noqa: E731
    for s in (-1, 1):
        for a, b in zip(cx, cx[1:]):
            wa, wb = min(1.15, upper(a)), min(1.15, upper(b))
            P = [(a, lower(a)), (b, lower(b)), (b, wb), (a, wa)]
            m.poly([V(*p, s * zc(p[1])) for p in P], [U(p) for p in P], V(0, 0, s))
            if upper(a) > 1.1501:
                P = [(a, wa), (b, wb), (b, upper(b)), (a, upper(a))]
                P = P if upper(b) > 1.1501 else [P[0], P[1], P[3]]
                m.poly([V(*p, s * zc(p[1])) for p in P], [U(p) for p in P], V(0, 0, s))
        for a, b in zip(AF, AF[1:]):
            m.poly([V(*a, s * 0.98), V(*b, s * 0.98), V(*b, s * 0.68), V(*a, s * 0.68)], [bk.uv(0, 0), bk.uv(0.05, 0), bk.uv(0.05, 0.3), bk.uv(0, 0.3)], V(wx[1] - (a[0] + b[0]) / 2, 0.34 - (a[1] + b[1]) / 2, 0))
        if lod == 0:  # the door's window, in its seal
            at = lambda a, b, d, s=s: V(a, b, s * (zc(b) + d))  # noqa: E731
            pts = [(1.72, 1.30), (2.47, 1.30), (2.44, 1.38), (2.03, 1.93), (1.72, 1.93)]
            window_ring(m, bk, cs, pts, at, 0.010, 0.022, uv=lambda p: (p[0] - 1.60, p[1] - 0.30))
            # the mirror on its arm
            rod(m, bk, V(2.52, 1.34, s * 0.93), V(2.58, 1.42, s * 1.10), 0.018, 5)
        mm = Mesh(9602)
        prof = [(-0.10, -0.16), (0.10, -0.16), (0.12, 0.0), (0.10, 0.17), (-0.10, 0.17), (-0.12, 0.0)] if lod == 0 else [(-0.11, -0.16), (0.11, -0.16), (0.11, 0.17), (-0.11, 0.17)]
        f_, b_ = [V(0.06, y * 0.86, x_ * 0.8) for x_, y in prof], [V(-0.04, y, x_) for x_, y in prof]
        for i in range(len(prof)):
            j = (i + 1) % len(prof)
            mm.poly([f_[i], f_[j], b_[j], b_[i]], [bk.uv(0, 0), bk.uv(0.05, 0), bk.uv(0.05, 0.1), bk.uv(0, 0.1)], f_[i] + f_[j] + b_[i] + b_[j])
        mm.poly(f_, [bk.uv(0.03 + 0.1 * p[2], 0.1 + p[1] * 0.1) for p in f_], V(1, 0, 0))
        mm.poly(b_, [al.uv(0.03 + 0.1 * p[2], 0.1 + p[1] * 0.1) for p in b_], V(-1, 0, 0))
        into(m, mm, rot_y(s * 0.12), (2.58, 1.50, s * 1.18))
        # wheels
        for x in wx:
            van_wheel(m, R, V(x, CB["wr"], s * (0.93 if x > 0 else 0.955)), s, CB["wr"], 18 if lod == 0 else 8, lod=lod)
        m.box(cw, (0.4, 0.40, s * 0.93 - 0.02), (1.3, sl, s * 0.93 + 0.02), skip="+y")
    # windows, the door, the back's lamps, bumper and window
    for s in (-1, 1):
        for a, b, c, d in CWIN:
            if lod == 0:
                window_ring(m, bk, gl, octagon(a, b, c, d), lambda p, q, e, s=s: V(p, q, s * (z + e)))
    atb = lambda a, b, d: V(x0 - d, b, a)  # noqa: E731
    if lod == 0:
        window_ring(m, bk, gl, octagon(-0.50, 0.50, 1.80, 2.32), atb)
    else:
        m.poly([atb(a, b, 0.012) for a, b in ((-0.5, 1.8), (0.5, 1.8), (0.5, 2.32), (-0.5, 2.32))], [gl.uv(0, 0), gl.uv(0.96, 0), gl.uv(0.96, 0.6), gl.uv(0, 0.6)], V(-1, 0, 0))
    m.box(cw, (0.66, 0.63, z - 0.01), (1.28, 2.37, z + 0.024), skip="-z+z")
    m.poly([V(0.66, 0.63, z + 0.024), V(1.28, 0.63, z + 0.024), V(1.28, 2.37, z + 0.024), V(0.66, 2.37, z + 0.024)], [dr.uv(0, 0), dr.uv(0.62, 0), dr.uv(0.62, 1.74), dr.uv(0, 1.74)], V(0, 0, 1))
    m.box(al, (0.72, 0.27, 1.12), (1.22, 0.30, 1.42))  # the step
    for x in (0.76, 1.18):
        bar(m, al, V(x, 0.285, 1.40), V(x, 0.50, 1.0), 0.03, 0.02, bev=0, caps=(False, False))
    for s in (-1, 1):
        m.box(cw, (x0 - 0.035, 0.80, s * 0.93 - 0.06), (x0, 1.12, s * 0.93 + 0.06), skip="+x-x")
        m.poly([V(x0 - 0.035, 0.80, s * 0.93 - 0.06), V(x0 - 0.035, 0.80, s * 0.93 + 0.06), V(x0 - 0.035, 1.12, s * 0.93 + 0.06), V(x0 - 0.035, 1.12, s * 0.93 - 0.06)], [lp.uv(0, 0), lp.uv(0.1, 0), lp.uv(0.1, 0.3), lp.uv(0, 0.3)], V(-1, 0, 0))
    m.box(swatch(R, WHT_), (x0 - 0.012, 0.86, -0.26), (x0, 0.97, 0.26), skip="+x")
    m.box(bk, (x0 - 0.09, 0.44, -1.02), (x0 + 0.02, 0.62, 1.02), skip="+x")
    # the roof: two hatches, a panel, the flue
    for xa, xb, w in ((-1.62, -0.92, 0.35), (0.55, 1.0, 0.22)):
        lo, hi = [V(xa, yr, -w), V(xb, yr, -w), V(xb, yr, w), V(xa, yr, w)], [V(xa + 0.05, yr + 0.13, -w + 0.05), V(xb - 0.05, yr + 0.11, -w + 0.05), V(xb - 0.05, yr + 0.11, w - 0.05), V(xa + 0.05, yr + 0.13, w - 0.05)]
        for i in range(4):
            j = (i + 1) % 4
            m.poly([lo[i], lo[j], hi[j], hi[i]], [cw.uv(0, 0), cw.uv(0.5, 0), cw.uv(0.5, 0.15), cw.uv(0, 0.15)], (lo[i] + lo[j]) / 2 - V((xa + xb) / 2, yr, 0) + UP * 0.05)
        m.poly(hi, [cw.uv(0.1, 0.2), cw.uv(0.7, 0.2), cw.uv(0.7, 0.7), cw.uv(0.1, 0.7)], UP)
    if lod == 0:
        m.box(bk, (-0.55, yr + 0.02, -0.75), (0.35, yr + 0.055, 0.35))
        rod(m, bk, V(-0.2, yr - 0.02, 0.8), V(-0.2, yr + 0.18, 0.8), 0.035, 8, 0.0, (False, True))
    # the awning wound out: its case, the cloth in a sag, the front rail, arms and legs
    ax0, ax1, ya, yb, zb = -2.0, 1.6, 2.72, 2.34, 2.92
    m.box(cw, (ax0 - 0.05, 2.66, z - 0.01), (ax1 + 0.05, 2.78, z + 0.11), skip="-z")
    nx, nz = (10, 4) if lod == 0 else (2, 2)
    G = [[V(ax0 + (ax1 - ax0) * i / nx, ya + (yb - ya) * j / nz - (0.05 * math.sin(math.pi * j / nz) * (0.6 + 0.4 * math.sin(math.pi * i / nx)) + (0.007 * math.sin(2.3 * i + j) if 0 < j < nz else 0)), z + 0.10 + (zb - z - 0.10) * j / nz) for i in range(nx + 1)] for j in range(nz + 1)]
    sheet(m, cv, G, [mirror(p[0] - ax0, cv.wm) for p in G[0]], [cv.hm * (j / nz) for j in range(nz + 1)], UP, two=True)
    m.box(al, (ax0 - 0.03, yb - 0.055, zb - 0.01), (ax1 + 0.03, yb + 0.02, zb + 0.05))
    hem = [[p + V(0, -0.055 - (0.12 + 0.012 * math.sin(1.7 * i)) * k, 0.03 + 0.01 * math.sin(2 * i) * k) for i, p in enumerate(G[-1])] for k in (0, 1)]
    sheet(m, cv, hem, [mirror(p[0] - ax0, cv.wm) for p in G[0]], [0.0, 0.14], V(0, 0, 1), two=True)
    q = 6 if lod == 0 else 3
    for sx, x in ((1, ax0 + 0.06), (-1, ax1 - 0.06)):
        rod(m, al, V(x, -FOOT, zb + 0.01), V(x, yb - 0.05, zb + 0.01), 0.017, q)
        if lod:
            continue
        el = V(x + sx * 0.95, 2.45, 1.95)
        rod(m, al, V(x + sx * 0.1, 2.62, z + 0.08), el, 0.018, q)
        rod(m, al, el, V(x + sx * 0.05, yb - 0.06, zb - 0.02), 0.018, q)
    # the table and chairs
    tx, tz = -0.55, 2.22
    m.box(R["cwhite"], (tx - 0.42, 0.70, tz - 0.29), (tx + 0.42, 0.725, tz + 0.29))
    for sx in (-1, 1):
        for sz in (-1, 1):
            if lod and sx * sz < 0:
                continue
            rod(m, al, V(tx + sx * 0.36, -FOOT if lod == 0 else 0.0, tz + sz * 0.24), V(tx + sx * 0.36, 0.70, tz + sz * 0.24), 0.012, q)
    if lod == 0:
        for (dx, dz), col, r, h in (((-0.20, 0.06), RED_, 0.04, 0.09), ((0.12, -0.08), BLU_, 0.04, 0.09), ((0.26, 0.12), GRN_, 0.035, 0.24)):
            sw = swatch(R, col)
            rod(m, sw, V(tx + dx, 0.725, tz + dz), V(tx + dx, 0.725 + h * (0.7 if h > 0.2 else 1), tz + dz), r, 8, 0.0, (False, True))
            if h > 0.2:
                rod(m, sw, V(tx + dx, 0.89, tz + dz), V(tx + dx, 0.725 + h, tz + dz), 0.013, 6, 0.0, (False, True))
    camp_chair(m, R, (tx - 0.86, 0.0, 2.16), 1.75, lod)
    camp_chair(m, R, (tx + 0.92, 0.0, 2.30), -1.35, lod)
    # the bikes on their carrier
    for zz_ in (-0.42, 0.42):
        for a, b in ((V(x0, 1.62, zz_), V(x0 - 0.10, 0.80, zz_)), (V(x0 - 0.02, 0.795, zz_ * 0.98), V(x0 - 0.42, 0.795, zz_ * 0.98)), (V(x0 - 0.10, 1.28, zz_), V(x0 - 0.36, 1.40, zz_)))[:3 if lod == 0 else 2]:
            rod(m, al, a, b, 0.014, q, 0.0, (True, True))
    for i, (bx, s, c) in enumerate(((x0 - 0.16, 1, RED_), (x0 - 0.34, -1, BLU_))):
        m.box(al, (bx - 0.03, 0.805, -0.88), (bx + 0.03, 0.825, 0.88), skip="-y" if lod else "")
        bicycle(m, R, bx, 0.83, s, c, lod)
    return m



# ----------------------------------------------------------------------------------------------
# the lookout
# ----------------------------------------------------------------------------------------------
LO = dict(hx=3.0, hz=2.2, h=1.30, zs=3.93, w=0.78)


def paint_boards(L):
    """Larch decking from above, two boards of it across the region: grooved, worn, silver, damp at the joists."""
    softwood(L, False, rgb(84, 70, 54), rgb(166, 150, 124), 0.5, 6, 3)
    L.tint(ss(-0.4, 1.2, L.noise(0.12, 0.9, 1.9)), rgb(164, 160, 148), 0.55)
    gr = np.sin(L.X * PI2 / 0.018)
    L.shade(ss(0.2, 1.0, gr), 0.2)
    L.hgt = L.hgt + 0.0015 * gr
    for y in (0.12, 0.72, 1.32, 1.92):  # screws, a stain below each pair
        for x in (0.03, 0.15, 0.23, 0.35):
            L.tint(L.discs([(x, y, 0.006)]), rgb(62, 52, 46), 0.85)
        L.tint(ss(0.05, 0.0, np.abs(L.Y - y)), rgb(74, 68, 56), 0.3)
    L.tint(ss(0.7, 1.7, L.noise(0.15, 0.3, 1.9)), ALGAE, 0.35)
    L.shade(ss(0.008, 0.0, np.minimum(np.minimum(L.X, L.wm - L.X), np.abs(L.X - 0.19))), 0.5)


def paint_panel(L):
    """A view's name-board: the skyline drawn on it with ticks and lines of words nobody could read, sun-bleached."""
    big = L.noise(0.6, beta=2.2)
    L.put(ONE(L), mix(rgb(196, 200, 192), rgb(150, 172, 184), ss(0.2, 0.55, L.Y)) * (1 + 0.03 * big)[..., None], 0.0, 0.3, 1.0)
    for y0, amp, c in ((0.33, 0.055, rgb(146, 160, 166)), (0.27, 0.05, rgb(112, 128, 126)), (0.19, 0.03, rgb(98, 112, 86))):
        xs = np.linspace(0, L.wm, 61)
        n = np.interp(xs, np.linspace(0, L.wm, 16), L.rng.normal(0, 1, 16)) + 0.45 * np.interp(xs, np.linspace(0, L.wm, 41), L.rng.normal(0, 1, 41))
        yy = np.interp(L.X[0], xs, y0 + amp * n)[None, :]
        L.tint(ss(0.004, -0.004, L.Y - yy), c, 0.9)
        L.tint(ss(0.004, 0.001, np.abs(L.Y - yy)), rgb(60, 66, 66), 0.5)
    seg = []
    for i in range(13):
        x = 0.10 + i * (L.wm - 0.2) / 12 + L.rng.uniform(-0.02, 0.02)
        y = L.rng.uniform(0.44, 0.47)
        L.tint(L.rect(x - 0.001, 0.33, x + 0.001, y), rgb(66, 70, 70), 0.6)
        seg.append(((x - 0.03, y + 0.012), (x + L.rng.uniform(0.0, 0.035), y + 0.012)))
    for c in range(3):
        for k in range(5):
            x0 = 0.08 + c * 0.5
            seg.append(((x0, 0.13 - 0.02 * k), (x0 + L.rng.uniform(0.25, 0.40), 0.13 - 0.02 * k)))
    t = L.lines(seg, 0.007, 0.5) * (0.45 + 0.55 * (L.noise(0.012, 0.05, 0.6) > -0.3))
    L.tint(t, rgb(62, 66, 66), 0.65)
    L.put(ss(0.022, 0.018, np.minimum(np.minimum(L.X, L.wm - L.X), np.minimum(L.Y, L.hm - L.Y))), rgb(88, 78, 64), 0.0, 0.7)
    L.tint(ss(0.2, 1.8, L.noise(0.4, beta=2.1)), rgb(212, 210, 198), 0.4)
    L.tint(ss(0.9, 1.9, L.noise(0.04, beta=1.7)), rgb(126, 124, 104), 0.4)


region("boards", 0.38, 2.2, 120, paint_boards)
region("panel", 1.60, 0.56, 120, paint_panel)


def lookout_build(R, lod=0):
    m = Mesh(9700)
    rng = np.random.default_rng(9701)
    c = LO
    hx, hz, h, w = c["hx"], c["hz"], c["h"], c["w"]
    tm, bd, dk, ir, pn = R["timber"], R["boards"], R["dark"], R["iron"], R["panel"]
    if lod == 2:
        m.poly([V(-hx, h, hz), V(hx, h, hz), V(hx, h, -hz), V(-hx, h, -hz)], [bd.uv(0, 0), bd.uv(0.38, 0), bd.uv(0.38, 2.2), bd.uv(0, 2.2)], UP)
        for a, b, o in ((V(-hx, 0, hz), V(hx, 0, hz), V(0, 0, 1)), (V(-hx, 0, -hz), V(hx, 0, -hz), V(0, 0, -1)), (V(-hx, 0, -hz), V(-hx, 0, hz), V(-1, 0, 0)), (V(hx, 0, -hz), V(hx, 0, hz), V(1, 0, 0))):
            m.poly([a + UP * (h - 0.24), b + UP * (h - 0.24), b + UP * h, a + UP * h], [tm.uv(0, 0), tm.uv(0, 2.4), tm.uv(0.2, 2.4), tm.uv(0.2, 0)], o)
        for x in (-2.75, 2.75):  # the legs, two cards each
            for z in (-2.0, 2.0):
                m.poly([V(x - 0.1, -FOOT, z), V(x + 0.1, -FOOT, z), V(x + 0.1, h - 0.1, z), V(x - 0.1, h - 0.1, z)], [tm.uv(0, 0), tm.uv(0.2, 0), tm.uv(0.2, 1.6), tm.uv(0, 1.6)], V(0, 0, z))
        for z in (-2.12, 2.12):
            for y in (h + 1.0, h + 0.5) if z < 0 else (h + 1.0,):
                for s in (-1, 1) if z < 0 else (1,):
                    m.poly([V(-2.95, y - 0.09, z), V(2.95, y - 0.09, z), V(2.95, y + 0.05, z), V(-2.95, y + 0.05, z)], [tm.uv(0, 0), tm.uv(0, 2.4), tm.uv(0.14, 2.4), tm.uv(0.14, 0)], V(0, 0, s))
        for x in (-2.92, 2.92):
            m.poly([V(x, h + 0.93, -2.1), V(x, h + 0.93, 2.1), V(x, h + 1.05, 2.1), V(x, h + 1.05, -2.1)], [tm.uv(0, 0), tm.uv(0, 2.4), tm.uv(0.14, 2.4), tm.uv(0.14, 0)], V(x, 0, 0))
        m.poly([V(-w, -FOOT, c["zs"]), V(w, -FOOT, c["zs"]), V(w, h - 0.05, hz), V(-w, h - 0.05, hz)], [bd.uv(0, 0), bd.uv(0.38, 0), bd.uv(0.38, 1.9), bd.uv(0, 1.9)], V(0, 1, 1))
        m.poly([V(0.69, 2.08, -1.52), V(2.29, 2.08, -1.52), V(2.29, 2.41, -1.97), V(0.69, 2.41, -1.97)], [pn.uv(0, 0), pn.uv(1.6, 0), pn.uv(1.6, 0.56), pn.uv(0, 0.56)], V(0, 1, 1))
        return m
    bv = 0.010 if lod == 0 else 0
    T = lambda a, b, w_, h_, up=UP, caps=(True, True), bev=None: bar(m, tm, a, b, w_, h_, up=up, bev=bv if bev is None else bev, caps=caps, vert=True)  # noqa: E731
    # the deck: boards across it, a finger's gap between, none quite level with the next
    n = 26 if lod == 0 else 1
    bw = 2 * hx / n
    for i in range(n):
        x0, x1 = -hx + bw * i + 0.004, -hx + bw * (i + 1) - 0.004
        y = h + rng.uniform(-0.004, 0.004) * (lod == 0)
        ze = hz + rng.uniform(-0.012, 0.012) * (lod == 0)
        u0, u1 = (0.0, 0.19) if i % 2 else (0.19, 0.38)
        if lod:
            u0, u1 = 0.0, 0.38
        for z0, z1 in ((-ze, 0.0), (0.0, ze)):
            v = (0.0, 2.2) if (z0 < 0) == bool(i % 3) else (2.2, 0.0)
            m.poly([V(x0, y, z1), V(x1, y, z1), V(x1, y, z0), V(x0, y, z0)], [bd.uv(u0, v[0]), bd.uv(u1, v[0]), bd.uv(u1, v[1]), bd.uv(u0, v[1])], UP)
        for s in (-1, 1):
            m.poly([V(x0, y - 0.035, s * ze), V(x1, y - 0.035, s * ze), V(x1, y, s * ze), V(x0, y, s * ze)], [bd.uv(u0, 0.4), bd.uv(u1, 0.4), bd.uv(u1, 0.435), bd.uv(u0, 0.435)], V(0, 0, s))
        for x, s in ((x0, -1), (x1, 1)):
            if (i == 0 and s < 0) or (i == n - 1 and s > 0):
                m.poly([V(x, y - 0.035, -ze), V(x, y - 0.035, ze), V(x, y, ze), V(x, y, -ze)], [tm.uv(0, 0), tm.uv(0, 2.4), tm.uv(0.035, 2.4), tm.uv(0.035, 0)], V(s, 0, 0))
    m.poly([V(-hx + 0.02, h - 0.037, -hz + 0.02), V(hx - 0.02, h - 0.037, -hz + 0.02), V(hx - 0.02, h - 0.037, hz - 0.02), V(-hx + 0.02, h - 0.037, hz - 0.02)], [dk.uv(0, 0), dk.uv(0.1, 0), dk.uv(0.1, 0.1), dk.uv(0, 0.1)], -UP)
    m.poly([V(-hx + 0.02, h - 0.030, -hz + 0.02), V(hx - 0.02, h - 0.030, -hz + 0.02), V(hx - 0.02, h - 0.030, hz - 0.02), V(-hx + 0.02, h - 0.030, hz - 0.02)], [dk.uv(0, 0), dk.uv(0.1, 0), dk.uv(0.1, 0.1), dk.uv(0, 0.1)], UP)
    # the frame under it: rim beams, joists, legs on both sides braced
    yj = h - 0.037 - 0.10
    for z in (-hz + 0.10, hz - 0.10):
        for x0, x1 in ((-hx + 0.03, 0.0), (0.0, hx - 0.03)):
            T(V(x0, yj, z), V(x1, yj, z), 0.07, 0.20, caps=(x0 < -1, x1 > 1))
    for x in np.linspace(-hx + 0.07, hx - 0.07, 7) if lod == 0 else ():
        T(V(x, yj + 0.01, -hz + 0.14), V(x, yj + 0.01, hz - 0.14), 0.06, 0.17, bev=0, caps=(False, False))
    LX = (-2.70, 0.0, 2.70)
    for x in LX:
        for z in (-1.95, 1.95):
            a = V(x + rng.uniform(-0.01, 0.01), -FOOT, z)
            T(a, V(x, yj - 0.09, z), 0.17, 0.17, up=V(0, 0, 1), caps=(False, False))
            if lod == 0:
                m.box(ir, (x - 0.10, 0.0, z - 0.10), (x + 0.10, 0.10, z + 0.10), skip="-y")
    for z in (-1.95, 1.95) if lod == 0 else ():
        for sx in (-1, 1):
            T(V(sx * 2.62, 0.22, z + 0.02), V(sx * 1.50, yj - 0.08, z + 0.02), 0.06, 0.12, bev=0, caps=(False, False))
    for sx in (-1, 1) if lod == 0 else ():
        for sz in (-1, 1):
            T(V(sx * 2.72, 0.22, sz * 1.88), V(sx * 2.72, yj - 0.08, sz * 0.9), 0.06, 0.12, bev=0, caps=(False, False))
    # the railings: posts, a broad top rail, boards between
    yt = h + 1.05
    back, front = [-2.90, -1.45, 0.0, 1.45, 2.90], [w + 0.07, 2.90]
    runs = [([V(x, 0, -2.10) for x in back], V(0, 0, 1)), ([V(-2.90, 0, z) for z in (-2.10, -0.7, 0.7, 2.10)], V(1, 0, 0)), ([V(2.90, 0, z) for z in (-2.10, -0.7, 0.7, 2.10)], V(-1, 0, 0)),
            ([V(x, 0, 2.10) for x in front], V(0, 0, -1)), ([V(-x, 0, 2.10) for x in front], V(0, 0, -1))]
    done = set()
    for P, inn in runs:
        for p in P:
            k = (round(p[0], 2), round(p[2], 2))
            if k not in done:
                done.add(k)
                T(p + UP * (h - 0.012), p + UP * (yt - 0.02), 0.085, 0.085, up=V(0, 0, 1), caps=(False, False))
        for i, (a, b) in enumerate(zip(P, P[1:])):
            t = unit(b - a)
            e0, e1 = (0.06 if i == 0 else 0.0), (0.06 if i == len(P) - 2 else 0.0)
            along = abs(t[0]) > 0.5
            T(a - t * (e0 if along else -e0 - 0.006 * (i == 0)) + UP * (yt + 0.001 * (i % 2)), b + t * (e1 if along else -e1 - 0.006 * (i == len(P) - 2)) + UP * (yt + 0.001 * (i % 2)), 0.13, 0.042, caps=(i == 0, i == len(P) - 2))
            for y in (0.16, 0.44, 0.72):
                if lod and y == 0.44:
                    continue
                if lod:
                    p, q = [e_ + inn * 0.06 + UP * (h + y) for e_ in (a, b)]
                    card(m, tm, p - UP * 0.06, p + UP * 0.06, q + UP * 0.06, q - UP * 0.06, (0.2, 0.0, 0.5, 0.6))
                    continue
                T(a + inn * 0.055 + UP * (h + y + rng.uniform(-0.006, 0.006)) - t * (0.03 if i == 0 and along else -0.08 * (i == 0)), b + inn * 0.055 + UP * (h + y + rng.uniform(-0.006, 0.006)) + t * (0.03 if i == len(P) - 2 and along else -0.08 * (i == len(P) - 2)), 0.026, 0.12, bev=0, caps=(i == 0, i == len(P) - 2))
    # the steps: two strings, open treads, a handrail each side
    ns = 6
    zf = c["zs"]
    for sx in (-1, 1):
        T(V(sx * (w - 0.03), -FOOT * 0.6, zf - 0.02), V(sx * (w - 0.03), h - 0.13, hz + 0.02), 0.055, 0.26, up=V(0, 1, 0.8), caps=(True, False))
        a, b = V(sx * (w + 0.03), 0.95, zf - 0.17), V(sx * (w + 0.03), yt - 0.02, hz - 0.06)
        T(a, b, 0.055, 0.09, caps=(True, True))
        T(V(sx * (w + 0.045), -FOOT, zf - 0.22), V(sx * (w + 0.045), 0.93, zf - 0.22), 0.085, 0.085, up=V(0, 0, 1), caps=(False, False))
        if lod == 0:
            T(a - UP * 0.45, b - UP * 0.45, 0.026, 0.10, bev=0, caps=(True, True))
    for i in range(ns):
        y, z = h * (i + 1) / (ns + 1) - 0.004, zf - 0.13 - (zf - hz - 0.02) * i / ns
        T(V(-w + 0.005, y - 0.02, z), V(w - 0.005, y - 0.02, z), 0.29, 0.042, bev=0.006 if lod == 0 else 0, caps=(lod == 0, lod == 0))
    # a bench, and the board that names the hills
    for x in (-2.15, -0.65):
        m.box(tm, (x - 0.05, h + 0.004, -1.08), (x + 0.05, h + 0.455, -0.74), grain="y", skip="-y+y")
    for i, z in enumerate((-1.055, -0.91, -0.765) if lod == 0 else (-0.91,)):
        T(V(-2.40, h + 0.477 + 0.001 * i, z), V(-0.40, h + 0.477 + 0.001 * i, z), 0.135 if lod == 0 else 0.42, 0.045)
    e = unit(V(0, 0.33, -0.45))
    nn = unit(V(0, 0.45, 0.33))
    P0 = V(0.69, 2.08, -1.52)
    L_ = 0.558
    F = [P0, P0 + V(1.6, 0, 0), P0 + V(1.6, 0, 0) + e * L_, P0 + e * L_]
    m.poly(F, [pn.uv(0, 0), pn.uv(1.6, 0), pn.uv(1.6, 0.56), pn.uv(0, 0.56)], nn)
    m.poly([p - nn * 0.03 for p in F], [tm.uv(0, 0.1), tm.uv(0, 1.7), tm.uv(0.42, 1.7), tm.uv(0.42, 0.1)], -nn)
    for i in range(4):
        a, b = F[i], F[(i + 1) % 4]
        m.poly([a, b, b - nn * 0.03, a - nn * 0.03], [tm.uv(0.1, 0.1), tm.uv(0.1, 0.1 + np.linalg.norm(a - b)), tm.uv(0.13, 0.1 + np.linalg.norm(a - b)), tm.uv(0.13, 0.1)], (a + b) / 2 - sum(F) / 4)
    for x in (0.95, 2.03):
        T(V(x, h + 0.004, -1.75), V(x, 2.205, -1.75), 0.09, 0.09, up=V(0, 0, 1), caps=(False, False))
    return m


# ----------------------------------------------------------------------------------------------
# the fishing boats: afloat, the water at y = 0
# ----------------------------------------------------------------------------------------------
FB = {
    0: dict(xs=[-3.06, -2.4, -1.3, 0.0, 1.2, 2.2, 2.9, 3.30], hb=[0.86, 0.99, 1.08, 1.10, 1.00, 0.72, 0.36, 0.0], yk=[-0.36, -0.44, -0.47, -0.47, -0.44, -0.37, -0.22, 0.10],
            ys=[0.66, 0.62, 0.58, 0.59, 0.65, 0.77, 0.90, 1.02], rake=0.06, stern=-0.05, base=-0.5),
    1: dict(xs=[-2.50, -1.8, -0.7, 0.5, 1.4, 2.05, 2.50], hb=[0.66, 0.80, 0.90, 0.86, 0.66, 0.36, 0.0], yk=[-0.24, -0.31, -0.34, -0.32, -0.26, -0.14, 0.12],
            ys=[0.52, 0.48, 0.46, 0.49, 0.57, 0.66, 0.77], rake=0.10, stern=-0.07, base=-0.4),
}


class FHull:
    def __init__(self, kind, k=2, xs=None):
        b = FB[kind]
        self.b = b
        self.st = catmull(list(zip(b["xs"], b["hb"], b["yk"], b["ys"])), k) if k else [np.array(r) for r in zip(b["xs"], b["hb"], b["yk"], b["ys"])]
        self.n = len(self.st)
        self.arr = np.array(self.st)

    def P(self, i, t, s, inn=0.0):
        x, hb, yk, ys = self.st[i]
        hb = max(hb, 0.0)
        f = min(1.0, hb / 0.55)
        p, q = 1.2 + 1.5 * f, 1.15 + 0.75 * f
        x = x + self.b["rake"] * t * (i == self.n - 1) + self.b["stern"] * t * (i == 0)
        return V(x, yk + (ys - yk) * t ** q, s * max(0.0, hb * (1 - (1 - t) ** p) - inn * min(1.0, hb / 0.2)))

    def at(self, x):
        """half-beam and sheer at x"""
        a = self.arr
        return float(np.interp(x, a[:, 0], a[:, 1])), float(np.interp(x, a[:, 0], a[:, 3]))

    def half(self, x, y):
        a = self.arr
        hb, yk, ys = [float(np.interp(x, a[:, 0], a[:, i])) for i in (1, 2, 3)]
        f = min(1.0, hb / 0.55)
        p, q = 1.2 + 1.5 * f, 1.15 + 0.75 * f
        t = min(1.0, max(0.0, (y - yk) / (ys - yk))) ** (1 / q)
        return hb * (1 - (1 - t) ** p)


def enamel(L, c, wear, bare=(rgb(104, 92, 76), rgb(150, 138, 116))):
    """Boat paint, coat on coat over planking: chalky, chafed through in streaks along the grain, chipped here and there."""
    softwood(L, True, bare[0], bare[1], 0.5, 0, 0)
    wc = L.col.copy()
    big, mid, g = L.noise(0.8, 0.4, 2.2), L.noise(0.10, beta=1.9), L.noise(0.6, 0.02, 1.6)
    c = np.asarray(c, np.float32) * (1 + 0.05 * big + 0.035 * mid + 0.025 * g)[..., None]
    c = mix(c, rgb(206, 206, 198), (0.22 * ss(-0.3, 1.6, L.noise(0.5, 0.2, 2.1)))[..., None])
    gone = ss(0.0, 0.25, L.noise(0.45, 0.07, 2.4) + 2.0 * wear - 2.3)
    L.put(ONE(L), wc, 0.0, 0.85, 1.0)
    L.put(1 - gone, c, 0.0006, 0.5, 1.0)
    L.tint(ss(1.0, 2.2, L.noise(0.25, 0.03, 1.8)), rgb(110, 108, 100), 0.35)


def paint_fhull(kind):
    def f(L):
        b = FB[kind]
        wl = -b["base"]
        if kind == 0:
            enamel(L, rgb(56, 94, 122), 0.22)
            for k in range(9):  # carvel planks' seams, just showing
                y = 0.10 + 0.135 * k + 0.05 * (L.X / L.wm - 0.4) ** 2 * k * 0.6
                s_ = ss(0.007, 0.002, np.abs(L.Y - y))
                L.shade(s_, 0.28)
                L.hgt = L.hgt - 0.0015 * s_
        else:
            enamel(L, rgb(204, 200, 184), 0.24)
        x = L.X
        for _ in range(16 if kind == 0 else 9):  # rust from the fastenings, the scuppers
            px, py = L.rng.uniform(0.2, L.wm - 0.3), wl + L.rng.uniform(0.18, 0.55)
            L.tint(ss(0.012, 0.002, np.abs(x - px + 0.004 * L.noise(0.1, 0.1, 1.8))) * ss(0.0, 0.01, py - L.Y) * ss(0.38, 0.0, py - L.Y), RUST, 0.6)
        L.tint(ss(0.6, 1.8, L.noise(0.5, 0.06, 1.8)) * ss(wl + 0.1, wl + 0.35, L.Y), rgb(120, 122, 118), 0.4)  # scuffs along the quay
        fp.waterline(L, wl + 0.03, rgb(112, 54, 44) if kind == 0 else rgb(58, 64, 62), 0.75)
        L.tint(ss(0.16, 0.0, np.abs(L.Y - wl - 0.05)) * ss(-0.3, 1.4, L.noise(0.12, 0.1, 1.7)), rgb(74, 84, 46), 0.6)
        L.tint(ss(0.9, 1.9, L.noise(0.03, 0.18, 1.5)) * ss(0.22, 0.04, np.abs(L.Y - wl - 0.05)), rgb(60, 70, 36), 0.7)
    return f


def paint_fsheer(L):
    """The rail and the rubbing strake: varnish gone grey, chafed by pots and rope. Upper half white, painted."""
    enamel(L, rgb(204, 200, 186), 0.34)
    wh = L.col.copy()
    softwood(L, True, rgb(88, 68, 46), rgb(150, 124, 88), 0.4, 4, 2)
    L.tint(ss(0.0, 1.5, L.noise(0.4, 0.03, 1.8)), rgb(150, 144, 130), 0.5)
    up = ss(0.10, 0.104, L.Y)
    L.col = mix(L.col, wh, up)
    L.tint(ss(0.7, 1.9, L.noise(0.1, 0.1, 1.7)), rgb(74, 66, 54), 0.4)


def paint_house(L):
    """The wheelhouse, unrolled: a side (0..1.16), half its front (1.16..1.78), its back with the door (1.78..3.02)."""
    grp(L, rgb(214, 212, 202), 1.4)
    L.tint(ss(0.22, 0.21, L.Y), rgb(58, 98, 126), 0.85)
    for x in (0.0, 1.16, 1.78, 3.02):
        L.shade(ss(0.02, 0.0, np.abs(L.X - x)), 0.3)
    q = boxline(L, 2.12, 0.05, 2.70, 1.50)  # the door
    seam(L, q, 0.6)
    L.tint(ss(0.0, -0.01, q), rgb(64, 100, 124), 0.75)
    w = boxline(L, 2.22, 0.98, 2.60, 1.38)
    L.put(ss(0.01, 0.0, w), rgb(44, 46, 48), 0.0, 0.5)
    L.put(ss(-0.018, -0.028, w), rgb(58, 70, 76), 0.0, 0.12)
    L.put(L.rect(2.16, 0.74, 2.20, 0.86), rgb(120, 118, 112), 0.006, 0.4)
    for a, b in ((0.30, 0.98), (1.22, 1.70)):  # the windows (glazed in the near model)
        w = boxline(L, a, 0.96, b, 1.40)
        L.put(ss(0.012, 0.0, w), rgb(44, 46, 48), 0.0, 0.5)
        L.put(ss(-0.02, -0.03, w), rgb(58, 70, 76), 0.0, 0.12)
    pts = [(x, 0.96) for x in (0.32, 0.95, 1.25, 1.66, 2.3, 2.55)] + [(L.rng.uniform(0, L.wm), L.hm) for _ in range(12)]
    drips(L, pts, RUST, 0.6, 0.4, 0.012)
    L.tint(ss(0.35, 0.0, L.Y) * ss(-0.4, 1.4, L.noise(0.1, 0.15, 1.7)), rgb(110, 104, 82), 0.5)


def paint_fdeck(L):
    """Deck planks painted grey, worn to the wood where men stand, wet, fish scales and slime."""
    enamel(L, rgb(124, 130, 130), 0.62)
    s_ = ss(0.006, 0.002, np.abs((L.Y + 0.05) % 0.11 - 0.055))
    L.shade(s_, 0.6)
    L.hgt = L.hgt - 0.002 * s_
    L.tint(ss(0.4, 1.6, L.noise(0.3, beta=2.0)), rgb(70, 72, 64), 0.5)
    L.tint(L.discs([(L.rng.uniform(0, L.wm), L.rng.uniform(0, L.hm), L.rng.uniform(0.003, 0.007)) for _ in range(80)]), rgb(186, 184, 172), 0.5)
    edge(L, 0.4, 0.05)


def paint_net(L):
    """A pot's netting over its hoops: black-green twine in diamonds, the dark inside, weed caught in it."""
    a, b = (L.X + L.Y) % 0.036, (L.X - L.Y) % 0.036
    tw = np.maximum(ss(0.006, 0.003, np.abs(a - 0.018)), ss(0.006, 0.003, np.abs(b - 0.018)))
    L.put(ONE(L), rgb(26, 28, 25), 0.0, 0.95, 0.7)
    L.put(tw, mix(rgb(66, 84, 74), rgb(110, 118, 104), ss(-1, 1.4, L.noise(0.08, beta=1.8))), 0.006, 0.9, 1.0)
    L.tint(ss(0.8, 1.7, L.noise(0.06, beta=1.7)), rgb(84, 78, 40), 0.7)
    for x in (0.0, L.wm / 2, L.wm):
        L.put(ss(0.013, 0.009, np.abs(L.X - x)), rgb(112, 74, 52), 0.01, 0.9)
    L.put(ss(0.02, 0.016, np.minimum(L.Y, L.hm - L.Y)), rgb(108, 98, 78), 0.01, 0.9)


def paint_buoy(L):
    """A net buoy, hard orange plastic bleached and slimed: its foot at the region's foot."""
    n = L.noise(0.08, beta=1.9)
    L.put(ONE(L), mix(rgb(176, 72, 34), rgb(206, 112, 62), np.clip(0.5 + 0.3 * n, 0, 1)), 0.0, 0.45, 1.0)
    L.tint(ss(0.24, 0.0, L.Y + 0.04 * n), rgb(82, 84, 46), 0.65)
    L.shade(ss(0.004, 0.001, np.abs(L.Y - L.hm / 2)), 0.3)
    L.tint(ss(0.7, 1.8, L.noise(0.02, 0.08, 1.5)), rgb(94, 72, 54), 0.4)


def paint_outboard(L):
    """An outboard's cowl from the side and its leg: charcoal enamel, a pale band, corrosion. No maker's name."""
    n = L.noise(0.08, beta=1.8)
    L.put(ONE(L), rgb(58, 60, 63) * (1 + 0.08 * n)[..., None], 0.0, 0.35, 1.0)
    L.put(ss(0.10, 0.105, L.Y) * ss(0.135, 0.13, L.Y), rgb(168, 166, 156), 0.0, 0.4)
    L.shade(ss(0.004, 0.001, np.abs(L.Y - 0.06)), 0.8)
    L.tint(ss(0.9, 1.8, L.noise(0.02, beta=1.4)), rgb(170, 168, 160), 0.5)
    L.tint(ss(0.5, 1.7, L.noise(0.1, beta=1.8)), rgb(120, 116, 104), 0.3)


region("fhull0", 6.45, 1.58, 62, paint_fhull(0))
region("fhull1", 5.20, 1.20, 66, paint_fhull(1))
region("fsheer", 2.2, 0.20, 90, paint_fsheer)
region("house", 3.02, 1.62, 84, paint_house)
region("fdeck", 1.6, 1.1, 80, paint_fdeck)
region("inside", 2.0, 0.62, 90, fp.paint_inside)
region("net", 0.56, 0.36, 150, paint_net)
region("buoy", 0.36, 0.30, 90, paint_buoy)
region("outboard", 0.36, 0.34, 120, paint_outboard)


def ball_buoy(m, R, c, r, n=8, k=5, stretch=1.15):
    """A buoy hanging: a rubber ball drawn up to its eye."""
    reg = R["buoy"]
    P = lambda i, j: c + V(r * math.sin(math.pi * i / k) * math.sin(PI2 * j / n), -r * stretch * math.cos(math.pi * i / k), r * math.sin(math.pi * i / k) * math.cos(PI2 * j / n))  # noqa: E731
    for i in range(k):
        for j in range(n):
            idx = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            idx = idx if 0 < i < k - 1 else ([idx[0], idx[2], idx[3]] if i == 0 else [idx[0], idx[1], idx[2]])
            pts = [P(*q) for q in idx]
            m.poly(pts, [reg.uv(reg.wm * q[1] / n, reg.hm * q[0] / k) for q in idx], sum(pts) / len(pts) - c, [unit(p - c) for p in pts])
    if n > 5:
        rod(m, swatch(R, BLK_), c + UP * r * stretch * 0.95, c + UP * (r * stretch + 0.05), 0.022, 5, 0.0, (False, True))


def pot_build(m, R, at, yaw, lod, tilt=0.0):
    """A lobster pot, 0.56 x 0.40 x 0.36: a slatted base, bowed hoops, netting over them."""
    t = Mesh(9801)
    net, wd = R["net"], R["fsheer"]
    n = 6 if lod == 0 else 4
    l, w, h = 0.28, 0.20, 0.35
    arc = [(w, 0.05)] + [(w * math.cos(math.pi * i / n) * 1.0, 0.13 + (h - 0.13) * math.sin(math.pi * i / n)) for i in range(n + 1)] + [(-w, 0.05)]
    ln = [0.0]
    for a, b in zip(arc, arc[1:]):
        ln.append(ln[-1] + math.hypot(a[0] - b[0], a[1] - b[1]))
    for i, (a, b) in enumerate(zip(arc, arc[1:])):
        va, vb = [net.hm * abs(((q / ln[-1]) * 2) % 2 - 1) for q in (ln[i], ln[i + 1])]
        t.poly([V(-l, a[1], a[0]), V(l, a[1], a[0]), V(l, b[1], b[0]), V(-l, b[1], b[0])], [net.uv(0, va), net.uv(0.56, va), net.uv(0.56, vb), net.uv(0, vb)], V(0, (a[1] + b[1]) / 2 - 0.12, (a[0] + b[0]) / 2))
    for s in (-1, 1):
        t.poly([V(s * l, y, z) for z, y in arc], [net.uv(0.28 + z, y) for z, y in arc], V(s, 0, 0))
    t.box(wd, (-l - 0.02, 0.0, -w - 0.015), (l + 0.02, 0.05, w + 0.015), skip="-y")
    if lod == 0:
        rs = swatch(R, BLK_)
        for x in (-l, l):
            H = [V(x, y + 0.004, z * 1.03) for z, y in arc[1:-1]]
            for a, b in zip(H, H[1:]):
                rod(t, rs, a, b, 0.010, 3)
    into(m, t, rot_y(yaw) @ rot_x(tilt), at)


def tray(m, reg, at, yaw, w, d, h, t=0.018, fill=None):
    """An open fish box."""
    q = Mesh(9802)
    lo, hi = [V(x, 0, z) for x, z in ((-w / 2 + 0.02, d / 2 - 0.02), (w / 2 - 0.02, d / 2 - 0.02), (w / 2 - 0.02, -d / 2 + 0.02), (-w / 2 + 0.02, -d / 2 + 0.02))], [V(x, h, z) for x, z in ((-w / 2, d / 2), (w / 2, d / 2), (w / 2, -d / 2), (-w / 2, -d / 2))]
    k = 1 - 2 * t / d
    for i in range(4):
        j = (i + 1) % 4
        ln = min(reg.wm, float(np.linalg.norm(hi[i] - hi[j])))
        uv = [reg.uv(0, 0), reg.uv(ln, 0), reg.uv(ln, reg.hm), reg.uv(0, reg.hm)]
        o = (lo[i] + lo[j]) / 2 * V(1, 0, 1)
        q.poly([lo[i], lo[j], hi[j], hi[i]], uv, o)
        A, B_ = hi[i] * V(k, 1, k), hi[j] * V(k, 1, k)
        q.poly([lo[i] * k + UP * 0.03, lo[j] * k + UP * 0.03, B_, A], uv, -o)
        q.poly([hi[i], hi[j], B_, A], [reg.uv(0, reg.hm - 0.02), reg.uv(ln, reg.hm - 0.02), reg.uv(ln, reg.hm), reg.uv(0, reg.hm)], UP)
    fl = fill or reg
    y = 0.03 if fill is None else h * 0.6
    q.poly([p * V(k, 0, k) + UP * y for p in (lo if fill is None else hi)], [fl.uv(0, 0), fl.uv(min(fl.wm, w), 0), fl.uv(min(fl.wm, w), min(fl.hm, d)), fl.uv(0, min(fl.hm, d))], UP)
    into(m, q, rot_y(yaw), at)


def rope_coil(m, R, c, r, lod, turns=3):
    for k in range(turns if lod == 0 else 1):
        rr = r - 0.018 * k * (1 if k < 3 else 0.3)
        ring_tube(m, R["rope"], np.asarray(c, float) + V(0.008 * (k % 2), 0.018 + 0.030 * k, 0.006 * k), V(0, 0, 1), V(1, 0, 0), rr, 0.018 if lod == 0 else 0.035, 11 if lod == 0 else 6, 3)


def fhull_skin(m, R, H, kind, ts, clinker, lod):
    hl, b = R["fhull%d" % kind], FB[kind]
    x0 = b["xs"][0] + min(b["stern"], 0)
    T = lambda p: hl.uv(p[0] - x0, p[1] - b["base"])  # noqa: E731
    n = H.n
    for s in (-1, 1):
        if clinker:
            for k in range(len(ts) - 1):
                lap = unit(V(0, -0.35, s)) * (0.016 if k else 0.0)
                fine = lambda i: min(1.0, H.st[i][1] / 0.4)  # noqa: E731
                lo, hi = [H.P(i, ts[k], s) + lap * max(0.0, fine(i)) for i in range(n)], [H.P(i, ts[k + 1], s) for i in range(n)]
                fp.strake(m, lo, hi, [T(p) for p in lo], [T(p) for p in hi], V(0, -0.2, s))
        else:
            G = np.array([[H.P(i, t, s) for i in range(n)] for t in ts])
            N = np.zeros_like(G)
            for a in range(len(ts)):
                for i in range(n):
                    k = np.cross(G[a, min(i + 1, n - 1)] - G[a, max(i - 1, 0)], G[min(a + 1, len(ts) - 1), i] - G[max(a - 1, 0), i])
                    k = k if np.linalg.norm(k) > 1e-9 else V(0.3, -0.2, s)
                    N[a, i] = unit(k if k[2] * s > 0 else -k)
            for a in range(len(ts) - 1):
                for i in range(n - 1):
                    idx = ((a, i), (a, i + 1), (a + 1, i + 1), (a + 1, i))
                    m.poly([G[q] for q in idx], [T(G[q]) for q in idx], V(0.05, -0.25, s), [N[q] for q in idx])
    lp = [H.P(0, t, -1) for t in ts[::-1]] + [H.P(0, t, 1) for t in ts[1:]]
    c = lp[0] * V(1, 1, 0)
    for a, b_ in zip(lp, lp[1:]):  # the transom, in a fan from the middle of its top
        m.poly([c, a, b_], [hl.uv(1.2 + 0.9 * p[2], p[1] - b["base"]) for p in (c, a, b_)], V(-1, 0, 0))


def rail_run(m, reg, H, s, y0, y1, zo, zi, v0, close=True):
    """A plank along the sheer: from y0 to y1 about it, from zo outside to zi inside the skin."""
    n = H.n
    f = lambda i: min(1.0, max(H.st[i][1], 0.0) / 0.25)  # noqa: E731
    row = lambda y, z: [H.P(i, 1.0, s) + V(0.0, y, s * z * f(i)) for i in range(n)]  # noqa: E731
    U = lambda P, v: [reg.uv(mirror(p[0] + 4.4, reg.wm), v) for p in P]  # noqa: E731
    A, B_, C, D_ = row(y0, zo), row(y1, zo), row(y1, zi), row(y0, zi)
    fp.strake(m, A, B_, U(A, v0), U(B_, v0 + 0.045), V(0, 0, s))
    fp.strake(m, B_, C, U(B_, v0 + 0.045), U(C, v0 + 0.09), UP)
    if close:
        fp.strake(m, C, D_, U(C, v0 + 0.045), U(D_, v0), V(0, 0, -s))
        fp.strake(m, D_, A, U(D_, v0), U(A, v0 + 0.045), -UP)


def fboat_far(R, kind):
    m = Mesh(9800 + kind)
    b, hl, dk, hs = FB[kind], R["fhull%d" % kind], R["fdeck"], R["house"]
    x0 = b["xs"][0] + b["stern"]
    st = ([(-3.06, 0.95, 0.64), (0.6, 1.08, 0.60), (2.3, 0.70, 0.78), (3.36, 0.0, 1.03)], [(-2.5, 0.72, 0.52), (0.3, 0.92, 0.48), (1.6, 0.6, 0.60), (2.6, 0.0, 0.78)])[kind]
    lo_ = -0.47 if kind == 0 else -0.34
    for s in (-1, 1):
        for (xa, ha, ya), (xb, hb, yb) in zip(st, st[1:]):
            fl = 0.70
            P = [V(xa, lo_, s * ha * fl), V(xb - (0.3 if hb == 0 else 0), lo_, s * hb * fl), V(xb, yb, s * hb), V(xa, ya, s * ha)]
            m.poly(P, [hl.uv(p[0] - x0, max(p[1], -0.12) - b["base"]) for p in P], V(0.1, -0.1, s))
    a = st[0]
    m.poly([V(a[0], lo_, -a[1] * 0.7), V(a[0], lo_, a[1] * 0.7), V(a[0], a[2], a[1]), V(a[0], a[2], -a[1])], [hl.uv(0.4, 0.38), hl.uv(2.0, 0.38), hl.uv(2.0, a[2] - b["base"]), hl.uv(0.4, a[2] - b["base"])], V(-1, 0, 0))
    dy = 0.14 if kind == 0 else 0.3
    rg = dk if kind == 0 else R["inside"]
    D_ = [V(x, y - dy, s * h * 0.95) for s in (1, -1) for x, h, y in (st[:3] if s > 0 else st[:3][::-1])]
    D_ = [D_[0], D_[1], D_[2], V(st[3][0] - 0.1, st[3][2] - dy, 0), D_[3], D_[4], D_[5]]
    for i in range(1, len(D_) - 1):
        T = [D_[0], D_[i], D_[i + 1]]
        m.poly(T, [rg.uv(abs(p[0]) / 3.4 * rg.wm, (p[2] + 1.1) / 2.2 * rg.hm) for p in T], UP)
    if kind == 0:
        xa, xb, w, y0, y1 = -2.36, -1.20, 0.58, 0.36, 2.04
        for s in (-1, 1):
            m.poly([V(xa, y0, s * w), V(xb, y0, s * w), V(xb - 0.05, y1, s * w * 0.95), V(xa, y1, s * w * 0.95)], [hs.uv(0, 0), hs.uv(1.16, 0), hs.uv(1.16, 1.62), hs.uv(0, 1.62)], V(0, 0, s))
        m.poly([V(xb, y0, -w), V(xb, y0, w), V(xb - 0.05, y1, w * 0.95), V(xb - 0.05, y1, -w * 0.95)], [hs.uv(1.20, 0), hs.uv(1.76, 0), hs.uv(1.76, 1.62), hs.uv(1.20, 1.62)], V(1, 0, 0))
        m.poly([V(xa, y0, -w), V(xa, y0, w), V(xa, y1, w * 0.95), V(xa, y1, -w * 0.95)], [hs.uv(1.78, 0), hs.uv(3.02, 0), hs.uv(3.02, 1.62), hs.uv(1.78, 1.62)], V(-1, 0, 0))
        m.poly([V(xa - 0.08, y1, -0.64), V(xa - 0.08, y1, 0.64), V(xb + 0.14, y1, 0.64), V(xb + 0.14, y1, -0.64)], [R["cwhite"].uv(0, 0), R["cwhite"].uv(0.8, 0), R["cwhite"].uv(0.8, 0.8), R["cwhite"].uv(0, 0.8)], UP)
        for s in (-1, 1):
            m.poly([V(-1.48, y1, 0.03), V(-1.42, y1, -0.03), V(-1.45, 3.1, 0)], [swatch(R, ALU_).uv(0, 0), swatch(R, ALU_).uv(0.05, 0), swatch(R, ALU_).uv(0.03, 0.3)], V(s, 0, s))
        nt = R["net"]
        m.poly([V(0.8, 0.45, 0.6), V(2.0, 0.55, 0.45), V(1.9, 1.15, 0.0), V(0.8, 0.95, 0.0)], [nt.uv(0, 0), nt.uv(0.56, 0), nt.uv(0.56, 0.3), nt.uv(0, 0.3)], V(0, 0.4, 1))
        m.poly([V(0.8, 0.45, -0.6), V(2.0, 0.55, -0.45), V(1.9, 1.15, 0.0), V(0.8, 0.95, 0.0)], [nt.uv(0, 0), nt.uv(0.56, 0), nt.uv(0.56, 0.3), nt.uv(0, 0.3)], V(0, 0.4, -1))
    else:
        ob = R["outboard"]
        for s in (-1, 1):
            m.poly([V(-2.92, 0.55, s * 0.12), V(-2.55, 0.55, s * 0.12), V(-2.58, 1.02, s * 0.12), V(-2.92, 0.98, s * 0.12)], [ob.uv(0, 0), ob.uv(0.36, 0), ob.uv(0.36, 0.34), ob.uv(0, 0.34)], V(0, 0, s))
        m.poly([V(-2.92, 0.98, -0.12), V(-2.92, 0.98, 0.12), V(-2.58, 1.02, 0.12), V(-2.58, 1.02, -0.12)], [ob.uv(0, 0.2), ob.uv(0.2, 0.2), ob.uv(0.2, 0.34), ob.uv(0, 0.34)], UP)
        wd = R["fsheer"]
        for x in (-1.4, 0.2, 1.2):
            hb_ = 0.8 if x < 1 else 0.68
            m.poly([V(x - 0.13, 0.43, -hb_), V(x - 0.13, 0.43, hb_), V(x + 0.13, 0.43, hb_), V(x + 0.13, 0.43, -hb_)], [wd.uv(0, 0), wd.uv(1.6, 0), wd.uv(1.6, 0.1), wd.uv(0, 0.1)], UP)
    return m


def crabber_build(R, lod=0):
    if lod == 2:
        return fboat_far(R, 0)
    m = Mesh(9800)
    H = FHull(0, 2 if lod == 0 else 0)
    n = H.n
    dk, fs, hs, bk, al, wh, ir, rp = R["fdeck"], R["fsheer"], R["house"], swatch(R, BLK_), swatch(R, ALU_), swatch(R, WHT_), R["iron"], R["rope"]
    fhull_skin(m, R, H, 0, [0.0, 0.12, 0.28, 0.48, 0.72, 1.0] if lod == 0 else [0.0, 0.3, 1.0], False, lod)
    drop = 0.24
    yd = lambda x: H.at(x)[1] - drop  # noqa: E731
    for s in (-1, 1):
        rail_run(m, fs, H, s, -0.03, 0.035, 0.03, -0.07, 0.004)  # the rail
        if lod == 0:
            rail_run(m, fs, H, s, -0.20, -0.135, 0.045, 0.0, 0.11, close=False)  # the rubbing strake
        # the bulwark's inside, the deck
        up, lo = [H.P(i, 1.0, s, 0.045) - UP * 0.028 for i in range(n)], [H.P(i, 1.0, s, 0.055) - UP * drop for i in range(n)]
        fp.strake(m, lo, up, [fs.uv(mirror(p[0] + 4.4, fs.wm), 0.11) for p in lo], [fs.uv(mirror(p[0] + 4.4, fs.wm), 0.20) for p in up], V(0, 0, -s))
    A, B_ = [H.P(i, 1.0, -1, 0.055) - UP * drop for i in range(n)], [H.P(i, 1.0, 1, 0.055) - UP * drop for i in range(n)]
    for i in range(n - 1):
        U = lambda p: dk.uv(mirror(p[0] + 4.8, dk.wm), 0.55 + p[2] * 0.49)  # noqa: E731
        m.poly([A[i], A[i + 1], B_[i + 1], B_[i]], [U(p) for p in (A[i], A[i + 1], B_[i + 1], B_[i])], UP)
    m.box(fs, (-3.09, 0.40, -0.80), (-3.02, 0.70, 0.80), grain="z")  # the transom's inner face and cap
    # the stem, the rudder, the samson post
    stem = [H.P(n - 1, 0.0, 0) + V(-0.10, -0.05, 0), H.P(n - 1, 0.5, 0) + V(0.02, 0, 0), H.P(n - 1, 1.0, 0) + V(0.03, 0.10, 0)]
    for a, b in zip(stem, stem[1:]):
        bar(m, fs, a, b, 0.07, 0.10, up=V(1, 0, 0), bev=0, caps=(False, b is stem[-1]))
    m.box(R["fhull0"], (-3.14, -0.42, -0.02), (-3.06, 0.30, 0.02), skip="+x")
    if lod == 0:
        bar(m, fs, V(2.5, yd(2.5), 0), V(2.5, yd(2.5) + 0.40, 0), 0.11, 0.11, up=V(0, 0, 1), bev=0.01, caps=(False, True))
        rod(m, bk, V(2.5, yd(2.5) + 0.27, -0.15), V(2.5, yd(2.5) + 0.27, 0.15), 0.014, 5, 0.0, (True, True))
    # the wheelhouse
    xa, xb, w, y0, y1 = -2.36, -1.20, 0.58, yd(-1.8) - 0.02, 2.02
    lean = 0.05
    C = lambda x, z, y: V(x - (lean * (y - y0) / (y1 - y0) if x > -1.5 else 0), y, z * (1 - 0.05 * (y - y0) / (y1 - y0)))  # noqa: E731
    for s in (-1, 1):
        m.poly([C(xa, s * w, y0), C(xb, s * w, y0), C(xb, s * w, y1), C(xa, s * w, y1)], [hs.uv(0, 0), hs.uv(1.16, 0), hs.uv(1.16, 1.62), hs.uv(0, 1.62)], V(0, 0, s))
        m.poly([C(xb, 0, y0), C(xb, s * w, y0), C(xb, s * w, y1), C(xb, 0, y1)], [hs.uv(1.78, 0), hs.uv(1.18, 0), hs.uv(1.18, 1.62), hs.uv(1.78, 1.62)], V(1, 0, 0))
    m.poly([C(xa, -w, y0), C(xa, w, y0), C(xa, w, y1), C(xa, -w, y1)], [hs.uv(1.80, 0), hs.uv(3.0, 0), hs.uv(3.0, 1.62), hs.uv(1.80, 1.62)], V(-1, 0, 0))
    sc = (y1 - y0) / 1.62
    if lod == 0:
        for s in (-1, 1):
            at = lambda a, b, d, s=s: C(xa + a, s * w, y0 + b * sc) + V(0, 0, s * d)  # noqa: E731
            window_ring(m, bk, hs, octagon(0.30, 0.98, 0.96, 1.40, 0.05), at, 0.016, 0.026, uv=lambda p: p)
            at = lambda a, b, d, s=s: C(xb, s * w * (1.78 - a) / 0.62, y0 + b * sc) + V(d, 0, 0)  # noqa: E731
            window_ring(m, bk, hs, octagon(1.22, 1.70, 0.96, 1.40, 0.05), at, 0.016, 0.026, uv=lambda p: p)
        at = lambda a, b, d: C(xa, w * (a - 2.40) / 0.62, y0 + b * sc) - V(d, 0, 0)  # noqa: E731
        window_ring(m, bk, hs, octagon(2.22, 2.60, 0.98, 1.38, 0.05), at, 0.016, 0.026, uv=lambda p: p)
        for s in (-1, 1):  # a grab rail down each side
            rod(m, al, V(-2.1, y0 + 0.72, s * 0.60), V(-1.4, y0 + 0.72, s * 0.60), 0.010, 5, 0.0, (True, True))
    # its roof, cambered, with a lip
    cw, G = R["cwhite"], []
    zs = (-0.68, -0.35, 0.0, 0.35, 0.68) if lod == 0 else (-0.68, 0.0, 0.68)
    for x in (xa - 0.10, xb + 0.16):
        G.append([V(x, y1 + 0.075 - 0.05 * (z / 0.68) ** 2, z) for z in zs])
    k = len(zs) - 1
    sheet(m, cw, G, [0.8 * i / k for i in range(k + 1)], [0.0, 0.8], UP)
    for row, o in ((G[0], V(-1, 0, 0)), (G[1], V(1, 0, 0)), ([G[0][0], G[1][0]], V(0, 0, -1)), ([G[0][-1], G[1][-1]], V(0, 0, 1))):
        sheet(m, cw, [[p * V(1, 0, 1) + UP * (y1 - 0.01) for p in row], row], [0.8 * i / (len(row) - 1) for i in range(len(row))], [0.0, 0.06], o)
    m.poly([V(xa - 0.10, y1 - 0.01, -0.68), V(xb + 0.16, y1 - 0.01, -0.68), V(xb + 0.16, y1 - 0.01, 0.68), V(xa - 0.10, y1 - 0.01, 0.68)], [cw.uv(0, 0), cw.uv(0.8, 0), cw.uv(0.8, 0.8), cw.uv(0, 0.8)], -UP)
    q = 6 if lod == 0 else 3
    rod(m, al, V(-1.45, y1 + 0.05, 0), V(-1.45, 3.05, 0), 0.026, q, 0.0, (False, True))
    if lod == 0:
        rod(m, al, V(-1.45, 2.72, -0.34), V(-1.45, 2.72, 0.34), 0.014, 5, 0.0, (True, True))
        for z in (-0.34, 0.34):  # wires to the roof's corners
            rod(m, bk, V(-1.45, 2.95, 0), V(-2.3, y1 + 0.05, z * 1.5), 0.004, 3)
        rod(m, swatch(R, RED_), V(-1.45, 3.05, 0), V(-1.45, 3.12, 0), 0.032, 6, 0.0, (False, True))
        rod(m, wh, V(-1.45, 2.78, 0.05), V(-1.45, 2.88, 0.05), 0.04, 6, 0.0, (True, True))
        rod(m, ir, V(-2.15, y1 + 0.03, -0.32), V(-2.15, y1 + 0.48, -0.32), 0.035, 7, 0.0, (False, True))  # the exhaust
        rod(m, bk, V(-2.0, y1 + 0.05, 0.30), V(-2.05, 3.05, 0.34), 0.006, 3)  # an aerial
        # a radar's drum, and a searchlight
        rod(m, wh, V(-1.85, y1 + 0.06, 0.0), V(-1.85, y1 + 0.24, 0.0), 0.17, 10, 0.0, (False, True))
    # the hatch amidships; the hauler at the rail; pots, boxes, rope, fenders
    m.box(fs, (-0.83, yd(-0.35) - 0.01, -0.42), (0.13, yd(-0.35) + 0.19, 0.42), skip="-y", fit=True)
    m.box(dk, (-0.86, yd(-0.35) + 0.19, -0.45), (0.16, yd(-0.35) + 0.235, 0.45), skip="-y", rnd=False)
    hy = H.at(0.5)[1]
    rod(m, ir, V(0.5, yd(0.5), 0.90), V(0.5, hy + 0.72, 0.90), 0.035, q, 0.0, (False, True))
    rod(m, ir, V(0.5, hy + 0.70, 0.88), V(0.5, hy + 0.84, 1.22), 0.026, q, 0.0, (False, True))
    if lod == 0:
        for za, ra, zb, rb in ((-0.05, 0.13, 0.0, 0.07), (0.0, 0.07, 0.05, 0.13)):  # its sheave
            for j in range(10):
                a, b = [V(math.cos(PI2 * (j + e) / 10), math.sin(PI2 * (j + e) / 10), 0) for e in (0, 1)]
                c = V(0.5 - 0.09, hy + 0.50, 0.92)
                X = lambda v, r, z: c + V(z, v[1] * r, v[0] * r)  # noqa: E731
                m.poly([X(a, ra, za), X(b, ra, za), X(b, rb, zb), X(a, rb, zb)], [ir.uv(0.02, 0.05), ir.uv(0.06, 0.05), ir.uv(0.06, 0.1), ir.uv(0.02, 0.1)], V(0, a[1] + b[1], a[0] + b[0]))
        for s_ in (-1, 1):
            m.poly([V(0.41 + s_ * 0.05, hy + 0.50 + 0.13 * math.sin(PI2 * j / 10), 0.92 + 0.13 * math.cos(PI2 * j / 10)) for j in range(10)], [ir.uv(0.12 + 0.1 * math.cos(PI2 * j / 10), 0.2 + 0.1 * math.sin(PI2 * j / 10)) for j in range(10)], V(s_, 0, 0))
    zf = yd(1.6)
    for x, z, up, yaw in ((1.62, 0.30, 0.0, 0.12), (1.58, -0.28, 0.0, -0.10), (1.60, 0.02, 0.34, 0.06), (0.98, 0.46, -0.03, 1.45))[:4 if lod == 0 else 3]:
        pot_build(m, R, (x, zf + up, z), yaw, lod, 0.0)
    pl, cr = R["plastic"], R["crate"]
    tray(m, pl, (0.42, yd(0.42), -0.55), 0.1, 0.60, 0.40, 0.19)
    if lod == 0:
        tray(m, pl, (0.45, yd(0.42) + 0.17, -0.53), 0.02, 0.60, 0.40, 0.19)
        tray(m, cr, (-0.92, yd(-0.9), 0.78), 0.04, 0.50, 0.24, 0.16)
        rope_coil(m, R, V(2.08, yd(2.1), 0.0), 0.17, lod, 3)
        rope_coil(m, R, V(-0.35, yd(-0.35) + 0.235, 0.1), 0.15, lod, 1)
        # the mooring rope, over the bow and down
        for a, b in ((V(2.5, yd(2.5) + 0.18, 0), V(3.05, H.at(3.05)[1] + 0.05, 0.14)), (V(3.05, H.at(3.05)[1] + 0.05, 0.14), V(3.24, 0.5, 0.17)), (V(3.24, 0.5, 0.17), V(3.36, -0.2, 0.18))):
            rod(m, rp, a, b, 0.014, 5)
    for x, s in ((-0.75, 1), (0.95, 1), (-1.5, -1), (1.35, -1)):
        hb = H.at(x)[0]
        c = V(x, H.at(x)[1] - 0.42, s * (max(hb, H.half(x, H.at(x)[1] - 0.3)) + 0.13))
        if lod == 0:
            ball_buoy(m, R, c, 0.14, 7, 5)
            rod(m, rp, c + UP * 0.18, V(x, H.at(x)[1] + 0.04, s * (hb + 0.03)), 0.008, 3)
        else:
            ball_buoy(m, R, c, 0.14, 5, 3)
    return m


def punt_build(R, lod=0):
    if lod == 2:
        return fboat_far(R, 1)
    m = Mesh(9801)
    H = FHull(1, 2 if lod == 0 else 0)
    n = H.n
    fs, ins, bk, al, rp, ob = R["fsheer"], R["inside"], swatch(R, BLK_), swatch(R, ALU_), R["rope"], R["outboard"]
    wd = _Sub(fs, 0.0, 0.0, fs.wm, 0.098)  # (the varnished half of it)
    fhull_skin(m, R, H, 1, [0.0, 0.17, 0.33, 0.49, 0.65, 0.82, 1.0] if lod == 0 else [0.0, 0.3, 0.6, 1.0], lod == 0, lod)
    yb = 0.16  # the bottom boards: over the water, even where the game floats her 15 cm low
    ti = [0.0, 0.35, 0.68, 1.0] if lod == 0 else [0.0, 1.0]

    def low(i):  # how far up the side the boards' height is, at each station
        yk, ys = H.st[i][2:4]
        f = min(1.0, max(H.st[i][1], 0.0) / 0.55)
        return max(0.0, min(0.9, (yb - 0.006 - yk) / (ys - yk))) ** (1 / (1.15 + 0.75 * f))
    tl = lambda i, u: low(i) + (1 - low(i)) * u  # noqa: E731
    U = lambda p, v: ins.uv(mirror(p[0] + 4.0, ins.wm), v * ins.hm)  # noqa: E731
    for s in (-1, 1):
        for a, b in zip(ti, ti[1:]):
            lo, hi = [H.P(i, tl(i, a), s, 0.03) for i in range(n)], [H.P(i, tl(i, b), s, 0.03) for i in range(n)]
            fp.strake(m, lo, hi, [U(p, 0.25 + 0.75 * a) for p in lo], [U(p, 0.25 + 0.75 * b) for p in hi], V(0, 0.3, -s))
        rail_run(m, fs, H, s, -0.045, 0.018, 0.032, -0.05, 0.004, close=False)
    A, B_ = [H.P(i, tl(i, 0.0), -1, 0.03) for i in range(n)], [H.P(i, tl(i, 0.0), 1, 0.03) for i in range(n)]
    for i in range(n - 1):
        m.poly([A[i], A[i + 1], B_[i + 1], B_[i]], [U(A[i], 0.03), U(A[i + 1], 0.03), U(B_[i + 1], 0.2), U(B_[i], 0.2)], UP)
    # the transom's inside, thick, with a pad for the motor
    P = [H.P(0, t, s, 0.03) + V(0.05, 0, 0) for s, tt in ((-1, (1.0, 0.6, 0.2)), (1, (0.2, 0.6, 1.0))) for t in tt]
    m.poly(P, [fs.uv(1.0 + p[2], 0.1 * (p[1] + 0.3)) for p in P], V(1, 0, 0))
    a, b = H.P(0, 1.0, -1), H.P(0, 1.0, 1)
    m.box(fs, (a[0] - 0.012, a[1] - 0.02, a[2]), (a[0] + 0.065, a[1] + 0.018, b[2]), grain="z")
    # bottom boards, thwarts and knees, the breasthook, the stem
    k = 5 if lod == 0 else 1
    for i in range(k):
        z = (i - (k - 1) / 2) * 0.155
        w = 0.07 if lod == 0 else 0.38
        xb = 1.55 - abs(z) * 1.2
        m.box(wd, (-2.40, yb - 0.02 + 0.002 * (i % 2), z - w), (xb, yb + 0.002 * (i % 2), z + w), skip="-y")
    yt = 0.375
    for x, w in ((-1.95, 0.22), (-0.55, 0.13), (0.85, 0.13)):
        z = H.half(x, yt) - 0.035
        m.box(wd, (x - w, yt - 0.035, -z), (x + w, yt, z), grain="z", skip="-z+z")
        if lod == 0:
            m.box(wd, (x - 0.02, yb, -0.03), (x + 0.02, yt - 0.035, 0.03), grain="y", skip="-y+y")
    xq = 2.0
    hb, ys = H.at(xq)
    m.poly([V(xq, ys - 0.004, -hb + 0.03), V(xq, ys - 0.004, hb - 0.03), V(2.55, H.at(2.5)[1] - 0.006, 0)], [fs.uv(0.2, 0.0), fs.uv(0.8, 0.0), fs.uv(0.5, 0.09)], UP)
    stem = [H.P(n - 1, 0.0, 0) + V(-0.12, -0.05, 0), H.P(n - 1, 0.5, 0) + V(0.015, 0, 0), H.P(n - 1, 1.0, 0) + V(0.02, 0.09, 0)]
    for a, b in zip(stem, stem[1:]):
        bar(m, fs, a, b, 0.055, 0.08, up=V(1, 0, 0), bev=0, caps=(False, b is stem[-1]))
    # the outboard, tilted up
    t = Mesh(9803)
    nn = 10 if lod == 0 else 6
    sup = lambda a, rx, rz: (rx * math.copysign(abs(math.sin(a)) ** 0.7, math.sin(a)), rz * math.copysign(abs(math.cos(a)) ** 0.7, math.cos(a)))  # noqa: E731
    secs = [(0.13, 0.095, 0.10), (0.17, 0.115, 0.14), (0.165, 0.115, 0.32), (0.13, 0.09, 0.40)] if lod == 0 else [(0.16, 0.11, 0.10), (0.165, 0.115, 0.32), (0.13, 0.09, 0.40)]
    S_ = []
    for rx, rz, y in secs:
        S_.append([V(-0.12 + sup(PI2 * j / nn, rx, rz)[0], y, sup(PI2 * j / nn, rx, rz)[1]) for j in range(nn)])
    for i in range(len(S_) - 1):
        for j in range(nn):
            q = (j + 1) % nn
            P = [S_[i][j], S_[i][q], S_[i + 1][q], S_[i + 1][j]]
            c = V(-0.12, 0, 0)
            t.poly(P, [ob.uv(p[0] + 0.30, p[1] - 0.07) for p in P], (P[0] + P[1]) * V(1, 0, 1) / 2 - c + UP * (0.05 if i else -0.05), [unit((p - c) * V(1, 0, 2) + UP * 0.03 * i) for p in P])
    t.poly(S_[-1], [ob.uv(p[0] + 0.30, 0.2 + p[2]) for p in S_[-1]], UP)
    t.poly(S_[0], [ob.uv(p[0] + 0.30, 0.01 + abs(p[2]) * 0.2) for p in S_[0]], -UP)
    t.box(al, (-0.155, -0.48, -0.035), (-0.045, 0.10, 0.035))
    t.box(al, (-0.25, -0.40, -0.10), (0.0, -0.385, 0.10))
    t.box(bk, (-0.03, -0.12, -0.10), (0.05, 0.07, 0.10))
    q = 6 if lod == 0 else 3
    rod(t, al, V(-0.24, -0.50, 0), V(0.02, -0.50, 0), 0.045, q, 0.0, (True, True))
    rod(t, bk, V(0.0, 0.16, 0.0), V(0.46, 0.22, 0.05), 0.020, q, 0.0, (False, True))
    if lod == 0:
        t.poly([V(-0.17, -0.53, 0.004), V(-0.05, -0.53, 0.004), V(-0.13, -0.66, 0.004)], [al.uv(0, 0), al.uv(0.05, 0), al.uv(0.03, 0.1)], V(0, 0, 1))
        t.poly([V(-0.17, -0.53, -0.004), V(-0.05, -0.53, -0.004), V(-0.13, -0.66, -0.004)], [al.uv(0, 0), al.uv(0.05, 0), al.uv(0.03, 0.1)], V(0, 0, -1))
        for j in range(3):  # the screw
            a = PI2 * j / 3 + 0.4
            d, e = V(0, math.sin(a), math.cos(a)), V(0.35, math.cos(a), -math.sin(a))
            c = V(-0.265, -0.50, 0)
            for sg in (-1, 1):
                t.poly([c + d * 0.02, c + d * 0.07 + e * 0.045, c + d * 0.115, c + d * 0.07 - e * 0.045], [al.uv(0, 0), al.uv(0.05, 0.02), al.uv(0.03, 0.1), al.uv(0, 0.05)], V(sg, 0, 0))
    into(m, t, rot_z(-0.42), (-2.56, 0.50, 0.0))
    # what lies in her: oars, a pot, a box, rope, a bucket, buoys
    for s in (-1, 1):
        a, b = V(-1.6, yt + 0.022, s * 0.40), V(0.95, yt + 0.022, s * 0.44)
        rod(m, wd, a, b, 0.021, q, 0.0, (True, False))
        m.box(wd, (0.94, yt + 0.014, s * 0.45 - 0.055), (1.55, yt + 0.030, s * 0.45 + 0.055))
    pot_build(m, R, (0.18, yb, -0.05), 0.15, lod)
    tray(m, R["plastic"], (-1.25, yb, 0.05), 0.08, 0.56, 0.38, 0.19)
    if lod == 0:
        rope_coil(m, R, V(1.32, yb + 0.002, 0.0), 0.16, lod, 3)
        ball_buoy(m, R, V(-1.18, yb + 0.20, 0.02), 0.13, 7, 5)
        for a, b in ((V(1.5, yb + 0.05, 0), V(2.25, H.at(2.25)[1] + 0.03, 0.06)), (V(2.25, H.at(2.25)[1] + 0.03, 0.06), V(2.50, H.at(2.5)[1] + 0.03, 0.09)), (V(2.50, H.at(2.5)[1] + 0.03, 0.09), V(2.62, -0.15, 0.10))):
            rod(m, rp, a, b, 0.012, 5)
        c = V(-0.22, yb, 0.36)
        for j in range(8):
            a, b = [V(math.sin(PI2 * (j + e) / 8), 0, math.cos(PI2 * (j + e) / 8)) for e in (0, 1)]
            for r0, r1, s in ((0.10, 0.13, 1), (0.092, 0.122, -1)):
                m.poly([c + a * r0, c + b * r0, c + b * r1 + UP * 0.24, c + a * r1 + UP * 0.24], [bk.uv(0, 0), bk.uv(0.05, 0), bk.uv(0.05, 0.2), bk.uv(0, 0.2)], (a + b) * s, [a * s, b * s, b * s, a * s])
            m.poly([c + a * 0.13 + UP * 0.24, c + b * 0.13 + UP * 0.24, c + b * 0.122 + UP * 0.24, c + a * 0.122 + UP * 0.24], [bk.uv(0, 0), bk.uv(0.05, 0), bk.uv(0.05, 0.02), bk.uv(0, 0.02)], UP)
        for s in (-1, 1):  # rowlocks
            for dx in (-0.045, 0.045):
                hb, ys = H.at(-0.05)
                rod(m, R["iron"], V(-0.05 + dx * 0.3, ys + 0.01, s * (hb - 0.01)), V(-0.05 + dx, ys + 0.12, s * (hb - 0.01)), 0.009, 4, 0.0, (False, True))
    for x, s in ((0.25, 1), (-1.3, -1)):
        hb, ys = H.at(x)
        c = V(x, ys - 0.33, s * (hb + 0.115))
        ball_buoy(m, R, c, 0.12, 7 if lod == 0 else 5, 5 if lod == 0 else 3)
        if lod == 0:
            rod(m, rp, c + UP * 0.15, V(x, ys + 0.02, s * (hb + 0.03)), 0.008, 3)
    return m



# ----------------------------------------------------------------------------------------------
# cabbage palms
# ----------------------------------------------------------------------------------------------
CORD = (0.56, 0.84)  # a fan of leaves: its width at the tips, the leaves' length


def paint_cordfan(dry=False):
    """Seven sword leaves fanned from the middle of the foot, cut out: folded along the midrib, paler at the base."""
    cols = [rgb(152, 128, 88), rgb(176, 152, 108), rgb(128, 106, 74)] if dry else [rgb(104, 126, 60), rgb(126, 144, 72), rgb(88, 110, 56), rgb(142, 152, 84)]

    def fn(L):
        L.put(ONE(L), cols[0], 0.0, 0.55, 1.0)
        L.a[:] = 0
        for i in L.rng.permutation(7):
            a = (i - 3) * 0.095 + L.rng.normal(0, 0.02)
            ln = L.hm * L.rng.uniform(0.82, 0.99) * (1 - 0.35 * abs(a))
            bend = L.rng.normal(0, 0.10 if dry else 0.03)
            x0 = L.wm / 2 + (i - 3) * 0.012
            t = np.clip(L.Y / ln, 0, 1)
            across = (L.X - x0 - np.tan(a) * L.Y - bend * L.Y * t) * math.cos(a)
            half = (0.016 if dry else 0.021) * np.clip(0.55 + 2.2 * t, 0, 1) * np.clip((1 - t) * 2.6, 0, 1) ** 0.8
            mk = np.clip((half - np.abs(across)) * L.ppm + 0.5, 0, 1) * (L.Y < ln)
            c = cols[int(L.rng.integers(len(cols)))] * L.rng.uniform(0.9, 1.1)
            u = np.clip(across / np.maximum(half, 1e-4), -1, 1)
            face = mix(c * 0.86, c * 1.10, np.clip(0.5 + 1.5 * u, 0, 1))
            face = mix(face, c * 1.15 if dry else rgb(196, 190, 140), 0.55 * ss(0.22, 0.0, t))
            face = mix(face, rgb(140, 118, 76), 0.6 * ss(0.90, 1.0, t))
            L.put(mk, face, 0.004 * (1 - np.abs(u)), 0.85 if dry else 0.5)
            L.shade(mk * ss(0.6, 1.0, np.abs(u)), 0.18)
            L.a = np.maximum(L.a, mk)
    return fn


def paint_cordbark(L):
    """Grey corky bark, cracked upright and across into small plates."""
    up, sq = L.noise(0.03, 0.22, 1.4), L.noise(0.05, 0.04, 1.3)
    t = np.clip(0.52 + 0.17 * up + 0.07 * sq, 0, 1)
    L.put(ONE(L), mix(rgb(108, 96, 80), rgb(162, 150, 132), t), 0.006 * up + 0.004 * sq, 0.93, 0.55 + 0.45 * t)
    L.shade(ss(0.7, 1.5, -up), 0.32)
    L.tint(ss(0.7, 1.7, L.noise(0.2)), LICHEN, 0.35)


region("cordfan", CORD[0], CORD[1], 230, paint_cordfan())
region("corddry", CORD[0], CORD[1], 130, paint_cordfan(True))
region("cordbark", 0.6, 1.3, 90, paint_cordbark)

# A trunk's joints: (the joint it comes from, where it is, its radius there); a head at every one nothing goes on from.
CORDS = [
    [(None, (0.0, 0.0, 0.0), 0.19), (0, (0.05, 1.0, 0.02), 0.145), (1, (0.02, 1.95, -0.03), 0.13), (2, (-0.55, 2.95, 0.22), 0.095), (2, (0.52, 3.15, -0.10), 0.10),
     (3, (-1.05, 3.75, 0.05), 0.07), (3, (-0.42, 4.10, 0.72), 0.07), (4, (0.38, 4.75, -0.62), 0.07), (4, (1.10, 4.20, 0.30), 0.07)],
    [(None, (0.0, 0.0, 0.0), 0.16), (0, (-0.06, 1.1, 0.03), 0.12), (1, (0.02, 2.2, 0.0), 0.11), (2, (0.50, 3.05, 0.25), 0.07), (2, (-0.38, 3.45, -0.22), 0.075)],
]


def cordyline_build(R, k, lod=0):
    m = Mesh(9900 + k)
    rng = np.random.default_rng(9910 + k)
    J = [(a, V(*p), r) for a, p, r in CORDS[k]]
    sides = (7, 5, 3)[lod]
    ends = [i for i in range(len(J)) if i not in [a for a, _, _ in J]]

    def ring(c, t, r):
        e1 = unit(np.cross(t, V(0, 0, 1)))
        e2 = np.cross(e1, t)
        return [c + r * (e1 * math.cos(PI2 * j / sides) + e2 * math.sin(PI2 * j / sides)) for j in range(sides)]

    for i, (a, p, r) in enumerate(J):
        if a is None:
            continue
        q, r0, back = J[a][1], J[a][2], J[a][0]
        d = unit(p - q)
        t0 = UP if back is None else unit(d + unit(q - J[back][1]))  # (a fork leaves along the trunk under it)
        secs = [ring(q - UP * FOOT, UP, r0 * 1.25)] if back is None else []
        secs.append(ring(q, t0, r0 * (1.12 if back is None else 1.0 - 0.03 * (i % 2))))  # (two forks from one joint: not the same ring)
        if lod == 0:
            secs.append(ring((p + q) / 2 + (t0 - d) * 0.18 * np.linalg.norm(p - q), unit(d + 0.3 * t0), (r0 + r) / 2))
        secs.append(ring(p, unit(d + 0.5 * UP), r))
        loft(m, R["cordbark"], secs, True, rep=1, fit=True)

    def fan(reg, foot, d, ln, droop, segs, roll):
        """A fan of leaves from `foot` along d, let down towards its tips by its own weight; lit as part of a round head."""
        side = unit(np.cross(d, UP) if abs(d[1]) < 0.95 else np.cross(d, V(1, 0, 0)))
        side = side * math.cos(roll) + np.cross(d, side) * math.sin(roll)
        w = ln * CORD[0] / CORD[1]
        rows = [(foot + d * ln * t - UP * droop * ln * t * t, t) for t in np.linspace(0, 1, segs + 1)]
        for (a, ta), (b, tb) in zip(rows, rows[1:]):
            P = [a - side * w / 2, a + side * w / 2, b + side * w / 2, b - side * w / 2]
            uv = [reg.uv(0, ta * reg.hm), reg.uv(reg.wm, ta * reg.hm), reg.uv(reg.wm, tb * reg.hm), reg.uv(0, tb * reg.hm)]
            n = np.cross(P[1] - P[0], P[3] - P[0])
            N = [unit(unit(q - foot + d * 0.2) * 0.75 + UP * 0.5) for q in P]
            for s in (1, -1):
                m.poly(P, uv, n * s, list(N))

    nf, nd, segs = ((34, 9, 2), (15, 4, 1), (8, 0, 1))[lod]
    for e in ends:
        c = J[e][1]
        for i in range(nf):
            # Round the head by the golden angle, from upright down to a little under level (from afar: one up, three round, four level).
            el = math.asin(np.clip(1 - (i + 0.5) / nf * 1.38, -1, 1)) if lod < 2 else (1.3, 0.75, 0.75, 0.75, 0.0, 0.0, 0.0, 0.0)[i]
            az = i * (2.39996 if lod < 2 else PI2 / (3 if i < 4 else 4)) + e
            d = V(math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az))
            if lod < 2:
                d = unit(d + rng.normal(0, 0.06, 3))
            fan(R["cordfan"], c + d * 0.03, d, rng.uniform(0.78, 0.95) * (1.0, 1.05, 1.0)[lod], 0.04 + 0.2 * math.cos(el) ** 2 + rng.uniform(0, 0.08), segs, rng.uniform(-0.6, 0.6))
        for i in range(nd):  # the dead ones hang against the branch
            az = i * PI2 / nd + rng.uniform(-0.3, 0.3)
            fan(R["corddry"], c - UP * 0.03, unit(V(0.42 * math.cos(az), -1, 0.42 * math.sin(az))), rng.uniform(0.45, 0.68), 0.0, 1, rng.uniform(-0.3, 0.3))
    return m


# ----------------------------------------------------------------------------------------------
# export, check, views
# ----------------------------------------------------------------------------------------------
B = lambda fn, *a: (lambda R: fn(R, *a))  # noqa: E731
MODELS = {  # name -> (build(R), the most triangles, how far its foot is under the ground: None where it has none)
    "barrier": (B(barrier_build, 0), 260, FOOT), "barrier_end": (B(barrier_end_build, 0), 260, 0.4),
    "barrier_1": (B(barrier_build, 1), 260, FOOT), "barrier_1_end": (B(barrier_end_build, 1), 260, 0.4),
}
MIDS = {}
FARS = {
    "barrier": (B(barrier_build, 0, True), 12), "barrier_end": (B(barrier_end_build, 0, True), 12),
    "barrier_1": (B(barrier_build, 1, True), 12), "barrier_1_end": (B(barrier_end_build, 1, True), 12),
}
for _k in range(1, 10):
    MODELS["marker_%d" % _k] = (B(marker_build, _k), 250, FOOT)
    FARS["marker_%d" % _k] = (B(marker_build, _k, True), 40)
for _k in (0, 1):
    MODELS["stall_%d" % _k] = (B(stall_build, _k), 2500, FOOT)
    MIDS["stall_%d" % _k] = (B(stall_build, _k, 1), 625)
    FARS["stall_%d" % _k] = (B(stall_build, _k, 2), 40)
for _n, _f, _l in (("colsign", colsign_build, 300), ("delineator", delineator_build, 200), ("milemarker", milemarker_build, 200), ("sign_fall", sign_fall_build, 200),
                   ("cattleguard", cattleguard_build, 700), ("fencepost", fencepost_build, 500)):
    MODELS[_n] = (B(_f), _l, FOOT)
    FARS[_n] = (B(_f, True), 40)
MODELS.update({"fountain": (fountain_build, 2000, FOOT), "well": (well_build, 1800, FOOT), "cairn": (cairn_build, 1500, FOOT), "cross": (cross_build, 1400, FOOT), "vent": (vent_build, 1100, FOOT)})
MIDS.update({"fountain": (B(fountain_build, 1), 500), "well": (B(well_build, 1), 450)})
FARS.update({"fountain": (B(fountain_build, 2), 40), "well": (B(well_build, 2), 40), "cairn": (B(cairn_build, True), 40), "cross": (B(cross_build, True), 40), "vent": (B(vent_build, True), 40)})
MODELS["camper"] = (camper_build, 4500, FOOT)
MIDS["camper"] = (B(camper_build, 1), 1200)
FARS["camper"] = (B(camper_build, 2), 40)
MODELS.update({"lookout": (lookout_build, 2000, FOOT), "fishingboat_0": (crabber_build, 2500, None), "fishingboat_1": (punt_build, 2500, None)})
MIDS.update({"lookout": (B(lookout_build, 1), 600), "fishingboat_0": (B(crabber_build, 1), 625), "fishingboat_1": (B(punt_build, 1), 625)})
FARS.update({"lookout": (B(lookout_build, 2), 40), "fishingboat_0": (B(crabber_build, 2), 40), "fishingboat_1": (B(punt_build, 2), 40)})
for _k in (0, 1):
    MODELS["cordyline_%d" % _k] = (B(cordyline_build, _k), 1800, FOOT)
    MIDS["cordyline_%d" % _k] = (B(cordyline_build, _k, 1), 480)
    FARS["cordyline_%d" % _k] = (B(cordyline_build, _k, 2), 185)
FAR_FOOT = {}
# The flat-coloured models these replace: their bounds (min, max). The new ones are printed beside them.
OLD = {"barrier": ((-2.05, 0.0, -0.09), (2.05, 0.78, 0.11)), "delineator": ((-0.05, 0.0, -0.01), (0.05, 1.2, 0.01)), "milemarker": ((-0.13, 0.0, -0.04), (0.13, 1.52, 0.02)),
       "sign_fall": ((-0.51, 0.0, -0.03), (0.51, 2.37, 0.04)), "cattleguard": ((-3.68, -0.1, -1.2), (3.68, 1.15, 1.2)), "fencepost": ((-0.02, 0.0, -0.03), (4.02, 1.2, 0.02)),
       "stall_0": ((-1.75, 0.0, -1.2), (1.75, 2.33, 1.4)), "stall_1": ((-1.75, 0.0, -1.2), (1.75, 2.33, 1.4)), "fountain": ((-2.31, 0.0, -2.31), (2.31, 3.25, 2.31)),
       "well": ((-1.29, -0.01, -1.03), (1.55, 2.31, 2.34)), "camper": ((-2.77, 0.0, -1.26), (3.53, 3.05, 2.95)), "cairn": ((-0.69, 0.0, -0.59), (0.72, 1.67, 0.62)),
       "cross": ((-0.83, 0.0, -1.15), (1.1, 5.1, 1.15)), "lookout": ((-3.0, -0.02, -2.22), (4.4, 6.3, 3.93)), "fishingboat_0": ((-3.12, -0.47, -1.35), (3.38, 3.14, 1.34)),
       "fishingboat_1": ((-2.94, -0.34, -1.12), (2.66, 1.03, 0.94)), "vent": ((-1.35, 0.0, -1.11), (1.31, 0.7, 1.24))}
OLD.update({"marker_%d" % k: ((-0.26, 0.0, -0.17), (0.26, 1.01, 0.17)) for k in range(1, 10)})


def twins(base):
    build, limit, foot_ = MODELS[base]
    out = [("", build, limit, foot_)]
    if base in MIDS:
        out.append(("_mid", MIDS[base][0], MIDS[base][1], foot_))
    if base in FARS:
        out.append(("_far", FARS[base][0], FARS[base][1], FAR_FOOT.get(base, foot_)))
    return out


def coplanar(tr, nr, area, tol=0.0012):
    """How many pairs of faces lie on one another looking the same way (they would flicker through each other)."""
    bad = 0
    c = tr.mean(1)
    lo, hi = tr.min(1), tr.max(1)
    for i in range(len(tr)):
        j = np.nonzero((nr[i + 1:] @ nr[i] > 0.9995))[0] + i + 1
        if not len(j):
            continue
        j = j[(np.abs((c[j] - c[i]) @ nr[i]) < tol) & (lo[j] < hi[i] + tol).all(1) & (hi[j] > lo[i] - tol).all(1)]
        a = int(np.argmax(np.abs(nr[i])))
        ax = [k for k in range(3) if k != a]
        for q in j:
            if overlap2(tr[i][:, ax], tr[q][:, ax]) > 0.02 * min(area[i], area[q]) + 1e-5:
                bad += 1
                if os.environ.get("VERBOSE"):
                    print("      flicker at", c[i].round(3), c[q].round(3), "facing", nr[i].round(2))
    return bad


def overlap2(a, b):
    """The area two triangles in the plane have in common."""
    def ccw(t):
        a_, b_ = t[1] - t[0], t[2] - t[0]
        return t if a_[0] * b_[1] - a_[1] * b_[0] > 0 else t[::-1]
    P = [tuple(p) for p in ccw(a.astype(float))]
    b = ccw(b.astype(float))
    for k in range(3):
        o, e = b[k], b[(k + 1) % 3] - b[k]
        out = []
        for p, q in zip(P, P[1:] + P[:1]):
            sp, sq = e[0] * (p[1] - o[1]) - e[1] * (p[0] - o[0]), e[0] * (q[1] - o[1]) - e[1] * (q[0] - o[0])
            if sp >= 0:
                out.append(p)
            if (sp > 0 > sq) or (sp < 0 < sq):
                t = sp / (sp - sq)
                out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
        P = out
        if len(P) < 3:
            return 0.0
    return 0.5 * abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(P, P[1:] + P[:1])))


def base_leafy(name):
    return name.startswith("cordyline")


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
            ok(np.isfinite(pos).all() and np.isfinite(nrm).all() and np.isfinite(uv).all(), "finite numbers")
            ok(tris <= lim, "triangles %d <= %d" % (tris, lim))
            ok(j["materials"][0]["name"] == "plant:" + ATLAS, "material name")
            bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
            ok(np.abs(bcf[:3] - mean).max() < 2e-3, "baseColorFactor")
            if foot_ is not None:
                ok(abs(pos[:, 1].min() + foot_) < 1e-4, "foot at y = %g (%g)" % (-foot_, pos[:, 1].min()))
            ok(uv.min() >= 0 and uv.max() <= 1, "uv range %g..%g" % (uv.min(), uv.max()))
            ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
            t = pos[idx.reshape(-1, 3)].astype(float)
            gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ln = np.linalg.norm(gn, axis=1)
            ok((ln > 1e-10).all(), "no degenerate triangles")
            if not base_leafy(name):  # (the leaves are lit as part of a round head, both faces alike)
                ok(((gn * nrm[idx.reshape(-1, 3)].sum(1)).sum(1) > 0).all(), "normals agree with winding")
            fl = coplanar(t, gn / np.maximum(ln, 1e-12)[:, None], ln / 2)
            ok(fl <= (1 if base_leafy(name) else 0), "%d pairs of faces lying on one another" % fl)  # (two forks leaving one joint)
            lo, hi = pos.min(0), pos.max(0)
            print("%-20s tris %4d  verts %5d  min %s  max %s" % (name, tris, len(pos), [round(float(v), 2) for v in lo], [round(float(v), 2) for v in hi]))
            if twin == "" and base in OLD:
                print("%-20s %s  min %s  max %s" % ("", "the old one:    ", list(OLD[base][0]), list(OLD[base][1])))
    for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
        p = os.path.join(TEX, ATLAS + suf)
        if not (os.path.exists(p) and Image.open(p).size == (S, S)):
            bad.append("texture " + suf)
    srgb = np.where(mean <= 0.0031308, mean * 12.92, 1.055 * mean ** (1 / 2.4) - 0.055) * 255
    print("atlas mean: linear %s, sRGB #%02x%02x%02x" % (mean.round(4).tolist(), *[int(round(v)) for v in srgb]))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


# --- views
def load(name, x=0.0, y=0.0, rot=0.0, z=0.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    for ob in [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]:
        ob.location = (x, y, z)
        ob.rotation_mode = "XYZ"
        ob.rotation_euler.z = rot
        for mt in ob.data.materials:
            bb.atlas_material(mt, ATLAS)
            mt.use_backface_culling = True
    bpy.context.view_layer.update()


GRASS, ROAD, WATER, DUST = (0.09, 0.10, 0.045), (0.10, 0.10, 0.10), (0.03, 0.06, 0.08), (0.30, 0.17, 0.10)


def view(path, items, target, az, dist, lens=35, poles=(), ground=GRASS, res=(800, 560), sun=(50, -30), eye=1.5):
    """Daylight, the camera at a rider's eye height `dist` from the target. items: (name, x, y, rot[, z]) in Blender's
    axes (the model's +Z is Blender's -Y, its height Blender's z)."""
    import bpy
    bp.reset_scene()
    for it in items:
        load(*it)
    for px, py in poles:
        ref_post(px, py)
    sc = bb.stage(res, ground, samples=16 if os.environ.get("QUICK") else 24, sun=sun)
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 2
    try:
        sc.cycles.use_adaptive_sampling = True
    except Exception:
        pass
    el = math.degrees(math.asin(max(-1.0, min(1.0, (eye - target[2]) / dist))))
    bb.camera(sc, target, az, el, dist, lens)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("rendered", path)


D = math.radians
VIEWS = {  # key -> (label, items, target, the camera's bearing, its distance, lens, poles, ground)
    "barrier": ("barrier x3 + barrier_end, from the road", [("barrier", -4.1, 0, 0), ("barrier", 0, 0, 0), ("barrier", 4.1, 0, 0), ("barrier_end", 6.15, 0, 0)], (0.8, 0, 0.45), -60, 2.6, 24, ((1.2, 0.6),), GRASS),
    "barrierlong": ("the same, along the road", [("barrier", -4.1, 0, 0), ("barrier", 0, 0, 0), ("barrier", 4.1, 0, 0), ("barrier_end", 6.15, 0, 0), ("barrier_end", -6.15, 0, math.pi)], (3.0, 0, 0.35), -160, 6.0, 28, ((1.2, 0.6),), GRASS),
    "barrier1": ("barrier_1 x2 + barrier_1_end (Utah)", [("barrier_1", -4.1, 0, 0), ("barrier_1", 0, 0, 0), ("barrier_1_end", 2.05, 0, 0)], (0.6, 0, 0.42), -55, 3.4, 24, ((0.4, 0.7),), DUST),
}
VIEWS.update({
    "markers": ("marker_1, 4, 9, 7", [("marker_1", -0.95, 0, 0.3), ("marker_4", -0.3, 0, 0.1), ("marker_9", 0.35, 0, -0.5), ("marker_7", 1.05, 0, -0.9)], (0, 0, 0.5), -90, 2.2, 28, (), GRASS),
    "stall0": ("stall_0", [("stall_0", 0, 0, 0.35)], (0, 0, 1.15), -90, 3.6, 24, ((2.1, -0.3),), ROAD),
    "stall0b": ("stall_0, close", [("stall_0", 0, 0, 0.15)], (0.3, -0.5, 0.95), -80, 1.7, 28, (), ROAD),
    "stall1": ("stall_1", [("stall_1", 0, 0, -0.35)], (0, 0, 1.15), -90, 3.6, 24, ((-2.1, -0.3),), ROAD),
    "stall1b": ("stall_1, close", [("stall_1", 0, 0, -0.1)], (0.1, -0.5, 0.95), -95, 1.7, 28, (), ROAD),
})
VIEWS.update({
    "colsign": ("colsign", [("colsign", 0, 0, 0.35)], (0, 0, 1.1), -90, 3.0, 26, ((1.15, -0.2),), GRASS),
    "ussigns": ("delineator, milemarker, sign_fall (front), milemarker, sign_fall (back)", [("delineator", -1.75, 0, 0.2), ("milemarker", -1.05, 0, 0.1), ("sign_fall", -0.2, 0, -0.1), ("milemarker", 0.75, 0, math.pi + 0.4), ("sign_fall", 1.6, 0, math.pi + 0.4)], (0, 0, 1.2), -90, 3.0, 22, (), DUST),
    "cattle": ("cattleguard, on the asphalt", [("cattleguard", 0, 0, 0, 0.03)], (0.6, 0, 0.2), -70, 4.5, 24, ((3.9, -0.9),), ROAD),
    "fence": ("fencepost x3", [("fencepost", -4, 0, 0), ("fencepost", 0, 0, 0), ("fencepost", 4, 0, 0)], (0.5, 0, 0.75), -65, 2.6, 26, ((1.0, 0.8),), DUST),
})
VIEWS.update({
    "fountain": ("fountain", [("fountain", 0, 0, 0.3)], (0, 0, 1.3), -90, 5.0, 26, ((2.5, -1.3),), ROAD),
    "well": ("well", [("well", 0, 0, -0.45)], (0.3, -0.5, 0.85), -90, 3.6, 24, ((1.9, 0.2),), (0.30, 0.27, 0.17)),
    "cairn": ("cairn", [("cairn", 0, 0, 0.4)], (0, 0, 0.7), -90, 2.6, 28, ((0.95, -0.2),), GRASS),
    "cross": ("cross", [("cross", 0, 0, 1.2)], (0, 0, 2.5), -90, 5.0, 24, ((1.3, -0.4),), GRASS),
    "vent": ("vent", [("vent", 0, 0, 0.4)], (0, 0, 0.25), -90, 2.8, 26, (), (0.20, 0.18, 0.16)),
})
VIEWS.update({
    "camper": ("camper", [("camper", 0, 0, 0.5)], (0, -0.6, 1.25), -90, 6.5, 24, ((-0.2, -3.6),), GRASS),
    "camperf": ("camper, its front", [("camper", 0, 0, -1.1)], (0.4, 0, 1.15), -90, 5.4, 26, (), GRASS),
    "camperb": ("camper, from behind", [("camper", 0, 0, 2.3)], (0, 0, 1.25), -90, 6.0, 24, (), GRASS),
})
VIEWS.update({
    "lookout": ("lookout", [("lookout", 0, 0, 0.6)], (0, -0.4, 1.3), -90, 7.0, 24, ((-2.2, -3.4),), GRASS),
    "lookoutb": ("lookout, from its deck", [("lookout", 0, 0, 0.0)], (0.6, 1.4, 2.0), -100, 3.2, 24, (), GRASS),
    "boat0": ("fishingboat_0", [("fishingboat_0", 0, 0, 0.45)], (0, 0, 0.9), -90, 5.5, 26, (), WATER),
    "boat0b": ("fishingboat_0, over the stern", [("fishingboat_0", 0, 0, 2.4)], (0, 0, 0.8), -90, 5.5, 26, (), WATER),
    "boat1": ("fishingboat_1", [("fishingboat_1", 0, 0, 0.45)], (0, 0, 0.4), -90, 4.5, 26, (), WATER),
    "boat1b": ("fishingboat_1, over the stern", [("fishingboat_1", 0, 0, 2.5)], (0, 0, 0.4), -90, 4.2, 26, (), WATER),
})
VIEWS.update({
    "cordyline": ("cordyline_0, cordyline_1", [("cordyline_0", -1.5, 0, 0.4), ("cordyline_1", 2.2, 0.6, 0.9)], (0.2, 0, 2.6), -90, 8.5, 26, ((-0.2, -0.6),), GRASS),
    "cordylinelods": ("cordyline_0, its _mid and _far", [("cordyline_0", -3.4, 0, 0.4), ("cordyline_0_mid", 0, 0, 0.4), ("cordyline_0_far", 3.4, 0, 0.4)], (0, 0, 2.6), -90, 11, 28, (), GRASS),
})
VIEWS.update({  # the twins, from where they are first seen
    "mids": ("the _mid twins", [("stall_0_mid", -10, 0, 0.35), ("stall_1_mid", -5.5, 0, 0.2), ("fountain_mid", 0, 0, 0.3), ("well_mid", 4.6, 0, -0.45), ("lookout_mid", -8, 8, 0.4), ("camper_mid", 1.5, 8, 0.4), ("fishingboat_0_mid", 9.5, 7, 0.5), ("fishingboat_1_mid", 9, 1, 0.5)], (0, 3, 1.0), -90, 17, 30, (), ROAD),
    "fars": ("the _far twins", [("stall_0_far", -10, 0, 0.35), ("stall_1_far", -5.5, 0, 0.2), ("fountain_far", 0, 0, 0.3), ("well_far", 4.6, 0, -0.45), ("lookout_far", -8, 8, 0.4), ("camper_far", 1.5, 8, 0.4), ("fishingboat_0_far", 9.5, 7, 0.5), ("fishingboat_1_far", 9, 1, 0.5)], (0, 3, 1.0), -90, 17, 30, (), ROAD),
    "fars2": ("the _far twins of the small ones", [("barrier_far", -4.1, 3, 0), ("barrier_far", 0, 3, 0), ("barrier_end_far", 2.05, 3, 0), ("marker_4_far", -3.4, 0, 0.2), ("colsign_far", -2.2, 0, 0.2), ("delineator_far", -1.1, 0, 0.1), ("milemarker_far", -0.6, 0, 0.1), ("sign_fall_far", 0.1, 0, 0.1), ("cairn_far", 1.6, 0, 0), ("vent_far", 3.6, 0, 0), ("cross_far", 5.0, 2.5, 0.2), ("fencepost_far", 4.5, 4, 0), ("cattleguard_far", -6, 6, 0.0)], (0.3, 1, 1.0), -90, 8, 24, (), GRASS),
})


def lineup(out, only=None):
    os.makedirs("/tmp/prev-roadside", exist_ok=True)
    tiles_ = []
    for key, (label, items, target, az, dist, lens, poles, ground) in VIEWS.items():
        p = "/tmp/prev-roadside/%s.png" % key
        if only is None or key in only:
            view(p, items, target, az, dist, lens=lens, poles=poles, ground=ground)
        if os.path.exists(p):
            im = Image.open(p).convert("RGB")
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, im.width, 28], fill=(20, 22, 20))
            d.text((10, 14), "%s, %g m away" % (label, dist) + ("   (pole: 1.75 m)" if poles else ""), fill=(240, 240, 230), font=font(18), anchor="lm")
            tiles_.append(im)
    if not tiles_ or not out:
        return
    w, h = tiles_[0].size
    cols = 4
    sheet_ = Image.new("RGB", (cols * w, ((len(tiles_) + cols - 1) // cols) * h), (20, 22, 20))
    for i, im in enumerate(tiles_):
        sheet_.paste(im, ((i % cols) * w, (i // cols) * h))
    sheet_.save(out, quality=86)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "check", "lineup")] or ["textures", "models", "check"]
    names = [a for a in args if a in MODELS] or list(MODELS)
    only = [a for a in args if a in VIEWS] or (["none"] if "sheet" in args else None)
    out = next((a for a in args if a.endswith(".jpg")), None if only and "sheet" not in args else "/tmp/prev-roadside/roadside-lineup.jpg")
    os.makedirs(TEX, exist_ok=True)
    if "textures" in steps:
        atl = atlas()
        atl.pack()
        atl.write()
    if "models" in steps:
        regs = atlas(False).pack()
        for name in names:
            for twin, fn, lim, foot_ in twins(name):
                m = fn(regs)
                if foot_ is not None:  # (what leans or runs down into the ground is cut off level)
                    m.verts = [(x, max(y, -foot_), z) for x, y, z in m.verts]
                lo = min(v[1] for v in m.verts)
                assert foot_ is None or abs(lo + foot_) < 1e-6, "%s%s: lowest point %g" % (name, twin, lo)
                if len(m.tris) > lim:
                    print("OVER BUDGET: %s%s: %d triangles of %d" % (name, twin, len(m.tris), lim))
                bp.export_model(name + twin, ATLAS, m)
    if "check" in steps and not check(names):
        sys.exit(1)
    if "lineup" in steps:
        lineup(out, only)


if __name__ == "__main__":
    main()
