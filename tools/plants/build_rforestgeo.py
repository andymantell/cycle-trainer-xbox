# build_rforestgeo.py - the small things of a Costa Rican lowland / premontane rainforest's floor (steep green
# country under a canopy that lets a hundredth of the light down; a red-brown clay trail through it) as real
# geometry, for where the rider is close enough (1 to 10 m, at a cyclist's eye height) to see a picture on a card
# for what it is. After photographs of each (iNaturalist, Costa Rica):
#   tropleafgeo_0/1     tropical leaf litter: a patch about 1.2 m across of large fallen leaves (10 - 30 cm, entire,
#                       drip-tipped) in tan, russet, ochre, a few dark brown and decaying, some eaten to their
#                       veins; nowhere 3 cm thick. _1 with a fallen palm frond's end and twigs on it. It lies flat:
#                       the game tilts it to the slope.
#   hotlipsgeo_0        hot lips (Palicourea elata): a shrub, 1.1 m, of glossy green leaves in opposite pairs,
#                       their veins pale; at the ends of a few stems a pair of bright red lip-shaped bracts.
#   calatheageo_0       Goeppertia (Calathea): a clump, 0.9 m, of large paddle leaves on long stalks, some marked
#                       with dark ovals either side of the midrib; two cone-like heads, one red, one yellow.
#   dieffengeo_0        Dieffenbachia: thick ringed canes, each ending in big oval leaves splashed cream; 0.7 m.
#   anthuriumgeo_0      a terrestrial Anthurium: a rosette, 0.7 m, of long heart-shaped leaves hanging from long
#                       stalks; one red spadix.
#   selaginellageo_0    Selaginella, spikemoss: a low patch 45 cm across of lacy fronds, fresh green, in layers.
#   monsterageo_0       a juvenile Monstera / Philodendron: a creeping stem over the floor and up a short rotten
#                       stump; small heart leaves below, bigger split and holed ones up the stump (15 - 40 cm).
#   cyclanthusgeo_0     Cyclanthus bipartitus: a clump, 1.3 m, of long-stalked pleated leaves, each split deep
#                       into two narrow lobes.
#   pipergeo_0          Piper auritum: a soft-wooded jointed shrub, 1.4 m, of big heart-shaped velvety leaves held
#                       out flat, pale green; a few thin white flower spikes.
#   marasmiusgeo_0      Marasmius / Mycena: six small mushrooms (wiry stems 3 - 8 cm; bell caps, orange-red and
#                       pale) on a bit of rotting wood, 15 cm.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump:
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles; 3000 at most)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "rforestgeo". Skins the geometry is wrapped in (stalks, canes, a spadix, cones, caps, the stump, the
# wood), and cut-out cells where the detail is finer than triangles can afford: every leaf's outline (hearts, a
# split Monstera leaf, the Cyclanthus's two lobes), a spikemoss frond, the litter looked down on (and its edge,
# thinning to single leaves and then nothing), a palm frond's end; and, for the lower levels, the lips whole.
# Under the canopy everything is in deep shade already: no albedo here is near black, and the greens are mid-toned.
# What lies on the ground is cut out, not a mat: the ground shows between its leaves, most at its rim, where the
# leaves are the oldest and brownest (the ground's own colour).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_rforestgeo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_rforestgeo.py textures     # only the atlas
#     python3 -I tools/plants/build_rforestgeo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_rforestgeo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_rforestgeo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_rforestgeo.py lineup       # only the line-up
#     python3 -I tools/plants/build_rforestgeo.py models previews pipergeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{tropleafgeo_0/1,hotlipsgeo_0,calatheageo_0,dieffengeo_0,anthuriumgeo_0,selaginellageo_0,
#                         monsterageo_0,cyclanthusgeo_0,pipergeo_0,marasmiusgeo_0}{,_mid,_far}.glb
#     game/assets/plants/textures/rforestgeo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, rforestgeo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_sakurageo.py (whose litter this one's follows) and build_medgeo.py (whose mat it is):
# Y up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material
# "plant:rforestgeo", no images embedded, baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX
# normal maps, UVs inside [0,1] and kept inside their cells. Smooth normals. The litter touches y = 0 all round its
# footprint. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
import build_meadowgeo as md  # noqa: E402  (quad(), every(), side_on())
from build_plants import Canvas, MeshBuilder, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import PAD, _d, blade, blit, cell_canvas, cubic, cuv, dirh, disc, fill, gauss, gtube, mid_of, perp, piece, ramp, spindle, strip, surf  # noqa: E402
from build_woodfloor2 import mx, px, streaks  # noqa: E402
from build_alpinegeo import dot, flat, nz  # noqa: E402
from build_moorgeo import arch, stem_skin  # noqa: E402
from build_meadowgeo import every  # noqa: E402
from build_canyongeo import Crust, knobs  # noqa: E402
from build_medgeo import along, mat  # noqa: E402
from build_sakurageo import cut, uvgrid  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "rforestgeo"
LINEUP_COPY = "/mnt/project-files/rforestgeo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LODS = ("", "_mid", "_far")
NEAR = {"tropleafgeo": (1000, 3000), "hotlipsgeo": (1000, 3000), "calatheageo": (800, 3000), "dieffengeo": (800, 3000), "anthuriumgeo": (600, 3000), "selaginellageo": (500, 3000),
        "monsterageo": (600, 3000), "cyclanthusgeo": (600, 3000), "pipergeo": (1000, 3000), "marasmiusgeo": (300, 3000)}
FLAT = ("tropleafgeo",)  # (these lie on the ground: their lowest points are at y = 0 all across them)
THIN = {"tropleafgeo": 0.03}  # (and these no thicker than this)
MOUND = ()  # (none a mound under its middle)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Stalks and skins (opaque; a cell's bottom is the part's base): the hot lips' woody stem, the leaf stalks of
# Calathea, Anthurium, Monstera (and its creeping stem), Cyclanthus; Piper's jointed stem; a mushroom's wiry stem;
# a twig; Dieffenbachia's ringed cane; the Anthurium's spadix; Piper's flower spike.
HL_STEM = (0, 0, 32, 160)
CA_STEM = (32, 0, 64, 160)
AN_STEM = (64, 0, 96, 160)
MO_STEM = (96, 0, 128, 160)
CY_STEM = (128, 0, 160, 160)
PI_STEM = (160, 0, 192, 160)
MA_STEM = (192, 0, 224, 160)
TW_SKIN = (224, 0, 256, 160)
DF_CANE = (256, 0, 320, 160)
AN_SPADIX = (320, 0, 352, 160)
PI_SPIKE = (352, 0, 384, 160)
# The Calathea's heads (opaque: bracts over bracts), red and yellow. One of the hot lips' two bracts (cut out; its
# foot at the bottom), and the pair from the side (the lower levels'). A mushroom's cap looked down on (opaque:
# its middle the cell's), orange-red and pale; its gills looked up at. The rotting wood; the stump's top; its side.
CA_CONE = [(384, 0, 448, 80), (384, 80, 448, 160)]
HL_LIP = (448, 0, 512, 80)
HL_FLOWER = (448, 80, 512, 160)
MA_CAP = [(512, 0, 576, 64), (576, 0, 640, 64)]
MA_GILL = (640, 0, 704, 64)
MA_WOOD = (512, 64, 640, 160)
MO_TOP = (640, 64, 704, 128)
MO_STUMP = (704, 0, 832, 160)
# A spikemoss frond looked down on (cut out; its foot at the bottom).
SE_FROND = [(832, 0, 928, 160), (928, 0, 1024, 160)]
# Leaves (cut out; the stalk's end at the bottom, or, of a heart, where its lobes part): the hot lips'; the
# Calathea's, plain and marked; the Dieffenbachia's, splashed and speckled; the Anthurium's; the Cyclanthus's.
HL_LEAF = [(0, 160, 80, 384), (80, 160, 160, 384)]
CA_LEAF = [(160, 160, 288, 416), (288, 160, 416, 416)]
DF_LEAF = [(416, 160, 528, 384), (528, 160, 640, 384)]
AN_LEAF = (640, 160, 800, 416)
CY_LEAF = (800, 160, 944, 416)
# Piper's, two; the Monstera's, a small heart and a big split one. Fallen leaves, six (tan, russet, ochre, dark
# and decaying, eaten to the veins, red-brown). A fallen palm frond's end.
PI_LEAF = [(0, 416, 176, 640), (176, 416, 352, 640)]
MO_LEAF = [(352, 416, 480, 576), (480, 416, 672, 640)]
LT_LEAF = [(672 + 56 * i, 416 + 112 * j, 728 + 56 * i, 528 + 112 * j) for j in range(2) for i in range(3)]
LT_PALM = (840, 416, 936, 640)
# The litter looked down on (cut out, mirrored: it tiles), and its edge (the patch at the bottom, single leaves
# and then nothing at the top).
LT_TOP = [(0, 640, 224, 864), (224, 640, 448, 864)]
LT_FRINGE = [(448, 640, 672, 864), (672, 640, 896, 864)]
AN_S, PI_S, MO_S = 0.2, 0.2, 0.2  # (how far up a heart's cell its stalk joins it: its lobes hang below that)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def ovate(a=0.85, b=0.6, tip=0.1, W=0.47):
    """An entire leaf's outline in its cell: its half-width (of the cell's) up it, broadest at 0.5 ** (1 / a) of
    the way; a drip tip the last `tip` of it; a stub of stalk at its foot."""
    def fn(u, v):
        t = np.clip(v, 0, 1)
        body = np.clip(np.sin(math.pi * np.clip(t / (1 - tip), 0, 1) ** a), 0, 1) ** b
        drip = 0.1 * smoothstep(1.0, 1 - tip, t) ** 0.6 * (t > 1 - tip * 1.8)
        wd = W * np.maximum(np.maximum(body, drip), 0.07 * (t < 0.05))
        return (np.abs(u - 0.5) < wd).astype(np.float32), wd
    return fn


def heart(s, a=0.62, b=0.6, W=0.47, sinus=0.13, tip=0.07, split=None):
    """A heart: broadest low down, two round lobes below where the stalk joins it (`s` up the cell), the notch
    between them; a drip tip. `split` = (side veins, their slope): slots in from its edge between the veins, and
    holes beside the midrib (a Monstera's)."""
    def fn(u, v):
        t, x = np.clip(v, 0, 1), np.abs(u - 0.5)
        drip = 0.09 * smoothstep(1.0, 1 - tip, t) ** 0.6 * (t > 1 - tip * 1.8)
        wd = W * np.maximum(np.clip(np.sin(math.pi * np.clip(t / (1 - tip), 0, 1) ** a), 0, 1) ** b, drip)
        ok = (x < wd) & ~((v < s) & (x < sinus * np.clip(1 - v / s, 0, 1) ** 0.8))
        if split is not None:
            xr = x / np.maximum(wd, 0.02)
            gap = np.abs(((v - s) * split[0] - xr * split[1]) % 1.0 - 0.5)  # (0.5 on a vein, 0 half way between two)
            gap = 0.5 - gap
            ok &= ~((gap < 0.13 + 0.06 * xr) & (xr > 0.46) & (v > s + 0.04) & (v < 0.86))
            ok &= ~((gap < 0.11) & (xr > 0.16) & (xr < 0.3) & (v > s + 0.1) & (v < 0.75))
        return ok.astype(np.float32), wd
    return fn


def paint_leaf(cv, rng, rect, outline, lo, hi, vein, nside=8, slope=0.5, radial=None, s=0.0, rough=0.4, pattern=None, pf=5.0, holes=None, strength=0.8, edge=None):
    """A leaf in its cell: its outline; `lo` to `hi` over it; a midrib and `nside` side veins running forward to
    its edge (`slope`), the blade quilted between them; of a heart, veins out of the stalk's end too (`radial`:
    their angles from the midrib). `pattern(c, u, v, xr, ph, n1, n3)` marks it; `holes` (a level of the fine noise)
    eats it; `edge` colours its margin."""
    n1, n2, n3, n4 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.2, 8.0), nz(rng, rect, 1.6, pf), nz(rng, rect, 1.0, 14.0)
    asp = (rect[2] - rect[0]) / (rect[3] - rect[1])

    def leaf(u, v):
        x = u - 0.5
        a, wd = outline(u, v)
        xr = np.abs(x) / np.maximum(wd, 0.02)
        ph = (v - s) * nside - xr * slope
        side = gauss((ph % 1.0) - 0.5, 0.05 + 0.04 * xr) * (v > s + 0.02) * smoothstep(1.05, 0.85, xr)
        vn = np.maximum(gauss(x, 0.012 + 0.014 * (1 - v)) * (v > s * 0.9), 0.65 * side)
        if radial is not None:
            dx, dy = x * asp, v - s
            rho, th = np.hypot(dx, dy), np.arctan2(np.abs(dx), dy)
            vn = np.maximum(vn, sum(gauss((th - t) * rho, 0.006 + 0.008 * (1 - np.clip(rho * 2, 0, 1))) for t in radial) * smoothstep(1.0, 0.8, xr))
        vn = np.clip(vn, 0, 1)
        c = mx(lo, hi, 0.5 + 0.3 * n1 + 0.15 * n2)
        if pattern is not None:
            c = pattern(c, u, v, xr, ph, n1, n3)
        if edge is not None:
            c = mx(c, edge[0], edge[1] * smoothstep(0.8, 1.0, xr + 0.08 * n2))
        c = mx(c, vein, strength * vn)
        if holes is not None:
            a = a * (n4 + 0.4 * n3 < holes)
        return c, 0.5 * (1 - xr * xr) + 0.35 * np.sin(ph * 2 * math.pi) * (1 - xr) * (v > s) - 0.9 * vn, rough, a
    fill(cv, rect, leaf)


def ringed(cv, rng, rect, lo, hi, ring, n, rough=0.5, dark=None):
    """A jointed stem's skin: `n` joints up it, at each a pale ring (a leaf's scar) and, over it, a darker line."""
    n1 = streaks(rng, *px(rect), 8)

    def skin(u, v):
        j = (v * n) % 1.0
        c = mx(lo, hi, 0.5 + 0.35 * n1 + 0.2 * (v - 0.5))
        c = mx(c, ring, smoothstep(0.84, 0.88, j) * (j < 0.95))
        if dark is not None:
            c = mx(c, dark, smoothstep(0.93, 0.96, j))
        return c, 0.6 * n1 + 1.2 * smoothstep(0.84, 0.9, j), rough
    fill(cv, rect, skin)


LT_COLS = (rgb(198, 164, 110), rgb(166, 98, 56), rgb(194, 146, 68), rgb(108, 80, 56), rgb(178, 160, 128), rgb(140, 82, 52))  # tan, russet, ochre, dark, grey-tan, red-brown
LT_GROUND = rgb(112, 86, 60)  # (the oldest of it: the colour of the ground it becomes)


def lt_col(rng, old=0.0):
    """A fallen leaf's colour; the older (0..1), the browner and nearer the ground's."""
    c = LT_COLS[int(rng.choice(6, p=(0.26, 0.22, 0.18, 0.12, 0.1, 0.12)))] * rng.uniform(0.9, 1.06)
    return _mix(c, LT_GROUND * rng.uniform(0.95, 1.12), min(1.0, old + 0.25 * rng.random()))


def lt_stamp(sub, rng, p, ang, L, c):
    """A fallen leaf painted small: entire, its midrib running out into a drip tip, a few side veins."""
    p, d = np.asarray(p, float), _d(ang)
    sub.leaf(p, ang, L, L * rng.uniform(0.36, 0.5), c, hamp=1.0, rough=0.75, shade=0.12, rib=0.0)
    for k in range(5):
        b = p + d * L * (0.16 + 0.15 * k)
        for sg in (-1, 1):
            sub.capsule(b, b + _d(ang + sg * 0.85) * L * 0.17 * math.sin(math.pi * (0.2 + 0.15 * k)), 0.45, 0.3, c * 0.86, c * 0.9, hamp=1.2, rough=0.75, shade=0.0)
    sub.capsule(p - d * L * 0.07, p + d * L * 1.05, max(0.7, L * 0.014), 0.45, c * 0.78, c * 0.9, hamp=1.4, rough=0.7, shade=0.0)


def paint_litter(cv, rng):
    for i, rect in enumerate(LT_LEAF):  # single leaves: each its own shape a little; the fourth rotting, the fifth eaten to its veins
        c = LT_COLS[i]
        paint_leaf(cv, rng, rect, ovate(a=rng.uniform(0.75, 1.0), b=rng.uniform(0.55, 0.7), tip=0.12, W=rng.uniform(0.4, 0.47)), c * 0.9, c * 1.08, c * (0.74 if i != 4 else 1.15),
                   nside=rng.integers(7, 11), slope=0.6, rough=0.75, holes={3: 0.9, 4: 0.15}.get(i, 1.9), strength=1.0 if i == 4 else 0.7,
                   pattern=lambda c0, u, v, xr, ph, n1, n3, i=i: mx(c0, LT_GROUND * (0.85 if i == 3 else 1.0), (0.5 if i in (3, 5) else 0.3) * smoothstep(0.2, 1.2, n3 + n1)),
                   edge=(LT_GROUND, 0.5))
    sub = cell_canvas(LT_PALM)  # a palm frond's end, dried: its rib, leaflets either side running forward, some gone
    w, h = LT_PALM[2] - LT_PALM[0], LT_PALM[3] - LT_PALM[1]
    p, ln = np.array([w / 2, h - PAD]), h - 2 * PAD - 30
    for k in range(19):
        f = (k + 0.5) / 19
        for sg in (-1, 1):
            if rng.random() < 0.14:
                continue
            c = _mix(rgb(176, 148, 100), rgb(142, 104, 66), rng.random()) * rng.uniform(0.92, 1.06)
            L = 44 * float(np.interp(f, [0.0, 0.3, 0.8, 1.0], [0.85, 1.0, 0.8, 0.55])) * rng.uniform(0.75, 1.0)
            sub.leaf(p - np.array([0.0, ln * f]), sg * rng.uniform(0.55, 0.8) * (1 - 0.3 * f), L, 6.5, c, hamp=1.3, rough=0.75, shade=0.2, rib=0.25)
    sub.capsule(p, p - np.array([0.0, ln + 6]), 2.6, 1.0, rgb(128, 96, 62), rgb(160, 126, 82), hamp=2.0, rough=0.7)
    blit(cv, sub, LT_PALM)
    for i, (top, edge) in enumerate(zip(LT_TOP, LT_FRINGE)):  # leaves on leaves, the lower the older; under them what is left of older ones, with holes
        for kind, rect in enumerate((top, edge)):
            sub = cell_canvas(rect)
            w = rect[2] - rect[0]
            hole, n2 = nz(rng, rect, 2.0, 3.0), nz(rng, rect, 1.0, 12.0)
            flat(sub, LT_GROUND * 1.05, 0.9, n2, 0.14)
            u, v = uvgrid(sub)
            a = smoothstep(-0.7, -0.3, hole + 0.35 * n2)
            if kind == 1:  # (the edge: less and less of it up the cell)
                a = a * smoothstep(-0.12, 0.12, 0.3 * hole + 0.2 * n2 - (v - 0.22) / 0.2)
            cut(sub, a)
            n, k = 64 + 8 * i, 0
            for _ in range(n * 30):
                if k >= n:
                    break
                L, ang = rng.uniform(34, 104) * (1 - 0.4 * k / n), rng.uniform(0, 6.28)
                p = rng.uniform(5, w - 5, 2)
                q = p + _d(ang) * L * 1.06
                if not (5 < q[0] < w - 5 and 5 < q[1] < w - 5):  # (whole leaves only: the cell is mirrored at its sides)
                    continue
                k += 1
                up = 1 - (p[1] + q[1]) / (2 * w)  # (how far up the cell)
                if kind == 1 and rng.random() > max(0.0, 1 - up / 0.88) ** 1.5:
                    continue
                dk = 0.94 + 0.16 * k / n
                lt_stamp(sub, rng, p, ang, L, lt_col(rng, (0.45 - 0.45 * k / n) + (0.5 * up if kind == 1 else 0.0)) * dk)
            blit(cv, sub, rect)
    stem_skin(cv, rng, TW_SKIN, [(0.0, rgb(112, 86, 62)), (0.5, rgb(134, 108, 80)), (1.0, rgb(122, 100, 78))], k=8, amp=0.14, rough=0.85)


def paint_hotlips(cv, rng):
    stem_skin(cv, rng, HL_STEM, [(0.0, rgb(124, 100, 74)), (0.5, rgb(110, 122, 76)), (1.0, rgb(98, 136, 72))], k=10, amp=0.1, rough=0.6)
    for i, rect in enumerate(HL_LEAF):  # glossy, the veins pale and strong, curving forward
        paint_leaf(cv, rng, rect, ovate(a=1.0, b=0.62, tip=0.1, W=0.46), rgb(50, 100, 52) * (1 + 0.1 * i), rgb(82, 138, 64) * (1 + 0.1 * i), rgb(182, 204, 122), nside=9 + i, slope=1.3, rough=0.3)
    paint_leaf(cv, rng, HL_LIP, ovate(a=1.15, b=0.5, tip=0.1, W=0.47), rgb(206, 30, 36), rgb(238, 66, 52), rgb(180, 24, 36), nside=5, slope=1.0, rough=0.3, strength=0.5)
    sub = cell_canvas(HL_FLOWER)  # the pair from the side: two red lips apart, the small flowers between them
    p = np.array([32.0, 72.0])
    sub.capsule(p + np.array([0.0, 6.0]), p, 2.2, 2.0, rgb(104, 132, 74), rgb(150, 60, 50), hamp=1.5, rough=0.5)
    for k in range(7):
        dot(sub, p + np.array([(k - 3) * 2.6, -13.0 - 5.0 * (k % 2)]), 2.6, _mix(rgb(236, 224, 150), rgb(250, 246, 210), rng.random()), hamp=1.5, rough=0.5)
    for sg in (-1, 1):
        sub.leaf(p, sg * 0.82, 46.0, 34.0, _mix(rgb(212, 34, 38), rgb(236, 62, 50), rng.random()), hamp=1.5, rough=0.3, shade=0.15, rib=0.1)
    blit(cv, sub, HL_FLOWER)


def paint_calathea(cv, rng):
    stem_skin(cv, rng, CA_STEM, [(0.0, rgb(122, 112, 78)), (0.3, rgb(86, 130, 64)), (1.0, rgb(108, 154, 76))], k=12, amp=0.08, rough=0.5)
    paint_leaf(cv, rng, CA_LEAF[0], ovate(a=1.05, b=0.5, tip=0.07, W=0.47), rgb(62, 118, 56), rgb(98, 154, 70), rgb(140, 186, 104), nside=24, slope=1.6, rough=0.4, strength=0.5)

    def marks(c, u, v, xr, ph, n1, n3):  # dark ovals either side of the midrib, in turn; a dark margin
        k = np.abs((ph * 0.25 + 0.25 * np.sign(u - 0.5)) % 1.0 - 0.5)
        return mx(c, rgb(46, 94, 54), np.maximum(smoothstep(0.2, 0.1, k) * smoothstep(0.1, 0.18, xr) * smoothstep(0.74, 0.6, xr), 0.8 * smoothstep(0.84, 0.95, xr)))
    paint_leaf(cv, rng, CA_LEAF[1], ovate(a=1.05, b=0.5, tip=0.07, W=0.47), rgb(112, 160, 82), rgb(150, 192, 102), rgb(176, 208, 128), nside=24, slope=1.6, rough=0.4, strength=0.4, pattern=marks)
    for i, rect in enumerate(CA_CONE):  # bracts over bracts, each set half a bract round from the last; their edges paler
        lo, hi, rim = ((rgb(190, 34, 48), rgb(232, 70, 62), rgb(246, 150, 96)), (rgb(226, 190, 64), rgb(246, 226, 110), rgb(252, 244, 176)))[i]
        n1 = nz(rng, rect, 2.0, 2.0)

        def cone(u, v, lo=lo, hi=hi, rim=rim, n1=n1):
            row = np.floor(v * 6)
            j, x = (v * 6) % 1.0, np.abs(((u * 5 + 0.5 * row) % 1.0) - 0.5) * 2
            sc = j + 0.45 * (1 - x * x)  # (a bract's rounded end)
            c = mx(mx(lo, hi, 0.4 + 0.3 * n1 + 0.4 * sc), rim, smoothstep(1.05, 1.3, sc))
            return c, 1.5 * sc, 0.45
        fill(cv, rect, cone)


def paint_dieffen(cv, rng):
    ringed(cv, rng, DF_CANE, rgb(64, 118, 58), rgb(98, 148, 72), rgb(176, 178, 126), 9, rough=0.45, dark=rgb(84, 92, 58))
    cream = rgb(234, 236, 190)
    for i, rect in enumerate(DF_LEAF):  # cream splashed from the midrib out between the veins (or speckled); the margin green
        def splash(c, u, v, xr, ph, n1, n3, i=i):
            t = n3 + 0.5 * n1 + (1.1 * (0.5 - xr) if i == 0 else 0.0)
            return mx(c, cream * (1 + 0.04 * n1)[..., None], smoothstep((-0.15, 0.75)[i], (0.2, 1.0)[i], t) * smoothstep(0.96, 0.78, xr))
        paint_leaf(cv, rng, rect, ovate(a=0.9, b=0.52, tip=0.09, W=0.47), rgb(52, 112, 56), rgb(84, 142, 66), rgb(196, 214, 150), nside=11, slope=1.1, rough=0.4, pattern=splash, pf=(4.0, 11.0)[i], strength=0.6)


def paint_anthurium(cv, rng):
    stem_skin(cv, rng, AN_STEM, [(0.0, rgb(118, 108, 78)), (0.3, rgb(92, 134, 68)), (1.0, rgb(116, 158, 82))], k=12, amp=0.08, rough=0.5)
    paint_leaf(cv, rng, AN_LEAF, heart(AN_S, a=0.6, b=0.6, sinus=0.15), rgb(68, 126, 56), rgb(108, 162, 74), rgb(166, 200, 122), nside=7, slope=1.2, radial=(0.0, 0.55, 1.2, 2.0, 2.7), s=AN_S, rough=0.35)
    hf = knobs(rng, *(int(x) for x in px(AN_SPADIX)), 4 * SS)
    fill(cv, AN_SPADIX, lambda u, v: (ramp(hf + 0.3 * (v - 0.5), [(0.0, rgb(176, 30, 34)), (0.5, rgb(214, 46, 40)), (1.0, rgb(240, 96, 64))]), 1.5 * hf, 0.45))  # red, close-set small flowers


def se_green(rng, f=0.0):
    return _mix(_mix(rgb(78, 142, 66), rgb(118, 178, 84), rng.random()), rgb(168, 208, 116), 0.6 * f)


def se_frond(sub, rng, p, ang, ln, depth, tone=1.0):
    """A spikemoss frond looked down on: its stem, side branches either side in turn (shorter to its end), theirs
    again; every stem flat and scaly (a row of small overlapping leaves each side of it), paler at its end."""
    p = np.asarray(p, float)
    n = max(3, int(ln / (5.5 if depth else 3.0)))
    if depth:
        for i in range(n):
            f = (i + 0.8) / (n + 0.6)
            sg = 1 if i % 2 else -1
            L = ln * (0.55 if depth == 2 else 0.5) * float(np.interp(f, [0.0, 0.2, 0.55, 1.0], [0.55, 1.0, 0.85, 0.2])) * rng.uniform(0.85, 1.0)
            se_frond(sub, rng, p + _d(ang) * ln * f, ang + sg * rng.uniform(0.7, 0.92), L, depth - 1, tone)
    for i in range(n):
        f0, f1 = i / n, (i + 1) / n
        sub.capsule(p + _d(ang) * ln * f0, p + _d(ang) * ln * f1, 2.0 - 0.6 * f0, 1.3 - 0.4 * f0, se_green(rng, f0) * tone * 0.92, se_green(rng, f1) * tone, hamp=1.2, rough=0.6, shade=0.12)


def paint_selaginella(cv, rng):
    for i, rect in enumerate(SE_FROND):
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        se_frond(sub, rng, (w / 2 + (4 if i else -3), h - PAD), (0.04, -0.05)[i], h - 2 * PAD - 6, 2, (1.0, 0.94)[i])
        blit(cv, sub, rect)


def paint_monstera(cv, rng):
    ringed(cv, rng, MO_STEM, rgb(96, 122, 70), rgb(124, 146, 84), rgb(168, 160, 116), 7, rough=0.55)
    paint_leaf(cv, rng, MO_LEAF[0], heart(MO_S, a=0.6, b=0.62, sinus=0.14), rgb(64, 122, 58), rgb(100, 156, 72), rgb(156, 194, 116), nside=6, slope=1.0, radial=(0.0, 0.6, 1.3, 2.1), s=MO_S, rough=0.35)
    paint_leaf(cv, rng, MO_LEAF[1], heart(MO_S, a=0.58, b=0.62, sinus=0.12, split=(8, 1.0)), rgb(56, 112, 56), rgb(92, 148, 68), rgb(150, 190, 112), nside=8, slope=1.0, radial=(0.0, 1.6, 2.4), s=MO_S, rough=0.35)
    n1, n2, n3 = streaks(rng, *px(MO_STUMP), 10), nz(rng, MO_STUMP, 2.0, 2.0), nz(rng, MO_STUMP, 1.2, 10.0)

    def stump(u, v):  # rotten bark, furrowed; moss over it from its top down and in patches
        c = mx(rgb(104, 80, 58), rgb(150, 120, 88), 0.5 + 0.4 * n1)
        m = smoothstep(-0.2, 0.5, n2 + 0.5 * n3 + (v - 0.55) * 1.6)
        return mx(c, mx(rgb(86, 124, 54), rgb(128, 160, 70), 0.5 + 0.4 * n3), m), 1.2 * n1 * (1 - m) + 0.8 * m * (1 + n3), 0.85
    fill(cv, MO_STUMP, stump)
    n4, n5 = nz(rng, MO_TOP, 2.0, 2.0), nz(rng, MO_TOP, 1.2, 8.0)

    def top(u, v):  # its top: punky wood, rings left in it, moss round its rim
        rho = np.hypot(u - 0.5, v - 0.5) / 0.5
        c = mx(rgb(118, 92, 66), rgb(162, 134, 98), 0.5 + 0.3 * n4 + 0.2 * np.sin(rho * 30 + 2 * n4))
        return mx(c, rgb(98, 136, 60), smoothstep(0.6, 0.95, rho + 0.2 * n5)), n5 - rho, 0.9
    fill(cv, MO_TOP, top)


def paint_cyclanthus(cv, rng):
    stem_skin(cv, rng, CY_STEM, [(0.0, rgb(116, 104, 76)), (0.3, rgb(84, 128, 64)), (1.0, rgb(104, 150, 74))], k=12, amp=0.08, rough=0.5)
    n1, n2 = nz(rng, CY_LEAF, 2.0, 2.0), nz(rng, CY_LEAF, 1.2, 8.0)
    asp, th = (CY_LEAF[2] - CY_LEAF[0]) / (CY_LEAF[3] - CY_LEAF[1]), 0.15

    def leaf(u, v):  # two long pointed lobes, each with its own strong rib, one blade below the cleft; pleated along the lobes
        X, a, c, hg, vn = (u - 0.5) * asp, 0.0 * u, None, 0.0 * u, 0.0 * u
        for sg in (-1, 1):
            xl, yl = X * math.cos(th) - sg * v * math.sin(th), sg * X * math.sin(th) + v * math.cos(th)
            wl = 0.112 * np.clip(np.sin(math.pi * np.clip(yl, 0, 1) ** 0.8), 0, 1) ** 0.6
            ins = (np.abs(xl) < wl) & (yl > 0)
            pl = np.sin(xl * 2 * math.pi * 42)
            a, hg = np.maximum(a, ins), np.where(ins, 0.5 * pl + 1.2 * (1 - np.abs(xl) / np.maximum(wl, 1e-3)), hg)
            vn = np.maximum(vn, ins * gauss(xl, 0.004 + 0.003 * (1 - v)))
        web = (v < 0.3) & (np.abs(X) < v * math.tan(th) + 0.112 * np.clip(np.sin(math.pi * np.clip(v, 0, 1) ** 0.8), 0, 1) ** 0.6) & (v > 0.0)
        a = np.maximum(a, web)
        c = mx(rgb(66, 124, 56), rgb(102, 158, 72), 0.5 + 0.3 * n1 + 0.15 * n2) * (1 + 0.05 * np.sin(X * 2 * math.pi * 42))[..., None]
        return mx(c, rgb(160, 196, 116), 0.8 * np.clip(vn, 0, 1)), hg - vn, 0.45, a.astype(np.float32)
    fill(cv, CY_LEAF, leaf)


def paint_piper(cv, rng):
    ringed(cv, rng, PI_STEM, rgb(88, 136, 68), rgb(118, 162, 84), rgb(150, 176, 108), 5, rough=0.6, dark=rgb(84, 104, 62))
    for i, rect in enumerate(PI_LEAF):  # velvety, pale green; the veins out of the stalk's end and off the midrib, sunk; the lobes unequal
        paint_leaf(cv, rng, rect, heart(PI_S, a=0.6 + 0.04 * i, b=0.58, sinus=0.11, tip=0.08), rgb(96, 150, 74) * (1 - 0.05 * i), rgb(134, 182, 96) * (1 - 0.05 * i), rgb(178, 210, 136),
                   nside=6, slope=1.5, radial=(0.0, 0.5, 1.05, 1.9, 2.6), s=PI_S, rough=0.78, holes=1.7 if i else None)
    n1 = knobs(rng, *(int(x) for x in px(PI_SPIKE)), 3 * SS)
    fill(cv, PI_SPIKE, lambda u, v: (ramp(n1 + 0.3 * v, [(0.0, rgb(200, 206, 160)), (0.6, rgb(232, 232, 200)), (1.3, rgb(246, 246, 226))]), 1.2 * n1, 0.6))


def paint_marasmius(cv, rng):
    stem_skin(cv, rng, MA_STEM, [(0.0, rgb(110, 70, 48)), (0.35, rgb(176, 120, 60)), (1.0, rgb(226, 204, 124))], k=10, amp=0.06, rough=0.45)
    for i, rect in enumerate(MA_CAP):  # a cap looked down on: pleated out from its middle, the middle darker
        stops = ([(0.0, rgb(186, 60, 32)), (0.25, rgb(226, 92, 38)), (0.8, rgb(238, 128, 58)), (1.0, rgb(244, 164, 96))],
                 [(0.0, rgb(196, 160, 112)), (0.25, rgb(226, 206, 166)), (0.8, rgb(238, 226, 194)), (1.0, rgb(244, 236, 212))])[i]
        n1 = nz(rng, rect, 2.0, 2.0)

        def capfn(u, v, stops=stops, n1=n1):
            rho, th = np.hypot(u - 0.5, v - 0.5) / 0.5, np.arctan2(v - 0.5, u - 0.5)
            pl = np.sin(th * 18) * smoothstep(0.2, 0.6, rho)
            return ramp(np.clip(rho + 0.06 * n1, 0, 1), stops) * (1 + 0.07 * pl)[..., None], 0.8 * pl + 0.3 * n1, 0.4
        fill(cv, rect, capfn)

    def gills(u, v):
        rho, th = np.hypot(u - 0.5, v - 0.5) / 0.5, np.arctan2(v - 0.5, u - 0.5)
        g = np.abs(np.sin(th * 13))
        return mx(rgb(214, 170, 120), rgb(246, 226, 184), g) * (1 - 0.15 * smoothstep(0.5, 0.0, rho))[..., None], g, 0.6
    fill(cv, MA_GILL, gills)
    n1, n2, n3 = streaks(rng, *px(MA_WOOD), 12), nz(rng, MA_WOOD, 2.0, 2.0), nz(rng, MA_WOOD, 1.0, 10.0)

    def wood(u, v):  # wet rotting wood, its bark half gone; a little moss; white threads of the fungus
        c = mx(rgb(98, 74, 54), rgb(146, 114, 82), 0.5 + 0.35 * n1 + 0.2 * n2)
        c = mx(c, rgb(98, 132, 62), 0.8 * smoothstep(0.7, 1.3, n2 + 0.4 * n3))
        return mx(c, rgb(226, 220, 200), 0.7 * smoothstep(1.7, 2.1, n3 - 0.3 * n2)), 1.2 * n1 + 0.4 * n3, 0.85
    fill(cv, MA_WOOD, wood)


def build_rforestgeo_textures():
    rng = np.random.default_rng(5231)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_litter(cv, rng)
    paint_hotlips(cv, rng)
    paint_calathea(cv, rng)
    paint_dieffen(cv, rng)
    paint_anthurium(cv, rng)
    paint_selaginella(cv, rng)
    paint_monstera(cv, rng)
    paint_cyclanthus(cv, rng)
    paint_piper(cv, rng)
    paint_marasmius(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: small parts
# ----------------------------------------------------------------------------------------------
def sheet_spec(lod):
    """What lies on the ground, for mg.mat(): the rings; the first of the edge's; the edge's tiles round it; the
    skin's tile, m (its leaves are 10 - 30 cm in a cell 0.6 m across); how much of its cell."""
    return {"": ([0.5 * i / 10 for i in range(11)] + [0.6, 0.7, 0.8, 0.9, 1.0], 10, 8, 0.6, 1.0),
            "_mid": ([0.0, 0.2, 0.4, 0.5, 0.7, 0.85, 1.0], 3, 8, 0.6, 0.9),
            "_far": ([0.0, 0.12, 0.55, 1.0], 1, 6, 0.6, 0.9)}[lod]


def stalk_pts(o, out, lean, h, bow=0.1, n=4, side=0.0):
    """A stalk's middle line: out of `o`, leaning `lean` from upright towards `out`, bowing over further."""
    axis, sd = UP * math.cos(lean) + out * math.sin(lean), np.array([-out[2], 0.0, out[0]])
    return [np.asarray(o, float) + axis * h * f + out * h * bow * f * f + sd * h * side * math.sin(math.pi * f) for f in np.linspace(0, 1, n)]


def hang(rng, at, out, el0, el1, L, s=0.0):
    """A blade's middle line (arch()), set so that the point `s` of the way along it is at `at` (a heart's stalk
    joins it above its lobes)."""
    at = np.asarray(at, float)
    ctl = arch(rng, at.copy(), out, el0, el1, L)
    sh = at - cubic(ctl, [s])[0][0]
    return [c + sh for c in ctl]


def lamina(mb, lf, lod, cell, far_k=1.8, rows=5, cols=3, mid=(3, 3), mid_k=1.2, fold=0.15, droop=0.0):
    """A leaf, its outline its cell's: `rows` of `cols` points along its curve; lower down fewer, the leaf a little
    bigger about where its stalk joins it; far off one quad, bigger still."""
    n, nc, k = {"": (rows, cols, 1.0), "_mid": (mid[0], mid[1], mid_k), "_far": (2, 2, far_k)}[lod]
    at = np.asarray(lf.get("at", lf["ctl"][0]), float)
    pts, tan = cubic([at + (np.asarray(c, float) - at) * k for c in lf["ctl"]], np.linspace(0, 1, n))
    blade(mb, pts, tan, lf["out"], [lf["w"] * k] * n, cell, cols=nc, fold=fold if nc > 2 else 0.0, droop=droop if nc > 2 else 0.0, roll=[lf["roll"] * (0.3 + 0.7 * j / (n - 1)) for j in range(n)])


def stalk(mb, pts, r, lod, cell, out, sides=4, tube=True, far=True, wk=2.4):
    """A stalk: a tube; lower down one of three sides through three points, or a flat thread; far off a thread, wider."""
    if lod == "":
        gtube(mb, pts, list(np.linspace(r[0], r[1], len(pts))), sides, cell, 0.0, 1.0)
    elif lod == "_mid" and tube:
        gtube(mb, [pts[0], pts[len(pts) // 2], pts[-1]], [r[0] * 1.15, (r[0] + r[1]) * 0.58, r[1] * 1.15], 3, mid_of(cell, 0.5, 0.6), 0.0, 1.0)
    elif lod == "_mid" or far:
        strip(mb, pts[0], pts[-1], (r[0] + r[1]) * (wk if lod == "_far" else 1.3), out, mid_of(cell, 0.5, 0.6))


def cap(mb, c, up, r, h, cell, sides, rings):
    """A mushroom's cap: a bell over `c`, the cell (looked down on) laid over it from its top."""
    e1, e2 = perp(up, np.array([1.0, 0.0, 0.3]))
    P, UV, N = [[c + up * h] * sides], [[cuv(cell, 0.5, 0.5)] * (sides + 1)], [[up] * sides]
    for i in range(1, rings + 1):
        a = 0.5 * math.pi * i / rings
        ds = [e1 * math.cos(2 * math.pi * j / sides) + e2 * math.sin(2 * math.pi * j / sides) for j in range(sides)]
        P.append([c + up * h * math.cos(a) + d * r * math.sin(a) ** 0.75 for d in ds])
        N.append([unit(up * math.cos(a) * r + d * math.sin(a) * h) for d in ds])
        UV.append([cuv(cell, 0.5 + 0.48 * i / rings * math.cos(2 * math.pi * j / sides), 0.5 + 0.48 * i / rings * math.sin(2 * math.pi * j / sides)) for j in range(sides + 1)])
    surf(mb, P, UV, wrap=True, N=N)


# ----------------------------------------------------------------------------------------------
# tropical leaf litter
# ----------------------------------------------------------------------------------------------
def tropleaf_skel(seed, R, H, nleaf, nfrond, ntwig, var):
    """A sheet a centimetre thick (the litter is its skin, cut out); on it single leaves, each a surface of its
    own, lying nearly flat, a little curled, the outermost over its rim (and the oldest); a palm frond's end and
    twigs lying across it."""
    rng = np.random.default_rng(seed)
    m = Crust(rng, R, H, 1)
    m.soft = True
    leaves, fronds, twigs = [], [], []
    for i in range(nleaf):
        q = 0.98 * rng.random() ** 0.6
        p = m.pt(q, rng.uniform(0, 6.28))
        p[1] += 0.004 + rng.uniform(0.0, 0.007)
        az, el = rng.uniform(0, 6.28), rng.uniform(-0.02, 0.06)
        d = dirh(az) * math.cos(el) + UP * math.sin(el)
        nr = UP + dirh(rng.uniform(0, 6.28)) * rng.uniform(0.0, 0.2)
        L = rng.uniform(0.12, 0.3) * (1 - 0.3 * q)
        v = int(rng.choice(6, p=(0.24, 0.2, 0.17, 0.13, 0.1, 0.16))) if q < 0.8 else int(rng.choice((1, 3, 3, 5, 4)))
        leaves.append(dict(p=p, d=d, nr=unit(nr - d * np.dot(nr, d)), L=L, W=L * 0.5, var=v, droop=rng.uniform(-0.05, 0.07)))
    for i in range(nfrond):
        az = rng.uniform(0, 6.28)
        L = rng.uniform(0.66, 0.76)
        fronds.append(dict(p=m.pt(0.1, az) - dirh(az + 0.4) * L * 0.5 + UP * 0.012, d=dirh(az + 0.4), L=L))
    for i in range(ntwig):
        az, L = rng.uniform(0, 6.28), rng.uniform(0.22, 0.46)
        c, d, sd = m.pt(rng.uniform(0.1, 0.6), rng.uniform(0, 6.28)), dirh(az), dirh(az + 1.57)
        r = rng.uniform(0.0035, 0.0055)
        twigs.append(dict(pts=[c + d * L * (f - 0.5) + sd * L * b + UP * (0.008 + r) for f, b in ((0.0, 0.0), (0.35, rng.normal(0, 0.04)), (0.7, rng.normal(0, 0.04)), (1.0, rng.normal(0, 0.05)))], r=r))
    return dict(m=m, leaves=leaves, fronds=fronds, twigs=twigs, var=var)


def tropleaf(sk, lod):
    mb = MeshBuilder()
    m, var, nl = sk["m"], sk["var"], len(sk["leaves"])
    mat(mb, m, LT_TOP[var], LT_FRINGE[var], lod, sheet_spec(lod))
    k = {"": 1.0, "_mid": 1.3, "_far": 1.9}[lod]
    for i, lf in enumerate(sk["leaves"]):
        if (lod == "_mid" and i % 2) or (lod == "_far" and i % every(nl, 7)):
            continue
        piece(mb, lf["p"] - lf["d"] * lf["L"] * k * 0.5, lf["d"], lf["nr"], lf["L"] * k, lf["W"] * k, LT_LEAF[lf["var"]], droop=lf["droop"], rows=3 if lod == "" else 2, flip=i % 2 == 1)
    for fr in (sk["fronds"] if lod != "_far" else []):  # (at its far level a frond reads as a dark shard)
        piece(mb, fr["p"], fr["d"], UP, fr["L"], fr["L"] * 0.43, LT_PALM, droop=0.0, rows={"": 5, "_mid": 3, "_far": 2}[lod])
    for i, tw in enumerate(sk["twigs"]):
        if lod == "":
            gtube(mb, tw["pts"], [tw["r"], tw["r"] * 0.85, tw["r"] * 0.7, tw["r"] * 0.5], 4, TW_SKIN, 0.0, 1.0)
        elif lod == "_mid":
            for a, b in ((0, 2), (2, 3)):
                strip(mb, tw["pts"][a], tw["pts"][b], tw["r"] * 2.6, UP, mid_of(TW_SKIN, 0.5, 0.5))
        elif i < 2:
            strip(mb, tw["pts"][0], tw["pts"][3], tw["r"] * 4, UP, mid_of(TW_SKIN, 0.5, 0.5))
    top = THIN["tropleafgeo"] - 0.002
    mb.verts = [(x, min(y, top), z) for x, y, z in mb.verts]  # (nowhere 3 cm thick)
    return mb


# ----------------------------------------------------------------------------------------------
# hot lips
# ----------------------------------------------------------------------------------------------
def hotlips_skel(seed, R, H, nstem, nlip):
    """Stems from the root, leaning out the more the later, each with two side shoots; leaves in opposite pairs,
    each pair across the last; at the ends of some, the lips."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems, leaves, lips = [], [], []

    def shoot(o, out, lean, h, r0, nodes, f0, lip):
        pts = stalk_pts(o, out, lean, h, bow=0.12, n=5, side=rng.normal(0, 0.03))
        stems.append(dict(pts=pts, r=(r0, r0 * 0.45), out=out, main=r0 > 0.006))
        z0 = rng.uniform(0, 6.28)
        for k in range(nodes):
            f = f0 + (1 - f0) * (k + (0.5 if lip else 1.0)) / (nodes + (0.5 if lip else 0.0))
            for s in (0, 1):
                lz, L = z0 + k * 1.5708 + s * math.pi + rng.normal(0, 0.2), rng.uniform(0.14, 0.21) * (0.7 + 0.3 * f)
                el0 = math.radians(rng.uniform(48, 76))
                leaves.append(dict(ctl=arch(rng, along(pts, f), dirh(lz), el0, el0 + math.radians(rng.uniform(15, 40)), L), out=dirh(lz), w=L * 0.38, var=int(rng.random() < 0.4), roll=rng.normal(0, 0.25)))
        if lip:
            lips.append(dict(c=pts[-1], ax=unit(pts[-1] - pts[-2]), spin=rng.uniform(0, 6.28), k=rng.uniform(0.9, 1.1)))
        return pts
    for i in range(nstem):
        q, az = (i + 0.5) / nstem, a0 + i * GA + rng.normal(0, 0.15)
        h = H * (1 - 0.32 * q) * rng.uniform(0.9, 1.0)
        pts = shoot(dirh(az) * R * 0.2 * q, dirh(az), math.radians(4 + 26 * q + rng.normal(0, 3)), h, 0.009, 5, 0.38, i < nlip)
        for k in range(2):
            baz = az + (1 if k else -1) * rng.uniform(0.6, 1.5)
            shoot(along(pts, rng.uniform(0.35, 0.62)), dirh(baz), math.radians(rng.uniform(32, 55)), h * rng.uniform(0.3, 0.42), 0.005, 3, 0.3, (2 * i + k) % 5 == 1)
    return dict(stems=stems, leaves=leaves, lips=lips)


def hotlips(sk, lod):
    mb = MeshBuilder()
    for st in sk["stems"]:
        stalk(mb, st["pts"], st["r"], lod, HL_STEM, st["out"], sides=5 if st["main"] else 3, tube=st["main"], far=st["main"], wk=1.8)
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if (lod == "_mid" and i % 2) or (lod == "_far" and i % every(nl, 24)):
            continue
        lamina(mb, lf, lod, HL_LEAF[lf["var"]], far_k=2.5, rows=4, cols=3, mid=(3, 2), mid_k=1.35, fold=0.25)
    for lp in sk["lips"]:
        c, ax, k = lp["c"], lp["ax"], lp["k"]
        e1, _ = perp(ax, dirh(lp["spin"]) + UP * 0.013)
        if lod != "":
            md.side_on(mb, c + UP * 0.034 * k, 0.05 * k * (1.0 if lod == "_mid" else 1.5), HL_FLOWER, lp["spin"], crossed=lod == "_mid")
            continue
        for s in (-1, 1):  # the two bracts, cupped, apart like lips; the small flowers between them
            d = unit(e1 * s * 0.82 + ax * 0.58)
            piece(mb, c, d, unit(ax * 0.82 - e1 * s * 0.58), 0.06 * k, 0.05 * k, HL_LIP, droop=-0.3, rows=3)
        disc(mb, c + ax * 0.012, ax, 0.013, mid_of(MA_CAP[1], 0.5), 5, dome=0.008)
    return mb


# ----------------------------------------------------------------------------------------------
# the stalked clumps: Calathea, Anthurium, Cyclanthus
# ----------------------------------------------------------------------------------------------
def clump_skel(seed, H, nleaf, stalk_h, lean, L, wk, el, bend, s=0.0, nvar=1, pvar=0.0, nhead=0, R=0.03):
    """Leaves from the root, each a blade on a long stalk: the first the tallest and most upright, the later
    lower and leaning further out. `el`: the blade's angle from upright where it leaves its stalk; `bend`: how
    much further over by its end. Heads on stalks of their own among them."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    leaves, heads = [], []
    for i in range(nleaf):
        q, az = (i + 0.5) / nleaf, a0 + i * GA + rng.normal(0, 0.15)
        out, ln = dirh(az), math.radians(lean[0] + (lean[1] - lean[0]) * q + rng.normal(0, 3))
        pts = stalk_pts(dirh(az) * R * (0.3 + q), out, ln, H * (stalk_h[0] + (stalk_h[1] - stalk_h[0]) * q) * rng.uniform(0.9, 1.05), bow=0.12, side=rng.normal(0, 0.03))
        ll = rng.uniform(*L) * (1 - 0.15 * q)
        el0 = ln + math.radians(rng.uniform(*el))
        o2 = dirh(az + rng.normal(0, 0.25))
        leaves.append(dict(pts=pts, out=o2, at=pts[-1], ctl=hang(rng, pts[-1], o2, el0, el0 + math.radians(rng.uniform(*bend)), ll, s), w=ll * wk,
                           var=int(rng.random() < pvar) if nvar > 1 else 0, roll=rng.normal(0, 0.2)))
    for i in range(nhead):
        az = a0 + 1.0 + i * 2.6
        pts = stalk_pts(dirh(az) * 0.03, dirh(az), math.radians(rng.uniform(8, 20)), H * rng.uniform(0.3, 0.42), bow=0.05)
        heads.append(dict(pts=pts, out=dirh(az), ax=unit(pts[-1] - pts[-2]), var=i % 2, L=rng.uniform(0.075, 0.095)))
    return dict(leaves=leaves, heads=heads)


def calathea(sk, lod):
    mb = MeshBuilder()
    for lf in sk["leaves"]:
        stalk(mb, lf["pts"], (0.0065, 0.004), lod, CA_STEM, lf["out"], sides=5)
        lamina(mb, lf, lod, CA_LEAF[lf["var"]], far_k=1.25, rows=6, cols=5, mid=(3, 3), mid_k=1.1, fold=0.3, droop=0.12)
    for hd in sk["heads"]:
        stalk(mb, hd["pts"], (0.005, 0.004), lod, CA_STEM, hd["out"], sides=4, tube=False)
        a, b = hd["pts"][-1], hd["pts"][-1] + hd["ax"] * hd["L"]
        if lod == "":
            gtube(mb, [a, a + (b - a) * 0.2, a + (b - a) * 0.55, a + (b - a) * 0.85, b], [0.006, 0.02, 0.024, 0.017, 0.0], 7, CA_CONE[hd["var"]], 0.0, 1.0, close=True)
        else:
            spindle(mb, a, b, 0.024 if lod == "_mid" else 0.034, 4 if lod == "_mid" else 3, mid_of(CA_CONE[hd["var"]], 0.6))
    return mb


def anthurium(sk, lod):
    mb = MeshBuilder()
    for lf in sk["leaves"]:
        stalk(mb, lf["pts"], (0.005, 0.0035), lod, AN_STEM, lf["out"], sides=4)
        lamina(mb, lf, lod, AN_LEAF, far_k=1.3, rows=6, cols=5, mid=(3, 3), mid_k=1.1, fold=0.22, droop=0.1)
    for hd in sk["heads"]:  # the spadix on its stalk, red, nodding; the narrow spathe bent back under it
        stalk(mb, hd["pts"], (0.0045, 0.0035), lod, AN_STEM, hd["out"], sides=4, tube=False)
        a = hd["pts"][-1]
        d = unit(hd["ax"] + hd["out"] * 0.7)
        b = a + d * hd["L"] * 1.2
        if lod == "":
            gtube(mb, [a, a + (b - a) * 0.3 + hd["out"] * 0.004, a + (b - a) * 0.7 + hd["out"] * 0.004, b], [0.006, 0.0085, 0.0075, 0.0], 6, AN_SPADIX, 0.0, 1.0, close=True)
            piece(mb, a, unit(hd["out"] * 0.6 - UP * 0.5), unit(UP + hd["out"] * 0.6), 0.07, 0.022, mid_of(AN_STEM, 0.9, 0.7), droop=0.2, rows=3)
        else:
            spindle(mb, a, b, 0.009 if lod == "_mid" else 0.016, 4 if lod == "_mid" else 3, mid_of(AN_SPADIX, 0.6))
    return mb


def cyclanthus(sk, lod):
    mb = MeshBuilder()
    for lf in sk["leaves"]:
        stalk(mb, lf["pts"], (0.007, 0.0045), lod, CY_STEM, lf["out"], sides=5)
        lamina(mb, lf, lod, CY_LEAF, far_k=1.2, rows=7, cols=5, mid=(4, 3), mid_k=1.1, fold=0.5, droop=0.35)
    return mb


# ----------------------------------------------------------------------------------------------
# Dieffenbachia
# ----------------------------------------------------------------------------------------------
def dieffen_skel(seed, H, ncane, nleaf):
    """Thick canes from one root, leaning apart, each bare and ringed below and ending in a head of leaves: short
    sheathing stalks round it, the blades held out and arching over."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    canes, leaves = [], []
    for i in range(ncane):
        q, az = i / max(ncane - 1, 1), a0 + i * 2 * math.pi / ncane + rng.normal(0, 0.2)
        h = H * rng.uniform(0.4, 0.52) * (1 - 0.25 * q)
        pts = stalk_pts(dirh(az) * 0.035 * (i > 0), dirh(az), math.radians(6 + 22 * q + rng.normal(0, 3)) if i else math.radians(5), h, bow=0.25 if i else 0.05)
        r = rng.uniform(0.014, 0.017)
        canes.append(dict(pts=pts, r=(r, r * 0.8), out=dirh(az)))
        z0, n = rng.uniform(0, 6.28), nleaf - int(q * 2)
        for k in range(n):
            f, lz = 0.6 + 0.4 * (k + 1) / n, z0 + k * GA
            b = along(pts, f)
            out = unit(dirh(lz) + dirh(az) * 0.5 * q)
            sp = stalk_pts(b, out, math.radians(60 - 42 * (k + 1) / n + rng.normal(0, 4)), rng.uniform(0.08, 0.14), bow=0.1, n=3)
            L = rng.uniform(0.24, 0.34) * (0.75 + 0.25 * (k + 1) / n)
            el0 = math.radians(72 - 42 * (k + 1) / n + rng.uniform(-6, 6))
            leaves.append(dict(pts=sp, out=out, at=sp[-1], ctl=arch(rng, sp[-1], out, el0, el0 + math.radians(rng.uniform(25, 50)), L), w=L * 0.5, var=int(rng.random() < 0.35), roll=rng.normal(0, 0.2)))
    return dict(canes=canes, leaves=leaves)


def dieffen(sk, lod):
    mb = MeshBuilder()
    for cn in sk["canes"]:
        if lod == "":
            gtube(mb, cn["pts"], list(np.linspace(cn["r"][0], cn["r"][1], 4)), 8, DF_CANE, 0.0, 1.0)
        else:
            gtube(mb, [cn["pts"][0], cn["pts"][2], cn["pts"][3]] if lod == "_mid" else [cn["pts"][0], cn["pts"][3]], [cn["r"][0] * 1.1] * (3 if lod == "_mid" else 2), 4 if lod == "_mid" else 3, mid_of(DF_CANE, 0.6, 0.5), 0.0, 1.0)
    for lf in sk["leaves"]:
        stalk(mb, lf["pts"], (0.0065, 0.0045), lod, CA_STEM, lf["out"], sides=4, tube=False, far=False)
        lamina(mb, lf, lod, DF_LEAF[lf["var"]], far_k=1.25, rows=5, cols=5, mid=(3, 3), mid_k=1.1, fold=0.25, droop=0.1)
    return mb


# ----------------------------------------------------------------------------------------------
# Selaginella
# ----------------------------------------------------------------------------------------------
def selaginella_skel(seed, R, nfrond, nroot):
    """Fronds out of a few rooted points, every way, each held out flat a little above the last and drooping at
    its end: layers of them."""
    rng = np.random.default_rng(seed)
    cs = [dirh(k * GA) * R * 0.62 * math.sqrt((k + 0.5) / nroot) for k in range(nroot)]
    fronds = []
    for i in range(nfrond):
        az = i * GA + rng.normal(0, 0.3)
        lay = (i // nroot) / max(nfrond // nroot - 1, 1)  # (0 the first and lowest, 1 the last, uppermost, shortest)
        el = math.radians(rng.uniform(2, 14) + 26 * lay)
        d = dirh(az) * math.cos(el) + UP * math.sin(el)
        nr = UP + rng.normal(0, 0.12, 3)
        L = rng.uniform(0.13, 0.19) * (1 - 0.3 * lay)
        fronds.append(dict(p=cs[i % nroot] + dirh(az) * rng.uniform(0.0, 0.02) + UP * (0.006 + 0.05 * lay), d=d, nr=unit(nr - d * np.dot(nr, d)), L=L, W=L * rng.uniform(0.58, 0.66),
                           var=int(rng.integers(2)), droop=rng.uniform(0.12, 0.3)))
    return dict(fronds=fronds)


def selaginella(sk, lod):
    mb = MeshBuilder()
    nf = len(sk["fronds"])
    for i, fr in enumerate(sk["fronds"]):
        if (lod == "_mid" and i % 2 == 0) or (lod == "_far" and i % every(nf, 24)):
            continue
        k = {"": 1.0, "_mid": 1.25, "_far": 1.8}[lod]
        piece(mb, fr["p"], fr["d"], fr["nr"], fr["L"] * k, fr["W"] * k, SE_FROND[fr["var"]], droop=fr["droop"], rows={"": 4, "_mid": 3, "_far": 2}[lod], flip=i % 2 == 1, w0=0.5)
    return mb


# ----------------------------------------------------------------------------------------------
# a juvenile Monstera on a stump
# ----------------------------------------------------------------------------------------------
def stump_r(y):
    return 0.082 + 0.04 * math.exp(-y / 0.07)


def monstera_skel(seed, H):
    """A short rotten stump; a stem creeping to it over the floor and up its side, a quarter turn round it; at
    each joint a leaf: small hearts over the floor, bigger split ones up the stump, standing out from it."""
    rng = np.random.default_rng(seed)
    S = np.array([0.17, 0.0, -0.02])
    vine, leaves = [], []
    for j in range(7):  # over the floor, wandering
        f = j / 6
        vine.append(np.array([-0.46 + (0.46 + S[0] - stump_r(0.0) - 0.012) * f, 0.012 + 0.006 * math.sin(3 * f), 0.14 * (1 - f) ** 1.5 + 0.045 * math.sin(7 * f) * (1 - f) + S[2] * f]))
    th = [math.pi + 1.5 * f for f in np.linspace(0, 1, 6)[1:]]
    for a, f in zip(th, np.linspace(0, 1, 6)[1:]):
        y = (H + 0.015) * f
        vine.append(S + dirh(a) * (stump_r(y) + 0.011) * (1.0 if f < 1 else 0.6) + UP * y)
    for j in range(1, 7):  # the floor's leaves: to one side and the other in turn
        t = unit(vine[j] - vine[j - 1])
        out = unit(np.array([-t[2], 0.0, t[0]]) * (1 if j % 2 else -1) + rng.normal(0, 0.25, 3) * np.array([1, 0, 1]))
        out = unit(np.array([out[0], 0.0, out[2]]))
        pts = stalk_pts(vine[j], out, math.radians(rng.uniform(25, 50)), rng.uniform(0.08, 0.14), bow=0.15, n=3)
        L, el0 = rng.uniform(0.14, 0.2) + 0.012 * j, math.radians(rng.uniform(65, 90))
        leaves.append(dict(pts=pts, out=out, at=pts[-1], ctl=hang(rng, pts[-1], out, el0, el0 + math.radians(rng.uniform(10, 30)), L, MO_S), w=L * 0.8, var=0, roll=rng.normal(0, 0.2)))
    for j, a in enumerate(th):  # the stump's: outwards, bigger the higher
        out = dirh(a + (0.5 if j % 2 else -0.5) + rng.normal(0, 0.2))
        pts = stalk_pts(vine[7 + j], out, math.radians(rng.uniform(42, 62)), rng.uniform(0.15, 0.23), bow=0.12)
        L, el0 = 0.26 + 0.03 * j + rng.uniform(0.0, 0.03), math.radians(rng.uniform(85, 110))
        leaves.append(dict(pts=pts, out=out, at=pts[-1], ctl=hang(rng, pts[-1], out, el0, el0 + math.radians(rng.uniform(10, 30)), L, MO_S), w=L * 0.857, var=1, roll=rng.normal(0, 0.2)))
    return dict(S=S, H=H, vine=vine, leaves=leaves)


def monstera(sk, lod):
    mb = MeshBuilder()
    S, H, vine = sk["S"], sk["H"], sk["vine"]
    ys = {"": (0.0, 0.03, 0.09, 0.2, 0.3, H), "_mid": (0.0, 0.07, H), "_far": (0.0, H)}[lod]
    sides = {"": 10, "_mid": 6, "_far": 4}[lod]
    gtube(mb, [S + UP * y for y in ys], [stump_r(y) for y in ys], sides, MO_STUMP if lod == "" else mid_of(MO_STUMP, 0.9), 0.0, 1.0)
    disc(mb, S + UP * H, UP, stump_r(H), MO_TOP, sides, dome=-0.015 if lod == "" else 0.0)
    if lod == "":
        gtube(mb, vine, [0.009] * len(vine), 4, MO_STEM, 0.0, 1.0)
    else:
        for a, b in ((0, 3), (3, 6), (6, 9), (9, 11)) if lod == "_mid" else ((0, 6), (6, 11)):
            strip(mb, vine[a], vine[b], 0.02 if lod == "_mid" else 0.03, UP + (vine[b] - S) * (2.0 if a >= 6 else 0.0), mid_of(MO_STEM, 0.5, 0.5))
    for lf in sk["leaves"]:
        stalk(mb, lf["pts"], (0.0045, 0.003), lod, AN_STEM, lf["out"], sides=4, far=False)
        lamina(mb, lf, lod, MO_LEAF[lf["var"]], far_k=1.3, rows=6, cols=5, mid=(3, 3), mid_k=1.1, fold=0.2, droop=0.12)
    return mb


# ----------------------------------------------------------------------------------------------
# Piper auritum
# ----------------------------------------------------------------------------------------------
def piper_skel(seed, R, H, nstem):
    """Soft jointed stems from the root, each with side branches going out; the leaves one to a joint, to one side
    and the other in turn, held out flat on short stalks, their ends drooping; thin flower spikes standing at
    some joints."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems, leaves, spikes = [], [], []

    def shoot(o, out, lean, h, r0, nodes, f0, bow):
        pts = stalk_pts(o, out, lean, h, bow=bow, n=5, side=rng.normal(0, 0.04))
        stems.append(dict(pts=pts, r=(r0, r0 * 0.5), out=out, main=r0 > 0.008))
        sd = np.array([-out[2], 0.0, out[0]])
        for k in range(nodes):
            f = f0 + (1 - f0) * (k + 1) / nodes
            b = along(pts, f)
            lo = unit(sd * (1 if k % 2 else -1) + out * rng.uniform(0.2, 0.9) + dirh(rng.uniform(0, 6.28)) * 0.3)
            lo = unit(np.array([lo[0], 0.0, lo[2]]))
            sp = stalk_pts(b, lo, math.radians(rng.uniform(40, 65)), rng.uniform(0.05, 0.09), bow=0.1, n=3)
            L, el0 = rng.uniform(0.21, 0.3) * (0.8 + 0.2 * f), math.radians(rng.uniform(72, 96))
            leaves.append(dict(pts=sp, out=lo, at=sp[-1], ctl=hang(rng, sp[-1], lo, el0, el0 + math.radians(rng.uniform(15, 35)), L, PI_S), w=L * 0.786, var=int(rng.random() < 0.4), roll=rng.normal(0, 0.2)))
            if rng.random() < 0.3:
                d = unit(UP + lo * -0.4 + rng.normal(0, 0.15, 3))
                ln = rng.uniform(0.09, 0.14)
                spikes.append([b, b + d * ln * 0.5 + lo * -0.008, b + d * ln + lo * -0.03])
        return pts
    for i in range(nstem):
        q, az = (i + 0.5) / nstem, a0 + i * GA + rng.normal(0, 0.2)
        h = H * (1 - 0.3 * q) * rng.uniform(0.9, 1.0)
        pts = shoot(dirh(az) * R * 0.2 * q, dirh(az), math.radians(5 + 20 * q + rng.normal(0, 3)), h, 0.011, 5, 0.45, 0.12)
        for k in range(2):
            baz = az + (1 if k else -1) * rng.uniform(0.5, 1.4)
            shoot(along(pts, rng.uniform(0.4, 0.7)), dirh(baz), math.radians(rng.uniform(50, 68)), h * rng.uniform(0.3, 0.42), 0.006, 4, 0.2, 0.05)
    return dict(stems=stems, leaves=leaves, spikes=spikes)


def piper(sk, lod):
    mb = MeshBuilder()
    for st in sk["stems"]:
        stalk(mb, st["pts"], st["r"], lod, PI_STEM, st["out"], sides=5 if st["main"] else 4, tube=st["main"], far=st["main"], wk=1.8)
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far" and i % every(nl, 26):
            continue
        if lod == "":
            stalk(mb, lf["pts"], (0.0035, 0.0028), lod, PI_STEM, lf["out"], sides=3)
        lamina(mb, lf, lod, PI_LEAF[lf["var"]], far_k=1.7, rows=4, cols=5, mid=(3, 2), mid_k=1.08, fold=0.12, droop=0.2)
    for i, sp in enumerate(sk["spikes"]):
        if lod == "":
            gtube(mb, sp, [0.0035, 0.0032, 0.0], 4, PI_SPIKE, 0.0, 1.0, close=True)
        elif lod == "_mid":
            strip(mb, sp[0], sp[2], 0.009, dirh(i * 1.3), mid_of(PI_SPIKE, 0.5, 0.5))
    return mb


# ----------------------------------------------------------------------------------------------
# Marasmius on rotting wood
# ----------------------------------------------------------------------------------------------
def marasmius_skel(seed, n):
    """A length of rotten branch half in the ground; out of its top and sides small mushrooms, their wiry stems
    bending up to stand, each under a bell cap."""
    rng = np.random.default_rng(seed)
    wood = [np.array([x, 0.011 + 0.004 * k, 0.012 * math.sin(k * 1.7)]) for k, x in enumerate((-0.074, -0.03, 0.025, 0.074))]
    rw = [0.026, 0.029, 0.027, 0.023]
    shrooms = []
    for i in range(n):
        f = (i + 0.5) / n + rng.normal(0, 0.03)
        c, phi = along(wood, min(max(f, 0.05), 0.95)), rng.uniform(-1.0, 1.0)
        rad = np.array([0.0, math.cos(phi), math.sin(phi)])
        base, h = c + rad * 0.026, rng.uniform(0.03, 0.08) * (1 - 0.3 * abs(phi))
        lean = np.array([rng.normal(0, 0.12), 0.0, rng.normal(0, 0.12)])
        pts = [base, base + rad * h * 0.3 + UP * h * 0.15, base + rad * h * 0.35 + (UP + lean) * h * 0.6, base + rad * h * 0.35 + (UP + lean) * h]
        r = rng.uniform(0.007, 0.014) * (0.7 + 0.3 * h / 0.08)
        shrooms.append(dict(pts=pts, r=r, hc=r * rng.uniform(0.75, 1.0), up=unit(UP + lean * 1.5), var=int(i % 3 == 2)))
    return dict(wood=wood, rw=rw, shrooms=shrooms)


def marasmius(sk, lod):
    mb = MeshBuilder()
    wood, rw = sk["wood"], sk["rw"]
    sides = {"": 10, "_mid": 8, "_far": 4}[lod]
    if lod == "_far":
        gtube(mb, [wood[0], wood[3]], [rw[1], rw[2]], sides, mid_of(MA_WOOD, 0.9), 0.0, 1.0)
    else:
        gtube(mb, wood, rw, sides, MA_WOOD, 0.0, 1.0)
    for p, r, d in ((wood[0], rw[0], wood[0] - wood[1]), (wood[3], rw[3], wood[3] - wood[2])):  # its broken ends
        disc(mb, p, unit(d), r if lod != "_far" else rw[1], mid_of(MA_WOOD, 0.4), sides, dome=0.004)
    for sh in sk["shrooms"]:
        pts, r, hc, up = sh["pts"], sh["r"], sh["hc"], sh["up"]
        c = pts[-1] - up * hc * 0.75
        if lod == "":
            gtube(mb, pts, [0.0016, 0.0013, 0.0012, 0.0012], 4, MA_STEM, 0.0, 1.0)
            cap(mb, c, up, r, hc, MA_CAP[sh["var"]], 9, 4)
            disc(mb, c, -up, r * 0.97, MA_GILL, 9, dome=-hc * 0.45)
        elif lod == "_mid":
            gtube(mb, [pts[0], pts[2], pts[3]], [0.0022] * 3, 3, mid_of(MA_STEM, 0.5, 0.6), 0.0, 1.0)
            cap(mb, c, up, r * 1.1, hc, MA_CAP[sh["var"]], 6, 2)
            disc(mb, c, -up, r * 1.07, MA_GILL, 6, dome=-hc * 0.4)
        else:
            strip(mb, pts[0], pts[3], 0.006, np.array([0.3, 0.0, 1.0]), mid_of(MA_STEM, 0.5, 0.6))
            cap(mb, c, up, r * 1.3, hc, mid_of(MA_CAP[sh["var"]], 0.8), 4, 1)
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "tropleafgeo_0": (tropleaf_skel, tropleaf, 5101, dict(R=0.54, H=0.011, nleaf=130, nfrond=0, ntwig=0, var=0)),
    "tropleafgeo_1": (tropleaf_skel, tropleaf, 5112, dict(R=0.58, H=0.011, nleaf=120, nfrond=1, ntwig=5, var=1)),
    "hotlipsgeo_0": (hotlips_skel, hotlips, 5201, dict(R=0.3, H=1.0, nstem=6, nlip=4)),
    "calatheageo_0": (clump_skel, calathea, 5301, dict(H=0.9, nleaf=14, stalk_h=(0.62, 0.34), lean=(6, 38), L=(0.34, 0.44), wk=0.5, el=(4, 20), bend=(15, 45), nvar=2, pvar=0.4, nhead=2)),
    "dieffengeo_0": (dieffen_skel, dieffen, 5401, dict(H=0.7, ncane=3, nleaf=7)),
    "anthuriumgeo_0": (clump_skel, anthurium, 5501, dict(H=0.7, nleaf=11, stalk_h=(0.8, 0.5), lean=(6, 42), L=(0.26, 0.36), wk=0.625, el=(78, 100), bend=(10, 30), s=AN_S, nhead=1)),
    "selaginellageo_0": (selaginella_skel, selaginella, 5601, dict(R=0.14, nfrond=150, nroot=6)),
    "monsterageo_0": (monstera_skel, monstera, 5701, dict(H=0.36)),
    "cyclanthusgeo_0": (clump_skel, cyclanthus, 5801, dict(H=1.3, nleaf=12, stalk_h=(0.62, 0.4), lean=(5, 36), L=(0.52, 0.7), wk=0.5625, el=(6, 22), bend=(30, 60))),
    "pipergeo_0": (piper_skel, piper, 5901, dict(R=0.3, H=1.3, nstem=4)),
    "marasmiusgeo_0": (marasmius_skel, marasmius, 6001, dict(n=6)),
}
_FULL, _SKEL = {}, {}


def _box(mb):
    v = np.array(mb.verts, float)
    return v.min(0), v.max(0)


def build(name, lod=""):
    """The model at one level. The full one lies or stands as it was made; the others are set into its bounding
    box (they are the same skeleton, so by little), so that all three have one origin and one size."""
    skel, emit, seed, par = KINDS[name]
    if name not in _SKEL:
        _SKEL[name] = skel(seed, **par)
    sk = _SKEL[name]
    if name not in _FULL:
        _FULL[name] = _box(finish_plant(emit(sk, "")))
    mb = finish_plant(emit(sk, lod))
    if lod == "":
        return mb
    lo, hi = _box(mb)
    flo, fhi = _FULL[name]
    k = (fhi - flo) / np.maximum(hi - lo, 1e-9)
    assert 0.5 < k.min() and k.max() < 2.0, (name + lod, "does not fill the full model's box", k)
    mb.verts = [tuple(float(c) for c in (np.array(v) - lo) * k + flo) for v in mb.verts]
    return finish_plant(mb)


ATLASES = {ATLAS: build_rforestgeo_textures}
# For bu.check() and bu.load_model(): name -> (atlas, builder, triangle limit).
PLANTS = {name + lod: (ATLAS, (lambda name=name, lod=lod: build(name, lod)), budget(name, lod)[1]) for name in KINDS for lod in LODS}


def cells_mean(rects, alb, mask):
    return np.mean([wg.cell_mean(r, alb, mask) for r in rects], axis=0)


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    # Each level inside its budget from below as well; the three levels of a model in one box; what lies on the
    # ground touching it all across its footprint, and no thicker than it may be.
    for name in KINDS:
        box = {}
        for lod in LODS:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + lod + ".glb"))
            pr = j["meshes"][0]["primitives"][0]
            tris = j["accessors"][pr["indices"]]["count"] // 3
            acc = j["accessors"][pr["attributes"]["POSITION"]]
            box[lod] = np.array(acc["min"] + acc["max"])
            lo, hi = budget(name, lod)
            if not lo <= tris <= hi:
                ok = False
                print("   FAIL: %s%s has %d triangles, outside %d..%d" % (name, lod, tris, lo, hi))
            if np.abs(box[lod] - box[""]).max() > 2e-3:
                ok = False
                print("   FAIL: %s%s is not in the full model's box: %s vs %s" % (name, lod, box[lod].round(3).tolist(), box[""].round(3).tolist()))
            if name.startswith(FLAT):  # in each third by third of its footprint that it reaches, something within 15 mm of y = 0
                pos = bu.accessor(j, b, pr["attributes"]["POSITION"]).astype(np.float64)
                f = np.clip(((pos[:, [0, 2]] - box[""][[0, 2]]) / (box[""][[3, 5]] - box[""][[0, 2]]) * 3).astype(int), 0, 2)
                low = [pos[(f[:, 0] == a) & (f[:, 1] == c), 1].min() for a in range(3) for c in range(3)
                       if ((f[:, 0] == a) & (f[:, 1] == c)).sum() >= 3 and not (name.startswith(MOUND) and a == 1 and c == 1)]
                if box[lod][1] != 0.0 or max(low) > 0.015:
                    ok = False
                    print("   FAIL: %s%s does not lie on the ground: lowest points by ninth %s" % (name, lod, np.round(low, 3).tolist()))
            thin = THIN.get(name.split("_")[0])
            if thin is not None and box[lod][4] > thin:
                ok = False
                print("   FAIL: %s%s is %.1f mm thick, over %.0f mm" % (name, lod, box[lod][4] * 1000, thin * 1000))
        s = box[""][3:] - box[""][:3]
        print("%-18s %.2f x %.3f x %.2f m (x, y, z), all three levels" % (name, *s))
    # What they are for: the litter tan and russet, none of it black, the ground showing through it and more at its
    # edge, the edge browner; every leaf green and mid-toned (not dark: the forest's shade darkens them already);
    # the lips red; the Dieffenbachia's leaf paler than the Calathea's for its cream; the marked Calathea paler
    # than the plain; the spadix red; the spikemoss a fresh green; Piper's leaf the palest green; the caps orange
    # and pale; the wood and the stump brown, not black.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    cm = lambda r: wg.cell_mean(r, alb, mask)

    def dark(r):  # (the share of a cell's opaque texels that are near black)
        a, m = alb[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4], mask[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4]
        return float((a[m].sum(-1) < 150).mean())

    def cover(r):  # (the share of a cell that is opaque)
        return float(mask[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4].mean())
    green = lambda m, r: m[1] > m[0] * 1.2 and m[1] > m[2] * 1.4 and 250 < m.sum() < 520 and m[1] > 105 and dark(r) < 0.03
    lt, lf, hl, lip, ca0, ca1 = cm(LT_TOP[0]), cm(LT_FRINGE[0]), cm(HL_LEAF[0]), cm(HL_LIP), cm(CA_LEAF[0]), cm(CA_LEAF[1])
    df, an, se, mo, cy, pi = cm(DF_LEAF[0]), cm(AN_LEAF), cells_mean(SE_FROND, alb, mask), cm(MO_LEAF[1]), cm(CY_LEAF), cm(PI_LEAF[0])
    sp, c0, c1, wd, stp, cone = cm(AN_SPADIX), cm(MA_CAP[0]), cm(MA_CAP[1]), cm(MA_WOOD), cm(MO_STUMP), cm(CA_CONE[0])
    for what, m, good in (("leaf litter", lt, lt[0] > lt[1] > lt[2] and lt[0] - lt[2] > 45 and lt.sum() > 300 and dark(LT_TOP[0]) < 0.02 and 0.6 < cover(LT_TOP[0]) < 0.97),
                          ("litter's edge", lf, lf[0] > lf[1] > lf[2] and cover(LT_FRINGE[0]) < 0.7 * cover(LT_TOP[0]) and lf.sum() < lt.sum() and dark(LT_FRINGE[0]) < 0.02),
                          ("rotting leaf", cm(LT_LEAF[3]), cm(LT_LEAF[3]).sum() > 200 and dark(LT_LEAF[3]) < 0.05), ("eaten leaf", cm(LT_LEAF[4]), cover(LT_LEAF[4]) < 0.75 * cover(LT_LEAF[0])),
                          ("hot lips leaf", hl, green(hl, HL_LEAF[0])), ("hot lips bract", lip, lip[0] > 195 and lip[1] < 90 and lip[2] < 90),
                          ("calathea leaf", ca0, green(ca0, CA_LEAF[0])), ("calathea, marked", ca1, green(ca1, CA_LEAF[1]) and ca1.sum() > ca0.sum() + 20),
                          ("calathea head", cone, cone[0] > 190 and cone[1] < 110), ("dieffenbachia leaf", df, df[1] > df[0] > df[2] and df.sum() > ca0.sum() + 60 and dark(DF_LEAF[0]) < 0.03),
                          ("anthurium leaf", an, green(an, AN_LEAF)), ("anthurium spadix", sp, sp[0] > 185 and sp[1] < 90), ("spikemoss", se, green(se, SE_FROND[0]) and se[1] > 140),
                          ("monstera leaf", mo, green(mo, MO_LEAF[1]) and cover(MO_LEAF[1]) < 0.92 * cover(MO_LEAF[0]) * 0.9 + 0.1), ("cyclanthus leaf", cy, green(cy, CY_LEAF)),
                          ("piper leaf", pi, green(pi, PI_LEAF[0]) and pi.sum() > hl.sum() + 60), ("orange cap", c0, c0[0] > 215 and c0[0] > c0[1] * 1.6 and c0[1] > c0[2] * 1.4),
                          ("pale cap", c1, c1.min() > 150 and c1[0] >= c1[1] >= c1[2]), ("rotting wood", wd, wd[0] > wd[2] and wd.sum() > 250 and dark(MA_WOOD) < 0.03),
                          ("stump", stp, stp.sum() > 270 and dark(MO_STUMP) < 0.03)):
        print("%-18s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"tropleafgeo": (-58, 38), "hotlipsgeo": (-58, 14), "calatheageo": (-58, 16), "dieffengeo": (-58, 20), "anthuriumgeo": (-58, 18), "selaginellageo": (-58, 30), "monsterageo": (-58, 22),
        "cyclanthusgeo": (-58, 14), "pipergeo": (-58, 14), "marasmiusgeo": (-58, 18)}
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("tropleafgeo_0", "tropleafgeo_1"), 38, 0.15), (("hotlipsgeo_0", "pipergeo_0"), 14, 0.25), (("calatheageo_0", "cyclanthusgeo_0"), 14, 0.25),
    (("dieffengeo_0", "anthuriumgeo_0"), 16, 0.2), (("monsterageo_0", "selaginellageo_0"), 22, 0.15), (("marasmiusgeo_0",), 20, 0.04),
]


def forest_floor(sc):
    """Wet red-brown clay under them."""
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.15, 0.09, 0.055, 1)
    return sc


def render_lineup(out):
    """A row to each pair of models: both at the full, mid and far levels, all close up and at one scale within a
    row; under each its triangle count."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:
        font = ImageFont.load_default()
    rows = []
    W = 2000
    for kinds, el, gap in ROWS:
        names = [k + lod for k in kinds for lod in LODS]
        path = "/tmp/rforestgeo_row_%s.png" % kinds[0]
        xs = wg.render_row(names, path, W, el, gap)
        im = Image.open(path).convert("RGB")
        dr = ImageDraw.Draw(im)
        for name, x in zip(names, xs):
            j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
            tris = j["accessors"][j["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            label = "%s  %d tris" % (name, tris)
            tw = dr.textlength(label, font=font)
            dr.text((x * W - tw / 2, im.height - 28), label, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        rows.append(im)
    im = Image.new("RGB", (W, sum(r.height for r in rows)), (24, 22, 18))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)
    print("wrote", out)
    if os.path.isdir(os.path.dirname(LINEUP_COPY)):
        im.save(LINEUP_COPY)
        print("wrote", LINEUP_COPY)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS or a in KINDS]
    what = {a for a in args if a not in names and a not in ATLASES and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names or any(n == k + lod for k in names for lod in LODS)
    if "textures" in what:
        build_rforestgeo_textures()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name):
                mb = fn()
                lod = "_" + name.rsplit("_", 1)[1] if name.endswith(("_mid", "_far")) else ""
                lo, hi = budget(name, lod)
                assert lo <= len(mb.tris) <= hi, (name, len(mb.tris), "outside the triangle budget %d..%d" % (lo, hi))
                bp.export_model(name, atlas, mb)
    if "check" in what and not check():
        sys.exit(1)
    if "previews" in what:
        saved = bu.PLANTS, wg.woodland
        bu.PLANTS, wg.woodland = PLANTS, forest_floor
        try:
            if "lineup" not in args:
                for name in PLANTS:
                    if sel(name) and (names or not name.endswith(("_mid", "_far"))):
                        az, el = VIEW[name.split("_")[0]]
                        wg.render_one(name, az=az, el=el)
            if not names or "lineup" in args:
                render_lineup(os.path.join(PREV, ATLAS + "_lineup.png"))
        finally:
            bu.PLANTS, wg.woodland = saved


if __name__ == "__main__":
    main()
