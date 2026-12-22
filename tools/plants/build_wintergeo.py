# build_wintergeo.py - the small things of Finnish Lapland's ground in deep winter (Yllas, Pallas: 50 - 80 cm of
# snow, wind-packed on the fells and soft in the forest; narrow spruces, mountain birch, open aapa bogs, reindeer)
# as real geometry, for where the rider is close enough (1 to 10 m, at a cyclist's eye height) to see a picture on
# a card for what it is. After photographs of each (iNaturalist, Finnish Lapland):
#   sprucesnowgeo_0/1   what lies on the snow under a spruce: a patch about 1.2 m across of shed needles, fallen
#                       twig tips, a few cones, bits of bark, a strand or two of horsehair lichen (Bryoria) blown
#                       down, on the snow and half sunk into it (_1 with more twigs). Nowhere 3 cm thick. It lies flat.
#   feedcratergeo_0     a reindeer's feeding crater: a pit 0.8 m across dug through the snow, its walls snow, its
#                       rim thrown up, trampled and pocked by hooves; at its bottom reindeer lichen (Cladonia
#                       stellaris, pale grey-green) and crowberry. Its origin is the snow's surface: the pit goes
#                       down from it (11 cm; the thrown-up rim stands 7 cm over it).
#   birchsnowgeo_0      dwarf birch (Betula nana): a dense low cluster, 0.8 m across, of thin red-brown leafless
#                       twigs standing 20 - 40 cm out of the snow, a little snow lodged in them.
#   willowsnowgeo_0     a willow clump (Salix lapponum, S. glauca): grey-brown leafless stems, 0.6 - 1 m, a few
#                       silver catkin buds on them; a small hollow in the snow round each stem's foot.
#   sedgesnowgeo_0      the tops of a dead sedge and cottongrass tussock on the bog: straw-coloured tufts of dry
#                       blades, 20 - 40 cm, out of a low hummock of snow, all bent one way by the wind.
#   junipersnowgeo_0    a low juniper (Juniperus communis var. nana), a mat 1.2 m across, almost buried: pillows of
#                       snow on its branches, dark green prickly shoots out from under their edges and between them.
#   ledumsnowgeo_0      Labrador tea (Rhododendron tomentosum): shoots 20 - 35 cm out of the snow, their narrow
#                       rolled leathery leaves drooping, rusty underneath.
#   snowstonegeo_0/1    a boulder (1.15 m, 0.7 m) under a thick pillow of snow: grey granite, crustose lichen on
#                       it, showing on its lee side and at its foot; the snow drifted up its windward side, a
#                       scoop blown out round the other.
#   snowstumpgeo_0      a spruce stump, 40 cm, under a tall cap of snow that overhangs it like a mushroom's; grey
#                       weathered wood showing on one side.
#   hooftrackgeo_0      a strip 2 m long of a reindeer's tracks: paired cloven prints, 8 - 10 cm, the dew claws'
#                       marks behind them, pressed into the snow, snow kicked up ahead of them. It lies flat.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump:
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles; 3000 at most)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "wintergeo". Everything here is in or on snow, so the snow is part of most models: a skin or a mound
# of it, whose rim is the clean, slightly blue-white snow of the game's ground (sRGB about 240) and is cut out in
# a broken edge, so that it goes over into the ground's snow with no line. The snow is never pure white and never
# grey; what stands out of it is mid-toned, none of it near black (the low sun is golden-pink: dark things would
# be holes in the picture). Nothing that lies stands up as a shard: a flat skin's parts are laid flat at every level.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_wintergeo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_wintergeo.py textures     # only the atlas
#     python3 -I tools/plants/build_wintergeo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_wintergeo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_wintergeo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_wintergeo.py lineup       # only the line-up
#     python3 -I tools/plants/build_wintergeo.py models previews snowstumpgeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{sprucesnowgeo_0/1,feedcratergeo_0,birchsnowgeo_0,willowsnowgeo_0,sedgesnowgeo_0,
#                         junipersnowgeo_0,ledumsnowgeo_0,snowstonegeo_0/1,snowstumpgeo_0,hooftrackgeo_0}{,_mid,_far}.glb
#     game/assets/plants/textures/wintergeo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, wintergeo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_savannageo.py and build_rforestgeo.py: Y up, metres, origin at the base (here: the snow's
# surface), one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:wintergeo", no images
# embedded, baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside
# [0,1] and kept inside their cells. Smooth normals. Every snow skin's rim is at y = 0 all round. Fixed seeds:
# deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
import build_alpinegeo as ag  # noqa: E402  (the cobble a boulder is)
from build_plants import Canvas, MeshBuilder, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import _d, blit, cell_canvas, cuv, dirh, fill, gauss, gtube, mid_of, perp, piece, ramp, strip, surf  # noqa: E402
from build_woodfloor2 import mx, px, streaks  # noqa: E402
from build_alpinegeo import dot, flat, leaf4, nz  # noqa: E402
from build_moorgeo import arch, stem_skin  # noqa: E402
from build_meadowgeo import every, orb  # noqa: E402
from build_canyongeo import Crust, knobs  # noqa: E402
from build_medgeo import along, mat  # noqa: E402
from build_sakurageo import cut, uvgrid  # noqa: E402
from build_rforestgeo import lamina, paint_leaf, sheet_spec, stalk, stalk_pts  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "wintergeo"
LINEUP_COPY = "/mnt/project-files/wintergeo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LODS = ("", "_mid", "_far")
NEAR = {"sprucesnowgeo": (1000, 3000), "feedcratergeo": (800, 3000), "birchsnowgeo": (1000, 3000), "willowsnowgeo": (1000, 3000), "sedgesnowgeo": (800, 3000), "junipersnowgeo": (1000, 3000),
        "ledumsnowgeo": (1000, 3000), "snowstonegeo": (600, 3000), "snowstumpgeo": (500, 3000), "hooftrackgeo": (1000, 3000)}
FLAT = ("sprucesnowgeo", "hooftrackgeo")  # (these lie on the snow: their lowest points are at y = 0 all across them)
THIN = {"sprucesnowgeo": 0.03, "hooftrackgeo": 0.04}  # (and these no thicker than this)
MOUND = ("hooftrackgeo",)  # (the trodden strip is a hair proud of the snow along its middle: the prints go down into that)
SUNK = ("feedcratergeo",)  # (this one goes down from its origin: it is not set on y = 0)
SNOW = rgb(238, 242, 248)  # (the game's snow: what every skin's rim is)
SNOW_SH = rgb(212, 224, 242)  # (snow in a hollow: bluer, never grey)
PRINT_SH = rgb(172, 194, 228)  # (the blue shadow in a hoof print)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Stalks and skins (opaque; a cell's bottom is the part's base): the stems of dwarf birch, willow, Labrador tea,
# juniper; a fallen spruce twig; a spruce cone's scales; a willow's catkin bud; a cushion of reindeer lichen; the
# stump's weathered wood. Cut out: a cone looked down on; a strand of Bryoria; bits of bark; a Labrador tea leaf
# from above and from below; dry sedge blades; a spruce twig's tip, two.
BN_STEM = (0, 0, 32, 160)
WI_STEM = (32, 0, 64, 160)
LE_STEM = (64, 0, 96, 160)
JU_STEM = (96, 0, 128, 160)
SS_SKIN = (128, 0, 160, 160)
SS_CONE = (160, 0, 224, 160)
WI_CATKIN = (224, 0, 288, 80)
FC_LICHEN = (224, 80, 288, 160)
SP_WOOD = (288, 0, 448, 160)
SS_CONETOP = (448, 0, 512, 160)
SS_BRYO = (512, 0, 576, 160)
SS_BARK = [(576, 0, 640, 80), (576, 80, 640, 160)]
LE_LEAF = [(640, 0, 672, 160), (672, 0, 704, 160)]
SE_BLADE = [(704, 0, 736, 160), (736, 0, 768, 160)]
SS_TIP = [(768, 0, 896, 160), (896, 0, 1024, 160)]
# Sprays and tufts whole (cut out; the foot at the bottom): dwarf birch's fine twigs, the willow's with its
# catkin buds, the sedge's dry blades, a Labrador tea shoot (the lower levels'), a juniper's prickly shoot.
BN_SPRAY = [(0, 160, 160, 416), (160, 160, 320, 416)]
WI_SPRAY = [(320, 160, 448, 416), (448, 160, 576, 416)]
SE_TUFT = [(576, 160, 704, 416), (704, 160, 832, 416)]
LE_SHOOT = (832, 160, 928, 416)
JU_SPRIG = [(928, 160, 1024, 288), (928, 288, 1024, 416)]
# Snow looked down on (opaque), and its edge (the snow at the bottom, broken up and then nothing at the top). The
# spruce's litter on snow (mirrored: it tiles), and its edge. The feeding crater's floor; a crowberry sprig.
SN_TOP = (0, 416, 224, 640)
SN_FRINGE = (224, 416, 448, 640)
SS_TOP = [(448, 416, 672, 640), (672, 416, 896, 640)]
SS_FRINGE = [(0, 640, 224, 864), (224, 640, 448, 864)]
FC_FLOOR = (448, 640, 672, 864)
FC_CROW = (672, 640, 784, 752)
# The hoof track looked down on (2 m by 0.5 m; its own edge cut out). The boulders' granite, unrolled from their
# tops (a cell's middle) to their feet (its rim): the lichen on the lee side (the cell's right) and at the foot.
HT_TOP = (0, 864, 640, 1024)
ST_ROCK = [(640, 864, 832, 1024), (832, 864, 1024, 1024)]
HT_X, HT_Z = 1.0, 0.25  # (half the track's length and width, m: what HT_TOP covers)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def snowfill(sub, rng, rect, hk=0.5):
    """Snow over a whole cell: blue-white, a shade bluer in its hollows; wind-packed, finely grained."""
    n1, n2 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.2, 10.0)
    flat(sub, SNOW, 0.82)
    sub.rgb[:] = mx(SNOW_SH, SNOW, 0.86 + 0.14 * np.clip(n1, -1.5, 1.5))
    sub.hgt[:] = hk * n1 + 0.12 * n2
    return n1, n2


def fringe_cut(sub, rng, rect, at=0.5, wid=0.3):
    """Cut a cell into an edge: whole at its bottom, broken up about `at` of the way up, nothing at its top; and
    what is left towards the top nothing but the ground's clean snow."""
    u, v = uvgrid(sub)
    hole, n2 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.0, 10.0)
    k = smoothstep(at - 0.3, at + 0.05, v)[..., None]
    sub.rgb[:] = sub.rgb * (1 - k) + SNOW * k
    sub.hgt *= 1 - k[..., 0]
    a = smoothstep(-0.1, 0.1, 0.35 * np.clip(hole, -1.5, 1.5) + 0.2 * n2 - (v - at) / wid)
    cut(sub, np.where(v < 0.08, 1.0, a * (v < 0.94)).astype(np.float32))


def paint_snow(cv, rng):
    sub = cell_canvas(SN_TOP)
    snowfill(sub, rng, SN_TOP)
    blit(cv, sub, SN_TOP)
    sub = cell_canvas(SN_FRINGE)
    snowfill(sub, rng, SN_FRINGE, hk=0.3)
    fringe_cut(sub, rng, SN_FRINGE)
    blit(cv, sub, SN_FRINGE)


def ang_of(v):
    """The canvas angle (0 = up the image, clockwise positive) of a canvas vector."""
    return math.atan2(v[0], -v[1])


def needles(sub, rng, a, b, n, L, col, r=0.9, lean=0.9):
    """Needles both sides of a twig from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ang = ang_of(b - a)
    for k in range(n):
        q = a + (b - a) * (k + rng.random()) / n
        for sg in (-1, 1):
            c = col(rng)
            sub.capsule(q, q + _d(ang + sg * rng.uniform(0.55, 1.15) * lean) * L * rng.uniform(0.75, 1.1), r, r * 0.55, c, c * 1.1, hamp=1.0, rough=0.55, shade=0.0)


def sp_green(rng):
    """A fallen spruce needle: green still, or yellowed, or brown."""
    k = rng.random()
    return (rgb(150, 122, 72) if k < 0.12 else rgb(128, 128, 70) if k < 0.22 else _mix(rgb(70, 102, 58), rgb(100, 130, 74), rng.random())) * rng.uniform(0.94, 1.06)


def twigfan(sub, rng, p, ang, ln, r, depth, col, bud=None, snow=0.0, spread=(0.35, 0.75), kids=(2, 3)):
    """A leafless twig painted whole: it forks, each fork shorter and thinner; `bud` marks its ends and joints;
    a dab of snow lodged here and there."""
    p = np.asarray(p, float)
    m = p + _d(ang) * ln * 0.5
    a2 = ang + rng.normal(0, 0.12)
    e = m + _d(a2) * ln * 0.5
    if depth > 0:
        for k in range(int(rng.integers(kids[0], kids[1] + 1))):
            f = rng.uniform(0.2, 0.95)
            b = p + (m - p) * 2 * f if f < 0.5 else m + (e - m) * (2 * f - 1)
            twigfan(sub, rng, b, ang + (1 if (k + depth) % 2 else -1) * rng.uniform(*spread), ln * rng.uniform(0.45, 0.7), r * 0.7, depth - 1, col, bud, snow, spread, kids)
        twigfan(sub, rng, e, a2 + rng.normal(0, 0.18), ln * 0.6, r * 0.6, depth - 1, col, bud, snow, spread, kids)
    c = col(rng)
    sub.capsule(p, m, r, r * 0.85, c, c, hamp=1.2, rough=0.7, shade=0.15)
    sub.capsule(m, e, r * 0.85, r * 0.6, c, c * 1.06, hamp=1.2, rough=0.7, shade=0.15)
    if bud is not None:
        bud(sub, rng, e, a2, r)
        bud(sub, rng, m, ang + rng.choice([-1, 1]) * 0.6, r)
    if rng.random() < snow:
        dot(sub, m + rng.normal(0, 1.0, 2), r * rng.uniform(2.2, 3.4), SNOW, hamp=2.0, rough=0.85)


def paint_sprucesnow(cv, rng):
    stem_skin(cv, rng, SS_SKIN, [(0.0, rgb(112, 92, 74)), (0.5, rgb(134, 108, 84)), (1.0, rgb(126, 100, 76))], k=8, amp=0.14, rough=0.85)
    hf, n1 = knobs(rng, *(int(x) for x in px(SS_CONE)), 9 * SS), streaks(rng, *px(SS_CONE), 6)
    fill(cv, SS_CONE, lambda u, v: (mx(rgb(132, 94, 62), rgb(184, 138, 90), 0.2 + 0.7 * hf + 0.1 * n1), 1.8 * hf, 0.6))  # a cone's scales, light brown, each one's edge paler
    cone = lambda r_: _mix(rgb(140, 100, 66), rgb(186, 140, 92), r_.random())
    sub = cell_canvas(SS_CONETOP)  # a cone looked down on: a spindle of overlapping scales, its stalk's end at the bottom
    sub.capsule((32.0, 144.0), (32.0, 22.0), 17.0, 11.0, rgb(138, 98, 64), rgb(150, 108, 70), hamp=2.5, rough=0.6, shade=0.2)
    for k in range(21):
        y = 148.0 - 6.2 * k
        wd = 17.0 - 6.0 * (k / 20) ** 1.5 - 5.0 * max(0.0, 1 - k / 2.5)
        for j in range(4):
            x = 32.0 + wd * (-0.75 + 0.5 * j + (0.25 if k % 2 else 0.0))
            if abs(x - 32.0) < wd:
                c = cone(rng)
                sub.capsule((x, y), (x, y - 3.5), 4.6, 4.0, c * 0.9, c * 1.08, hamp=1.6, rough=0.6, shade=0.15)
    blit(cv, sub, SS_CONETOP)
    sub = cell_canvas(SS_BRYO)  # a strand of horsehair lichen: a tangle of dark brown-grey hairs, combed one way
    for k in range(150):
        p = np.array([32.0 + rng.normal(0, 5.0), rng.uniform(100, 156)])
        ang, c = rng.normal(0, 0.25), _mix(rgb(84, 72, 60), rgb(126, 110, 90), rng.random())
        for _ in range(int(rng.integers(3, 8))):
            ang += rng.normal(0, 0.3)
            q = p + _d(ang) * rng.uniform(9, 18)
            if not (5 < q[0] < 59 and 4 < q[1] < 157):
                break
            sub.capsule(p, q, 0.75, 0.6, c, c * 1.06, hamp=0.8, rough=0.8, shade=0.0)
            p = q
    blit(cv, sub, SS_BRYO)
    for i, rect in enumerate(SS_BARK):  # a flake of bark: grey scales outside, the red-brown of its inside at its broken edges
        n1, n2 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.2, 8.0)

        def flake(u, v, i=i, n1=n1, n2=n2):
            rho = np.hypot((u - 0.5) / (0.42 - 0.1 * i), (v - 0.5) / 0.4) + 0.14 * n1 + 0.05 * n2
            c = mx(rgb(142, 124, 106), rgb(118, 102, 90), 0.5 + 0.5 * n2)
            return mx(c, rgb(158, 106, 76), smoothstep(0.7, 0.95, rho)), 1.2 * n2 - 2 * rho, 0.85, (rho < 1.0).astype(np.float32)
        fill(cv, rect, flake)
    for i, rect in enumerate(SS_TIP):  # a twig's tip, fallen: its side twigs, needles all along them
        sub = cell_canvas(rect)
        p, ln = np.array([64.0 + (5 if i else -4), 156.0]), 138.0
        a0 = (0.04, -0.05)[i]
        e = p + _d(a0) * ln
        for k in range(3 + i):
            f = 0.22 + 0.5 * k / (2 + i)
            for sg in (-1, 1):
                b = p + _d(a0) * ln * (f + rng.uniform(-0.03, 0.03))
                q = b + _d(a0 + sg * rng.uniform(0.6, 0.85)) * rng.uniform(34, 50) * (1 - 0.5 * f)
                needles(sub, rng, b, q, 13, 13.0, sp_green, r=1.0)
                sub.capsule(b, q, 1.2, 0.8, rgb(128, 102, 78), rgb(140, 114, 84), hamp=1.3, rough=0.8, shade=0.1)
        needles(sub, rng, p + _d(a0) * 8, e, 46, 15.0, sp_green, r=1.05)
        sub.capsule(p, e, 2.0, 1.0, rgb(122, 98, 76), rgb(142, 116, 86), hamp=1.5, rough=0.8, shade=0.15)
        blit(cv, sub, rect)
    for i, (top, edge) in enumerate(zip(SS_TOP, SS_FRINGE)):  # snow; on it and sunk into it needles, crumbs of bark, bits of twig, hairs of lichen
        for kind, rect in enumerate((top, edge)):
            sub = cell_canvas(rect)
            w = rect[2] - rect[0]
            n1, _ = snowfill(sub, rng, rect, hk=0.4)
            thin = (lambda q: 1.0) if kind == 0 else (lambda q: max(0.0, 1 - (1 - q[1] / w) / 0.7) ** 1.5)
            for k in range(1500 + 300 * i):
                p = rng.uniform(1, w - 1, 2)
                if rng.random() > thin(p) * (0.35 + 0.65 * (n1[int(p[1] * SS), int(p[0] * SS)] < 0.4)):
                    continue
                c = sp_green(rng)
                c = _mix(c, SNOW, rng.uniform(0.0, 0.45))  # (half sunk: snow over it)
                sub.capsule(p, p + _d(rng.uniform(0, 6.28)) * rng.uniform(3.5, 6.5), 0.62, 0.45, c, c * 1.05, hamp=0.8, rough=0.6, shade=0.0)
            for k in range(46 + 30 * i):
                p = rng.uniform(6, w - 6, 2)
                if rng.random() < thin(p):
                    if k % 3 == 0:
                        dot(sub, p, rng.uniform(1.0, 2.4), _mix(rgb(134, 112, 92), rgb(156, 112, 82), rng.random()), hamp=1.4, rough=0.85)
                    else:
                        q = p + _d(rng.uniform(0, 6.28)) * rng.uniform(7, 20)
                        sub.capsule(p, q, 0.9, 0.6, rgb(120, 98, 78), rgb(138, 112, 86), hamp=1.3, rough=0.8, shade=0.1)
                        if k % 3 == 1:
                            needles(sub, rng, p, q, 5, 5.0, sp_green, r=0.6)
            if kind == 1:
                fringe_cut(sub, rng, rect, at=0.52, wid=0.28)
            blit(cv, sub, rect)


def lichen_col(rng):
    """Reindeer lichen: pale grey-green, nearly white where it is dry."""
    return _mix(rgb(188, 198, 170), rgb(226, 228, 208), rng.random())


def crow_col(rng):
    """Crowberry in winter: dull green, some of it bronzed."""
    return (rgb(110, 96, 62) if rng.random() < 0.15 else _mix(rgb(66, 98, 58), rgb(98, 128, 74), rng.random())) * rng.uniform(0.94, 1.06)


def paint_crater(cv, rng):
    hf = knobs(rng, *(int(x) for x in px(FC_LICHEN)), 5 * SS)
    fill(cv, FC_LICHEN, lambda u, v: (ramp(hf, [(0.0, rgb(172, 182, 152)), (0.5, rgb(206, 212, 188)), (1.0, rgb(232, 234, 216))]), 1.6 * hf, 0.9))  # a cushion: little round heads, close
    sub = cell_canvas(FC_CROW)  # a crowberry sprig: a stem, its tiny blunt leaves all round it, two side shoots
    p = np.array([56.0, 108.0])
    for a0, ln, f0 in ((0.0, 98.0, 0.0), (-0.6, 50.0, 0.3), (0.55, 56.0, 0.42)):
        b = p + _d(0.0) * 98.0 * f0
        e = b + _d(a0) * ln
        sub.capsule(b, e, 1.6, 1.0, rgb(126, 98, 74), rgb(118, 110, 76), hamp=1.3, rough=0.7, shade=0.1)
        needles(sub, rng, b + (e - b) * (0.12 if f0 == 0 else 0.0), e, int(ln / 2.6), 6.5, crow_col, r=1.5, lean=1.0)
    blit(cv, sub, FC_CROW)
    sub = cell_canvas(FC_FLOOR)  # the pit's floor: what the reindeer dug for. Lichen cushions, crowberry between them, old litter; snow fallen back in at its edge
    w = FC_FLOOR[2] - FC_FLOOR[0]
    n1, n2 = nz(rng, FC_FLOOR, 2.0, 2.0), nz(rng, FC_FLOOR, 1.0, 10.0)
    flat(sub, rgb(124, 106, 82), 0.9, n2, 0.1)
    at = lambda p: n1[int(np.clip(p[1], 0, w - 1) * SS), int(np.clip(p[0], 0, w - 1) * SS)]
    for _ in range(3800):
        p = rng.uniform(0, w, 2)
        if at(p) < 0.25:
            c = crow_col(rng)
            sub.capsule(p, p + _d(rng.uniform(0, 6.28)) * rng.uniform(2.0, 4.0), 1.0, 0.8, c, c * 1.08, hamp=1.0, rough=0.6, shade=0.0)
    for k in range(60):
        c0 = np.array([w / 2, w / 2]) + _d(k * GA) * w * 0.47 * math.sqrt((k + 0.5) / 60) + rng.normal(0, 4, 2)
        R = rng.uniform(8, 19) * (1.0 if at(c0) > -0.3 else 0.6)
        for _ in range(int(R * R * 0.75)):
            q = c0 + _d(rng.uniform(0, 6.28)) * R * math.sqrt(rng.random())
            dot(sub, q, rng.uniform(1.3, 2.4), lichen_col(rng), hamp=1.6, rough=0.9)
    for _ in range(70):  # crumbs of snow kicked back in
        dot(sub, rng.uniform(4, w - 4, 2), rng.uniform(1.5, 5.0), SNOW * rng.uniform(0.97, 1.0), hamp=2.2, rough=0.85)
    u, v = uvgrid(sub)
    k = smoothstep(0.37, 0.45, np.hypot(u - 0.5, v - 0.5) + 0.035 * n1 + 0.012 * n2)
    sub.rgb[:] = mx(sub.rgb, mx(SNOW_SH, SNOW, 0.6 + 0.2 * n2), k)
    sub.hgt[:] = sub.hgt * (1 - k) + 0.3 * n2 * k
    blit(cv, sub, FC_FLOOR)


def paint_birch(cv, rng):
    n1, hf = streaks(rng, *px(BN_STEM), 6), knobs(rng, *(int(x) for x in px(BN_STEM)), 6 * SS, r=(0.2, 0.35))

    def stem(u, v):  # red-brown, glossy, dotted with pale warts
        c = ramp(v, [(0.0, rgb(118, 80, 66)), (0.5, rgb(138, 86, 66)), (1.0, rgb(152, 96, 72))]) * (1 + 0.1 * n1)[..., None]
        return mx(c, rgb(190, 164, 138), 0.7 * smoothstep(0.5, 0.8, hf)), 0.8 * n1 + 0.8 * hf, 0.5
    fill(cv, BN_STEM, stem)
    col = lambda r_: _mix(rgb(120, 78, 64), rgb(156, 98, 74), r_.random())
    bud = lambda sub, r_, p, a, r: sub.capsule(p, p + _d(a) * 2.6, max(r * 1.25, 1.3), 0.9, rgb(148, 104, 72), rgb(170, 122, 84), hamp=1.4, rough=0.5, shade=0.0)
    for i, rect in enumerate(BN_SPRAY):
        sub = cell_canvas(rect)
        twigfan(sub, rng, (80.0 + (6 if i else -6), 254.0), (0.05, -0.06)[i], 104.0, 2.7, 3, col, bud, snow=0.16 + 0.1 * i, spread=(0.3, 0.7))
        blit(cv, sub, rect)


def paint_willow(cv, rng):
    stem_skin(cv, rng, WI_STEM, [(0.0, rgb(124, 112, 96)), (0.45, rgb(142, 124, 100)), (0.8, rgb(156, 126, 92)), (1.0, rgb(170, 128, 84))], k=10, amp=0.1, rough=0.6)  # grey-brown; this year's wood yellower
    n1 = streaks(rng, *px(WI_CATKIN), 10)
    fill(cv, WI_CATKIN, lambda u, v: (mx(ramp(v, [(0.0, rgb(136, 96, 70)), (0.2, rgb(150, 108, 76)), (0.3, rgb(214, 214, 204)), (1.0, rgb(238, 238, 230))]), rgb(196, 198, 190), 0.25 * np.clip(n1, 0, 1)),
                                      0.9 * n1, 0.95))  # a catkin out of its bud scale: silver hairs
    col = lambda r_: _mix(rgb(128, 112, 92), rgb(166, 130, 90), r_.random())

    def bud(sub, r_, p, a, r):
        if r_.random() < 0.5:
            sub.leaf(p, a + r_.normal(0, 0.2), r_.uniform(11, 15), 8.0, _mix(rgb(214, 214, 204), rgb(240, 240, 232), r_.random()), hamp=1.8, rough=0.95, shade=0.1, rib=0.0)
            dot(sub, p, 2.2, rgb(146, 104, 74), hamp=1.4, rough=0.5)
    for i, rect in enumerate(WI_SPRAY):
        sub = cell_canvas(rect)
        twigfan(sub, rng, (64.0 + (5 if i else -5), 254.0), (0.04, -0.05)[i], 124.0, 3.4, 2, col, bud, snow=0.1, spread=(0.3, 0.55), kids=(2, 3))
        blit(cv, sub, rect)


STRAW = (rgb(208, 186, 130), rgb(184, 160, 108), rgb(224, 206, 156), rgb(170, 152, 114), rgb(196, 168, 110))


def sedge_blade(sub, rng, p, ang, ln, r):
    """A dry blade: straight, then bent or broken over near its end."""
    c = STRAW[int(rng.integers(len(STRAW)))] * rng.uniform(0.94, 1.06)
    f = rng.uniform(0.55, 0.9)
    m = np.asarray(p, float) + _d(ang) * ln * f
    e = m + _d(ang + rng.normal(0, 0.5)) * ln * (1 - f)
    sub.capsule(p, m, r, r * 0.8, c * 0.94, c, hamp=1.2, rough=0.6, shade=0.2)
    sub.capsule(m, e, r * 0.8, r * 0.35, c, c * 1.05, hamp=1.2, rough=0.6, shade=0.2)
    return e


def paint_sedge(cv, rng):
    for i, rect in enumerate(SE_BLADE):
        sub = cell_canvas(rect)
        for k in range(2 + i):
            sedge_blade(sub, rng, (10.0 + 12.0 * k / (1 + i), 158.0), rng.normal(0, 0.03), rng.uniform(120, 150), 2.4)
        blit(cv, sub, rect)
    for i, rect in enumerate(SE_TUFT):  # a tuft: blades fanned from its foot; an old cottongrass head or two, its wool gone grey
        sub = cell_canvas(rect)
        p = np.array([64.0, 254.0])
        for k in range(34 + 8 * i):
            a = rng.normal(0, 0.2)
            e = sedge_blade(sub, rng, p + np.array([rng.normal(0, 5.0), 0.0]), a, rng.uniform(120, 236) * (1 - 0.5 * abs(a)), rng.uniform(1.4, 2.3))
            if k % 16 == 3:
                for _ in range(14):
                    dot(sub, e + rng.normal(0, 3.2, 2), rng.uniform(1.4, 2.6), _mix(rgb(214, 206, 186), rgb(236, 232, 218), rng.random()), hamp=1.5, rough=0.95)
        blit(cv, sub, rect)


def ju_green(rng):
    """A juniper needle: dark green, its upper side's pale band showing on some."""
    return (rgb(128, 150, 130) if rng.random() < 0.16 else _mix(rgb(60, 92, 58), rgb(92, 124, 76), rng.random())) * rng.uniform(0.94, 1.06)


def paint_juniper(cv, rng):
    stem_skin(cv, rng, JU_STEM, [(0.0, rgb(118, 98, 82)), (0.5, rgb(136, 108, 84)), (1.0, rgb(126, 112, 80))], k=12, amp=0.14, rough=0.85)
    for i, rect in enumerate(JU_SPRIG):  # a prickly shoot: needles standing off it in threes, its side shoots the same; snow caught in it
        sub = cell_canvas(rect)
        p, ln, a0 = np.array([48.0 + (3 if i else -3), 126.0]), 112.0, (0.03, -0.04)[i]
        e = p + _d(a0) * ln
        for k in range(3 + i):
            f = 0.15 + 0.55 * k / (2 + i)
            sg = 1 if k % 2 else -1
            b = p + _d(a0) * ln * f
            q = b + _d(a0 + sg * rng.uniform(0.55, 0.8)) * rng.uniform(32, 44) * (1 - 0.35 * f)
            needles(sub, rng, b, q, 11, 12.0, ju_green, r=1.15, lean=1.05)
            sub.capsule(b, q, 1.3, 0.9, rgb(124, 104, 78), rgb(112, 118, 78), hamp=1.3, rough=0.8, shade=0.1)
        needles(sub, rng, p + _d(a0) * 4, e, 30, 13.5, ju_green, r=1.25, lean=1.05)
        sub.capsule(p, e, 1.8, 1.0, rgb(126, 104, 80), rgb(110, 120, 78), hamp=1.5, rough=0.8, shade=0.15)
        for _ in range(3 + 2 * i):
            dot(sub, p + _d(a0) * ln * rng.uniform(0.25, 0.85) + rng.normal(0, 7, 2), rng.uniform(2.5, 5.0), SNOW, hamp=2.2, rough=0.85)
        blit(cv, sub, rect)


def strap(W=0.44):
    """A narrow leathery leaf's outline: its sides parallel, its end blunt, its foot drawn in to its short stalk."""
    def fn(u, v):
        t = np.clip(v, 0, 1)
        wd = W * np.minimum(np.clip(t / 0.14, 0.12, 1) ** 0.6, np.clip((1 - t) / 0.16, 0, 1) ** 0.5)
        return (np.abs(u - 0.5) < wd).astype(np.float32), wd
    return fn


LE_TOP = (rgb(74, 100, 62), rgb(104, 126, 76))  # a Labrador tea leaf from above: dark leathery green
LE_RUST = (rgb(150, 96, 62), rgb(184, 124, 78))  # and from below: rusty felt


def paint_ledum(cv, rng):
    stem_skin(cv, rng, LE_STEM, [(0.0, rgb(116, 92, 74)), (0.5, rgb(140, 100, 72)), (1.0, rgb(164, 110, 72))], k=10, amp=0.12, rough=0.9)  # rusty-woolly towards its end
    groove = lambda c, u, v, xr, ph, n1, n3: mx(c * (1 + 0.1 * n3)[..., None], rgb(88, 84, 56), 0.3 * smoothstep(0.3, 0.9, v + 0.3 * n1))  # (wrinkled; bronzed by the frost to its end)
    paint_leaf(cv, rng, LE_LEAF[0], strap(), LE_TOP[0], LE_TOP[1], rgb(120, 138, 88), nside=1, slope=0.0, rough=0.45, pattern=groove, pf=9.0, strength=0.5, edge=(rgb(96, 104, 62), 0.6))
    paint_leaf(cv, rng, LE_LEAF[1], strap(), LE_RUST[0], LE_RUST[1], rgb(126, 108, 66), nside=1, slope=0.0, rough=0.95, strength=0.6, edge=(rgb(92, 106, 64), 0.9))  # (its edges, rolled under, green)
    sub = cell_canvas(LE_SHOOT)  # a shoot whole from the side: leaves hanging down its upper half, those at its end standing off it
    p = np.array([48.0, 254.0])
    e = p + np.array([3.0, -236.0])
    for k in range(26):
        f = 0.36 + 0.62 * k / 25
        b = p + (e - p) * f
        sg = 1 if k % 2 else -1
        a = sg * (2.25 - 1.3 * smoothstep(0.7, 1.0, f) + rng.normal(0, 0.2))
        c = _mix(*LE_RUST, rng.random()) if rng.random() < 0.35 else _mix(*LE_TOP, rng.random())
        sub.leaf(b, a, rng.uniform(30, 42), 7.0, c, hamp=1.4, rough=0.6, shade=0.2, rib=0.2)
    sub.capsule(p, e, 2.4, 1.5, rgb(118, 94, 74), rgb(162, 110, 72), hamp=1.5, rough=0.9, shade=0.15)
    for k in range(5):
        sub.leaf(e, (k - 2) * 0.5 + rng.normal(0, 0.1), rng.uniform(16, 24), 7.0, _mix(*LE_TOP, rng.random()), hamp=1.4, rough=0.5, shade=0.2, rib=0.2)
    blit(cv, sub, LE_SHOOT)


def paint_stone(cv, rng):
    for i, rect in enumerate(ST_ROCK):  # granite: grey, speckled with pink feldspar and grey mica; on it crustose lichens (pale grey, yellow-green map lichen, dark grey), on the lee side and round the foot
        n1, n2, n3 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.0, 12.0), nz(rng, rect, 1.6, 5.0)
        k1, k2 = knobs(rng, *(int(x) for x in px(rect)), 4 * SS, r=(0.25, 0.45)), knobs(rng, *(int(x) for x in px(rect)), 11 * SS, r=(0.5, 0.85))

        def rock(u, v, i=i, n1=n1, n2=n2, n3=n3, k1=k1, k2=k2):
            c = mx(rgb(136, 134, 132), rgb(166, 162, 158), 0.5 + 0.3 * n1 + 0.2 * n2)
            c = mx(c, rgb(180, 156, 146), 0.6 * smoothstep(0.45, 0.8, k1) * (n3 > 0))
            c = mx(c, rgb(104, 104, 106), 0.6 * smoothstep(0.5, 0.8, k1) * (n3 < -0.4))
            rho, lee = np.hypot(u - 0.5, v - 0.5) / 0.48, (u - 0.5) / np.maximum(np.hypot(u - 0.5, v - 0.5), 1e-3)
            where = np.clip(np.maximum(smoothstep(0.1, 0.7, lee), smoothstep(0.7, 0.95, rho)) + 0.25 * n1, 0, 1)
            li = smoothstep(0.45, 0.7, k2) * where
            lc = np.where((n3 > 1.1)[..., None], rgb(176, 178, 112), np.where((n3 < -0.6)[..., None], rgb(108, 110, 104), rgb(190, 194, 182)))
            return mx(c, lc, 0.9 * li), 0.7 * n2 + 0.5 * n1 + 0.5 * li, 0.85
        fill(cv, rect, rock)


def paint_stump(cv, rng):
    n1, n2, n3 = streaks(rng, *px(SP_WOOD), 14), streaks(rng, *px(SP_WOOD), 5), nz(rng, SP_WOOD, 2.0, 2.0)

    def wood(u, v):  # weathered grey, its grain running up it, cracked; what is left of its bark at its foot
        c = mx(rgb(132, 128, 122), rgb(172, 168, 160), 0.5 + 0.4 * n1)
        c = mx(c, rgb(104, 98, 92), 0.8 * smoothstep(1.1, 1.6, n1 + 0.5 * n2))
        bark = smoothstep(0.34, 0.2, v + 0.1 * n3)
        return mx(c, mx(rgb(112, 92, 76), rgb(138, 112, 90), 0.5 + 0.5 * n2), bark), 1.2 * n1 + 0.8 * bark * n2, 0.85
    fill(cv, SP_WOOD, wood)


def hoof_prints():
    """A reindeer walking along +x: each hind hoof set down just behind where the fore hoof on its side was, so
    the prints lie in pairs, left and right by turns. Each: where, its heading, its length and width; and the
    lumps of snow kicked out ahead of it (where, how big)."""
    rng = np.random.default_rng(5591)
    prints, lumps = [], []
    for k in range(7):
        x, sd = -0.8 + 0.27 * k + rng.normal(0, 0.012), (1 if k % 2 else -1)
        for j in range(2):
            c = np.array([x - 0.105 * j + rng.normal(0, 0.008), sd * 0.062 + rng.normal(0, 0.012)])
            L = rng.uniform(0.085, 0.1)
            prints.append(dict(c=c, a=rng.normal(0, 0.14) + 0.1 * sd, L=L, W=L * rng.uniform(0.86, 0.96)))
            for _ in range(4):
                lumps.append((c[0] + rng.uniform(0.05, 0.16), c[1] + rng.normal(0, 0.04), rng.uniform(0.008, 0.016)))
    return prints, lumps


def hoof_field(x, z):
    """How deep the track is trodden at (x, z), 0 to 1, and how much kicked-up snow lies there, 0 to 1."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    prints, lumps = hoof_prints()
    d, up = np.zeros(np.broadcast(x, z).shape), np.zeros(np.broadcast(x, z).shape)
    for p in prints:
        ca, sa = math.cos(p["a"]), math.sin(p["a"])
        lx, lz = (x - p["c"][0]) * ca + (z - p["c"][1]) * sa, -(x - p["c"][0]) * sa + (z - p["c"][1]) * ca
        L, W = p["L"], p["W"]
        d = np.maximum(d, 0.22 * (1 - smoothstep(0.5, 1.0, np.hypot(lx / (L * 0.78), lz / (W * 0.8)))))  # (the snow about it pressed down a little too)
        t = np.clip(lx / (L * 0.5), -1, 1)
        for sg in (-1, 1):  # the two halves of the hoof: crescents, apart at their toes
            off = sg * W * (0.27 + 0.07 * np.clip(t, 0, 1) - 0.05 * np.clip(-t, 0, 1))
            d = np.maximum(d, 1 - smoothstep(0.55, 1.0, np.hypot(lx / (L * 0.5), (lz - off) / (W * 0.2 * (1 - 0.35 * np.clip(t, 0, 1))))))
            d = np.maximum(d, 0.7 * (1 - smoothstep(0.5, 1.0, np.hypot(lx + L * 0.5 + 0.034, lz - sg * W * 0.46) / 0.012)))  # (a dew claw)
    for lx, lz, r in lumps:
        up = np.maximum(up, np.exp(-((x - lx) ** 2 + (z - lz) ** 2) / (2 * r * r)))
    return d, up * (1 - np.clip(d * 3, 0, 1))


def paint_hooftrack(cv, rng):
    sub = cell_canvas(HT_TOP)
    n1, n2 = snowfill(sub, rng, HT_TOP, hk=0.3)
    u, v = uvgrid(sub)
    x, z = (u - 0.5) * 2 * HT_X, (v - 0.5) * 2 * HT_Z
    d, up = hoof_field(x, z)
    sub.rgb[:] = mx(mx(sub.rgb, PRINT_SH, 0.9 * d), SNOW, 0.8 * up)  # blue shadow in the prints; the kicked-up lumps clean
    sub.hgt[:] = sub.hgt - 3.2 * d + 1.6 * up
    bd = np.minimum(HT_X - np.abs(x), HT_Z - np.abs(z))  # (how far in from the strip's edge, m)
    k = smoothstep(0.11, 0.05, bd)[..., None]
    sub.rgb[:] = sub.rgb * (1 - k) + SNOW * k
    hole = nz(rng, HT_TOP, 2.0, 3.0)
    cut(sub, (smoothstep(-0.1, 0.1, 0.3 * np.clip(hole, -1.5, 1.5) + 0.18 * n2 + (bd - 0.05) / 0.035) * (bd > 0.008)).astype(np.float32))
    blit(cv, sub, HT_TOP)


def build_wintergeo_textures():
    rng = np.random.default_rng(7331)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_snow(cv, rng)
    paint_sprucesnow(cv, rng)
    paint_crater(cv, rng)
    paint_birch(cv, rng)
    paint_willow(cv, rng)
    paint_sedge(cv, rng)
    paint_juniper(cv, rng)
    paint_ledum(cv, rng)
    paint_stone(cv, rng)
    paint_stump(cv, rng)
    paint_hooftrack(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: snow
# ----------------------------------------------------------------------------------------------
def lobs(rng, amp=0.1, ks=(2, 3, 5)):
    """An uneven outline: (waves round it, how deep, where)."""
    return [(k, amp * rng.uniform(0.4, 1.0) / math.sqrt(k), rng.uniform(0, 6.28)) for k in ks]


def rim(lob, th):
    return 1 + sum(a * math.cos(k * th + p) for k, a, p in lob)


# A skin's rings: (points round it; the rings, of its radius; the first of its edge's).
SKIN = {"": (32, [i / 10 for i in range(11)], 7), "_mid": (16, [0.0, 0.3, 0.55, 0.72, 0.88, 1.0], 3), "_far": (8, [0.0, 0.62, 1.0], 1)}


def ring_spec(lod, q_in):
    """SKIN, for a skin with a hole in its middle (something stands in it) out to `q_in` of its radius."""
    N, qs, i0 = SKIN[lod]
    keep = [q for q in qs if q > q_in + 0.04]
    return N, [q_in] + keep, max(1, i0 - (len(qs) - len(keep) - 1))


def hill(H, bumps=(), power=1.0):
    """A low dome of snow, `H` at its middle, and on it humps and hollows (x, z, radius, height)."""
    def hf(x, z, q):
        return H * max(0.0, 1 - q * q) ** power + sum(h * math.exp(-((x - bx) ** 2 + (z - bz) ** 2) / (2 * r * r)) for bx, bz, r, h in bumps)
    return hf


def skin(mb, lod, R, lob, hf, spec=None, top=SN_TOP, M=8, sunk=False, taper=0.7):
    """Snow as a skin over the ground: rings of points from its middle (or from a hole there) out, at the height
    hf(x, z, q), coming down to nothing from `taper` of its radius out; its rim on y = 0. Inside, the snow's cell
    laid on from above; the rings from the edge's first out carry the edge's cell round it (mirrored tile by tile:
    `M` of them), the snow at the cell's bottom and nothing at its top. Its normals are the height's own, so that
    the two parts meet with no crease."""
    N, qs, i0 = spec or SKIN[lod]
    Rm = R * (1 + sum(abs(a) for _, a, _ in lob))

    def g(x, z):
        q = math.hypot(x, z) / (R * rim(lob, math.atan2(z, x)))
        return float(hf(x, z, q)) * (1 - float(smoothstep(taper, 1.0, min(q, 1.0))))
    P, Nn, e = [], [], 0.012
    for q in qs:
        row, nrow = [], []
        for j in range(N):
            th = 2 * math.pi * j / N
            r = R * q * rim(lob, th)
            x, z = r * math.cos(th), r * math.sin(th)
            y = g(x, z)
            row.append(np.array([x, 0.0 if q >= 1 else (y if sunk else max(y, 0.003)), z]))
            nrow.append(UP if q >= 1 else unit(np.array([-(g(x + e, z) - g(x - e, z)) / (2 * e), 1.0, -(g(x, z + e) - g(x, z - e)) / (2 * e)])))
        P.append(row)
        Nn.append(nrow)
    k = max(1, N // M)
    tri = lambda j: (lambda m: m if m <= 1 else 2 - m)((j / k) % 2)
    pl = lambda p: cuv(top, 0.5 + 0.47 * p[0] / Rm, 0.5 + 0.47 * p[2] / Rm)
    surf(mb, P[:i0 + 1], [[pl(row[j % N]) for j in range(N + 1)] for row in P[:i0 + 1]], wrap=True, N=Nn[:i0 + 1])
    surf(mb, P[i0:], [[cuv(SN_FRINGE, tri(j), (q - qs[i0]) / (1 - qs[i0])) for j in range(N + 1)] for q in qs[i0:]], wrap=True, N=Nn[i0:])


# A pillow's outline from its top down (how far out, how high): rounded, overhanging, curling back under.
PILLOW = {"": (14, ((0.0, 1.0), (0.3, 0.97), (0.58, 0.88), (0.8, 0.7), (0.95, 0.45), (1.0, 0.22), (0.94, 0.05), (0.78, 0.0))),
          "_mid": (8, ((0.0, 1.0), (0.55, 0.9), (0.92, 0.5), (1.0, 0.18), (0.8, 0.0))),
          "_far": (6, ((0.0, 1.0), (0.8, 0.72), (1.0, 0.1)))}


def pillow(mb, c, rx, rz, h, lod, lob, yaw=0.0, spec=None):
    """A pillow of snow lying on something: `c` the middle of its underside."""
    N, prof = spec or PILLOW[lod]
    c, ex, ez = np.asarray(c, float), dirh(yaw), dirh(yaw + math.pi / 2)
    cell, m = mid_of(SN_TOP, 0.7), np.asarray(c, float) + UP * h * 0.3
    P, UV = [], []
    for rho, yy in prof:
        P.append([c + (ex * rx * math.cos(a) + ez * rz * math.sin(a)) * rho * rim(lob, a) + UP * h * yy for a in (2 * math.pi * j / N for j in range(N))])
        UV.append([cuv(cell, 0.5 + 0.48 * rho * math.cos(2 * math.pi * j / N), 0.5 + 0.48 * rho * math.sin(2 * math.pi * j / N)) for j in range(N + 1)])
    surf(mb, P, UV, hint=[[p - m for p in row] for row in P], wrap=True)


def lay(mb, it, cell, k=1.0, rows=2, flip=False):
    """A cut-out cell lying where `it` says: flat, or nearly."""
    piece(mb, it["p"] - it["d"] * it["L"] * k * 0.5, it["d"], it["nr"], it["L"] * k, it["W"] * k, cell, droop=0.0, rows=rows, flip=flip)


# ----------------------------------------------------------------------------------------------
# under a spruce
# ----------------------------------------------------------------------------------------------
def sprucesnow_skel(seed, R, H, ntip, nbark, nbryo, ncone, ntwig, var):
    """A sheet a centimetre thick (the needles on the snow are its skin, its edge cut out); on it twig tips, bits
    of bark and strands of lichen, each a surface of its own lying flat; cones half sunk; bare twigs across it."""
    rng = np.random.default_rng(seed)
    m = Crust(rng, R, H, 1)
    m.soft = True

    def flatbit(q, L, wk):
        p = m.pt(q, rng.uniform(0, 6.28))
        p[1] += 0.004 + rng.uniform(0.0, 0.006)
        d = dirh(rng.uniform(0, 6.28))
        nr = UP + dirh(rng.uniform(0, 6.28)) * rng.uniform(0.0, 0.1)
        return dict(p=p, d=d, nr=unit(nr - d * np.dot(nr, d)), L=L, W=L * wk, var=int(rng.integers(2)))
    tips = [flatbit(0.98 * rng.random() ** 0.6, rng.uniform(0.085, 0.15), 0.8) for _ in range(ntip)]
    barks = [flatbit(0.9 * rng.random() ** 0.6, rng.uniform(0.03, 0.055), 0.8) for _ in range(nbark)]
    bryos = [flatbit(rng.uniform(0.15, 0.7), rng.uniform(0.15, 0.22), 0.4) for _ in range(nbryo)]
    cones, twigs = [], []
    for i in range(ncone):
        c, L = m.pt(0.8 * math.sqrt((i + 0.5) / ncone), i * GA + rng.normal(0, 0.4)), rng.uniform(0.1, 0.14)
        cones.append(dict(c=np.array([c[0], 0.0, c[2]]), d=dirh(rng.uniform(0, 6.28)), L=L, r=L * rng.uniform(0.1, 0.12)))
    for i in range(ntwig):
        az, L = rng.uniform(0, 6.28), rng.uniform(0.22, 0.42)
        c, d, sd = m.pt(rng.uniform(0.1, 0.6), rng.uniform(0, 6.28)), dirh(az), dirh(az + 1.57)
        r = rng.uniform(0.003, 0.0045)
        twigs.append(dict(pts=[c + d * L * (f - 0.5) + sd * L * b + UP * (0.004 + r) for f, b in ((0.0, 0.0), (0.35, rng.normal(0, 0.04)), (0.7, rng.normal(0, 0.04)), (1.0, rng.normal(0, 0.05)))], r=r))
    return dict(m=m, tips=tips, barks=barks, bryos=bryos, cones=cones, twigs=twigs, var=var)


def sprucesnow(sk, lod):
    mb = MeshBuilder()
    m, var, nt = sk["m"], sk["var"], len(sk["tips"])
    mat(mb, m, SS_TOP[var], SS_FRINGE[var], lod, sheet_spec(lod))
    k = {"": 1.0, "_mid": 1.35, "_far": 2.0}[lod]
    for i, it in enumerate(sk["tips"]):
        if lod == "" or (lod == "_mid" and i % 2 == 0) or (lod == "_far" and i % every(nt, 6) == 0):
            lay(mb, it, SS_TIP[it["var"]], k, flip=i % 2 == 1)
    for i, it in enumerate(sk["barks"]):
        if lod == "" or (lod == "_mid" and i % 2 == 0):
            lay(mb, it, SS_BARK[it["var"]], k)
    for i, it in enumerate(sk["bryos"]):
        if lod != "_far" or i == 0:
            lay(mb, it, SS_BRYO, k)
    for i, cn in enumerate(sk["cones"]):
        c, d, L, r = cn["c"], cn["d"], cn["L"], cn["r"]
        if lod == "":  # (half sunk: its underside is in the snow)
            a = c - d * L * 0.5 + UP * r * 0.45
            gtube(mb, [a, a + d * L * 0.14, a + d * L * 0.45, a + d * L * 0.8, a + d * L], [r * 0.35, r * 0.9, r, r * 0.75, 0.0], 7, SS_CONE, 0.0, 1.0, close=True)
        elif lod == "_mid" or i < 2:  # (flat on the snow: nothing of it stands up)
            kk = 1.1 if lod == "_mid" else 1.6
            piece(mb, c - d * L * 0.55 * kk + UP * 0.012, d, UP, L * 1.1 * kk, L * 0.44 * kk, SS_CONETOP, droop=0.0, rows=2)
    for i, tw in enumerate(sk["twigs"]):
        if lod == "":
            gtube(mb, tw["pts"], [tw["r"], tw["r"] * 0.85, tw["r"] * 0.7, tw["r"] * 0.5], 4, SS_SKIN, 0.0, 1.0)
        elif lod == "_mid":
            for a, b in ((0, 2), (2, 3)):
                strip(mb, tw["pts"][a], tw["pts"][b], tw["r"] * 2.6, UP, mid_of(SS_SKIN, 0.5, 0.5))
        elif i < 2:
            strip(mb, tw["pts"][0], tw["pts"][3], tw["r"] * 2.8, UP, mid_of(SS_SKIN, 0.5, 0.5))
    top = THIN["sprucesnowgeo"] - 0.002
    mb.verts = [(x, min(y, top), z) for x, y, z in mb.verts]  # (nowhere 3 cm thick)
    return mb


# ----------------------------------------------------------------------------------------------
# a reindeer's feeding crater
# ----------------------------------------------------------------------------------------------
FC_PIT, FC_DEEP, FC_CREST = 0.42, 0.11, 0.07  # the pit's floor: out to this much of the skin's radius; how far down; how high the thrown-up rim


def crater_skel(seed, R, ncush, nsprig, npock):
    """A skin of snow with a hole in its middle: down into the pit, up over the thrown-up rim, out to nothing.
    The rim pocked by hooves and lumpy with what they threw out. The pit's floor a surface of its own (the lichen
    and crowberry looked down on); on it cushions of lichen and sprigs of crowberry standing."""
    rng = np.random.default_rng(seed)
    lob = lobs(rng, 0.13, (2, 3, 4))
    spot = lambda q, th: np.array([R * q * rim(lob, th) * math.cos(th), 0.0, R * q * rim(lob, th) * math.sin(th)])
    cush, sprigs, pocks = [], [], []
    for i in range(ncush):
        r = rng.uniform(0.04, 0.07)
        c = spot(0.31 * math.sqrt((i + 0.5) / ncush), i * GA + rng.normal(0, 0.3))
        cush.append(dict(c=c + UP * (-FC_DEEP + r * 0.5), r=r))
    for i in range(nsprig):
        az, L = rng.uniform(0, 6.28), rng.uniform(0.07, 0.1)
        p = spot(0.34 * math.sqrt(rng.random()), rng.uniform(0, 6.28)) + UP * (-FC_DEEP + 0.004)
        sprigs.append(dict(p=p, d=unit(UP * rng.uniform(0.5, 1.0) + dirh(az) * 0.7), spin=rng.uniform(0, 6.28), L=L))
    for i in range(npock):
        p = spot(rng.uniform(0.6, 0.86), i * GA + rng.normal(0, 0.3))
        pocks.append((p[0], p[2], rng.uniform(0.028, 0.04), -rng.uniform(0.02, 0.034)) if i % 3 else (p[0], p[2], rng.uniform(0.03, 0.05), rng.uniform(0.012, 0.022)))
    return dict(R=R, lob=lob, cush=cush, sprigs=sprigs, pocks=pocks)


def crater(sk, lod):
    mb = MeshBuilder()
    R, lob = sk["R"], sk["lob"]
    soft = {"": 1.0, "_mid": 0.5, "_far": 0.0}[lod]

    def hf(x, z, q):
        y = _mix(-FC_DEEP, FC_CREST * (1 - float(smoothstep(0.62, 0.97, q))), float(smoothstep(FC_PIT - 0.02, 0.57, q)))
        w = float(smoothstep(0.5, 0.6, q)) * (1 - float(smoothstep(0.86, 0.98, q))) * soft
        return y + w * sum(h * math.exp(-((x - bx) ** 2 + (z - bz) ** 2) / (2 * r * r)) for bx, bz, r, h in sk["pocks"])
    spec = {"": (40, [0.38, 0.42, 0.46, 0.5, 0.54, 0.58, 0.62, 0.68, 0.74, 0.8, 0.86, 0.93, 1.0], 9), "_mid": (16, [0.38, 0.47, 0.56, 0.66, 0.8, 1.0], 4), "_far": (8, [0.38, 0.58, 0.76, 1.0], 2)}[lod]
    skin(mb, lod, R, lob, hf, spec=spec, sunk=True, taper=0.98)
    N, qf = {"": (20, [0.0, 0.14, 0.28, FC_PIT]), "_mid": (12, [0.0, 0.25, FC_PIT]), "_far": (8, [0.0, FC_PIT])}[lod]
    Rm = R * FC_PIT * (1 + sum(abs(a) for _, a, _ in lob))
    P = []
    for q in qf:
        row = []
        for j in range(N):
            th = 2 * math.pi * j / N
            x, z = R * q * rim(lob, th) * math.cos(th), R * q * rim(lob, th) * math.sin(th)
            row.append(np.array([x, -FC_DEEP + 0.008 + (0.007 * math.sin(9 * x + 2) * math.cos(8 * z) if q < FC_PIT else -0.004), z]))
        P.append(row)
    surf(mb, P, [[cuv(FC_FLOOR, 0.5 + 0.44 * row[j % N][0] / Rm, 0.5 + 0.44 * row[j % N][2] / Rm) for j in range(N + 1)] for row in P], hint=UP, wrap=True)
    for i, cu in enumerate(sk["cush"]):
        if lod == "":
            orb(mb, cu["c"], cu["r"], FC_LICHEN, sides=7, tall=0.5, spin=i)
        elif lod == "_mid" and i % 2 == 0:
            orb(mb, cu["c"], cu["r"] * 1.15, mid_of(FC_LICHEN, 0.8), sides=4, tall=0.5, spin=i)
    for i, sp in enumerate(sk["sprigs"]):
        if lod == "_far" or (lod == "_mid" and i % 2):
            continue
        e1, e2 = perp(sp["d"], dirh(sp["spin"]))
        k = 1.0 if lod == "" else 1.3
        piece(mb, sp["p"], sp["d"], e1, sp["L"] * k, sp["L"] * k, FC_CROW, droop=0.1, rows=2)
        if lod == "":
            piece(mb, sp["p"], sp["d"], e2, sp["L"], sp["L"], FC_CROW, droop=0.0, rows=2, flip=True)
    mb.verts = [(x, max(y, -FC_DEEP - 0.004), z) for x, y, z in mb.verts]  # (nothing of it under the pit's floor)
    return mb


# ----------------------------------------------------------------------------------------------
# dwarf birch, willow: leafless twigs out of the snow
# ----------------------------------------------------------------------------------------------
def shrub_skel(seed, R, H, nstem, hmin, lean, r0, nside, spray, nsnow, ncat, dimple, H0, kind):
    """Stems out of the snow from under it, the tallest in the middle, those further out leaning out; side twigs
    off each; a spray of fine twigs at every end. Snow lodged on some; catkin buds along some; the snow about
    each stem's foot hollowed (`dimple`: how wide, how deep)."""
    rng = np.random.default_rng(seed)
    lob, a0 = lobs(rng, 0.1), rng.uniform(0, 6.28)
    stems, sides, tips, holes, snows, cats = [], [], [], [], [], []

    def tip(pts, main):
        L = rng.uniform(*spray) * (1.0 if main else 0.8)
        tips.append(dict(p=pts[-1], d=unit(pts[-1] - pts[-2]), L=L, var=int(rng.integers(2)), spin=rng.uniform(0, 6.28), main=main))
    for i in range(nstem):
        f = math.sqrt((i + 0.3) / nstem) if i else 0.0
        az = a0 + i * GA + rng.normal(0, 0.2)
        o, out = dirh(az) * R * 0.5 * f, dirh(az + rng.normal(0, 0.35))
        h = H * (1 - (1 - hmin) * f) * (rng.uniform(0.9, 1.0) if i else 1.0)
        pts = stalk_pts(o, out, math.radians(lean[0] + (lean[1] - lean[0]) * f + rng.normal(0, 3)), h, bow=rng.uniform(0.05, 0.18), n=5, side=rng.normal(0, 0.04))
        stems.append(dict(pts=pts, r=(r0 * (1 - 0.3 * f), r0 * 0.42), out=out))
        holes.append((o[0], o[2], dimple[0], -dimple[1]))
        tip(pts, True)
        for k in range(nside):
            fb, baz = rng.uniform(0.35, 0.8), az + (1 if k % 2 else -1) * rng.uniform(0.5, 1.5)
            sp = stalk_pts(along(pts, fb), dirh(baz), math.radians(rng.uniform(20, 50)), h * (1 - fb) * rng.uniform(0.6, 1.0) + 0.05, bow=0.1, n=3)
            sides.append(dict(pts=sp, r=(r0 * 0.5, r0 * 0.3), out=dirh(baz)))
            tip(sp, False)
    every_ = stems + sides
    for _ in range(nsnow):
        st = every_[int(rng.integers(len(every_)))]
        r = rng.uniform(0.012, 0.021)
        snows.append(dict(c=along(st["pts"], rng.uniform(0.3, 0.85)) + UP * r * 0.5, r=r))
    for i in range(ncat):
        st = every_[int(rng.integers(len(every_)))]
        f = rng.uniform(0.4, 0.95)
        a, b = along(st["pts"], f), along(st["pts"], min(1.0, f + 0.05))
        t = unit(b - a) if np.linalg.norm(b - a) > 1e-6 else UP
        sd = unit(np.cross(t, dirh(rng.uniform(0, 6.28)) + UP * 0.01))
        cats.append(dict(c=a + sd * 0.007 + t * 0.006, up=unit(t + sd * 0.35)))
    return dict(R=R, lob=lob, H0=H0, stems=stems, sides=sides, tips=tips, holes=holes, snows=snows, cats=cats, **kind)


def shrub(sk, lod):
    mb = MeshBuilder()
    skin(mb, lod, sk["R"], sk["lob"], hill(sk["H0"], sk["holes"] if lod == "" else ()))
    for i, st in enumerate(sk["stems"]):
        if lod != "_far" or i % sk["far_stems"] == 0:
            stalk(mb, st["pts"], st["r"], lod, sk["stem"], st["out"], sides=sk["nsides"], tube=sk["tube"], wk=sk["far_wk"])
    for i, st in enumerate(sk["sides"]):
        if lod == "":
            gtube(mb, st["pts"], list(np.linspace(st["r"][0], st["r"][1], 3)), 3, sk["stem"], 0.3, 1.0)
        elif lod == "_mid" and i % sk["mid_sides"] == 0:
            strip(mb, st["pts"][0], st["pts"][-1], (st["r"][0] + st["r"][1]) * 1.4, st["out"], mid_of(sk["stem"], 0.5, 0.7))
    k, nt = {"": 1.0, "_mid": 1.3, "_far": 1.9}[lod], len(sk["tips"])
    for i, tp in enumerate(sk["tips"]):
        if lod == "_far" and i % every(nt, sk["far_tips"]):
            continue
        e1, e2 = perp(tp["d"], dirh(tp["spin"]))
        L = tp["L"] * k
        piece(mb, tp["p"] - tp["d"] * L * 0.1, tp["d"], e1, L, L * sk["wk"], sk["spray"][tp["var"]], droop=0.0, rows=2, flip=i % 2 == 1)
        if lod == "":
            piece(mb, tp["p"] - tp["d"] * L * 0.1, tp["d"], e2, L, L * sk["wk"], sk["spray"][1 - tp["var"]], droop=0.0, rows=2)
    for i, sn in enumerate(sk["snows"]):
        if lod == "":
            orb(mb, sn["c"], sn["r"], mid_of(SN_TOP, 0.4), sides=6, tall=0.7, spin=i)
        elif lod == "_mid" and i % 2 == 0:
            orb(mb, sn["c"], sn["r"] * 1.2, mid_of(SN_TOP, 0.4), sides=3, tall=0.7, spin=i)
    for i, ct in enumerate(sk["cats"]):
        if lod == "":
            orb(mb, ct["c"], 0.0048, WI_CATKIN, up=ct["up"], sides=5, tall=1.7, spin=i)
        elif lod == "_mid" and i % 2 == 0:
            strip(mb, ct["c"] - ct["up"] * 0.009, ct["c"] + ct["up"] * 0.011, 0.012, dirh(i * GA), mid_of(WI_CATKIN, 0.8, 0.6), fx=(0.1, 0.9))
    return mb


BIRCH = dict(stem=BN_STEM, spray=BN_SPRAY, wk=0.62, nsides=4, tube=False, mid_sides=2, far_stems=2, far_tips=14, far_wk=2.2)
WILLOW = dict(stem=WI_STEM, spray=WI_SPRAY, wk=0.5, nsides=5, tube=True, mid_sides=1, far_stems=1, far_tips=14, far_wk=1.5)


# ----------------------------------------------------------------------------------------------
# a sedge tussock's dead tops
# ----------------------------------------------------------------------------------------------
def sedge_skel(seed, R, H0, ntuft, nblade, wind):
    """A hummock of snow; out of its top tufts of dry blades and single blades, all arched over down the wind."""
    rng = np.random.default_rng(seed)
    lob = lobs(rng, 0.1)
    hf = hill(H0, power=0.8)

    def bl(q, L, wk):
        az = rng.uniform(0, 6.28)
        x, z = R * q * math.cos(az), R * q * math.sin(az)
        out = dirh(wind + rng.normal(0, 0.4))
        el0 = math.radians(rng.uniform(4, 26))
        p0 = np.array([x, max(hf(x, z, q) - 0.015, 0.0), z])
        return dict(ctl=arch(rng, p0, out, el0, el0 + math.radians(rng.uniform(25, 70)), L), out=out, w=L * wk, roll=rng.normal(0, 0.3), var=int(rng.integers(2)))
    tufts = [bl(0.5 * math.sqrt((i + 0.2) / ntuft) if i else 0.0, rng.uniform(0.24, 0.4) if i else 0.42, 0.5) for i in range(ntuft)]
    blades = [bl(0.6 * math.sqrt(rng.random()), rng.uniform(0.2, 0.4), 0.2) for _ in range(nblade)]
    return dict(R=R, lob=lob, hf=hf, tufts=tufts, blades=blades)


def sedge(sk, lod):
    mb = MeshBuilder()
    skin(mb, lod, sk["R"], sk["lob"], sk["hf"])
    nt = len(sk["tufts"])
    for i, lf in enumerate(sk["tufts"]):
        if lod == "" or (lod == "_mid" and i % 2 == 0) or (lod == "_far" and i % every(nt, 13) == 0):
            lamina(mb, lf, lod, SE_TUFT[lf["var"]], far_k=1.5, rows=4, cols=3, mid=(3, 2), mid_k=1.2, fold=0.25)
    for i, lf in enumerate(sk["blades"]):
        if lod == "" or (lod == "_mid" and i % 5 == 0):
            lamina(mb, lf, lod, SE_BLADE[lf["var"]], rows=4, cols=2, mid=(3, 2), mid_k=1.5, fold=0.0)
    return mb


# ----------------------------------------------------------------------------------------------
# a juniper under snow
# ----------------------------------------------------------------------------------------------
def junipersnow_skel(seed, R, npil, nedge, nfree, nstem):
    """Snow over the ground; on the juniper's branches pillows of it, the biggest in the middle; prickly shoots
    out from under every pillow's edge, and standing between the pillows; a few bare branches from the middle out."""
    rng = np.random.default_rng(seed)
    lob, a0 = lobs(rng, 0.12), rng.uniform(0, 6.28)
    pils, sprigs, stems = [], [], []

    def sprig(p, d):
        L = rng.uniform(0.09, 0.14)
        sprigs.append(dict(p=p, d=unit(d), L=L, var=int(rng.integers(2)), spin=rng.uniform(0, 6.28), bend=rng.uniform(-0.1, 0.12)))
    for i in range(npil):
        f = math.sqrt(i / npil)
        rx = rng.uniform(0.19, 0.25) * (1 - 0.3 * f)
        pl = dict(c=dirh(a0 + i * GA) * R * 0.56 * f + UP * rng.uniform(0.035, 0.07), rx=rx, rz=rx * rng.uniform(0.75, 0.95), h=rx * rng.uniform(0.55, 0.75), yaw=rng.uniform(0, 3.14), lob=lobs(rng, 0.1))
        pils.append(pl)
        ex, ez = dirh(pl["yaw"]), dirh(pl["yaw"] + math.pi / 2)
        for k in range(nedge):
            a = 2 * math.pi * (k + rng.random()) / nedge
            o = ex * pl["rx"] * math.cos(a) + ez * pl["rz"] * math.sin(a)
            sprig(pl["c"] + o * 0.8 + UP * pl["h"] * rng.uniform(0.0, 0.2), unit(o) + UP * rng.uniform(-0.15, 0.7) + rng.normal(0, 0.2, 3))
    for i in range(nfree):
        az = rng.uniform(0, 6.28)
        sprig(dirh(az) * R * rng.uniform(0.25, 0.82) + UP * 0.03, UP * rng.uniform(0.4, 1.0) + dirh(az + rng.normal(0, 0.5)) * rng.uniform(0.2, 0.9))
    for i in range(nstem):
        az = a0 + 1.0 + i * 2 * math.pi / nstem + rng.normal(0, 0.2)
        stems.append([dirh(az + 0.2 * math.sin(j + i)) * R * (0.06 + 0.7 * j / 3) + UP * (0.035 + 0.02 * j + (0.07 if j == 3 else 0.0)) for j in range(4)])
    return dict(R=R, lob=lob, pils=pils, sprigs=sprigs, stems=stems)


def junipersnow(sk, lod):
    mb = MeshBuilder()
    skin(mb, lod, sk["R"], sk["lob"], hill(0.05))
    spec = {"": None, "_mid": (6, ((0.0, 1.0), (0.6, 0.86), (1.0, 0.3), (0.82, 0.0))), "_far": (4, ((0.0, 1.0), (0.75, 0.7), (1.0, 0.08)))}[lod]
    for i, pl in enumerate(sk["pils"]):
        if lod != "_far" or i < 3:
            kk = 1.0 if lod != "_far" else 1.25
            pillow(mb, pl["c"], pl["rx"] * kk, pl["rz"] * kk, pl["h"], lod, pl["lob"], pl["yaw"], spec=spec)
    if lod == "":
        for pts in sk["stems"]:
            gtube(mb, pts, [0.011, 0.009, 0.007, 0.005], 4, JU_STEM, 0.0, 1.0)
    step, k = {"": (1, 1.0), "_mid": (3, 1.5), "_far": (13, 2.3)}[lod]
    for i, sp in enumerate(sk["sprigs"]):
        if i % step:
            continue
        e1, e2 = perp(sp["d"], dirh(sp["spin"]) + UP * 0.01)
        base, L = sp["p"] - sp["d"] * 0.012 * k, sp["L"] * k
        piece(mb, base, sp["d"], e1, L, L * 0.75, JU_SPRIG[sp["var"]], droop=sp["bend"], rows=3 if lod == "" else 2)
        if lod == "":
            piece(mb, base, sp["d"], e2, L, L * 0.75, JU_SPRIG[1 - sp["var"]], droop=0.0, rows=2)
    return mb


# ----------------------------------------------------------------------------------------------
# Labrador tea
# ----------------------------------------------------------------------------------------------
def ledum_skel(seed, R, H, nshoot, nleaf):
    """Shoots out of the snow, leaning every way; up the upper half of each its leaves, round it, the lower ones
    hanging, those at its end standing off it."""
    rng = np.random.default_rng(seed)
    lob, a0 = lobs(rng, 0.1), rng.uniform(0, 6.28)
    shoots, holes = [], []
    for i in range(nshoot):
        f = math.sqrt((i + 0.3) / nshoot) if i else 0.0
        az = a0 + i * GA + rng.normal(0, 0.2)
        o, out = dirh(az) * R * 0.55 * f, dirh(az + rng.normal(0, 0.5))
        h = H * (1 - 0.42 * f) * (rng.uniform(0.9, 1.0) if i else 1.0)
        pts = stalk_pts(o, out, math.radians(4 + 30 * f + rng.normal(0, 4)), h, bow=rng.uniform(0.08, 0.22), n=4, side=rng.normal(0, 0.05))
        leaves, z0 = [], rng.uniform(0, 6.28)
        for k in range(nleaf):
            g = (k + 0.5) / nleaf
            fl = 0.42 + 0.58 * g
            b, lz = along(pts, fl) + (pts[-1] - pts[0]) * 0.0, z0 + k * GA
            i0 = min(int(fl * 3), 2)
            b = pts[i0] + (pts[i0 + 1] - pts[i0]) * (fl * 3 - i0)
            el = math.radians(128 - 85 * smoothstep(0.65, 1.0, g) + rng.normal(0, 14))  # (from upright: over 90, it hangs)
            d = dirh(lz) * math.sin(el) + UP * math.cos(el)
            nr = unit(UP * math.sin(el) - dirh(lz) * math.cos(el))
            leaves.append(dict(p=b, d=d, nr=nr, L=rng.uniform(0.03, 0.05), under=rng.random() < 0.38, bend=rng.uniform(-0.3, 0.05)))
        shoots.append(dict(pts=pts, r=(0.0034, 0.002), out=out, leaves=leaves, spin=rng.uniform(0, 6.28)))
        holes.append((o[0], o[2], 0.03, -0.012))
    return dict(R=R, lob=lob, shoots=shoots, holes=holes)


def ledum(sk, lod):
    mb = MeshBuilder()
    skin(mb, lod, sk["R"], sk["lob"], hill(0.04, sk["holes"] if lod == "" else ()))
    for i, sh in enumerate(sk["shoots"]):
        pts = sh["pts"]
        if lod == "":
            gtube(mb, pts, list(np.linspace(sh["r"][0], sh["r"][1], 4)), 4, LE_STEM, 0.0, 1.0)
            for lf in sh["leaves"]:
                leaf4(mb, lf["p"], lf["d"], lf["nr"], lf["L"], lf["L"] * 0.24, LE_LEAF[int(lf["under"])], bend=lf["bend"], cup=0.5)
            continue
        if lod == "_mid" or i % 2 == 0:
            strip(mb, pts[0], pts[1], 0.008 if lod == "_mid" else 0.014, sh["out"], mid_of(LE_STEM, 0.5, 0.3))
        a = pts[1] - (pts[2] - pts[1]) * 0.1  # the shoot's upper part whole: its picture, on two crossed cards (far off, on one)
        d = unit(pts[-1] - a)
        L = float(np.linalg.norm(pts[-1] - a)) * 1.12
        e1, e2 = perp(d, dirh(sh["spin"]))
        k = 1.0 if lod == "_mid" else 1.5
        piece(mb, a, d, e1, L, L * 0.375 * k, LE_SHOOT, droop=0.0, rows=2, fyr=(0.3, 1.0))
        if lod == "_mid":
            piece(mb, a, d, e2, L, L * 0.375, LE_SHOOT, droop=0.0, rows=2, flip=True, fyr=(0.3, 1.0))
    return mb


# ----------------------------------------------------------------------------------------------
# a boulder under snow; a stump under snow
# ----------------------------------------------------------------------------------------------
LEE = 0.0  # (before a boulder is turned: the side its lichen is painted on; the wind comes from the other)


def snowstone_skel(seed, D, hk, var, T0):
    """The Alps' cobble, bigger; on it a pillow of snow, thick on its top, further down its windward side than its
    lee; about it a skin of snow, drifted up to the pillow on the windward side, scooped out round the lee."""
    sk = ag.cobble_skel(seed, D, hk, ST_ROCK[var])
    rng = np.random.default_rng(seed + 1)
    sk.update(D=D, T0=T0, lob=lobs(rng, 0.1), R=D * 0.5 + 0.42, top=float(sk["cy"] + sk["sc"][1]))
    return sk


def snowstone(sk, lod):
    mb = MeshBuilder()
    N, nr = {"": (24, 9), "_mid": (12, 6), "_far": (6, 3)}[lod]
    P, run, _ = ag.cobble_grid(sk, N, nr)
    surf(mb, P, [[cuv(sk["cell"], 0.5 + 0.48 * run[i][j % N] * math.cos(2 * math.pi * j / N), 0.5 + 0.48 * run[i][j % N] * math.sin(2 * math.pi * j / N)) for j in range(N + 1)] for i in range(nr)], hint=UP, wrap=True)
    Np, fs = {"": (24, [0.0, 0.2, 0.4, 0.58, 0.74, 0.86, 0.94, 1.0]), "_mid": (10, [0.0, 0.45, 0.8, 1.0]), "_far": (6, [0.0, 0.62, 1.0])}[lod]
    c0, cell, D = np.array([0.0, sk["cy"], 0.0]), mid_of(SN_TOP, 0.8), sk["D"]
    P = []
    for f in fs:
        row = []
        for j in range(Np):
            th = 2 * math.pi * j / Np
            w = 0.5 - 0.5 * math.cos(th - LEE)  # (1 to windward)
            p = ag.cobble_pt(sk, f * (0.95 + 0.85 * w), th)
            out = unit(p - c0)
            q = p - out * 0.02 if f >= 1 else p + unit(out * 0.55 + UP * 0.45) * sk["T0"] * (0.6 + 0.4 * w) * (1 - f ** 4) ** 0.6
            q[1] = max(q[1], 0.004)
            row.append(q)
        P.append(row)
    surf(mb, P, [[cuv(cell, 0.5 + 0.48 * row[j % Np][0] / (D * 0.75), 0.5 + 0.48 * row[j % Np][2] / (D * 0.75)) for j in range(Np + 1)] for row in P], hint=[[p - c0 for p in row] for row in P], wrap=True)
    R, aw = sk["R"], LEE + math.pi - sk["yaw"]  # (where the wind comes from, the boulder turned)
    q_in = D * 0.34 / R

    def hf(x, z, q):
        w = 0.5 + 0.5 * math.cos(math.atan2(z, x) - aw)
        return sk["top"] * 0.5 * w ** 1.5 * (1 - float(smoothstep(q_in, 0.82, q))) + 0.012 + 0.05 * (1 - w) ** 2 * math.exp(-((q - 0.64) / 0.1) ** 2 / 2)
    skin(mb, lod, R, sk["lob"], hf, spec=ring_spec(lod, q_in), taper=0.75)
    return mb


def snowstump_skel(seed, r0, hs, wind):
    rng = np.random.default_rng(seed)
    return dict(r0=r0, hs=hs, wind=wind, R=0.6, lob=lobs(rng, 0.1), plob=lobs(rng, 0.08), ph=rng.uniform(0, 6.28), yaw=rng.uniform(0, 3.14))


def snowstump(sk, lod):
    """The stump: a tube, wider and buttressed at its foot. On it a tall cap of snow, overhanging it all round.
    About it a skin of snow, drifted up its windward side."""
    mb = MeshBuilder()
    r0, hs, wind = sk["r0"], sk["hs"], sk["wind"]
    N, ys = {"": (14, [0.0, 0.05, 0.12, 0.25, hs]), "_mid": (8, [0.0, 0.1, hs]), "_far": (5, [0.0, hs])}[lod]
    P = []
    for y in ys:
        k = 1.0 + 0.5 * (1 - float(smoothstep(0.0, 0.16, y))) - 0.03 * y / hs
        b = 0.14 * (1 - float(smoothstep(0.0, 0.14, y)))
        P.append([dirh(a) * r0 * k * (1 + b * math.cos(4 * a + sk["ph"])) + UP * y for a in (2 * math.pi * j / N for j in range(N))])
    surf(mb, P, [[cuv(SP_WOOD, j / N, y / hs) for j in range(N + 1)] for y in ys], hint=[[p * [1, 0, 1] for p in row] for row in P], wrap=True)
    spec = {"": (18, PILLOW[""][1]), "_mid": None, "_far": None}[lod]
    pillow(mb, -dirh(wind) * 0.025 + UP * (hs - 0.03), r0 * 1.8, r0 * 1.65, 0.3, lod, sk["plob"], sk["yaw"], spec=spec)
    R = sk["R"]
    q_in = r0 * 0.8 / R

    def hf(x, z, q):
        w = 0.5 + 0.5 * math.cos(math.atan2(z, x) - wind)
        return 0.22 * w ** 1.5 * (1 - float(smoothstep(q_in, 0.78, q))) + 0.035 * max(0.0, 1 - q * q)
    skin(mb, lod, R, sk["lob"], hf, spec=ring_spec(lod, q_in), taper=0.75)
    return mb


# ----------------------------------------------------------------------------------------------
# a reindeer's tracks
# ----------------------------------------------------------------------------------------------
def hooftrack_skel(seed):
    return dict()


def hooftrack(sk, lod):
    """A strip of snow a hair proud of the ground along its middle (so that it is not lost in it), its edge cut
    out by its skin; the prints pressed down into that, the kicked-up snow on it. Lower down softer, far off flat."""
    mb = MeshBuilder()
    zn = [-0.25, -0.19, -0.145] + [round(-0.12 + 0.02 * i, 3) for i in range(13)] + [0.145, 0.19, 0.25]
    xs, zs, deep = {"": (np.linspace(-HT_X, HT_X, 77), zn, 1.0), "_mid": (np.linspace(-HT_X, HT_X, 31), [-0.25, -0.13, -0.07, 0.0, 0.07, 0.13, 0.25], 0.6),
                    "_far": (np.linspace(-HT_X, HT_X, 9), [-0.25, -0.1, 0.1, 0.25], 0.0)}[lod]
    X, Z = np.meshgrid(xs, np.array(zs) * HT_Z / 0.25, indexing="ij")
    d, up = hoof_field(X, Z)
    bd = np.minimum(HT_X - np.abs(X), HT_Z - np.abs(Z))
    rise = smoothstep(0.0, 0.1, bd)
    Y = np.where((np.abs(X) > HT_X - 1e-9) & (np.abs(Z) > HT_Z - 1e-9), 0.0, 0.003 + rise * (0.025 * (1 - 0.92 * deep * d) + 0.009 * deep * up))
    surf(mb, np.stack([X, Y, Z], -1), [[cuv(HT_TOP, X[i, j] / (2 * HT_X) + 0.5, Z[i, j] / (2 * HT_Z) + 0.5) for j in range(len(zs))] for i in range(len(xs))], hint=UP)
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "sprucesnowgeo_0": (sprucesnow_skel, sprucesnow, 7101, dict(R=0.58, H=0.01, ntip=34, nbark=14, nbryo=2, ncone=4, ntwig=2, var=0)),
    "sprucesnowgeo_1": (sprucesnow_skel, sprucesnow, 7112, dict(R=0.6, H=0.01, ntip=48, nbark=10, nbryo=1, ncone=2, ntwig=6, var=1)),
    "feedcratergeo_0": (crater_skel, crater, 7201, dict(R=0.92, ncush=9, nsprig=16, npock=26)),
    "birchsnowgeo_0": (shrub_skel, shrub, 7301, dict(R=0.36, H=0.3, nstem=20, hmin=0.55, lean=(4, 42), r0=0.0036, nside=2, spray=(0.13, 0.19), nsnow=14, ncat=0, dimple=(0.025, 0.008), H0=0.045, kind=BIRCH)),
    "willowsnowgeo_0": (shrub_skel, shrub, 7401, dict(R=0.34, H=0.82, nstem=9, hmin=0.6, lean=(3, 24), r0=0.0075, nside=3, spray=(0.2, 0.27), nsnow=8, ncat=26, dimple=(0.04, 0.035), H0=0.06, kind=WILLOW)),
    "sedgesnowgeo_0": (sedge_skel, sedge, 7501, dict(R=0.38, H0=0.11, ntuft=34, nblade=80, wind=0.6)),
    "junipersnowgeo_0": (junipersnow_skel, junipersnow, 7601, dict(R=0.62, npil=6, nedge=14, nfree=20, nstem=5)),
    "ledumsnowgeo_0": (ledum_skel, ledum, 7701, dict(R=0.33, H=0.34, nshoot=15, nleaf=16)),
    "snowstonegeo_0": (snowstone_skel, snowstone, 7801, dict(D=1.15, hk=0.62, var=0, T0=0.24)),
    "snowstonegeo_1": (snowstone_skel, snowstone, 7812, dict(D=0.7, hk=0.78, var=1, T0=0.2)),
    "snowstumpgeo_0": (snowstump_skel, snowstump, 7901, dict(r0=0.15, hs=0.4, wind=2.4)),
    "hooftrackgeo_0": (hooftrack_skel, hooftrack, 8001, dict()),
}
_FULL, _SKEL = {}, {}


def _box(mb):
    v = np.array(mb.verts, float)
    return v.min(0), v.max(0)


def build(name, lod=""):
    """The model at one level. The full one lies or stands as it was made; the others are set into its bounding
    box (they are the same skeleton, so by little), so that all three have one origin and one size. (The feeding
    crater goes down from its origin: it alone is not held to y >= 0.)"""
    skel, emit, seed, par = KINDS[name]
    fin = (lambda mb: mb) if name.startswith(SUNK) else finish_plant
    if name not in _SKEL:
        _SKEL[name] = skel(seed, **par)
    sk = _SKEL[name]
    if name not in _FULL:
        _FULL[name] = _box(fin(emit(sk, "")))
    mb = fin(emit(sk, lod))
    if lod == "":
        return mb
    lo, hi = _box(mb)
    flo, fhi = _FULL[name]
    k = (fhi - flo) / np.maximum(hi - lo, 1e-9)
    assert 0.5 < k.min() and k.max() < 2.0, (name + lod, "does not fill the full model's box", k)
    mb.verts = [tuple(float(c) for c in (np.array(v) - lo) * k + flo) for v in mb.verts]
    return fin(mb)


ATLASES = {ATLAS: build_wintergeo_textures}
# For bu.check() and bu.load_model(): name -> (atlas, builder, triangle limit).
PLANTS = {name + lod: (ATLAS, (lambda name=name, lod=lod: build(name, lod)), budget(name, lod)[1]) for name in KINDS for lod in LODS}


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    # Each level inside its budget from below as well; the three levels of a model in one box; every model on the
    # snow's surface (the crater alone going down from it, and no more than the game lets a model: 12 cm); what
    # lies on the snow touching it all across its footprint, and no thicker than it may be.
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
            if (not -0.118 < box[lod][1] < -0.08) if name.startswith(SUNK) else box[lod][1] != 0.0:
                ok = False
                print("   FAIL: %s%s: its lowest point is at %.3f m" % (name, lod, box[lod][1]))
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
    # What they are for: the snow blue-white, about sRGB 240, never pure white and never grey; its edge broken up,
    # and what is left of it at its rim the ground's own snow; the litter nearly all snow, with needles on it; the
    # hoof track nearly all snow, blue in its prints; the crater's lichen pale grey-green, its floor mid-toned; the
    # birch red-brown, the willow grey-brown, its catkins silver; the sedge straw; the juniper dark green but no
    # part of it black; the Labrador tea leaf green above and rusty below; the granite and the stump's wood grey;
    # the Bryoria dark brown-grey, and not black either.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    cm = lambda r: wg.cell_mean(r, alb, mask)

    def part(r, fn):  # (the share of a cell's opaque texels that fn is true of)
        a, m = alb[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4], mask[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4]
        return float(fn(a[m]).mean())
    dark = lambda r: part(r, lambda a: a.sum(-1) < 150)
    white = lambda r: part(r, lambda a: a.min(-1) >= 254)
    cover = lambda r: float(mask[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4].mean())
    upper = lambda r: (r[0], r[1], r[2], (r[1] + r[3]) // 2)  # (an edge's outer half)
    snow = np.asarray(SNOW, np.float64) * 255
    snowy = lambda m, r: m.min() > 226 and m.max() < 252 and 3 < m[2] - m[0] < 24 and white(r) < 0.01
    sn, sf, st, se, ht = cm(SN_TOP), cm(upper(SN_FRINGE)), cm(SS_TOP[0]), cm(upper(SS_FRINGE[0])), cm(HT_TOP)
    li, fl, cr, bs, bsp, ws, wc = cm(FC_LICHEN), cm(FC_FLOOR), cm(FC_CROW), cm(BN_STEM), cm(BN_SPRAY[0]), cm(WI_STEM), cm(WI_CATKIN)
    tu, ju, lt, lr, ro, wd, br, co, tp = cm(SE_TUFT[0]), cm(JU_SPRIG[0]), cm(LE_LEAF[0]), cm(LE_LEAF[1]), cm(ST_ROCK[0]), cm(SP_WOOD), cm(SS_BRYO), cm(SS_CONE), cm(SS_TIP[0])
    for what, m, good in (("snow", sn, snowy(sn, SN_TOP)),
                          ("snow's rim", sf, np.abs(sf - snow).sum() < 14 and white(SN_FRINGE) < 0.01 and cover(SN_FRINGE) < 0.75 and cover((SN_FRINGE[0], SN_FRINGE[1], SN_FRINGE[2], SN_FRINGE[1] + 50)) < 0.15),
                          ("spruce litter", st, st.min() > 205 and st[2] > st[0] and 0.02 < part(SS_TOP[0], lambda a: a.sum(-1) < 560) < 0.35 and dark(SS_TOP[0]) < 0.01),
                          ("litter's rim", se, np.abs(se - snow).sum() < 20 and cover(SS_FRINGE[0]) < 0.75 and cover((SS_FRINGE[0][0], SS_FRINGE[0][1], SS_FRINGE[0][2], SS_FRINGE[0][1] + 50)) < 0.15),
                          ("hoof track", ht, ht.min() > 218 and ht[2] > ht[0] + 5 and 0.015 < part(HT_TOP, lambda a: a[:, 2] - a[:, 0] > 30) < 0.25 and dark(HT_TOP) == 0 and white(HT_TOP) < 0.01),
                          ("reindeer lichen", li, li[1] >= li[0] and li[1] > li[2] + 12 and li.sum() > 540), ("crater's floor", fl, 380 < fl.sum() < 660 and dark(FC_FLOOR) < 0.02),
                          ("crowberry", cr, cr[1] > cr[0] and cr[1] > cr[2] * 1.25 and cr.sum() > 220 and dark(FC_CROW) < 0.05),
                          ("birch stem", bs, bs[0] > bs[1] * 1.3 and bs[1] > bs[2] and 250 < bs.sum() < 420 and dark(BN_STEM) < 0.02), ("birch twigs", bsp, bsp[0] > bsp[1] * 1.2 and bsp.sum() > 260 and dark(BN_SPRAY[0]) < 0.05),
                          ("willow stem", ws, ws[0] > ws[1] > ws[2] and ws[0] - ws[2] < 70 and ws.sum() > 320 and dark(WI_STEM) < 0.02), ("willow catkin", wc, wc.min() > 170),
                          ("sedge", tu, tu[0] > tu[1] > tu[2] and tu.sum() > 430 and tu[2] < 0.75 * tu[0]),
                          ("juniper", ju, ju[1] > ju[0] * 1.1 and ju[1] > ju[2] * 1.15 and 220 < ju.sum() < 480 and dark(JU_SPRIG[0]) < 0.05),
                          ("ledum leaf", lt, lt[1] > lt[0] and lt[1] > lt[2] * 1.3 and 220 < lt.sum() < 400 and dark(LE_LEAF[0]) < 0.03), ("ledum leaf's underside", lr, lr[0] > lr[1] * 1.3 and lr[1] > lr[2] * 1.2 and lr.sum() > 300),
                          ("granite", ro, abs(ro[0] - ro[2]) < 30 and 380 < ro.sum() < 560 and dark(ST_ROCK[0]) < 0.01), ("stump's wood", wd, abs(wd[0] - wd[2]) < 40 and wd.sum() > 360 and dark(SP_WOOD) < 0.01),
                          ("bryoria", br, br[0] > br[1] > br[2] and 220 < br.sum() < 380 and dark(SS_BRYO) < 0.08), ("spruce cone", co, co[0] > co[1] > co[2] and co.sum() > 320),
                          ("spruce twig tip", tp, tp[1] > tp[2] * 1.25 and tp.sum() > 230 and dark(SS_TIP[0]) < 0.05)):
        print("%-22s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"sprucesnowgeo": (-58, 38), "feedcratergeo": (-58, 34), "birchsnowgeo": (-58, 16), "willowsnowgeo": (-58, 12), "sedgesnowgeo": (-58, 16), "junipersnowgeo": (-58, 22), "ledumsnowgeo": (-58, 16),
        "snowstonegeo": (-58, 18), "snowstumpgeo": (-58, 16), "hooftrackgeo": (-58, 40)}
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("sprucesnowgeo_0", "sprucesnowgeo_1"), 38, 0.15), (("hooftrackgeo_0",), 42, 0.15), (("feedcratergeo_0", "snowstumpgeo_0"), 30, 0.15), (("snowstonegeo_0", "snowstonegeo_1"), 20, 0.15),
    (("junipersnowgeo_0", "sedgesnowgeo_0"), 22, 0.15), (("birchsnowgeo_0", "ledumsnowgeo_0"), 16, 0.15), (("willowsnowgeo_0",), 14, 0.2),
]


def snowfield(sc):
    """Snow under them, and Lapland's low sun on it: golden-pink, from one side."""
    import bpy
    import mathutils
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.82, 0.87, 0.94, 1)
    sun = bpy.data.objects.get("sun")
    if sun is not None:
        sun.rotation_euler = (math.radians(70), 0, math.radians(-40))
        sun.data.color = (1.0, 0.84, 0.72)
        sun.data.energy = 2.4
    sc.view_settings.exposure = -0.7
    # (The feeding crater goes down from its origin: a hole in the preview's ground under it, so that its pit shows.)
    ground = next((o for o in sc.objects if o.type == "MESH" and o.data.materials and o.data.materials[0].name.startswith("ground")), None)
    for ob in list(sc.objects):
        if ob.type != "MESH" or ob is ground or ground is None:
            continue
        pts = [ob.matrix_world @ mathutils.Vector(c) for c in ob.bound_box]
        if min(q.z for q in pts) < -0.05:
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.37, depth=1.0, location=((min(q.x for q in pts) + max(q.x for q in pts)) / 2, (min(q.y for q in pts) + max(q.y for q in pts)) / 2, 0.0))
            cyl = bpy.context.object
            cyl.hide_render = True
            mod = ground.modifiers.new("pit", "BOOLEAN")
            mod.operation, mod.object = "DIFFERENCE", cyl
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
        path = "/tmp/wintergeo_row_%s.png" % kinds[0]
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
        build_wintergeo_textures()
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
        bu.PLANTS, wg.woodland = PLANTS, snowfield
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
