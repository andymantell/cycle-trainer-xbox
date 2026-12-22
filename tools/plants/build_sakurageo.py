# build_sakurageo.py - the small things of a Japanese valley's ground in the week the cherries flower (the avenues
# along road and river, the sugi on the hills, the paddies not yet flooded) as real geometry, for where the rider is
# close enough (1 to 10 m, at a cyclist's eye height) to see a picture on a card for what it is. After photographs of
# each (iNaturalist, Japan):
#   petalgeo_0/1        fallen Somei-yoshino petals: a scatter 1.2 - 1.4 m across of pale pink-white single petals
#                       (their ends notched) lying on the ground, thick in its middle, thinning to single petals
#                       round it; nowhere a centimetre thick. _1 a little pinker, a few whole fallen flowers and
#                       calyx stalks in it. It lies flat: the game tilts it to the slope.
#   cedarlittergeo_0    the floor under sugi: a patch about 1 m across of shed russet-brown sprays (awl needles all
#                       along them) and small round cones, lying flat; its edge broken, the last sprays single.
#   sasageo_0/1         kumazasa, dwarf bamboo: thin culms, at each one's end a hand of broad lance-shaped leaves,
#                       many with the pale dried margin winter leaves them. _0 a clump, 0.75 m; _1 lower and wider.
#   fukigeo_0           Japanese butterbur (Petasites japonicus): big round kidney-shaped leaves, 22 - 38 cm across,
#                       on long stalks, 40 - 65 cm; at its foot two fukinoto, pale green-cream buds in their bracts.
#   horsetailgeo_0      field horsetail: a patch 0.4 m across of green sterile stems, 20 - 40 cm, whorls of thin
#                       branches up them; a few tsukushi among them, pale brown shoots ending in a cone.
#   gengegeo_0          Chinese milk vetch (renge, Astragalus sinicus), the spring paddy's flower: a carpet 0.6 m
#                       across of low pinnate leaves; heads of pink-magenta pea flowers in a whorl on 10 - 25 cm stalks.
#   violetgeo_0         Viola mandshurica: a tuft 15 cm across of narrow long-stalked leaves; deep violet flowers.
#   paintedferngeo_0    Japanese painted fern (Athyrium niponicum): a clump, 40 - 60 cm, of arching silvery
#                       grey-green fronds, their midribs wine red.
#   mossstonegeo_0      a rounded granite stone, 45 cm, half in the ground, its top thick with bright yellow-green
#                       feathery moss (Hypnum) that hangs a little over its sides.
#   dayflowergeo_0      Asiatic dayflower (Commelina communis): a sprawl 35 cm across of jointed stems and
#                       lance-shaped leaves; small bright blue flowers of two petals.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump:
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles; 3000 at most)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "sakurageo". Skins the geometry is wrapped in (stalks, strap leaves, petals, a cone, the stone and its
# moss), and cut-out cells where the detail is finer than triangles can afford: the petals and the litter looked
# down on (and each one's edge, thinning to nothing), a sugi spray, a pinna and a whole frond, a horsetail's whorl
# and its whole stem, a milk vetch leaf, a sprig of moss, the butterbur's leaf; and, for the lower levels, whole flowers.
# The game's grass stands knee high (0.4 - 0.5 m): only the butterbur and the dwarf bamboo stand clear of it; the
# rest are for where it is short or there is none (the road's edge, the paddies' banks, under the trees).
# What lies on the ground is cut out, not a mat: the ground shows between its petals and its sprays, most at its rim.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_sakurageo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_sakurageo.py textures     # only the atlas
#     python3 -I tools/plants/build_sakurageo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_sakurageo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_sakurageo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_sakurageo.py lineup       # only the line-up
#     python3 -I tools/plants/build_sakurageo.py models previews fukigeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{petalgeo_0/1,cedarlittergeo_0,sasageo_0/1,fukigeo_0,horsetailgeo_0,gengegeo_0,violetgeo_0,
#                         paintedferngeo_0,mossstonegeo_0,dayflowergeo_0}{,_mid,_far}.glb
#     game/assets/plants/textures/sakurageo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, sakurageo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_medgeo.py (whose mat the petals' and the litter's is, and whose shoot the sugi spray),
# build_canyongeo.py, build_meadowgeo.py (whose pea the milk vetch's florets are), build_moorgeo.py,
# build_alpinegeo.py (whose cobble the stone is) and build_woodgeo.py (whose fern the painted fern follows): Y up,
# metres, origin at the base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material
# "plant:sakurageo", no images embedded, baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX
# normal maps, UVs inside [0,1] and kept inside their cells (the lower levels' skins to a smaller middle). Smooth
# normals. The petals and the litter touch y = 0 all round their footprints. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
import build_alpinegeo as ag  # noqa: E402  (the cobble, its granite, leaf4(), ball())
import build_meadowgeo as md  # noqa: E402  (quad(), every(), pea(), orb())
import build_medgeo as mg  # noqa: E402  (mat(), shoot(), along(), tilted())
from build_plants import Canvas, MeshBuilder, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import PAD, _d, blade, blit, cell_canvas, cubic, cuv, dirh, disc, fill, gauss, gtube, leaf_frame, mid_of, perp, piece, ramp, spindle, strip, surf  # noqa: E402
from build_woodfloor2 import fcoef, mx, over, px, streaks  # noqa: E402
from build_alpinegeo import dot, flat, nz, tri3  # noqa: E402
from build_moorgeo import arc, arch, cross2, stem_skin  # noqa: E402
from build_meadowgeo import every, quad  # noqa: E402
from build_canyongeo import Crust, knobs, rosette  # noqa: E402
from build_medgeo import along, mat, shoot, tilted  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "sakurageo"
LINEUP_COPY = "/mnt/project-files/sakurageo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LODS = ("", "_mid", "_far")
NEAR = {"petalgeo": (1000, 3000), "cedarlittergeo": (1000, 3000), "sasageo": (1000, 3000), "fukigeo": (800, 3000), "horsetailgeo": (800, 3000), "gengegeo": (800, 3000),
        "violetgeo": (400, 3000), "paintedferngeo": (800, 3000), "mossstonegeo": (600, 3000), "dayflowergeo": (500, 3000)}
FLAT = ("petalgeo", "cedarlittergeo")  # (these lie on the ground: their lowest points are at y = 0 all across them)
THIN = {"petalgeo": 0.01}  # (and these no thicker than this)
INSIDE = ()  # (none of these is a shrub whose far level is an outline inside the full model's box)
MOUND = ()  # (nor a mound under its middle)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Stalks (opaque; a cell's bottom is the part's base): a sasa culm, the butterbur's leaf stalk, a horsetail's green
# stem and its fertile shoot's, the milk vetch's, the violet's, the fern's wine-red stipe, the dayflower's.
SA_STEM = (0, 0, 32, 160)
FK_STEM = (32, 0, 64, 160)
HT_SKIN = (64, 0, 96, 160)
HT_FERT = (96, 0, 128, 160)
GE_STEM = (128, 0, 160, 160)
VI_STEM = (160, 0, 192, 160)
PF_STIPE = (192, 0, 224, 160)
DF_STEM = (224, 0, 256, 160)
# Strap leaves (opaque; the blade's foot at the bottom): sasa, green with a dried margin, and more of it dried;
# the violet's; the dayflower's.
SA_LEAF = [(256, 0, 304, 160), (304, 0, 352, 160)]
VI_LEAF = (352, 0, 400, 160)
DF_LEAF = (400, 0, 448, 160)
# Petals (cut out; the foot at the bottom): a cherry's, pale and pinker; a violet's upper and its lower (white at
# the throat, veined); a dayflower's; a milk vetch floret's (opaque). A horsetail's cone and a butterbur bract (opaque).
PT_PETAL = [(448, 0, 512, 80), (448, 80, 512, 160)]
VI_PETAL = [(512, 0, 576, 80), (512, 80, 576, 160)]
DF_PETAL = (576, 0, 640, 80)
GE_PETAL = (576, 80, 640, 160)
HT_CONE = (640, 0, 704, 80)
FK_BRACT = (640, 80, 704, 160)
# Looked down on or into: the butterbur's flower head (opaque); a horsetail's whorl; a sugi cone's skin (opaque);
# and, for the lower levels, a cherry flower, a violet, a dayflower, a milk vetch head; a fukinoto from the side.
FK_HEAD = (704, 0, 768, 64)
HT_WHORL = (704, 64, 768, 128)
CS_CONE = (768, 64, 832, 128)
PT_FLOWER = (768, 0, 832, 64)
VI_FLOWER = (832, 0, 896, 64)
DF_FLOWER = (896, 0, 960, 64)
GE_HEAD = (960, 0, 1024, 64)
FK_BUD = (896, 64, 960, 128)
PT_STALK = (832, 64, 864, 160)  # (a cherry's calyx and stalk: opaque)
# Cut out (the base at the bottom): a whole horsetail stem, older and younger; a fern's pinna; its whole frond's
# blade; a milk vetch leaf; a shed sugi spray.
HT_SHOOT = [(0, 160, 96, 384), (96, 160, 192, 384)]
PF_PINNA = [(192, 160, 256, 384), (256, 160, 320, 384)]
PF_FROND = [(320, 160, 432, 384), (432, 160, 544, 384)]
GE_LEAF = [(544, 160, 608, 320), (608, 160, 672, 320)]
CS_SPRAY = [(672, 160, 736, 384), (736, 160, 800, 384)]
# The butterbur's leaf looked down on (cut out; its stalk's end at the cell's middle, the notch towards the bottom).
FK_LEAF = (800, 160, 1024, 384)
# Looked down on (cut out, mirrored: they tile): fallen petals, pale and pinker; each one's edge (the patch at the
# bottom, single petals and then nothing at the top). A sprig of moss (cut out; the base at the bottom).
PT_TOP = [(0, 384, 224, 608), (224, 384, 448, 608)]
PT_FRINGE = [(448, 384, 672, 608), (672, 384, 896, 608)]
MS_FEATHER = [(896, 384, 960, 496), (960, 384, 1024, 496)]
# The sugi litter looked down on and its edge, likewise. The stone unrolled from its top (the cell's middle) to the
# ground (its rim), moss over its top; the moss alone, likewise, its rim ragged (cut out).
CL_TOP = (0, 608, 224, 832)
CL_FRINGE = (224, 608, 448, 832)
MS_ROCK = (448, 608, 672, 832)
MS_MOSS = (672, 608, 864, 800)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def uvgrid(sub):
    """A cell canvas's u (right) and v (up), 0..1, per pixel."""
    hh, ww = sub.a.shape
    return (np.broadcast_to(((np.arange(ww) + 0.5) / ww)[None, :], (hh, ww)).astype(np.float32),
            np.broadcast_to(1 - ((np.arange(hh) + 0.5) / hh)[:, None], (hh, ww)).astype(np.float32))


def cut(sub, a):
    """Cut a cell's canvas out by the field a (the canvas is premultiplied)."""
    sub.rgb *= a[..., None]
    sub.a *= a
    sub.hgt *= a
    sub.rough *= a


def obovate(u, v, notch=0.0, foot=0.45):
    """A petal's outline in its cell: narrow at the foot, broad and round past its middle; its end notched."""
    x, t = np.abs(u - 0.5) * 2, np.clip(v, 0, 1)
    wd = 0.95 * np.sin(math.pi * t ** 1.4) ** 0.45 * (foot + (1 - foot) * smoothstep(0.0, 0.5, t))
    return ((x < wd) & (v < 1 - notch + notch * smoothstep(0.0, 0.35, x))).astype(np.float32)


PT_WHITE = (rgb(253, 243, 244), rgb(250, 232, 238))
PT_PINK = (rgb(246, 222, 228), rgb(240, 200, 214))
PT_FOOT = (rgb(238, 190, 202), rgb(228, 160, 182))


def pt_col(rng, i):
    c = _mix(PT_WHITE[i], PT_PINK[i], rng.random())
    return c if rng.random() > 0.08 else _mix(c, rgb(226, 200, 180), 0.6)  # (a few gone over: bruised, buff)


def pt_stamp(sub, rng, p, L, c):
    """A fallen petal painted small: narrow at its foot, two round lobes at its end."""
    a = rng.uniform(0, 6.28)
    d, s, p = _d(a), _d(a + 1.5708), np.asarray(p, float)
    sub.capsule(p - d * L * 0.42, p + d * L * 0.12, L * 0.1, L * 0.33, _mix(c, PT_FOOT[1], 0.4), c, hamp=0.6, rough=0.55, shade=0.05)
    for sg in (-1, 1):
        dot(sub, p + d * L * 0.2 + s * sg * L * 0.15, L * 0.24, c, hamp=0.6, rough=0.55)


def pt_calyx(sub, rng, p, L):
    """A fallen calyx on its stalk: red-brown, the five sepals a star at its end."""
    a = rng.uniform(0, 6.28)
    q = np.asarray(p, float) + _d(a) * L
    sub.capsule(p, q, 0.8, 1.0, rgb(140, 110, 70), rgb(166, 92, 80), hamp=1.0, rough=0.6)
    for k in range(5):
        sub.capsule(q, q + _d(a + (k - 2) * 0.62) * 3.4, 1.0, 0.5, rgb(170, 84, 82), rgb(186, 104, 96), hamp=1.0, rough=0.6)


def paint_petals(cv, rng):
    for i, rect in enumerate(PT_PETAL):
        n1 = nz(rng, rect, 2.0, 2.0)

        def petal(u, v, i=i, n1=n1):  # nearly white, a pink flush; pinker at its foot; faint veins fanning
            c = mx(PT_WHITE[i], PT_PINK[i], 0.4 + 0.25 * n1)
            c = mx(c, PT_FOOT[i], smoothstep(0.4, 0.0, v))
            vein = np.sin((u - 0.5) * 2 * math.pi * 5 * (0.5 + v))
            return c * (1 - 0.03 * vein ** 2)[..., None], 0.7 * (1 - (2 * u - 1) ** 2) + 0.3 * vein, 0.55, obovate(u, v, 0.18)
        fill(cv, rect, petal)
    stem_skin(cv, rng, PT_STALK, [(0.0, rgb(138, 122, 72)), (0.6, rgb(160, 96, 78)), (1.0, rgb(182, 96, 92))], k=8, amp=0.08, rough=0.6)
    sub = cell_canvas(PT_FLOWER)  # a whole flower looked into: five notched petals a little apart, the eye red
    c0, R = np.array([32.0, 32.0]), 26.0
    for k in range(5):
        e, s = _d(0.3 + k * 2 * math.pi / 5), _d(0.3 + k * 2 * math.pi / 5 + 1.5708)
        c = pt_col(rng, 1)
        sub.capsule(c0 + e * R * 0.12, c0 + e * R * 0.62, R * 0.1, R * 0.3, PT_FOOT[1], c, hamp=0.8, rough=0.55, shade=0.0)
        for sg in (-1, 1):
            dot(sub, c0 + e * R * 0.72 + s * sg * R * 0.13, R * 0.22, c, hamp=0.8, rough=0.55)
    for k in range(14):
        dot(sub, c0 + _d(k * GA) * R * 0.2 * math.sqrt((k + 0.5) / 14), 1.1, _mix(rgb(206, 92, 110), rgb(236, 206, 120), rng.random()), hamp=1.5)
    blit(cv, sub, PT_FLOWER)
    for i, (top, edge) in enumerate(zip(PT_TOP, PT_FRINGE)):  # the scatter: nothing but petals, the ground between them
        w = top[2] - top[0]
        sub = cell_canvas(top)
        for k in range(540):
            pt_stamp(sub, rng, rng.uniform(11, w - 11, 2), rng.uniform(8.5, 10.5), pt_col(rng, i) * (0.9 + 0.1 * k / 540))
            if i == 1 and k % 36 == 20:
                pt_calyx(sub, rng, rng.uniform(26, w - 26, 2), rng.uniform(11, 16))
        blit(cv, sub, top)
        sub = cell_canvas(edge)  # (fewer and fewer up the cell: none in its top tenth)
        for k in range(540):
            p = rng.uniform(11, w - 11, 2)
            if rng.random() < max(0.0, 1 - (1 - p[1] / w) / 0.9) ** 1.6:
                pt_stamp(sub, rng, p, rng.uniform(8.5, 10.5), pt_col(rng, i) * (0.9 + 0.1 * k / 540))
        blit(cv, sub, edge)


def cs_brown(rng):
    return _mix(rgb(152, 88, 46), rgb(200, 132, 72), rng.random()) if rng.random() > 0.25 else _mix(rgb(128, 96, 68), rgb(166, 136, 104), rng.random())


def cs_needle(dark=1.0):
    def fn(sub, rng, b, ang, s, f):  # awl needles, curved in towards the shoot's end, all the way along it
        c = cs_brown(rng) * dark
        arc(sub, b, ang + s * rng.uniform(0.5, 0.95), rng.uniform(5.5, 8.0), -s * 0.5, 1.15, c * 0.9, c, n=3, hamp=1.2, rough=0.8, taper=0.7)
    return fn


def paint_litter(cv, rng):
    for rect in CS_SPRAY:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        shoot(sub, rng, (w / 2, h - PAD), rng.normal(0, 0.03), h - 2 * PAD - 10, w, h, cs_needle(), 3.2, rgb(136, 86, 52), sw=1.7, nside=4, lean=(0.35, 0.6))
        blit(cv, sub, rect)
    hf = knobs(rng, *(int(x) for x in px(CS_CONE)), 9 * SS)
    fill(cv, CS_CONE, lambda u, v: (ramp(hf, [(0.0, rgb(116, 82, 56)), (0.5, rgb(152, 108, 70)), (1.0, rgb(192, 146, 100))]), 2.0 * hf, 0.85))  # a cone: round, its scales each a boss
    for kind, rect in enumerate((CL_TOP, CL_FRINGE)):  # sprays on sprays, the lower the darker; older, broken litter under them, with holes
        sub = cell_canvas(rect)
        w = rect[2] - rect[0]
        hole, n2 = nz(rng, rect, 2.0, 3.0), nz(rng, rect, 1.0, 12.0)
        flat(sub, rgb(132, 96, 64), 0.9, n2, 0.12)
        u, v = uvgrid(sub)
        a = smoothstep(-0.9, -0.5, hole + 0.3 * n2)
        if kind == 1:  # (the edge: less and less of it up the cell)
            a = a * smoothstep(-0.12, 0.12, 0.3 * hole + 0.2 * n2 - (v - 0.3) / 0.22)
        cut(sub, a)
        for k in range(150):
            p = rng.uniform(10, w - 10, 2)
            if kind == 1 and rng.random() > max(0.0, 1 - (1 - p[1] / w) / 0.86) ** 1.2:
                continue
            dk = 0.76 + 0.26 * k / 150
            shoot(sub, rng, p, rng.uniform(0, 6.28), rng.uniform(40, 88), w, w, cs_needle(dk), 3.2, rgb(128, 82, 50) * dk, sw=1.3, nside=2, lean=(0.35, 0.65))
        blit(cv, sub, rect)


def paint_sasa(cv, rng):
    stem_skin(cv, rng, SA_STEM, [(0.0, rgb(136, 130, 86)), (0.5, rgb(118, 142, 80)), (1.0, rgb(112, 152, 82))], k=12, amp=0.08, rough=0.5)
    for i, rect in enumerate(SA_LEAF):
        n1, n2 = nz(rng, rect, 2.0, 2.0), streaks(rng, *px(rect), 20)

        def leaf(u, v, i=i, n1=n1, n2=n2):  # leathery green, fine parallel veins; the margin dried pale, most towards its end
            x = np.abs(u - 0.5) * 2
            c = mx(rgb(64, 106, 50), rgb(102, 148, 68), 0.5 + 0.3 * n1 + 0.2 * n2) * (1 + 0.05 * np.sin(u * 2 * math.pi * 9))[..., None]
            c = mx(c, rgb(152, 178, 106), 0.7 * gauss(u - 0.5, 0.03))
            edge = (0.74, 0.46)[i] - 0.1 * n1 - 0.3 * smoothstep(0.5, 1.0, v)
            dry = smoothstep(edge, edge + 0.09, x + 0.05 * n2)
            c = mx(c, mx(rgb(230, 218, 174), rgb(198, 174, 122), 0.5 + 0.4 * n2), dry)
            return c, 0.8 * gauss(u - 0.5, 0.2) + 0.3 * n2, 0.5 + 0.3 * dry
        fill(cv, rect, leaf)


def paint_fuki(cv, rng):
    stem_skin(cv, rng, FK_STEM, [(0.0, rgb(156, 124, 112)), (0.3, rgb(142, 162, 102)), (1.0, rgb(130, 168, 94))], k=12, amp=0.08, rough=0.55, ridges=3)
    n1, n2, n3 = nz(rng, FK_LEAF, 2.2, 1.0), nz(rng, FK_LEAF, 1.2, 8.0), nz(rng, FK_LEAF, 2.0, 5.0)
    ribs = [0.52, -0.52, 1.12, -1.12, 1.78, -1.78, 2.45, -2.45, math.pi]  # (from the notch round: the veins out of the stalk's end)

    def leaf(u, v):  # round, kidney-shaped: a notch to the stalk; scalloped; soft bright green, the veins pale and sunk
        x, y = u - 0.5, v - 0.5
        rho, th = np.hypot(x, y) / 0.5, np.arctan2(y, x)
        off = (th + math.pi / 2 + math.pi) % (2 * math.pi) - math.pi  # (round from straight down the cell)
        vein = sum(gauss(((off - a + math.pi) % (2 * math.pi) - math.pi) * rho, 0.013 + 0.012 * (1 - rho)) for a in ribs) * smoothstep(1.0, 0.75, rho)
        net = smoothstep(0.07, 0.0, np.abs(n3))
        c = mx(rgb(92, 142, 62), rgb(136, 180, 84), 0.5 + 0.3 * n1 + 0.15 * n2)
        c = mx(mx(c, rgb(122, 164, 78), 0.35 * net), rgb(182, 208, 126), 0.8 * np.clip(vein, 0, 1))
        a = (rho < 0.9 + 0.025 * np.cos(off * 24) + 0.03 * n1) & (np.abs(off) > 0.36 * smoothstep(0.03, 0.3, rho))
        return c, 0.5 * n1 - 1.3 * np.clip(vein, 0, 1) - 0.4 * net, 0.6, a.astype(np.float32)
    fill(cv, FK_LEAF, leaf)
    n4 = streaks(rng, *px(FK_BRACT), 10)
    fill(cv, FK_BRACT, lambda u, v: (ramp(v, [(0.0, rgb(168, 190, 108)), (0.5, rgb(200, 216, 130)), (1.0, rgb(226, 230, 162))]) * (1 + 0.06 * n4)[..., None], 0.8 * n4 + gauss(u - 0.5, 0.25), 0.6))
    sub = cell_canvas(FK_HEAD)  # the head looked down on: a dozen small heads of cream florets, crowded
    flat(sub, rgb(198, 208, 128), 0.7)
    for k in range(13):
        c0 = np.array([32.0, 32.0]) + _d(k * GA) * 25 * math.sqrt((k + 0.5) / 13)
        dot(sub, c0, 7.0, rgb(214, 216, 142), hamp=1.5)
        for j in range(12):
            dot(sub, c0 + _d(j * GA) * 5.6 * math.sqrt((j + 0.5) / 12), 1.5, _mix(rgb(232, 228, 180), rgb(250, 246, 214), rng.random()), hamp=2.0)
    blit(cv, sub, FK_HEAD)
    sub = cell_canvas(FK_BUD)  # a fukinoto from the side (the lower levels'): bracts cupped about the cream head
    p = np.array([32.0, 60.0])
    for k in (0, 6, 1, 5, 2, 4):
        sub.leaf(p, (k - 3) * 0.33, rng.uniform(42, 50), 19.0, _mix(rgb(176, 198, 112), rgb(212, 224, 150), rng.random()), hamp=1.5, rough=0.6, rib=0.1)
    for k in range(26):
        dot(sub, np.array([32.0, 24.0]) + _d(k * GA) * 13 * math.sqrt((k + 0.5) / 26), 2.0, _mix(rgb(228, 226, 176), rgb(248, 244, 210), rng.random()), hamp=2.0)
    for a in (-0.22, 0.22):
        sub.leaf(p, a, 30.0, 17.0, rgb(196, 212, 130), hamp=1.5, rough=0.6, rib=0.1)
    blit(cv, sub, FK_BUD)


def ht_green(rng):
    return _mix(rgb(94, 148, 74), rgb(132, 178, 92), rng.random())


def paint_horsetail(cv, rng):
    n1 = nz(rng, HT_SKIN, 2.0, 2.0)

    def skin(u, v):  # green, grooved; at each joint a pale sheath, its teeth dark
        j = (v * 7) % 1.0
        c = mx(rgb(92, 146, 74), rgb(126, 174, 90), 0.5 + 0.3 * n1) * (1 + 0.05 * np.sin(u * 2 * math.pi * 6))[..., None]
        c = mx(c, rgb(198, 194, 144), smoothstep(0.82, 0.86, j))
        return mx(c, rgb(98, 90, 64), smoothstep(0.93, 0.96, j)), np.sin(u * 2 * math.pi * 6) + 1.5 * smoothstep(0.82, 0.86, j), 0.6
    fill(cv, HT_SKIN, skin)
    n2 = nz(rng, HT_FERT, 2.0, 2.0)

    def fert(u, v):  # tsukushi: flesh-pale, succulent; brown toothed sheaths at its joints
        j = (v * 4) % 1.0
        c = mx(rgb(208, 178, 140), rgb(232, 208, 172), 0.5 + 0.3 * n2)
        sh = smoothstep(0.6, 0.64, j) * (j < 0.84 + 0.12 * (np.sin(u * 2 * math.pi * 6) > 0))
        return mx(c, mx(rgb(150, 110, 74), rgb(112, 82, 60), smoothstep(0.7, 0.95, j)), sh), 1.2 * sh, 0.6
    fill(cv, HT_FERT, fert)

    def cone(u, v):  # the cone: shields in rings, each set half a shield round from the last; pale between them
        cell = np.abs(np.sin((u * 6 + 0.5 * np.floor(v * 9)) * math.pi)) * np.abs(np.sin(v * 9 * math.pi))
        return mx(rgb(228, 210, 164), rgb(152, 110, 74), smoothstep(0.2, 0.6, cell)), 1.5 * cell, 0.7
    fill(cv, HT_CONE, cone)
    sub = cell_canvas(HT_WHORL)  # a whorl looked down on: its branches out of the joint
    c0 = np.array([32.0, 32.0])
    for k in range(11):
        c = ht_green(rng)
        arc(sub, c0, k * 2 * math.pi / 11 + rng.normal(0, 0.08), rng.uniform(22, 27), rng.normal(0, 0.15), 1.4, c * 0.92, c, n=3, hamp=1.2, rough=0.6, taper=0.5)
    dot(sub, c0, 2.8, rgb(150, 176, 104), hamp=1.5)
    blit(cv, sub, HT_WHORL)
    for i, rect in enumerate(HT_SHOOT):  # a whole stem from the side: whorl on whorl, the branches rising, shorter to its top
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        p, H, sc = np.array([w / 2, h - PAD]), (h - 2 * PAD - 6) * (1.0, 0.86)[i], (1.0, 0.72)[i]
        n = 11 - 2 * i
        for k in range(n):
            f = (k + 1.2) / (n + 0.6)
            b = p - np.array([0.0, H * f])
            L = 40 * sc * float(np.interp(f, [0.0, 0.15, 0.45, 1.0], [0.5, 0.9, 1.0, 0.28]))
            for s in (-1, 1):
                for _ in range(3):
                    c = ht_green(rng)
                    arc(sub, b, s * rng.uniform(0.62, 1.12), L * rng.uniform(0.8, 1.0), -s * 0.3, 1.05, c * 0.9, c, n=4, hamp=1.0, rough=0.6, taper=0.5)
            dot(sub, b, 2.0, rgb(190, 190, 140), hamp=1.5)
        sub.capsule(p, p - np.array([0.0, H]), 1.9, 0.8, rgb(96, 146, 76), rgb(126, 172, 92), hamp=1.6, rough=0.6)
        blit(cv, sub, rect)


def ge_green(rng):
    return _mix(rgb(88, 138, 68), rgb(126, 170, 86), rng.random())


def paint_genge(cv, rng):
    stem_skin(cv, rng, GE_STEM, [(0.0, rgb(130, 126, 88)), (0.4, rgb(116, 146, 84)), (1.0, rgb(126, 156, 90))], k=10, amp=0.08, rough=0.6)
    n1 = nz(rng, GE_PETAL, 2.0, 2.0)
    fill(cv, GE_PETAL, lambda u, v: (ramp(v, [(0.0, rgb(248, 230, 238)), (0.35, rgb(238, 150, 200)), (1.0, rgb(206, 50, 152))]) * (1 + 0.04 * n1)[..., None], gauss(u - 0.5, 0.25) + 0.3 * n1, 0.5))  # white at its foot, magenta at its end
    sub = cell_canvas(GE_HEAD)  # a head looked down on: the florets in one whorl, white in the middle, magenta-tipped
    c0, R = np.array([32.0, 32.0]), 27.0
    for k in range(9):
        e = _d(0.2 + k * 2 * math.pi / 9)
        sub.capsule(c0 + e * R * 0.12, c0 + e * R * 0.74, R * 0.1, R * 0.2, rgb(248, 228, 238), _mix(rgb(210, 56, 156), rgb(232, 96, 180), rng.random()), hamp=1.0, rough=0.5, shade=0.0)
        sub.capsule(c0 + e * R * 0.5, c0 + e * R * 0.9, R * 0.06, R * 0.09, rgb(196, 60, 150), rgb(170, 60, 150), hamp=1.3, rough=0.5, shade=0.0)
    dot(sub, c0, R * 0.13, rgb(170, 190, 120), hamp=1.5)
    blit(cv, sub, GE_HEAD)
    for rect in GE_LEAF:  # a leaf: four or five pairs of small oval leaflets and one at its end
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        p, ln, tone = np.array([w / 2, h - PAD]), h - 2 * PAD - 24, rng.uniform(0.94, 1.05)
        for k in range(5):
            b = p - np.array([0.0, ln * (0.2 + 0.8 * k / 4)])
            for s in (-1, 1):
                sub.leaf(b, s * rng.uniform(1.0, 1.3), rng.uniform(21, 25), 13.0, ge_green(rng) * tone, hamp=1.4, rough=0.6, rib=0.2)
        sub.leaf(p - np.array([0.0, ln]), rng.normal(0, 0.1), 21.0, 13.0, ge_green(rng) * tone, hamp=1.4, rough=0.6, rib=0.2)
        sub.capsule(p, p - np.array([0.0, ln]), 1.3, 0.8, rgb(126, 150, 92), rgb(140, 166, 100), hamp=1.4, rough=0.6)
        blit(cv, sub, rect)


def paint_violet(cv, rng):
    stem_skin(cv, rng, VI_STEM, [(0.0, rgb(126, 112, 100)), (0.4, rgb(110, 136, 84)), (1.0, rgb(122, 128, 104))], k=10, amp=0.08, rough=0.55)
    n1, n2 = nz(rng, VI_LEAF, 2.0, 2.0), streaks(rng, *px(VI_LEAF), 6)

    def leaf(u, v):  # narrow, a little glossy; the midrib pale, side veins running forward from it
        c = mx(rgb(72, 116, 58), rgb(106, 150, 76), 0.5 + 0.3 * n1 + 0.15 * n2)
        side = np.sin((v * 9 - np.abs(u - 0.5) * 5) * math.pi) ** 8
        return mx(mx(c, rgb(96, 140, 72), 0.4 * side), rgb(150, 182, 110), 0.8 * gauss(u - 0.5, 0.035)), 0.8 * gauss(u - 0.5, 0.22) - 0.4 * side, 0.45
    fill(cv, VI_LEAF, leaf)
    for i, rect in enumerate(VI_PETAL):
        n3 = nz(rng, rect, 2.0, 2.0)

        def petal(u, v, i=i, n3=n3):  # deep violet; the lowest white at the throat, dark veins out over the white
            c = mx(rgb(102, 60, 176), rgb(136, 96, 208), 0.45 + 0.3 * n3 + 0.2 * v)
            vein = np.abs(np.sin((u - 0.5) * 2 * math.pi * 4 * (0.45 + v))) ** 10
            if i == 1:
                c = mx(c, rgb(238, 232, 246), smoothstep(0.55, 0.15, v))
            return mx(c, rgb(84, 46, 150), (0.25 + 0.55 * i * smoothstep(0.7, 0.3, v)) * vein), 0.7 * (1 - (2 * u - 1) ** 2), 0.5, obovate(u, v, 0.03, 0.3)
        fill(cv, rect, petal)
    sub = cell_canvas(VI_FLOWER)  # the flower looked into (the lower levels'): two petals up, two to the sides, one down
    c0, R = np.array([32.0, 30.0]), 25.0
    vio = lambda: _mix(rgb(102, 60, 176), rgb(138, 98, 210), rng.random())
    for a in (-0.42, 0.42, -1.75, 1.75):
        sub.capsule(c0 + _d(a) * R * 0.1, c0 + _d(a) * R * 0.62, R * 0.14, R * 0.32, vio() * 0.94, vio(), hamp=0.8, rough=0.5, shade=0.0)
    sub.capsule(c0, c0 + _d(math.pi) * R * 0.72, R * 0.16, R * 0.34, rgb(236, 230, 246), vio(), hamp=0.8, rough=0.5, shade=0.0)
    for a in (-0.25, 0.0, 0.25):
        sub.capsule(c0 + _d(math.pi + a) * R * 0.1, c0 + _d(math.pi + a) * R * 0.5, 0.7, 0.5, rgb(84, 46, 150), rgb(96, 56, 164), hamp=1.0, rough=0.5, shade=0.0)
    dot(sub, c0, R * 0.09, rgb(230, 170, 70), hamp=1.5)
    blit(cv, sub, VI_FLOWER)


def pf_env(sb):
    """How long a painted fern's pinnae are up its blade (0 = the lowest pair, 1 = the tip), as a share of the longest."""
    return np.interp(sb, [0.0, 0.12, 0.35, 0.7, 1.0], [0.55, 0.85, 1.0, 0.6, 0.06])


def pf_pinna(sub, rng, p, ang, ln, wd, tone=1.0):
    """A pinna: pointed, toothed pinnules either side of its costa, silver next to it and grey-green outside; the
    costa wine red."""
    p, n = np.asarray(p, float), max(4, int(ln / 4.2))
    for i in range(n):
        f = (i + 0.5) / n
        b, L = p + _d(ang) * ln * f, wd * (1 - 0.8 * f ** 1.4)
        for s in (-1, 1):
            a = ang + s * rng.uniform(1.0, 1.25)
            sub.leaf(b, a, L, max(3.4, ln / n * 1.3), _mix(rgb(112, 148, 122), rgb(144, 172, 142), rng.random()) * tone, hamp=1.2, rough=0.6, rib=0.0)
            sub.leaf(b, a, L * 0.62, max(2.2, ln / n * 0.8), _mix(rgb(188, 200, 196), rgb(216, 224, 218), rng.random()) * tone, hamp=1.3, rough=0.55, rib=0.0)
    sub.capsule(p, p + _d(ang) * ln, max(0.9, wd * 0.05), 0.5, rgb(136, 58, 78) * tone, rgb(152, 86, 98) * tone, hamp=1.5, rough=0.5)


def paint_fern(cv, rng):
    stem_skin(cv, rng, PF_STIPE, [(0.0, rgb(120, 70, 66)), (0.3, rgb(132, 54, 74)), (1.0, rgb(152, 78, 92))], k=12, amp=0.08, rough=0.5)
    for rect in PF_PINNA:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        pf_pinna(sub, rng, (w / 2, h - PAD), 0.0, h - 2 * PAD - 4, 25.0)
        blit(cv, sub, rect)
    for rect in PF_FROND:  # a whole blade (the lower levels'): pinnae in pairs up the rachis, their lengths by pf_env
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        p, ln, n = np.array([w / 2, h - PAD]), h - 2 * PAD - 6, 15
        for j in range(n):
            sb = (j + 0.5) / n * 0.95
            L = 50 * float(pf_env(sb))
            for s in (-1, 1):
                pf_pinna(sub, rng, p - np.array([0.0, ln * sb]), s * (1.32 - 0.45 * sb), L * rng.uniform(0.92, 1.0), max(4.0, L * 0.2))
        pf_pinna(sub, rng, p - np.array([0.0, ln * 0.93]), 0.0, ln * 0.07, 4.0)
        sub.capsule(p, p - np.array([0.0, ln * 0.95]), 1.6, 0.7, rgb(134, 56, 76), rgb(150, 80, 94), hamp=1.6, rough=0.5)
        blit(cv, sub, rect)


def ms_green(rng):
    return _mix(rgb(136, 162, 44), rgb(192, 206, 74), rng.random()) if rng.random() > 0.15 else _mix(rgb(198, 186, 78), rgb(216, 202, 104), rng.random())


def ms_feather(sub, rng, p, ang, ln, tone=1.0, w=1.0):
    """A Hypnum shoot: a feather, its side branches short and close, curling to one side as it goes."""
    q, c, n, curl = np.asarray(p, float), ms_green(rng) * tone, max(3, int(ln / 2.6)), rng.normal(0, 0.5)
    for i in range(n):
        f = (i + 0.5) / n
        a = ang + curl * f
        q2 = q + _d(a) * ln / n
        L = ln * 0.3 * math.sin(math.pi * min(f * 1.1 + 0.08, 1.0)) ** 0.7
        for s in (-1, 1):
            sub.capsule(q, q + _d(a + s * 1.15) * L, 0.9 * w, 0.4 * w, c * 0.92, c, hamp=1.0, rough=0.85)
        sub.capsule(q, q2, 1.1 * w, 1.0 * w, c, c * 1.05, hamp=1.4, rough=0.85)
        q = q2


def moss_canvas(rng, rect, n, ln, reach=1.0):
    """Moss looked down on: feathers every way, the upper the brighter; none darker than a deep green."""
    sub = cell_canvas(rect)
    w = rect[2] - rect[0]
    flat(sub, rgb(112, 138, 46), 0.9, nz(rng, rect, 1.6, 4.0), 0.15)
    for k in range(n):
        p = np.array([w / 2, w / 2]) + _d(rng.uniform(0, 6.28)) * w / 2 * reach * math.sqrt(rng.random())
        ms_feather(sub, rng, p, rng.uniform(0, 6.28), rng.uniform(*ln), 0.8 + 0.25 * k / n)
    return sub


def paint_mossstone(cv, rng):
    sk = mossstone_skel(KINDS["mossstonegeo_0"][2], **KINDS["mossstonegeo_0"][3])
    _, run, length = ag.cobble_grid(sk, 48, 11)
    k_uv = 0.48 * (1 - 2 * PAD / (MS_ROCK[2] - MS_ROCK[0]))  # (see mossstone(): how its skin is laid in the cell)
    ag.paint_granite(cv, rng, MS_ROCK, 2 * k_uv * run[-1], 0.01 * k_uv / length, 2, 6)
    sub = moss_canvas(rng, MS_ROCK, 1500, (8, 15), reach=0.8)  # the moss on it: over its top, further down one side than another, its edge ragged
    u, v = uvgrid(sub)
    n1 = nz(rng, MS_ROCK, 1.6, 4.0)
    th, rr = np.arctan2(v - 0.5, u - 0.5), np.hypot(u - 0.5, v - 0.5) / k_uv
    edge = 0.5 * (1 + sum(a * np.cos(k * th + ph) for k, a, ph in sk["co"]))
    cut(sub, smoothstep(edge + 0.08, edge - 0.01, rr + 0.04 * n1))
    over(cv, sub, MS_ROCK)
    sub = moss_canvas(rng, MS_MOSS, 1300, (9, 16))  # the moss alone: thick, and at its rim only the ends of its feathers
    u, v = uvgrid(sub)
    w = MS_MOSS[2] - MS_MOSS[0]
    cut(sub, smoothstep(0.86, 0.72, np.hypot(u - 0.5, v - 0.5) / 0.5 + 0.08 * nz(rng, MS_MOSS, 1.6, 4.0)))
    for k in range(150):
        a = rng.uniform(0, 6.28)
        ms_feather(sub, rng, np.array([w / 2, w / 2]) + _d(a) * w * rng.uniform(0.3, 0.39), a + rng.normal(0, 0.5), rng.uniform(9, 14), rng.uniform(0.9, 1.05))
    blit(cv, sub, MS_MOSS)
    for rect in MS_FEATHER:  # a sprig: a few feathers from one foot
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for k in range(5):
            a = (k - 2) * 0.24 + rng.normal(0, 0.06)
            ms_feather(sub, rng, (w / 2 + (k - 2) * 2.0, h - PAD - 2), a, (h - 2 * PAD - 22) * rng.uniform(0.7, 1.0) * (1 - 0.12 * abs(k - 2)), rng.uniform(0.92, 1.05), w=1.5)
        blit(cv, sub, rect)


def paint_dayflower(cv, rng):
    stem_skin(cv, rng, DF_STEM, [(0.0, rgb(140, 132, 96)), (0.3, rgb(112, 152, 84)), (1.0, rgb(122, 164, 92))], k=10, amp=0.08, rough=0.5)
    n1, n2 = nz(rng, DF_LEAF, 2.0, 2.0), streaks(rng, *px(DF_LEAF), 18)
    fill(cv, DF_LEAF, lambda u, v: (mx(mx(rgb(84, 140, 64), rgb(124, 174, 86), 0.5 + 0.3 * n1 + 0.2 * n2) * (1 + 0.04 * np.sin(u * 2 * math.pi * 7))[..., None], rgb(150, 190, 112), 0.6 * gauss(u - 0.5, 0.03)),
                                    0.8 * gauss(u - 0.5, 0.2) + 0.3 * n2, 0.45))  # bright green, parallel-veined, a little glossy
    n3 = nz(rng, DF_PETAL, 2.0, 2.0)

    def petal(u, v):  # an ear: round, clear blue, on a narrow claw
        x = (u - 0.5) * 2
        a = (np.hypot(x, (v - 0.6) / 0.39) < 1.0) | ((np.abs(x) < 0.13) & (v < 0.4))
        return mx(rgb(46, 98, 228), rgb(88, 140, 246), 0.5 + 0.3 * n3 + 0.2 * (v - 0.5)), 0.8 * (1 - x * x), 0.45, a.astype(np.float32)
    fill(cv, DF_PETAL, petal)
    sub = cell_canvas(DF_FLOWER)  # the flower from in front: the two blue ears, the small white petal under them, the yellow staminodes, the long stamens
    c0 = np.array([32.0, 36.0])
    sub.leaf((14.0, 59.0), 1.35, 38.0, 15.0, rgb(108, 160, 80), hamp=1.3, rough=0.5, rib=0.15)  # (the folded spathe it stands out of)
    for s in (-1, 1):
        dot(sub, c0 + np.array([s * 11.5, -13.0]), 12.5, _mix(rgb(46, 98, 228), rgb(84, 136, 244), rng.random()), hamp=1.0, rough=0.45)
    dot(sub, c0 + np.array([0.0, 7.0]), 4.0, rgb(236, 238, 246), hamp=1.0, rough=0.5)
    for s in (-1, 1):
        arc(sub, c0, math.pi + s * 0.35, 17.0, s * 0.5, 0.8, rgb(214, 216, 238), rgb(196, 176, 130), n=4, hamp=1.0, rough=0.5, taper=0.3)
    for dx, dy in ((-4.5, -5.0), (0.0, -7.0), (4.5, -5.0)):
        dot(sub, c0 + np.array([dx, dy]), 2.3, rgb(246, 208, 44), hamp=2.0, rough=0.5)
    blit(cv, sub, DF_FLOWER)


def build_sakurageo_textures():
    rng = np.random.default_rng(4129)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_petals(cv, rng)
    paint_litter(cv, rng)
    paint_sasa(cv, rng)
    paint_fuki(cv, rng)
    paint_horsetail(cv, rng)
    paint_genge(cv, rng)
    paint_violet(cv, rng)
    paint_fern(cv, rng)
    paint_mossstone(cv, rng)
    paint_dayflower(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: small parts
# ----------------------------------------------------------------------------------------------
def sheet_spec(lod, R):
    """What lies on the ground, for mg.mat(): the rings; the first of the edge's; the edge's tiles round it; the
    skin's tile, m; how much of its cell. (The far level is nearly all edge: a skin in one piece over it would show
    each petal six times its size; the edge's cell, six times round, thins outwards as the patch does.)"""
    return {"": ([0.5 * i / 10 for i in range(11)] + [0.6, 0.7, 0.8, 0.9, 1.0], 10, 10, 0.3, 1.0),
            "_mid": ([0.0, 0.2, 0.4, 0.5, 0.7, 0.85, 1.0], 3, 8, 0.6, 0.9),
            "_far": ([0.0, 0.12, 0.55, 1.0], 1, 6, 0.6, 0.9)}[lod]


def strap(mb, lf, lod, cell, shape, far_k, fold=0.25, t0=0.0):
    """A strap leaf along its curve (from `t0` of it): four rows of three points; lower down three of two, bigger;
    far off one bent quad, bigger still. `shape`: its width along it."""
    n, cols, k = {"": (4, 3, 1.0), "_mid": (3, 2, 1.4), "_far": (2, 2, far_k)}[lod]
    pts, tan = cubic(lf["ctl"], np.linspace(t0, 1, n))
    widths = [lf["w"] * k * x for x in np.interp(np.linspace(0, 1, n), [0.0, 0.25, 0.65, 1.0], shape)] if n > 2 else [lf["w"] * k * 0.9, lf["w"] * k * 0.4]
    blade(mb, pts, tan, lf["out"], widths, cell if lod == "" else mid_of(cell, 0.9, 0.5), cols=cols, fold=fold if lod == "" else 0.0, roll=[lf["roll"] * (0.3 + 0.7 * j / (n - 1)) for j in range(n)])


def funnel(mb, b, n, e1, e2, R, rise, cell, N, a0=0.0):
    """A whorl: its picture (looked down on, the joint at its middle) on a shallow funnel, the branches rising."""
    rim = [(b + n * R * rise + (e1 * math.cos(a0 + a) + e2 * math.sin(a0 + a)) * R, a) for a in (2 * math.pi * j / N for j in range(N + 1))]
    for (p0, a), (p1, a1) in zip(rim[:-1], rim[1:]):
        tri3(mb, [b, p0, p1], [cuv(cell, 0.5, 0.5), cuv(cell, 0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)), cuv(cell, 0.5 + 0.5 * math.cos(a1), 0.5 + 0.5 * math.sin(a1))],
             [n, unit(n * 0.8 + (p0 - b) * 0.3 / R), unit(n * 0.8 + (p1 - b) * 0.3 / R)])


# ----------------------------------------------------------------------------------------------
# fallen cherry petals
# ----------------------------------------------------------------------------------------------
def petal_skel(seed, R, H, npetal, nflower, var):
    """A sheet a few millimetres thick (the scatter is its skin, cut out); on it single petals, each a surface of
    its own, a little tilted, most towards the middle; and whole fallen flowers, each on its stalk."""
    rng = np.random.default_rng(seed)
    m = Crust(rng, R, H, 1)
    m.soft = True
    petals, flowers = [], []
    for i in range(npetal):
        p = m.pt(rng.random() ** 0.8, rng.uniform(0, 6.28))
        p[1] += 0.0034 + rng.uniform(0.0, 0.0016)
        az, el = rng.uniform(0, 6.28), rng.uniform(-0.04, 0.2)
        d = dirh(az) * math.cos(el) + UP * math.sin(el)
        nr = UP + dirh(rng.uniform(0, 6.28)) * rng.uniform(0.0, 0.25)
        petals.append(dict(p=p, d=d, nr=unit(nr - d * np.dot(nr, d)), L=rng.uniform(0.012, 0.015), curl=rng.uniform(-0.12, 0.1), var=var if rng.random() > 0.2 else 1 - var))
    for i in range(nflower):
        p = m.pt(0.75 * math.sqrt((i + 0.5) / nflower), i * GA + rng.normal(0, 0.3))
        flowers.append(dict(c=p + UP * 0.0045, n=unit(UP + dirh(rng.uniform(0, 6.28)) * rng.uniform(0.0, 0.15)), r=rng.uniform(0.014, 0.017), spin=rng.uniform(0, 6.28),
                            stalk=dirh(rng.uniform(0, 6.28)) * rng.uniform(0.02, 0.03)))
    return dict(m=m, petals=petals, flowers=flowers, var=var)


def petal_patch(sk, lod):
    mb = MeshBuilder()
    m, var = sk["m"], sk["var"]
    mat(mb, m, PT_TOP[var], PT_FRINGE[var], lod, sheet_spec(lod, m.R))
    if lod != "_far":
        k = 1.0 if lod == "" else 1.8
        for i, pt in enumerate(sk["petals"]):
            if lod == "_mid" and i % 8:
                continue
            piece(mb, pt["p"], pt["d"], pt["nr"], pt["L"] * k, pt["L"] * 0.8 * k, PT_PETAL[pt["var"]], droop=pt["curl"], rows=2, flip=i % 2 == 1)
        for fl in sk["flowers"]:
            c, n, r = fl["c"], fl["n"], fl["r"]
            e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.013)
            if lod == "_mid":
                quad(mb, c, e1, e2, r * 1.2, PT_FLOWER, n)
                continue
            for j in range(5):
                e = e1 * math.cos(j * 2 * math.pi / 5) + e2 * math.sin(j * 2 * math.pi / 5)
                piece(mb, c + e * r * 0.12, unit(e + n * 0.2), unit(n - e * 0.2), r * 0.88, r * 0.7, PT_PETAL[1], droop=0.0, rows=2)
            disc(mb, c + n * 0.0008, n, r * 0.2, mid_of(PT_FLOWER, 0.22), 5, dome=r * 0.08, hint=e1)
            strip(mb, c - UP * 0.001, c + fl["stalk"] - UP * 0.002, 0.0018, UP, PT_STALK)
    top = THIN["petalgeo"] - 0.0002
    mb.verts = [(x, min(y, top), z) for x, y, z in mb.verts]  # (nowhere a centimetre thick)
    return mb


# ----------------------------------------------------------------------------------------------
# sugi litter
# ----------------------------------------------------------------------------------------------
def litter_skel(seed, R, H, nspray, ncone):
    """The sheet again (its skin the litter, cut out); on it shed sprays, each a bent cut-out of its own, lying;
    and cones, round, sunk a little into it."""
    rng = np.random.default_rng(seed)
    m = Crust(rng, R, H, 1)
    m.soft = True
    sprays, cones = [], []
    for i in range(nspray):
        q = 0.98 * rng.random() ** 0.7
        p = m.pt(q, rng.uniform(0, 6.28))
        p[1] += 0.005 + rng.uniform(0.0, 0.006)
        az, el = rng.uniform(0, 6.28), rng.uniform(-0.03, 0.14)
        d = dirh(az) * math.cos(el) + UP * math.sin(el)
        nr = UP + dirh(rng.uniform(0, 6.28)) * rng.uniform(0.0, 0.3)
        sprays.append(dict(p=p, d=d, nr=unit(nr - d * np.dot(nr, d)), L=rng.uniform(0.12, 0.24) * (1 - 0.35 * q), var=int(rng.integers(2)), droop=rng.uniform(0.0, 0.1)))
    for i in range(ncone):
        r = rng.uniform(0.008, 0.011)
        cones.append(dict(c=m.pt(0.85 * math.sqrt((i + 0.5) / ncone), i * GA + rng.normal(0, 0.4)) + UP * (0.003 + r * 0.7), r=r, up=unit(rng.normal(0, 1, 3) + UP * 0.5)))
    return dict(m=m, sprays=sprays, cones=cones)


def litter(sk, lod):
    mb = MeshBuilder()
    m, ns = sk["m"], len(sk["sprays"])
    mat(mb, m, CL_TOP, CL_FRINGE, lod, sheet_spec(lod, m.R))
    for i, sp in enumerate(sk["sprays"]):
        if (lod == "_mid" and i % 4) or (lod == "_far" and i % every(ns, 4)):
            continue
        k = {"": 1.0, "_mid": 1.35, "_far": 1.8}[lod]
        piece(mb, sp["p"], sp["d"], sp["nr"], sp["L"] * k, sp["L"] * 0.29 * k, CS_SPRAY[sp["var"]], droop=sp["droop"], rows=3 if lod == "" else 2, flip=i % 2 == 1)
    for i, cn in enumerate(sk["cones"]):
        if lod == "":
            md.orb(mb, cn["c"], cn["r"], CS_CONE, up=cn["up"], sides=6)
        elif i < (10 if lod == "_mid" else 2):
            ag.ball(mb, cn["c"], cn["r"] * (1.0 if lod == "_mid" else 1.6), mid_of(CS_CONE, 0.5), up=cn["up"])
    return mb


# ----------------------------------------------------------------------------------------------
# kumazasa
# ----------------------------------------------------------------------------------------------
def sasa_skel(seed, R, H, nculm, nleaf):
    """Thin culms, leaning out the more the further from the middle; at each one's end a hand of leaves, held out
    all round and arching over, and one or two lower down it."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    culms, leaves = [], []
    for i in range(nculm):
        q, az = math.sqrt((i + 0.5) / nculm), a0 + i * GA + rng.normal(0, 0.2)
        o, out = dirh(az) * R * 0.72 * q, dirh(az + rng.normal(0, 0.4))
        lean = math.radians(rng.uniform(3, 10) + 22 * q * rng.random())
        h = H * rng.uniform(0.62, 1.0) * (1 - 0.3 * q * q)
        axis = UP * math.cos(lean) + out * math.sin(lean)
        pts = [o + axis * h * f + out * h * 0.1 * f * f + dirh(az + 2.0 * j) * 0.008 * (0 < j < 3) for j, f in enumerate((0.0, 0.35, 0.7, 1.0))]
        culms.append(dict(pts=pts, az=az))
        n, z0 = int(rng.integers(nleaf - 2, nleaf + 1)), rng.uniform(0, 6.28)
        for k in range(n):
            f = 1.0 if k < n - 2 else rng.uniform(0.5, 0.85)
            lz, el0, L = z0 + k * 2 * math.pi / max(n - 2, 1) + rng.normal(0, 0.25), math.radians(rng.uniform(50, 80)), rng.uniform(0.15, 0.24)
            ctl = arch(rng, along(pts, f), dirh(lz), el0, el0 + math.radians(rng.uniform(10, 40)), L)
            leaves.append(dict(ctl=ctl, out=dirh(lz), w=L * rng.uniform(0.2, 0.26), var=int(rng.random() < 0.4), roll=rng.normal(0, 0.3)))
    return dict(culms=culms, leaves=leaves)


def sasa(sk, lod):
    mb = MeshBuilder()
    for i, cu in enumerate(sk["culms"]):
        pts = cu["pts"]
        if lod == "":
            gtube(mb, pts, [0.0032, 0.0028, 0.0024, 0.002], 3, SA_STEM, 0.0, 1.0)
        elif lod == "_mid" or i % 3 == 0:
            strip(mb, pts[0], pts[3], 0.008 if lod == "_mid" else 0.014, dirh(cu["az"] + 1.57), mid_of(SA_STEM, 0.5, 0.5))
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if (lod == "_mid" and i % 2) or (lod == "_far" and i % every(nl, 22)):
            continue
        strap(mb, lf, lod, SA_LEAF[lf["var"]], [0.3, 1.0, 0.8, 0.05], 2.3)
    return mb


# ----------------------------------------------------------------------------------------------
# Japanese butterbur
# ----------------------------------------------------------------------------------------------
def fuki_skel(seed, H, nleaf, nbud):
    """Leaves from the root, each a round blade held out like a dish on a long stalk (the first the tallest, the
    later lower and leaning further out); fukinoto at its foot."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    leaves = []
    for i in range(nleaf):
        q, az = (i + 0.5) / nleaf, a0 + i * GA + rng.normal(0, 0.15)
        out, lean, h = dirh(az), math.radians(6 + 30 * q + rng.normal(0, 3)), H * (1.0 - 0.42 * q) * rng.uniform(0.9, 0.98)
        axis = UP * math.cos(lean) + out * math.sin(lean)
        pts = [out * 0.025 * (0.3 + q) + axis * h * f + out * h * 0.12 * f * f for f in (0.0, 0.35, 0.7, 1.0)]
        r = rng.uniform(0.11, 0.19) * (1.0 - 0.15 * q)
        n = unit(UP + out * rng.uniform(0.15, 0.55) + dirh(rng.uniform(0, 6.28)) * 0.15)
        e2 = unit(out - n * np.dot(out, n))  # (the notch towards the plant's middle)
        leaves.append(dict(pts=pts, az=az, c=pts[-1] + e2 * r * 0.05, n=n, e1=np.cross(e2, n), e2=e2, r=r, cup=rng.uniform(0.1, 0.25), ph=rng.uniform(0, 6.28)))
    buds = [dict(o=dirh(a0 + 1.0 + k * 2.6) * rng.uniform(0.07, 0.11), h=rng.uniform(0.06, 0.085), spin=rng.uniform(0, 6.28)) for k in range(nbud)]
    return dict(leaves=leaves, buds=buds)


def dish(mb, lf, cell, rhos, N, k=1.0):
    """The butterbur's blade: rings of points about the stalk's end, a shallow dish, its edge waving."""
    c, n, e1, e2, r = lf["c"], lf["n"], lf["e1"], lf["e2"], lf["r"] * k
    P, UV = [], []
    for rho in rhos:
        row, uv = [], []
        for j in range(N + 1):
            a = 2 * math.pi * j / N
            if j < N:
                row.append(c + (e1 * math.cos(a) + e2 * math.sin(a)) * r * rho + n * r * rho * rho * (lf["cup"] + 0.07 * math.cos(5 * a + lf["ph"])))
            uv.append(cuv(cell, 0.5 + 0.5 * rho * math.cos(a), 0.5 + 0.5 * rho * math.sin(a)))
        P.append(row)
        UV.append(uv)
    surf(mb, P, UV, hint=n, wrap=True)


def fuki(sk, lod):
    mb = MeshBuilder()
    for lf in sk["leaves"]:
        pts = lf["pts"]
        if lod == "":
            gtube(mb, pts, [0.0075, 0.0065, 0.0055, 0.0045], 5, FK_STEM, 0.0, 1.0)
            dish(mb, lf, FK_LEAF, (0.0, 0.3, 0.62, 0.85, 1.0), 14)
        elif lod == "_mid":
            gtube(mb, [pts[0], pts[2], pts[3]], [0.008, 0.006, 0.005], 3, mid_of(FK_STEM, 0.5, 0.6), 0.0, 1.0)
            dish(mb, lf, FK_LEAF, (0.0, 0.55, 1.0), 7)
        else:
            strip(mb, pts[0], pts[3], 0.018, dirh(lf["az"] + 1.57), mid_of(FK_STEM, 0.5, 0.6))
            dish(mb, lf, FK_LEAF, (0.0, 1.0), 5, k=1.06)
    for bd in sk["buds"]:
        o, h = bd["o"], bd["h"]
        if lod != "":
            md.side_on(mb, o + UP * h * 0.56, h * 0.56, FK_BUD, bd["spin"], crossed=lod == "_mid")
            continue
        for k in range(8):  # its bracts, cupped about the head
            e = dirh(bd["spin"] + k * 2 * math.pi / 8)
            d = unit(UP + e * 0.45)
            ag.leaf4(mb, o + e * 0.012, d, unit(e - d * np.dot(e, d)), h * 1.05, h * 0.5, FK_BRACT, bend=-0.25)
        disc(mb, o + UP * h * 0.72, UP, h * 0.34, FK_HEAD, 6, dome=h * 0.18)
    return mb


# ----------------------------------------------------------------------------------------------
# field horsetail
# ----------------------------------------------------------------------------------------------
HT_ENV = ([0.0, 0.15, 0.45, 1.0], [0.5, 0.9, 1.0, 0.28])  # (how long a whorl's branches are up the stem)


def horsetail_skel(seed, R, nstem, nfert):
    rng = np.random.default_rng(seed)
    stems, ferts = [], []
    for i in range(nstem):
        q, az = math.sqrt((i + 0.5) / nstem), i * GA + rng.normal(0, 0.3)
        lean = math.radians(rng.uniform(0, 7) + 8 * q)
        h = rng.uniform(0.2, 0.4) * (1 - 0.25 * q * rng.random())
        stems.append(dict(o=dirh(az) * R * q, ax=unit(UP * math.cos(lean) + dirh(az + rng.normal(0, 0.6)) * math.sin(lean)), h=h, spin=rng.uniform(0, 6.28), var=int(h < 0.27), nw=7))
    for i in range(nfert):
        ferts.append(dict(o=dirh(i * GA + 1.0) * R * rng.uniform(0.2, 0.95), ax=unit(UP + dirh(rng.uniform(0, 6.28)) * rng.uniform(0, 0.12)), h=rng.uniform(0.1, 0.19), L=rng.uniform(0.026, 0.036)))
    return dict(stems=stems, ferts=ferts)


def horsetail(sk, lod):
    mb = MeshBuilder()
    for i, st in enumerate(sk["stems"]):
        o, ax, h = st["o"], st["ax"], st["h"]
        e1, e2 = perp(ax, dirh(st["spin"]) + UP * 0.013)
        if lod == "":
            gtube(mb, [o, o + ax * h * 0.5, o + ax * h], [0.0022, 0.0016, 0.0], 3, HT_SKIN, 0.0, 1.0, close=True)
            for k in range(st["nw"]):
                f = 0.16 + 0.78 * k / (st["nw"] - 1)
                funnel(mb, o + ax * h * f, ax, e1, e2, h * 0.22 * float(np.interp(f, *HT_ENV)), 0.62, HT_WHORL, 6, a0=k * 0.7)
        elif lod == "_mid":
            cross2(mb, o, ax, h * 1.02, h * 0.43, HT_SHOOT[st["var"]], HT_SHOOT[st["var"]], st["spin"], rows=(3, 3), flip=i % 2 == 1)
        elif i % 2 == 0:
            piece(mb, o, ax, e1, h * 1.02, h * 0.6, HT_SHOOT[st["var"]], droop=0.0, rows=2, flip=i % 4 == 2)
    for i, ft in enumerate(sk["ferts"]):
        o, ax, h, L = ft["o"], ft["ax"], ft["h"], ft["L"]
        if lod == "":
            gtube(mb, [o, o + ax * h * 0.5, o + ax * h], [0.003, 0.0027, 0.0024], 4, HT_FERT, 0.0, 1.0)
            spindle(mb, o + ax * h, o + ax * (h + L), 0.0065, 5, HT_CONE)
        elif lod == "_mid":
            strip(mb, o, o + ax * h, 0.007, dirh(i * 1.3), mid_of(HT_FERT, 0.6, 0.5))
            spindle(mb, o + ax * h, o + ax * (h + L), 0.0075, 3, mid_of(HT_CONE, 0.5))
        elif i < 3:
            strip(mb, o, o + ax * (h + L), 0.013, dirh(i * 1.3), mid_of(HT_FERT, 0.6, 0.5))
    return mb


# ----------------------------------------------------------------------------------------------
# Chinese milk vetch
# ----------------------------------------------------------------------------------------------
def genge_skel(seed, R, nplant, nleaf, nhead):
    """Several plants run together: pinnate leaves low over the ground every way; stalks standing out of them,
    each ending in a whorl of pea flowers, their standards up."""
    rng = np.random.default_rng(seed)
    cs = [dirh(k * GA) * R * 0.55 * math.sqrt((k + 0.5) / nplant) for k in range(nplant)]
    leaves, heads = [], []
    for i in range(nleaf):
        az = rng.uniform(0, 6.28)
        base = cs[i % nplant] + dirh(az) * rng.uniform(0.0, R * 0.42) + UP * rng.uniform(0.008, 0.045)
        az2, el = az + rng.normal(0, 0.7), math.radians(rng.uniform(5, 45))
        d = dirh(az2) * math.cos(el) + UP * math.sin(el)
        nr = UP + rng.normal(0, 0.2, 3)
        leaves.append(dict(p=base, d=d, nr=unit(nr - d * np.dot(nr, d)), L=rng.uniform(0.06, 0.1), var=int(rng.integers(2)), droop=rng.uniform(0.05, 0.3)))
    for i in range(nhead):
        az = i * GA + rng.normal(0, 0.3)
        o, lean, h = cs[i % nplant] + dirh(az) * rng.uniform(0.02, R * 0.3), math.radians(rng.uniform(4, 24)), rng.uniform(0.1, 0.25)
        axis = UP * math.cos(lean) + dirh(az) * math.sin(lean)
        pts = [o + axis * h * f + dirh(az + 1.3) * h * 0.05 * math.sin(math.pi * f) for f in (0.0, 0.5, 1.0)]
        top, ax, r = pts[-1], unit(pts[-1] - pts[-2]), rng.uniform(0.013, 0.016)
        e1, e2 = perp(ax, dirh(rng.uniform(0, 6.28)) + UP * 0.013)
        fl = []
        for k in range(8):
            e = e1 * math.cos(k * math.pi / 4) + e2 * math.sin(k * math.pi / 4)
            fl.append(dict(c=top + e * r * 0.3, n=unit(e + ax * rng.uniform(0.25, 0.6)), r=r * 0.8, roll=rng.normal(0, 0.25)))
        heads.append(dict(pts=pts, az=az, c=top, ax=ax, e1=e1, e2=e2, r=r, fl=fl))
    return dict(leaves=leaves, heads=heads)


def genge(sk, lod):
    mb = MeshBuilder()
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far" and i % every(nl, 20):
            continue
        k = 1.0 if lod != "_far" else 1.9
        piece(mb, lf["p"], lf["d"], lf["nr"], lf["L"] * k, lf["L"] * 0.42 * k, GE_LEAF[lf["var"]], droop=lf["droop"], rows=3 if lod == "" else 2, flip=i % 2 == 1)
    for hd in sk["heads"]:
        pts, c, ax, r = hd["pts"], hd["c"], hd["ax"], hd["r"]
        if lod == "":
            gtube(mb, pts, [0.0016, 0.0014, 0.0012], 3, GE_STEM, 0.0, 1.0)
            for fl in hd["fl"]:
                md.pea(mb, fl, GE_PETAL)
        elif lod == "_mid":
            strip(mb, pts[0], pts[2], 0.005, dirh(hd["az"] + 1.57), mid_of(GE_STEM, 0.5, 0.6))
            quad(mb, c + ax * r * 0.4, hd["e1"], hd["e2"], r * 1.8, GE_HEAD, ax)
            tilted(mb, c + ax * r * 0.2, ax, hd["e1"], hd["e2"], r * 1.6, GE_HEAD)
        else:
            tilted(mb, c + ax * r * 0.2, ax, hd["e1"], hd["e2"], r * 2.6, mid_of(GE_HEAD, 0.92))
    return mb


# ----------------------------------------------------------------------------------------------
# Viola mandshurica
# ----------------------------------------------------------------------------------------------
def violet_skel(seed, nleaf, nflower):
    """Leaves from the root, each a narrow blade on a stalk as long as itself, the inner standing, the outer
    leaning out; scapes among them, each bent over in a hook at its top, the flower looking out sideways."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    leaves, flowers = [], []
    for i in range(nleaf):
        az, q = a0 + i * GA, (i + 0.5) / nleaf
        el0, T = math.radians(10 + 40 * q + rng.normal(0, 5)), rng.uniform(0.09, 0.15) * (1 - 0.2 * q)
        ctl = arch(rng, dirh(az) * 0.004 + UP * 0.002, dirh(az + rng.normal(0, 0.2)), el0, el0 + math.radians(rng.uniform(15, 50)), T)
        leaves.append(dict(ctl=ctl, out=dirh(az), az=az, w=T * rng.uniform(0.13, 0.17), roll=rng.normal(0, 0.3)))
    for i in range(nflower):
        az, lean, h = a0 + 1.0 + i * GA, math.radians(rng.uniform(4, 18)), rng.uniform(0.085, 0.13)
        axis, side = UP * math.cos(lean) + dirh(az) * math.sin(lean), dirh(az + rng.normal(0, 0.5))
        pts = [dirh(az) * 0.004 + axis * h * f for f in (0.0, 0.5, 1.0)]
        pts += [pts[-1] + axis * 0.006 + side * 0.005, pts[-1] + axis * 0.005 + side * 0.012]
        n = unit(side + UP * rng.uniform(-0.25, 0.15))
        eu = unit(UP - n * np.dot(UP, n))
        flowers.append(dict(pts=pts, az=az, c=pts[-1], n=n, eu=eu, e1=np.cross(eu, n), r=rng.uniform(0.0095, 0.012)))
    return dict(leaves=leaves, flowers=flowers)


def violet(sk, lod):
    mb = MeshBuilder()
    for i, lf in enumerate(sk["leaves"]):
        strap(mb, lf, lod if lod != "_mid" else "", VI_LEAF, [0.5, 1.0, 0.7, 0.05], 1.6, fold=0.3 if lod == "" else 0.1, t0=0.45 if lod != "_far" else 0.3)
        sp, _ = cubic(lf["ctl"], [0.0, 0.22, 0.45])
        if lod == "":
            gtube(mb, sp, [0.0011, 0.001, 0.0009], 3, VI_STEM, 0.0, 1.0)
        elif lod == "_mid":
            strip(mb, sp[0], sp[2], 0.0028, dirh(lf["az"] + 1.57), mid_of(VI_STEM, 0.5, 0.6))
    for fl in sk["flowers"]:
        pts, c, n, eu, e1, r = fl["pts"], fl["c"], fl["n"], fl["eu"], fl["e1"], fl["r"]
        if lod == "_far":
            quad(mb, c, e1, eu, r * 1.7, VI_FLOWER, n)
            continue
        if lod == "":
            gtube(mb, pts, [0.001, 0.0009, 0.0008, 0.0008, 0.0008], 3, VI_STEM, 0.0, 1.0)
            spindle(mb, c, c - n * r * 0.75 + eu * r * 0.1, r * 0.2, 3, mid_of(VI_PETAL[0], 0.4, 0.6))  # (the spur behind it)
        else:
            for a, b in ((0, 2), (2, 4)):
                strip(mb, pts[a], pts[b], 0.0026, dirh(fl["az"] + 1.57), mid_of(VI_STEM, 0.5, 0.6))
        # two petals up and bent back, two to the sides, the lowest the longest, white at the throat
        for a, cell, k, back in ((-0.42, 0, 1.0, 0.35), (0.42, 0, 1.0, 0.35), (-1.8, 0, 0.92, 0.1), (1.8, 0, 0.92, 0.1), (math.pi, 1, 1.1, -0.1)):
            e = eu * math.cos(a) + e1 * math.sin(a)
            piece(mb, c + e * r * 0.08, unit(e - n * back), unit(n + e * back), r * k, r * k * 0.72, VI_PETAL[cell], droop=0.0, rows=2)
    return mb


# ----------------------------------------------------------------------------------------------
# Japanese painted fern
# ----------------------------------------------------------------------------------------------
STIPE = 0.24  # (of a frond's length is its bare stalk)


def fern_skel(seed, H, nfrond, npair):
    """Fronds from one crown, arching out and over, the later lower: each a stipe and a blade of pinnae in pairs."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    fronds = []
    for i in range(nfrond):
        az, q = a0 + i * GA + rng.normal(0, 0.15), (i + 0.5) / nfrond
        out, L, el0 = dirh(az), H * rng.uniform(0.95, 1.25) * (1 - 0.2 * q), math.radians(16 + 32 * q + rng.normal(0, 4))
        ctl = arch(rng, out * 0.015 + UP * 0.004, out, el0, el0 + math.radians(rng.uniform(45, 70)), L)
        fronds.append(dict(ctl=ctl, out=out, az=az, L=L, hw=L * rng.uniform(0.19, 0.23), roll=rng.normal(0, 0.2), jit=rng.uniform(0.9, 1.05, (npair, 2)), dr=rng.uniform(0.05, 0.25, (npair, 2)),
                           var=int(rng.integers(2))))
    return dict(fronds=fronds)


def fern(sk, lod):
    mb = MeshBuilder()
    sat = lambda sb: STIPE + (1 - STIPE) * sb  # where along the frond a share of its blade is
    for fr in sk["fronds"]:
        L, hw, ctl = fr["L"], fr["hw"], fr["ctl"]
        if lod == "":
            ts = np.linspace(0, 1, 8)
            pts, _ = cubic(ctl, ts)
            gtube(mb, pts, [0.0026 * (1 - 0.8 * t) + 0.0004 for t in ts], 3, PF_STIPE, 0.0, 1.0, close=True)
            n = fr["jit"].shape[0]
            sp = (1 - STIPE) * L / n
            for j in range(n):  # each pinna a bent cut-out of its own, leaning towards the tip, drooping
                sb = (j + 0.5) / n * 0.93
                (p,), (t,) = cubic(ctl, [sat(sb)])
                s, nr = leaf_frame(t, fr["out"])
                fwd = math.radians(10 + 28 * sb)
                for si, sg in enumerate((-1, 1)):
                    d = unit(s * sg * math.cos(fwd) + t * math.sin(fwd))
                    ln = hw * float(pf_env(sb)) * fr["jit"][j, si]
                    piece(mb, p, d, unit(nr - d * np.dot(nr, d)), ln, max(ln * 0.29, sp * 0.9), PF_PINNA[(fr["var"] + j) % 2], droop=fr["dr"][j, si], rows=3, flip=si == 0)
            (p,), (t,) = cubic(ctl, [sat(0.93)])
            s, nr = leaf_frame(t, fr["out"])
            piece(mb, p, t, nr, (1 - sat(0.93)) * L * 1.05, sp * 1.6, PF_PINNA[fr["var"]], droop=0.1, rows=2)
            continue
        # the mid and far levels: the blade as one surface cut out by a whole frond's picture, a shallow V along its rachis
        rows = [0.0, 0.15, 0.35, 0.55, 0.75, 0.9, 1.0] if lod == "_mid" else [0.0, 0.5, 1.0]
        pts, tan = cubic(ctl, [sat(sb) for sb in rows])
        blade(mb, pts, tan, fr["out"], [hw * 2.08] * len(rows), PF_FROND[fr["var"]], cols=3 if lod == "_mid" else 2, fold=0.25 if lod == "_mid" else 0.0, roll=[fr["roll"] * f for f in rows], fy=rows)
        if lod == "_mid":
            sp, _ = cubic(ctl, [0.0, STIPE * 0.6, STIPE * 1.05])
            strip(mb, sp[0], sp[2], 0.006, dirh(fr["az"] + 1.57), mid_of(PF_STIPE, 0.5, 0.4))
    return mb


# ----------------------------------------------------------------------------------------------
# a mossy stone
# ----------------------------------------------------------------------------------------------
def mossstone_skel(seed, D, hk, nsprig=70):
    """The Alps' cobble, bigger; how far down each side of it the moss comes (`co`); sprigs standing out of the moss."""
    sk = ag.cobble_skel(seed, D, hk, MS_ROCK)
    rng = np.random.default_rng(seed + 1)
    sk["co"] = fcoef(rng, (1, 2, 3), 0.22)
    P, run, _ = ag.cobble_grid(sk, 48, 24)
    sk["fine"] = (np.array(P, float), np.asarray(run, float))
    sk["sprigs"] = []
    for i in range(nsprig):
        g, th = 0.2 + 0.78 * math.sqrt((i + 0.5) / nsprig), i * GA + rng.normal(0, 0.3)
        p, n = moss_pt(sk, g, th)
        d = unit(n * rng.uniform(0.5, 1.0) + unit(p * [1, 0, 1] + 1e-6) * g * rng.uniform(0.2, 0.9) - UP * 0.5 * (g > 0.8) + rng.normal(0, 0.3, 3))
        sk["sprigs"].append(dict(p=p - d * 0.004, d=d, e=perp(d, rng.normal(0, 1, 3))[0], L=rng.uniform(0.03, 0.05), var=int(rng.integers(2))))
    return sk


def on_stone(sk, r, th):
    """The point of the stone `r` of the way down it (0 its top, 1 the ground on its longest side) on the bearing th."""
    P, run = sk["fine"]
    N = P.shape[1]
    x = (th % (2 * math.pi)) / (2 * math.pi) * N
    j0, f = int(x) % N, x - int(x)
    a, b = (np.array([np.interp(r, run[:, j], P[:, j, c]) for c in range(3)]) for j in (j0, (j0 + 1) % N))
    return a * (1 - f) + b * f


def moss_pt(sk, g, th, T=0.02):
    """A point of the moss (g: 0 its middle, 1 its rim, which hangs a little clear of the stone), and out from the stone there."""
    mr = 0.5 * (1 + sum(a * math.cos(k * th + ph) for k, a, ph in sk["co"])) + 0.06
    p = on_stone(sk, g * mr, th)
    n = unit(p - np.array([0.0, sk["cy"] * 0.4, 0.0]))
    return p + n * T * (0.45 + 0.55 * (1 - g ** 3)) - UP * (0.012 if g >= 1.0 else 0.0), n


def mossstone(sk, lod):
    """The stone as the cobble is: rings of points from its top down to the ground, its skin unrolled from the
    cell's middle. Over its top the moss, a second skin standing off it, its rim cut out in feathers; sprigs out of that."""
    mb = MeshBuilder()
    N, nr = {"": (28, 11), "_mid": (16, 8), "_far": (8, 4)}[lod]
    P, run, _ = ag.cobble_grid(sk, N, nr)
    surf(mb, P, [[cuv(MS_ROCK, 0.5 + 0.48 * run[i][j % N] * math.cos(2 * math.pi * j / N), 0.5 + 0.48 * run[i][j % N] * math.sin(2 * math.pi * j / N)) for j in range(N + 1)] for i in range(nr)], hint=UP, wrap=True)
    Nc, gs = {"": (28, [0.0, 0.3, 0.55, 0.75, 0.9, 1.0]), "_mid": (12, [0.0, 0.5, 0.85, 1.0]), "_far": (6, [0.0, 0.7, 1.0])}[lod]
    surf(mb, [[moss_pt(sk, g, 2 * math.pi * j / Nc)[0] for j in range(Nc)] for g in gs],
         [[cuv(MS_MOSS, 0.5 + 0.48 * g * math.cos(2 * math.pi * j / Nc), 0.5 + 0.48 * g * math.sin(2 * math.pi * j / Nc)) for j in range(Nc + 1)] for g in gs], hint=UP, wrap=True)
    for i, sp in enumerate(sk["sprigs"]):
        if lod == "_far" or (lod == "_mid" and i % 3):
            continue
        k = 1.0 if lod == "" else 1.3
        piece(mb, sp["p"], sp["d"], sp["e"], sp["L"] * k, sp["L"] * 0.57 * k, MS_FEATHER[sp["var"]], droop=0.2, rows=3 if lod == "" else 2, flip=i % 2 == 1)
    return mb


# ----------------------------------------------------------------------------------------------
# Asiatic dayflower
# ----------------------------------------------------------------------------------------------
def dayflower_skel(seed, R, nstem, flower):
    """Stems sprawling out from the root, kinked at every joint, their ends rising; a leaf at each joint, to one
    side and the other in turn; at most ends a flower standing out of its folded spathe."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems, leaves, flowers = [], [], []
    for i in range(nstem):
        az = a0 + i * 2 * math.pi / nstem + rng.normal(0, 0.25)
        reach, rise, bend = R * rng.uniform(0.6, 1.0), rng.uniform(0.07, 0.2), rng.normal(0, 0.25)
        pts = [dirh(az + bend * f) * reach * f ** 0.85 + dirh(az + 1.57) * 0.012 * (1 if j % 2 else -1) * (0 < j < 5) + UP * (0.008 + 0.01 * math.sin(math.pi * min(2 * f, 1.0)) + rise * f ** 2.6)
               for j, f in ((j, j / 5) for j in range(6))]
        stems.append(dict(pts=pts, az=az))
        for j in range(1, 6):
            lz, el0, L = az + bend * j / 5 + (1 if j % 2 else -1) * rng.uniform(0.7, 1.4), math.radians(rng.uniform(45, 75)), rng.uniform(0.05, 0.08) * (1 - 0.06 * j)
            leaves.append(dict(ctl=arch(rng, pts[j], dirh(lz), el0, el0 + math.radians(rng.uniform(15, 40)), L), out=dirh(lz), w=L * rng.uniform(0.28, 0.34), roll=rng.normal(0, 0.3)))
        if i == 0 or rng.random() < flower:
            ax = unit(pts[-1] - pts[-2])
            n = unit(dirh(az + rng.normal(0, 0.6)) + UP * rng.uniform(0.3, 0.8))
            eu = unit(UP - n * np.dot(UP, n))
            flowers.append(dict(p=pts[-1], ax=ax, c=pts[-1] + ax * 0.012 + UP * 0.006, n=n, eu=eu, e1=np.cross(eu, n), r=rng.uniform(0.0085, 0.0105)))
    return dict(stems=stems, leaves=leaves, flowers=flowers)


def dayflower(sk, lod):
    mb = MeshBuilder()
    for st in sk["stems"]:
        pts = st["pts"]
        if lod == "":
            gtube(mb, pts, [0.0024 - 0.0002 * j for j in range(6)], 3, DF_STEM, 0.0, 1.0)
        elif lod == "_mid":
            for a, b in ((0, 2), (2, 4), (4, 5)):
                strip(mb, pts[a], pts[b], 0.005, UP, mid_of(DF_STEM, 0.5, 0.6))
        else:
            strip(mb, pts[1], pts[5], 0.008, UP, mid_of(DF_STEM, 0.5, 0.6))
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far" and i % every(nl, 15):
            continue
        strap(mb, lf, lod, DF_LEAF, [0.45, 1.0, 0.75, 0.05], 1.7)
    for fl in sk["flowers"]:
        c, n, eu, e1, r = fl["c"], fl["n"], fl["eu"], fl["e1"], fl["r"]
        if lod != "":
            quad(mb, c + eu * r * 0.5, e1, eu, r * (1.9 if lod == "_mid" else 2.6), DF_FLOWER, n)
            continue
        for s in (-1, 1):  # the two ears; under them the white petal and the stamens; behind, the spathe
            quad(mb, c + eu * r * 0.75 + e1 * s * r * 0.7, e1, eu, r * 0.78, DF_PETAL, unit(n + e1 * s * 0.3))
        quad(mb, c - eu * r * 0.1 + n * 0.001, e1, eu, r * 0.55, mid_of(DF_FLOWER, 0.34, 0.44), n)
        d = unit(fl["ax"] + UP * 0.3)
        piece(mb, fl["p"], d, perp(d, n)[0], 0.022, 0.012, mid_of(DF_LEAF, 0.8), droop=0.1, rows=2)
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "petalgeo_0": (petal_skel, petal_patch, 3101, dict(R=0.66, H=0.004, npetal=750, nflower=0, var=0)),
    "petalgeo_1": (petal_skel, petal_patch, 3112, dict(R=0.74, H=0.004, npetal=720, nflower=9, var=1)),
    "cedarlittergeo_0": (litter_skel, litter, 3201, dict(R=0.56, H=0.012, nspray=200, ncone=26)),
    "sasageo_0": (sasa_skel, sasa, 3301, dict(R=0.36, H=0.78, nculm=22, nleaf=7)),
    "sasageo_1": (sasa_skel, sasa, 3312, dict(R=0.52, H=0.46, nculm=24, nleaf=6)),
    "fukigeo_0": (fuki_skel, fuki, 3401, dict(H=0.66, nleaf=9, nbud=2)),
    "horsetailgeo_0": (horsetail_skel, horsetail, 3501, dict(R=0.2, nstem=30, nfert=6)),
    "gengegeo_0": (genge_skel, genge, 3601, dict(R=0.3, nplant=5, nleaf=170, nhead=16)),
    "violetgeo_0": (violet_skel, violet, 3701, dict(nleaf=16, nflower=8)),
    "paintedferngeo_0": (fern_skel, fern, 3801, dict(H=0.44, nfrond=11, npair=11)),
    "mossstonegeo_0": (mossstone_skel, mossstone, 3901, dict(D=0.46, hk=0.75)),
    "dayflowergeo_0": (dayflower_skel, dayflower, 4001, dict(R=0.2, nstem=9, flower=0.7)),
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


ATLASES = {ATLAS: build_sakurageo_textures}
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
    # What they are for: the petals nearly white, pink in them, the second pinker; the litter russet, not black;
    # sasa green, its margin pale; the butterbur a soft bright green; the horsetail green, its cone pale brown; the
    # milk vetch magenta; the violet violet; the fern silvery grey-green; the moss a bright yellow-green, the stone
    # under it grey; the dayflower blue.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    cm = lambda r: wg.cell_mean(r, alb, mask)

    def dark(r):  # (the share of a cell's opaque texels that are near black)
        a, m = alb[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4], mask[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4]
        return float((a[m].sum(-1) < 90).mean())

    def cover(r):  # (the share of a cell that is opaque)
        return float(mask[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4].mean())
    p0, p1, t0, lt, lf, sl, sd, fk = cm(PT_PETAL[0]), cm(PT_PETAL[1]), cm(PT_TOP[0]), cm(CL_TOP), cm(CL_FRINGE), cm(SA_LEAF[0]), cm(SA_LEAF[1]), cm(FK_LEAF)
    hs, hc, gp, vp, fp, mo, ro, dp = cells_mean(HT_SHOOT, alb, mask), cm(HT_CONE), cm(GE_PETAL), cm(VI_PETAL[0]), cells_mean(PF_PINNA, alb, mask), cm(MS_MOSS), cm(MS_ROCK), cm(DF_PETAL)
    for what, m, good in (("cherry petal", p0, p0.min() > 215 and p0[0] > p0[1] and p0[0] >= p0[2]), ("pinker petal", p1, p1.min() > 195 and p1[0] - p1[1] > p0[0] - p0[1] + 4),
                          ("petal scatter", t0, t0.min() > 205 and 0.3 < cover(PT_TOP[0]) < 0.9 and cover(PT_FRINGE[0]) < 0.5 * cover(PT_TOP[0])),
                          ("sugi litter", lt, lt[0] > lt[1] > lt[2] and lt[0] - lt[2] > 45 and lt.sum() > 300 and dark(CL_TOP) < 0.02 and 0.5 < cover(CL_TOP) < 0.97),
                          ("litter's edge", lf, lf[0] > lf[1] > lf[2] and cover(CL_FRINGE) < 0.8 * cover(CL_TOP)),
                          ("sasa leaf", sl, sl[1] > sl[0] > sl[2] and 280 < sl.sum() < 520), ("sasa leaf, dried", sd, sd.sum() > sl.sum() + 30 and sd[1] >= sd[2]),
                          ("butterbur leaf", fk, fk[1] > fk[0] * 1.25 and fk[1] > fk[2] * 1.7 and fk[1] > 140), ("horsetail stem", hs, hs[1] > hs[0] * 1.2 and hs[1] > hs[2] * 1.5 and hs[1] > 135),
                          ("horsetail cone", hc, hc[0] > hc[1] > hc[2] and hc.sum() > 380), ("milk vetch floret", gp, gp[0] > 205 and gp[1] < 170 and gp[2] > 150 and gp[0] > gp[2]),
                          ("violet petal", vp, vp[2] > 170 and vp[2] > vp[0] > vp[1] and vp.sum() > 300), ("fern pinna", fp, fp.max() - fp.min() < 45 and fp[1] >= fp[0] and fp.sum() > 420),
                          ("moss", mo, mo[1] > mo[0] > mo[2] * 1.8 and mo[1] > 150 and dark(MS_MOSS) < 0.02), ("mossy stone", ro, ro[1] >= ro[2] and ro.sum() > 270 and dark(MS_ROCK) < 0.03),
                          ("dayflower petal", dp, dp[2] > 215 and dp[2] > dp[1] > dp[0] and dp[0] < 110)):
        print("%-18s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"petalgeo": (-58, 38), "cedarlittergeo": (-58, 32), "sasageo": (-58, 14), "fukigeo": (-58, 18), "horsetailgeo": (-58, 14), "gengegeo": (-58, 20), "violetgeo": (-58, 18),
        "paintedferngeo": (-58, 20), "mossstonegeo": (-58, 22), "dayflowergeo": (-58, 26)}
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("petalgeo_0", "petalgeo_1"), 38, 0.15), (("cedarlittergeo_0",), 30, 0.15), (("sasageo_0", "sasageo_1"), 14, 0.2), (("fukigeo_0", "paintedferngeo_0"), 16, 0.2),
    (("horsetailgeo_0", "gengegeo_0"), 16, 0.12), (("mossstonegeo_0", "dayflowergeo_0"), 22, 0.1), (("violetgeo_0",), 22, 0.08),
]


def valley(sc):
    """Damp brown earth under them."""
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.13, 0.1, 0.065, 1)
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
        path = "/tmp/sakurageo_row_%s.png" % kinds[0]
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
        build_sakurageo_textures()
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
        bu.PLANTS, wg.woodland = PLANTS, valley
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
