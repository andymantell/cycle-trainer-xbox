# build_dunesgeo.py - the small things of the Dunes' ground (the Schoorlse Duinen, North Holland: big old grey dunes
# of pale yellow-grey sand, plantations of Corsican and Scots pine over a floor of needles, open grey dune heath,
# blown-out bare sand, and rabbits everywhere) as real geometry, for where the rider is close enough (1 to 10 m, at
# a cyclist's eye height) to see a picture on a card for what it is. After photographs of each (iNaturalist, North
# Holland):
#   pinelittergeo_0/1     what lies under a black pine: a mat 1.2 m across of long fallen needles in pairs (10 - 15
#                         cm; russet to grey-brown), two or three cones (5 - 8 cm, glossy yellow-brown) lying on it
#                         (_1 with a fallen twig and flakes of bark). Nowhere 3 cm thick but for the cones.
#   dunemossgeo_0/1       grey dune moss (Campylopus introflexus): a carpet 1 m across on the sand, a dense low olive
#                         turf of little stars, each leaf ending in a white hair so that the whole is frosted grey;
#                         dry curled patches in it; its edge broken (_1 with tufts of reindeer lichen in it). Flat:
#                         nowhere 4 cm thick.
#   sandsedgegeo_0        sand sedge (Carex arenaria): shoots coming up in a straight line along a runner, a strip
#                         1.2 m long; each a tuft of a few stiff grey-green blades, 15 - 25 cm, some with a brown
#                         flower spike.
#   greyhairgeo_0         grey hair-grass (Corynephorus canescens): a dense bluish-grey tussock of fine bristle
#                         leaves, 15 - 25 cm, purplish-silver panicles above it.
#   burnetrosegeo_0       burnet rose (Rosa spinosissima): a low suckering thicket, 0.3 - 0.5 m, 1 m across: bristly
#                         stems, tiny pinnate leaves, a few creamy-white flowers and black hips.
#   creepingwillowgeo_0   creeping willow (Salix repens): a low sprawling patch, 0.3 - 0.6 m, 1.2 m across: small
#                         silvery grey-green leaves on thin brown stems.
#   buglossgeo_0          viper's bugloss (Echium vulgare): a rough rosette, three flowering spikes, 50 - 80 cm, of
#                         vivid blue flowers (their buds pink).
#   pansygeo_0            dune pansy (Viola tricolor subsp. curtisii): a low clump 20 cm across, violet-blue and
#                         yellow flowers on short stems.
#   hawkweedgeo_0         a hawkweed or cat's-ear: a hairy rosette, wiry stems 30 - 50 cm, small bright yellow heads.
#   polypodygeo_0         common polypody: a clump of simple once-cut fresh green fronds, 30 - 40 cm.
#   blowoutgeo_0          bare sand, 1.5 m, for the blowouts: wind ripples, a rabbit's scrapes with the sand kicked
#                         out behind them, a scatter of droppings, a few dead marram blades. Flat: nowhere 4 cm thick.
#   burrowgeo_0           a rabbit's burrow: a mound of spoil sand 0.8 m across, the hole in one side of it sloping
#                         down into it (deep shadow-brown, not black), droppings before it, trampled runs.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump:
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles; 3000 at most)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "dunesgeo". What lies flat is a skin whose rim is the colour of the game's ground there (the dune's
# sand, sRGB about 196 184 156; under the pines a needle-brown, about 128 102 74) and is cut out in a broken edge,
# so that it goes over into the ground with no line. Nothing is near black (a dark thing is a hole in the picture:
# the hips are a deep plum, the burrow's hole a shadow-brown). Nothing that lies stands up as a shard: a flat
# skin's parts are laid flat at every level.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_dunesgeo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_dunesgeo.py textures     # only the atlas
#     python3 -I tools/plants/build_dunesgeo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_dunesgeo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_dunesgeo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_dunesgeo.py lineup       # only the line-up
#     python3 -I tools/plants/build_dunesgeo.py models previews pansygeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{pinelittergeo_0/1,dunemossgeo_0/1,sandsedgegeo_0,greyhairgeo_0,burnetrosegeo_0,
#                         creepingwillowgeo_0,buglossgeo_0,pansygeo_0,hawkweedgeo_0,polypodygeo_0,blowoutgeo_0,
#                         burrowgeo_0}{,_mid,_far}.glb
#     game/assets/plants/textures/dunesgeo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, dunesgeo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_rotoruageo.py and build_wintergeo.py: Y up, metres, origin at the base (the ground), one
# mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:dunesgeo", no images embedded,
# baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside [0,1] and kept
# inside their cells. Smooth normals. Every flat skin's rim is at y = 0 all round; nothing is under y = 0 (the game
# lets a model go 12 cm down: the burrow's hole goes down into its own mound instead). Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
from build_plants import Canvas, MeshBuilder, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import _d, blit, cell_canvas, cuv, dirh, disc, fill, gtube, mid_of, perp, piece, ramp, strip, surf  # noqa: E402
from build_woodfloor2 import mx, px, streaks  # noqa: E402
from build_alpinegeo import dot, flat, leaf1, leaf4, nz  # noqa: E402
from build_moorgeo import arc, arch, cross2, stem_skin  # noqa: E402
from build_meadowgeo import every, orb  # noqa: E402
from build_canyongeo import Crust, knobs  # noqa: E402
from build_medgeo import along, mat  # noqa: E402
from build_sakurageo import funnel, uvgrid  # noqa: E402
from build_fjordgeo import cl_floret  # noqa: E402
from build_rforestgeo import lamina, paint_leaf, sheet_spec, stalk_pts  # noqa: E402
from build_wintergeo import lay, lobs  # noqa: E402
from build_rotoruageo import fern, fern_skel, flatbit, fringe_cut, grasslike, skin  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "dunesgeo"
LINEUP_COPY = "/mnt/project-files/dunesgeo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
PAD = wg.PAD
LODS = ("", "_mid", "_far")
NEAR = {"pinelittergeo": (1000, 3000), "dunemossgeo": (1000, 3000), "sandsedgegeo": (600, 3000), "greyhairgeo": (600, 3000), "burnetrosegeo": (1000, 3000), "creepingwillowgeo": (800, 3000),
        "buglossgeo": (500, 3000), "pansygeo": (300, 3000), "hawkweedgeo": (500, 3000), "polypodygeo": (1000, 3000), "blowoutgeo": (1000, 3000), "burrowgeo": (1000, 3000)}
FLAT = ("pinelittergeo", "dunemossgeo", "blowoutgeo")  # (these lie on the ground: their lowest points are at y = 0 all across them)
THIN = {"dunemossgeo": 0.04, "blowoutgeo": 0.04}  # (and these no thicker than this)
DEEPEST = -0.12  # (what the game lets a model go under its origin; none of these goes under it at all)
SAND = rgb(196, 184, 156)  # (the game's dune sand: what a skin's rim is on the open dune)
GROUND_PN = rgb(128, 102, 74)  # (and its ground under the pines, needle-brown: what the pine litter's rim is)
DROPPING = rgb(128, 100, 68)  # (a rabbit's dropping: a dry brown pellet of chewed grass)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Skins (opaque; a cell's bottom is the part's base): a pine cone's scales; a pine twig; the rose's bristly stem;
# the willow's; the bugloss's; the hawkweed's and pansy's; the polypody's stipe. Cut out: a sand sedge's blade, two;
# a dead marram blade; fallen pine needles in pairs, two; flakes of pine bark; a rose petal; the pansy looked into,
# two; the hawkweed's head looked down on; the bugloss's flower looked into; the rose's flower looked into.
# Skins again: a rose hip's; the hawkweed's involucre; a rabbit's dropping.
PN_CONE = (0, 0, 128, 160)
PN_TWIG = (128, 0, 160, 160)
RO_STEM = (160, 0, 192, 160)
WL_STEM = (192, 0, 224, 160)
BG_STEM = (224, 0, 256, 160)
HW_STEM = (256, 0, 288, 160)
PP_STIPE = (288, 0, 320, 160)
SS_BLADE = [(320, 0, 352, 160), (352, 0, 384, 160)]
MR_BLADE = (384, 0, 416, 160)
PN_FASC = [(416, 0, 480, 160), (480, 0, 544, 160)]
PN_BARK = [(544, 0, 608, 80), (544, 80, 608, 160)]
RO_PETAL = (608, 0, 672, 80)
RO_HIP = (608, 80, 672, 160)
PA_FACE = [(672, 0, 752, 80), (672, 80, 752, 160)]
HW_HEAD = (752, 0, 832, 80)
HW_BUD = (752, 80, 832, 160)
BG_FLOWER = (832, 0, 896, 80)
DROP = (832, 80, 896, 160)
RO_FACE = (896, 0, 1024, 128)
# Shoots and leaves (cut out; the foot at the bottom): a rose shoot, two (the second with hips); a willow shoot,
# two; the bugloss's flowering spike, its rosette leaf; the hawkweed's leaf; a polypody's lobe, its whole frond (the
# lower levels'); a tuft of grey hair-grass.
RO_SPRAY = [(0, 160, 128, 416), (128, 160, 256, 416)]
WL_SPRAY = [(256, 160, 384, 416), (384, 160, 512, 416)]
BG_SPIKE = (512, 160, 608, 416)
BG_LEAF = (608, 160, 672, 416)
HW_LEAF = (672, 160, 736, 416)
PP_PINNA = (736, 160, 800, 416)
PP_FROND = (800, 160, 928, 416)
GH_TUFT = (928, 160, 1024, 416)
# Looked down on (opaque; mirrored, they tile), and their edges (the skin at the bottom, broken up and then nothing
# at the top): the pine's needle mat; the moss. The hair-grass's panicles on their stems (cut out).
PN_TOP = (0, 416, 224, 640)
PN_FRINGE = (224, 416, 448, 640)
MS_TOP = (448, 416, 672, 640)
MS_FRINGE = (672, 416, 896, 640)
GH_PANICLE = (896, 416, 1024, 640)
# The blown sand looked down on (the whole skin's picture: its scrapes are where the model's are), the sand's edge;
# the burrow's mound looked down on (likewise); the hole looked into; a tuft of reindeer lichen looked down on; a
# pansy's leaf; a sand sedge's flowering stalk.
SA_TOP = (0, 640, 224, 864)
SA_FRINGE = (224, 640, 448, 864)
BU_TOP = (448, 640, 672, 864)
BU_HOLE = (672, 640, 800, 768)
CL_TUFT = (800, 640, 928, 768)
PA_LEAF = (672, 768, 736, 864)
SS_SPIKE = (928, 640, 992, 864)
# A sand sedge's tuft from the side, two (the second in flower); a pine cone lying, looked down on; the bugloss's
# rosette looked down on, and the hawkweed's (the far level's).
SS_TUFT = [(0, 864, 128, 1024), (128, 864, 256, 1024)]
PN_CONETOP = (256, 864, 352, 1024)
BG_ROSETTE = (352, 864, 512, 1024)
HW_ROSETTE = (512, 864, 672, 1024)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def lance(W=0.42, peak=0.75, foot=0.06):
    """A leaf's outline in its cell: widest where `peak` puts it (under 1: below its middle; over: above), drawn
    to a point; a stalk's width at its foot."""
    def fn(u, v):
        t = np.clip(v, 0, 1)
        wd = np.maximum(W * np.sin(np.pi * t ** peak) ** 0.8, foot * (t < 0.6))
        return ((np.abs(u - 0.5) < wd) & (v > 0.01) & (v < 0.99)).astype(np.float32), wd
    return fn


def strap(W=0.4):
    """A polypody's lobe: a strap, a little narrower to its blunt end, broad where it joins the rachis."""
    def fn(u, v):
        t = np.clip(v, 0, 1)
        wd = W * (1 - 0.3 * t) * np.clip((1 - t) / 0.1, 0, 1) ** 0.5
        return (np.abs(u - 0.5) < wd).astype(np.float32), wd
    return fn


def thin_out(kind, w):
    """How much of what is strewn over a cell is kept at a point: all of it; or (an edge's cell) less and less up it."""
    return (lambda q: 1.0) if kind == 0 else (lambda q: max(0.0, 1 - (1 - q[1] / w) / 0.7) ** 1.5)


def at_px(field, p):
    """A noise field (of a cell's size) at a point of its cell canvas."""
    h, w = field.shape
    return float(field[min(max(int(p[1] * SS), 0), h - 1), min(max(int(p[0] * SS), 0), w - 1)])


PN_COLS = (rgb(170, 112, 68), rgb(152, 100, 64), rgb(188, 134, 82), rgb(142, 116, 96), rgb(162, 140, 114), rgb(178, 122, 72), rgb(132, 106, 88), rgb(196, 150, 96))


def pn_pair(sub, rng, p, ang, L, r=0.6, spread=0.12):
    """A fallen fascicle of black pine: two long stiff needles out of one short grey sheath, a little apart, each
    bent once; russet, greying with age."""
    c = PN_COLS[int(rng.integers(len(PN_COLS)))] * rng.uniform(0.94, 1.06)
    p = np.asarray(p, float)
    for k in (-1, 1):
        a = ang + k * spread * 0.5 + rng.normal(0, 0.02)
        f = rng.uniform(0.4, 0.7)
        m = p + _d(a) * L * f
        e = m + _d(a + rng.normal(0, 0.1)) * L * (1 - f)
        sub.capsule(p, m, r, r, c * 0.95, c, hamp=1.0, rough=0.55, shade=0.15)
        sub.capsule(m, e, r, r * 0.6, c, c * 1.05, hamp=1.0, rough=0.55, shade=0.15)
    sub.capsule(p, p + _d(ang) * L * 0.06, r * 1.7, r * 1.4, rgb(124, 104, 88), rgb(138, 116, 96), hamp=1.3, rough=0.8, shade=0.1)


def cone_col(hf):
    """A black pine cone's scales: glossy yellow-brown, each one's boss paler."""
    return mx(rgb(138, 100, 58), rgb(210, 170, 100), 0.1 + 0.85 * hf)


def paint_pine(cv, rng):
    hf, n1 = knobs(rng, *(int(x) for x in px(PN_CONE)), 13 * SS, r=(0.62, 0.9)), nz(rng, PN_CONE, 1.6, 4.0)
    fill(cv, PN_CONE, lambda u, v: (mx(cone_col(hf), rgb(160, 140, 112), 0.2 * smoothstep(0.4, 1.4, n1)), 2.4 * hf, 0.42))
    hf2 = knobs(rng, *(int(x) for x in px(PN_CONETOP)), 12 * SS, r=(0.62, 0.9))

    def conetop(u, v):  # a cone lying, looked down on: an egg, its stalk's end at the bottom
        t = np.clip((v - 0.04) / 0.92, 0, 1)
        wd = 0.42 * np.clip(np.sin(np.pi * t ** 0.7), 0, 1) ** 0.75
        rho = np.abs(u - 0.5) / np.maximum(wd, 1e-3)
        return cone_col(hf2) * (1 - 0.18 * rho * rho)[..., None], 2.4 * hf2 + 3 * np.sqrt(np.clip(1 - rho * rho, 0, 1)), 0.42, ((rho < 1.0) & (v > 0.04) & (v < 0.96)).astype(np.float32)
    fill(cv, PN_CONETOP, conetop)
    stem_skin(cv, rng, PN_TWIG, [(0.0, rgb(120, 102, 86)), (0.5, rgb(142, 118, 94)), (1.0, rgb(134, 110, 84))], k=8, amp=0.14, rough=0.85)
    for i, rect in enumerate(PN_FASC):
        sub = cell_canvas(rect)
        for k in range(1 + i):
            pn_pair(sub, rng, (28.0 + 12.0 * k + 4 * (1 - i), 156.0), rng.normal(0, 0.03) + (0.06 if k else -0.02), rng.uniform(140, 150), r=1.8, spread=0.13)
        blit(cv, sub, rect)
    for i, rect in enumerate(PN_BARK):  # a flake of the pine's bark: a plate, brown with a grey bloom, its broken edge darker
        m1, m2 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.2, 6.0)

        def flake(u, v, i=i, m1=m1, m2=m2):
            rho = np.hypot((u - 0.5) / (0.44 - 0.1 * i), (v - 0.5) / 0.42) * (1 + 0.3 * m1 + 0.1 * m2)
            c = mx(rgb(128, 98, 78), rgb(180, 146, 116), 0.5 + 0.3 * m1 + 0.2 * m2)
            c = mx(c, rgb(150, 132, 120), 0.5 * smoothstep(0.3, 1.2, m2))
            return mx(c, rgb(110, 80, 62), 0.8 * smoothstep(0.6, 1.0, rho)), 1.2 * (1 - rho * rho) + 0.6 * m2, 0.9, (rho < 1.0).astype(np.float32)
        fill(cv, rect, flake)
    for kind, rect in enumerate((PN_TOP, PN_FRINGE)):  # the mat looked down on: needles every way, layer on layer, the upper the paler
        sub = cell_canvas(rect)
        w = rect[2] - rect[0]
        flat(sub, GROUND_PN, 0.9, nz(rng, rect, 1.2, 8.0), 0.1)
        thin = thin_out(kind, w)
        for k in range(1700):
            p = rng.uniform(1, w - 1, 2)
            if rng.random() < thin(p):
                pn_pair(sub, rng, p, rng.uniform(0, 6.28), rng.uniform(36, 54), r=0.6 + 0.12 * k / 1700, spread=rng.uniform(0.05, 0.22))
        if kind == 1:
            fringe_cut(sub, rng, rect, GROUND_PN, at=0.52, wid=0.28)
        blit(cv, sub, rect)


CL_R = 0.6  # (how much of its cell a lichen tuft's picture fills, of the half cell)
HAIR = rgb(222, 224, 210)  # (the white hair a Campylopus leaf ends in)


def ms_star(sub, rng, p, r, c, hair):
    """A Campylopus shoot looked down on: a little star of stiff leaves; out of the end of each a white hair, bent
    back (many of them are the carpet's grey frost)."""
    a0, n = rng.uniform(0, 6.28), int(rng.integers(6, 9))
    for k in range(n):
        a = a0 + k * 6.283 / n + rng.normal(0, 0.2)
        q = p + _d(a) * r * rng.uniform(0.7, 1.0)
        sub.capsule(p, q, r * 0.24, r * 0.1, c * 0.86, c * 1.05, hamp=1.2, rough=0.85, shade=0.0)
        if rng.random() < hair:
            sub.capsule(q, q + _d(a + rng.normal(0, 0.6)) * r * 0.7, 0.5, 0.36, HAIR * 0.95, HAIR, hamp=1.6, rough=0.6, shade=0.0)


def paint_moss(cv, rng):
    for kind, rect in enumerate((MS_TOP, MS_FRINGE)):  # the carpet looked down on: stars shoulder to shoulder; in patches dry, curled shut and greyer
        sub = cell_canvas(rect)
        w = rect[2] - rect[0]
        dry = nz(rng, rect, 2.2, 2.0)
        flat(sub, rgb(100, 106, 62), 0.9, nz(rng, rect, 1.6, 4.0), 0.12)
        thin = thin_out(kind, w)
        for k in range(3000):
            p = rng.uniform(0, w, 2)
            if rng.random() > thin(p):
                continue
            t = float(smoothstep(0.5, 1.1, at_px(dry, p)))
            c = _mix(_mix(rgb(96, 112, 56), rgb(144, 152, 84), rng.random()), _mix(rgb(124, 116, 86), rgb(158, 150, 116), rng.random()), t) * (0.84 + 0.2 * k / 3000)
            ms_star(sub, rng, p, rng.uniform(3.0, 4.6) * (1 - 0.3 * t), c, 0.72 + 0.25 * t)
        if kind == 1:
            fringe_cut(sub, rng, rect, SAND, at=0.5, wid=0.3)
        blit(cv, sub, rect)
    sub = cell_canvas(CL_TUFT)  # a tuft of reindeer lichen looked down on: pale grey-green branch ends, crowded
    ph = rng.uniform(0, 6.28, 2)
    for k in range(190):  # (its outline lobed; all of it well inside its cell, so that a few-sided dome carries it whole: CL_R of the cell's half)
        th = rng.uniform(0, 6.28)
        p = np.array([64.0, 64.0]) + _d(th) * 64.0 * CL_R / 1.28 * (1 + 0.18 * math.sin(3 * th + ph[0]) + 0.1 * math.sin(5 * th + ph[1])) * math.sqrt(rng.random())
        cl_floret(sub, rng, p, rng.uniform(3.6, 5.4), dark=0.8 + 0.2 * k / 190)
    blit(cv, sub, CL_TUFT)


def ss_green(rng):
    """Sand sedge: a stiff grey-green."""
    return _mix(rgb(104, 134, 82), rgb(148, 168, 108), rng.random()) * rng.uniform(0.95, 1.05)


SS_BROWN = (rgb(146, 100, 58), rgb(196, 150, 92))  # its spikelets: chestnut, paler chaff


def ss_spike(sub, rng, p, ang, L, r=1.0):
    """A sand sedge's spike at a stalk's end: spikelets up it on both sides, close, the upper smaller."""
    p = np.asarray(p, float)
    for k in range(7):
        f = k / 6
        b = p + _d(ang) * L * f
        c = _mix(*SS_BROWN, rng.random())
        sub.capsule(b, b + _d(ang + (1 if k % 2 else -1) * rng.uniform(0.3, 0.6)) * L * 0.3 * (1 - 0.5 * f), 2.6 * r * (1 - 0.35 * f), 1.2 * r, c * 0.9, c, hamp=1.6, rough=0.75)


def paint_sedge(cv, rng):
    tip = lambda c, u, v, xr, ph, n1, n3: mx(c, rgb(196, 178, 128), smoothstep(0.78, 0.97, v + 0.05 * n1))  # (its tip dead: straw)
    paint_leaf(cv, rng, SS_BLADE[0], grasslike(), rgb(102, 132, 80), rgb(144, 166, 106), rgb(160, 178, 122), nside=1, slope=0.0, rough=0.5, strength=0.35, pattern=tip)
    paint_leaf(cv, rng, SS_BLADE[1], grasslike(0.36), rgb(124, 138, 84), rgb(166, 170, 110), rgb(176, 182, 128), nside=1, slope=0.0, rough=0.55, strength=0.35,
               pattern=lambda c, u, v, xr, ph, n1, n3: mx(c, rgb(196, 178, 128), smoothstep(0.5, 0.9, v + 0.08 * n1)))
    for i, rect in enumerate(SS_TUFT):  # a tuft from the side: a few stiff blades out of one foot, straight, their ends bent; the second in flower
        sub = cell_canvas(rect)
        p = np.array([64.0, 157.0])
        if i:
            e = p + _d(0.06) * 140.0
            sub.capsule(p, e, 1.5, 1.1, rgb(118, 140, 84), rgb(150, 150, 96), hamp=1.3, rough=0.6)
            ss_spike(sub, rng, e - _d(0.06) * 26.0, 0.06, 26.0)
        for k in range(7):
            a = (k - 3) * 0.17 + rng.normal(0, 0.05)
            c = ss_green(rng)
            arc(sub, p + np.array([rng.normal(0, 2.0), 0.0]), a, rng.uniform(100, 148) * (1 - 0.35 * abs(a)), rng.normal(0, 0.25) + a * 0.5, 2.5, c * 0.92, _mix(c, rgb(196, 178, 128), 0.45), rough=0.5, taper=0.7)
        blit(cv, sub, rect)
    sub = cell_canvas(SS_SPIKE)  # the flowering stalk: three-cornered, bare; the spike at its end
    p, e = np.array([32.0, 221.0]), np.array([34.0, 14.0])
    sub.capsule(p, e + np.array([0.0, 40.0]), 2.0, 1.4, rgb(116, 140, 84), rgb(150, 152, 98), hamp=1.4, rough=0.6)
    ss_spike(sub, rng, e + np.array([0.0, 50.0]), 0.01, 50.0, r=1.9)
    blit(cv, sub, SS_SPIKE)
    c = rgb(206, 190, 148)  # a dead marram blade: rolled, straw, weathering grey
    sub = cell_canvas(MR_BLADE)
    arc(sub, (15.0, 157.0), 0.01, 152.0, 0.04, 3.6, c * 0.95, _mix(c, rgb(186, 180, 160), 0.6), n=8, rough=0.6, taper=0.75)
    sub.capsule((15.0, 150.0), (16.0, 60.0), 0.8, 0.5, c * 0.84, c * 0.9, hamp=0.4, rough=0.6, shade=0.0)
    blit(cv, sub, MR_BLADE)


def gh_blue(rng):
    """Grey hair-grass: a glaucous blue-grey."""
    return _mix(rgb(126, 156, 158), rgb(174, 196, 196), rng.random()) * rng.uniform(0.95, 1.05)


def paint_greyhair(cv, rng):
    sub = cell_canvas(GH_TUFT)  # a tuft: bristles fanned out of a foot of pinkish sheaths, straight and stiff; a dead straw one here and there
    p = np.array([48.0, 253.0])
    for k in range(64):
        a = rng.normal(0, 0.17)
        c1 = gh_blue(rng) if rng.random() > 0.12 else rgb(198, 184, 148) * rng.uniform(0.95, 1.05)
        arc(sub, p + np.array([rng.normal(0, 3.0), 0.0]), a, rng.uniform(150, 242) * (1 - 0.6 * abs(a)), rng.normal(0, 0.14), 1.25, _mix(rgb(166, 132, 138), c1, 0.3), c1, n=6, hamp=1.0, rough=0.55, taper=0.6)
    blit(cv, sub, GH_TUFT)
    sub = cell_canvas(GH_PANICLE)  # its panicles: slender stems; at each one's end a narrow tuft of tiny spikelets, purplish silver
    p = np.array([64.0, 221.0])
    for k in range(5):
        a = (k - 2) * 0.12 + rng.normal(0, 0.03)
        L = rng.uniform(150, 205) * (1 - 0.3 * abs(a))
        e = p + _d(a) * L
        sub.capsule(p + np.array([(k - 2) * 2.0, 0.0]), e, 1.0, 0.7, rgb(170, 150, 140), rgb(178, 150, 152), hamp=1.2, rough=0.6)
        for j in range(36):
            f = rng.random()
            q = e - _d(a) * 52.0 * f + np.array([rng.normal(0, 1.2 + 3.8 * math.sin(math.pi * min(f + 0.1, 1.0))), 0.0])
            c = _mix(rgb(184, 164, 166), rgb(226, 220, 214), rng.random())
            sub.capsule(q, q - _d(a + rng.normal(0, 0.5)) * rng.uniform(2.5, 4.5), 1.25, 0.8, c * 0.95, c, hamp=1.5, rough=0.7, shade=0.0)
    for k in range(12):
        a = rng.normal(0, 0.3)
        c1 = gh_blue(rng)
        arc(sub, p + np.array([rng.normal(0, 4.0), 0.0]), a, rng.uniform(60, 110), rng.normal(0, 0.2), 1.25, _mix(rgb(166, 132, 138), c1, 0.3), c1, n=5, rough=0.55, taper=0.6)
    blit(cv, sub, GH_PANICLE)


def ro_green(rng):
    """Burnet rose: a fresh mid green, a little blue in it."""
    return _mix(rgb(70, 116, 54), rgb(116, 154, 74), rng.random()) * rng.uniform(0.95, 1.05)


RO_PLUM = (rgb(84, 50, 60), rgb(126, 80, 92))  # a hip: black to the eye, here a deep plum (nothing in the game is black)


def ro_leaf(sub, rng, p, ang, L, tone=1.0):
    """A burnet rose's leaf painted small: seven or nine tiny round toothed leaflets in pairs along a rachis, one at its end."""
    p, n = np.asarray(p, float), int(rng.integers(3, 5))
    for i in range(n):
        b = p + _d(ang) * L * (i + 0.7) / (n + 0.6)
        for s in (-1, 1):
            sub.leaf(b, ang + s * rng.uniform(0.95, 1.25), L * 0.27, L * 0.19, ro_green(rng) * tone, hamp=1.2, rough=0.5, rib=0.15)
    sub.leaf(p + _d(ang) * L * 0.86, ang, L * 0.29, L * 0.2, ro_green(rng) * tone, hamp=1.2, rough=0.5, rib=0.15)
    sub.capsule(p, p + _d(ang) * L * 0.88, 0.7, 0.5, rgb(132, 104, 70), rgb(120, 134, 72), hamp=1.3, rough=0.5)


def ro_shoot(sub, rng, w, h, hips):
    """A rose shoot: a stem thick with fine bristles, zigzag; a leaf at every joint, to alternate sides; (on some) hips on short stalks."""
    p, ln, n = np.array([w / 2, h - PAD]), h - 2 * PAD - 10, 9
    q = p
    for i in range(n):
        f = (i + 1) / n
        sg = 1 if i % 2 else -1
        q2 = p - np.array([sg * 3.0 * (1 - f), ln * f])
        for _ in range(7):  # bristles: straight, fine, pale
            b = q + (q2 - q) * rng.random()
            sub.capsule(b, b + _d(rng.choice([-1, 1]) * rng.uniform(1.0, 1.9)) * rng.uniform(3.0, 5.5), 0.5, 0.3, rgb(176, 138, 104), rgb(196, 166, 128), hamp=0.8, rough=0.6, shade=0.0)
        sub.capsule(q, q2, 2.3 * (1 - 0.5 * f), 2.3 * (1 - 0.5 * f), rgb(138, 92, 68), rgb(146, 104, 72), hamp=1.6, rough=0.6)
        ro_leaf(sub, rng, q2, sg * rng.uniform(0.75, 1.15), rng.uniform(42, 54) * (1 - 0.3 * f), tone=0.92 + 0.12 * f)
        if hips and i in hips:
            c = q2 + _d(-sg * 0.8) * 15.0
            sub.capsule(q2, c, 0.8, 0.7, rgb(132, 96, 70), rgb(126, 84, 70), hamp=1.2, rough=0.6)
            dot(sub, c, 6.4, _mix(*RO_PLUM, 0.2), hamp=2.4, rough=0.3)
            dot(sub, c + np.array([-1.8, -1.8]), 2.2, RO_PLUM[1], hamp=2.6, rough=0.25)
        q = q2
    ro_leaf(sub, rng, q, rng.normal(0, 0.15), 40.0, tone=1.06)


def paint_rose(cv, rng):
    hf, n1 = knobs(rng, *(int(x) for x in px(RO_STEM)), 4 * SS, r=(0.25, 0.45)), streaks(rng, *px(RO_STEM), 8)

    def stem(u, v):  # red-brown, thick with bristles (pale points)
        c = ramp(v, [(0.0, rgb(118, 88, 68)), (0.6, rgb(144, 96, 70)), (1.0, rgb(136, 112, 70))]) * (1 + 0.1 * n1)[..., None]
        return mx(c, rgb(190, 158, 122), 0.8 * smoothstep(0.55, 0.85, hf)), 1.0 * n1 + 2.0 * hf, 0.65
    fill(cv, RO_STEM, stem)
    for i, rect in enumerate(RO_SPRAY):
        sub = cell_canvas(rect)
        ro_shoot(sub, rng, rect[2] - rect[0], rect[3] - rect[1], (2, 5, 6) if i else ())
        blit(cv, sub, rect)
    cream = (rgb(238, 230, 198), rgb(250, 246, 228))
    sub = cell_canvas(RO_PETAL)  # a petal: broad, notched; cream, a little yellow at its foot
    sub.leaf((32.0, 78.0), 0.0, 74.0, 62.0, cream[1], hamp=1.4, rough=0.5, shade=0.08, rib=0.0)
    sub.leaf((32.0, 76.0), 0.0, 40.0, 30.0, _mix(cream[0], rgb(236, 220, 150), 0.5), hamp=1.4, rough=0.5, shade=0.0, rib=0.0)
    blit(cv, sub, RO_PETAL)
    sub = cell_canvas(RO_FACE)  # the flower looked into: five petals, a boss of yellow stamens
    for k in range(5):
        a = k * 2 * math.pi / 5 + 0.2
        sub.leaf(np.array([64.0, 64.0]) + _d(a) * 5.0, a, 56.0, 52.0, _mix(*cream, 0.5 + 0.5 * (k % 2)), hamp=1.4, rough=0.5, shade=0.1, rib=0.0)
    for k in range(60):
        q = np.array([64.0, 64.0]) + _d(rng.uniform(0, 6.28)) * 15.0 * math.sqrt(rng.random())
        dot(sub, q, 1.7, _mix(rgb(226, 178, 44), rgb(250, 222, 90), rng.random()), hamp=2.2, rough=0.6)
    dot(sub, (64.0, 64.0), 4.5, rgb(190, 196, 96), hamp=2.4, rough=0.5)
    blit(cv, sub, RO_FACE)
    n2 = nz(rng, RO_HIP, 1.6, 3.0)
    fill(cv, RO_HIP, lambda u, v: (mx(mx(RO_PLUM[0], RO_PLUM[1], 0.4 + 0.3 * n2 + 0.5 * np.exp(-((u - 0.3) / 0.12) ** 2 - ((v - 0.62) / 0.16) ** 2)), rgb(118, 92, 70), smoothstep(0.86, 0.97, v)), 0.4 * n2, 0.28))


def wl_grey(rng):
    """Creeping willow: silvery grey-green above; silky white beneath (a leaf turned over, now and then)."""
    return (_mix(rgb(176, 188, 170), rgb(204, 212, 196), rng.random()) if rng.random() < 0.22 else _mix(rgb(108, 134, 96), rgb(156, 174, 134), rng.random())) * rng.uniform(0.95, 1.05)


def wl_shoot(sub, rng, p, ang, ln, r, side=0):
    """A willow shoot: a thin brown stem; small oval pointed leaves up it to alternate sides, close, the youngest at its end."""
    p, n = np.asarray(p, float), max(4, int(ln / 13))
    q = p
    for i in range(n):
        f = (i + 1) / n
        q2 = p + _d(ang + 0.1 * math.sin(f * 4.0)) * ln * f
        sub.capsule(q, q2, r * (1 - 0.6 * f), r * (1 - 0.6 * f), rgb(126, 92, 62), _mix(rgb(150, 112, 70), rgb(150, 150, 84), f), hamp=1.5, rough=0.6)
        sg = 1 if i % 2 else -1
        sub.leaf(q2, ang + sg * rng.uniform(0.5, 0.95), rng.uniform(20, 29) * (1 - 0.3 * f * f), rng.uniform(8.5, 11.5), wl_grey(rng), hamp=1.2, rough=0.55, rib=0.3)
        if side and i in (2, 5) and ln > 120:
            wl_shoot(sub, rng, q2, ang - sg * rng.uniform(0.5, 0.8), ln * 0.36, r * 0.7)
        q = q2
    sub.leaf(q, ang, 20.0, 8.0, wl_grey(rng) * 1.05, hamp=1.2, rough=0.55, rib=0.3)


def paint_willow(cv, rng):
    stem_skin(cv, rng, WL_STEM, [(0.0, rgb(116, 90, 66)), (0.6, rgb(140, 102, 66)), (1.0, rgb(152, 128, 76))], k=8, amp=0.1, rough=0.6)
    for i, rect in enumerate(WL_SPRAY):
        sub = cell_canvas(rect)
        wl_shoot(sub, rng, (64.0 + (5 if i else -5), 252.0), (0.03, -0.03)[i], 236.0, 2.4, side=1)
        blit(cv, sub, rect)


def bg_green(rng):
    """Viper's bugloss: a dull rough green."""
    return _mix(rgb(82, 116, 60), rgb(122, 150, 82), rng.random()) * rng.uniform(0.95, 1.05)


BG_BLUE = (rgb(58, 82, 204), rgb(110, 122, 238))  # its flowers: a vivid blue
BG_PINK = (rgb(206, 96, 152), rgb(236, 150, 190))  # their buds, and their long stamens: pink


def paint_bugloss(cv, rng):
    hf, n1 = knobs(rng, *(int(x) for x in px(BG_STEM)), 5 * SS, r=(0.2, 0.4)), streaks(rng, *px(BG_STEM), 8)

    def stem(u, v):  # green, rough: a red-brown spot at the foot of every bristle
        c = ramp(v, [(0.0, rgb(112, 124, 76)), (0.5, rgb(112, 142, 82)), (1.0, rgb(126, 152, 92))]) * (1 + 0.08 * n1)[..., None]
        return mx(c, rgb(128, 78, 66), 0.85 * smoothstep(0.5, 0.8, hf)), 0.8 * n1 + 2.0 * hf, 0.7
    fill(cv, BG_STEM, stem)
    speck = lambda c, u, v, xr, ph, n1, n3: mx(c, rgb(170, 188, 134), 0.55 * smoothstep(0.9, 1.5, n3))  # (pale bristle bases: it is rough to the eye)
    paint_leaf(cv, rng, BG_LEAF, lance(0.42, 0.9), rgb(80, 114, 58), rgb(120, 150, 80), rgb(156, 178, 116), nside=1, slope=0.0, rough=0.7, strength=0.7, pattern=speck, pf=12.0)
    sub = cell_canvas(BG_SPIKE)  # the spike: up the stem short coiled side branches, each with a row of flowers (open below, in bud at its coiled end) among bristly green bracts
    p, ln = np.array([48.0, 253.0]), 240.0
    sub.capsule(p, p - np.array([0.0, ln]), 3.0, 1.4, rgb(110, 138, 80), rgb(124, 150, 90), hamp=1.6, rough=0.7)
    n = 19
    for i in range(n):
        f = 0.06 + 0.92 * i / (n - 1)
        b = p - np.array([0.0, ln * f])
        sg = 1 if i % 2 else -1
        cl, a = 34.0 * (1 - 0.72 * f) + 5.0, sg * (1.15 - 0.45 * f)
        sub.leaf(b, a + sg * 0.35, cl * 1.15, 6.0, bg_green(rng), hamp=1.1, rough=0.7, rib=0.2)
        m = max(2, int(cl / 6.5))
        for k in range(m):
            g = (k + 1) / m
            q = b + _d(a - sg * 0.5 * g * g) * cl * g
            sub.leaf(q, a - sg * 1.3, 7.0, 3.6, bg_green(rng) * 0.95, hamp=1.0, rough=0.7, rib=0.0)
            if g > 0.8 and m > 2:
                dot(sub, q + _d(a - sg * 1.0) * 2.0, 2.3, _mix(*BG_PINK, rng.random()), hamp=1.8, rough=0.5)
            else:
                c0 = q + _d(a - sg * 1.57) * 3.0
                dot(sub, c0, 4.3 * (1 - 0.25 * f), _mix(*BG_BLUE, rng.random()), hamp=1.8, rough=0.45)
                dot(sub, c0 + _d(a - sg * 1.57) * 1.5, 1.7, _mix(BG_BLUE[1], rgb(170, 176, 246), 0.6), hamp=2.2, rough=0.45)
                sub.capsule(c0, c0 + _d(a - sg * 1.2) * 6.0, 0.55, 0.45, BG_PINK[0], BG_PINK[1], hamp=2.4, rough=0.5, shade=0.0)
    blit(cv, sub, BG_SPIKE)
    sub = cell_canvas(BG_FLOWER)  # a flower looked into: a funnel of five lobes, the upper the longer; four long pink stamens out of it
    c0 = np.array([32.0, 40.0])
    for k in range(5):
        a = k * 2 * math.pi / 5
        sub.leaf(c0 + _d(a) * 2.0, a, 24.0 + 6.0 * math.cos(a), 24.0, _mix(*BG_BLUE, 0.3 + 0.5 * (k % 2)), hamp=1.4, rough=0.45, shade=0.1, rib=0.0)
    dot(sub, c0, 7.0, rgb(84, 70, 178), hamp=1.0, rough=0.45)
    for k in range(4):
        e = c0 + _d(2.3 + 0.55 * k) * rng.uniform(17, 23)
        sub.capsule(c0, e, 1.0, 0.8, BG_PINK[0], BG_PINK[1], hamp=2.2, rough=0.5, shade=0.0)
        dot(sub, e, 1.7, rgb(120, 110, 170), hamp=2.6, rough=0.5)
    blit(cv, sub, BG_FLOWER)
    paint_rosette(cv, rng, BG_ROSETTE, 15, (54, 74), 0.2, bg_green)


def paint_rosette(cv, rng, rect, n, L, wk, col):
    """A rosette looked down on (the far level's): leaves every way out of its middle, the inner the shorter and brighter."""
    sub = cell_canvas(rect)
    c0 = np.array([(rect[2] - rect[0]) / 2.0, (rect[3] - rect[1]) / 2.0])
    for k in range(n):
        a, ln = k * GA + rng.normal(0, 0.1), rng.uniform(*L) * (1 - 0.45 * k / n)
        sub.leaf(c0 + _d(a) * 3.0, a, ln, ln * wk, col(rng) * (0.9 + 0.16 * k / n), hamp=1.3, rough=0.6, rib=0.3)
    blit(cv, sub, rect)


PA_VIOLET = (rgb(98, 76, 196), rgb(146, 124, 228))  # the dune pansy's upper petals: violet-blue
PA_YELLOW = (rgb(240, 206, 70), rgb(250, 232, 130))  # its lip: yellow (on some the side petals too, paler)


def paint_pansy(cv, rng):
    for i, rect in enumerate(PA_FACE):  # the flower looked into: two petals up, two to the sides, the lip down; dark whiskers into its yellow eye
        sub = cell_canvas(rect)
        c0 = np.array([40.0, 38.0])
        for sg in (-1, 1):
            sub.leaf(c0, sg * 0.5, 36.0, 31.0, _mix(*PA_VIOLET, 0.2 + 0.2 * i), hamp=1.4, rough=0.5, shade=0.1, rib=0.0)
        for sg in (-1, 1):
            sub.leaf(c0, sg * 1.75, 31.0, 27.0, _mix(*PA_VIOLET, 0.75) if i == 0 else _mix(PA_YELLOW[1], rgb(250, 244, 214), 0.5), hamp=1.5, rough=0.5, shade=0.1, rib=0.0)
        sub.leaf(c0 + np.array([0.0, -2.0]), math.pi, 37.0, 37.0, _mix(PA_VIOLET[1], rgb(214, 204, 240), 0.5) if i == 0 else PA_YELLOW[1], hamp=1.6, rough=0.5, shade=0.08, rib=0.0)
        sub.leaf(c0, math.pi, 21.0, 21.0, PA_YELLOW[0], hamp=1.7, rough=0.5, shade=0.0, rib=0.0)
        for a in (math.pi - 0.5, math.pi - 0.22, math.pi, math.pi + 0.22, math.pi + 0.5, 1.75, -1.75):
            sub.capsule(c0 + _d(a) * 4.0, c0 + _d(a) * (15.0 if abs(a) > 2 else 11.0), 0.7, 0.4, rgb(86, 58, 150), rgb(98, 70, 164), hamp=1.0, rough=0.5, shade=0.0)
        dot(sub, c0, 3.4, rgb(236, 170, 44), hamp=2.4, rough=0.5)
        blit(cv, sub, rect)
    sub = cell_canvas(PA_LEAF)  # a leaf: oblong, blunt, round-toothed; green
    sub.leaf((32.0, 93.0), 0.0, 88.0, 44.0, rgb(92, 138, 66), hamp=1.3, rough=0.5, rib=0.3)
    for k in range(5):
        for sg in (-1, 1):
            sub.capsule((32.0, 78.0 - 13.0 * k), (32.0 + sg * 13.0, 70.0 - 13.0 * k), 0.7, 0.4, rgb(120, 162, 86), rgb(108, 150, 76), hamp=0.4, rough=0.5, shade=0.0)
    blit(cv, sub, PA_LEAF)


def hw_green(rng):
    """The hawkweed's leaf: grey-green under its hairs."""
    return _mix(rgb(92, 126, 68), rgb(134, 160, 92), rng.random()) * rng.uniform(0.95, 1.05)


def paint_hawkweed(cv, rng):
    stem_skin(cv, rng, HW_STEM, [(0.0, rgb(118, 112, 80)), (0.3, rgb(112, 130, 80)), (1.0, rgb(130, 142, 96))], k=10, amp=0.1, rough=0.6)
    hairs = lambda c, u, v, xr, ph, n1, n3: mx(c, rgb(186, 198, 160), 0.5 * smoothstep(0.8, 1.5, n3))  # (long pale hairs all over it)
    paint_leaf(cv, rng, HW_LEAF, lance(0.44, 1.5, 0.08), rgb(90, 124, 66), rgb(134, 160, 92), rgb(166, 184, 124), nside=5, slope=0.7, rough=0.7, strength=0.6, pattern=hairs, pf=14.0)
    sub = cell_canvas(HW_HEAD)  # the head looked down on: strap florets in rings, square-ended, the inner the shorter and deeper yellow
    c0 = np.array([40.0, 40.0])
    for n, r0, r1, col in ((22, 8.0, 35.0, rgb(250, 214, 44)), (17, 5.0, 26.0, rgb(254, 224, 58)), (12, 2.0, 16.0, rgb(246, 196, 36))):
        for k in range(n):
            a = k * 6.283 / n + rng.normal(0, 0.06)
            c = col * rng.uniform(0.95, 1.03)
            sub.capsule(c0 + _d(a) * r0, c0 + _d(a) * r1 * rng.uniform(0.92, 1.0), 2.3, 2.5, c * 0.95, c, hamp=1.4, rough=0.5, shade=0.12)
    dot(sub, c0, 5.5, rgb(236, 176, 30), hamp=2.4, rough=0.6)
    blit(cv, sub, HW_HEAD)
    n1 = streaks(rng, *px(HW_BUD), 6)
    fill(cv, HW_BUD, lambda u, v: (mx(ramp(v, [(0.0, rgb(100, 116, 72)), (1.0, rgb(126, 138, 88))]), rgb(84, 88, 66), 0.6 * smoothstep(0.3, 1.2, n1)), 1.2 * n1, 0.7))  # the involucre: green bracts, dark hairs down them
    paint_rosette(cv, rng, HW_ROSETTE, 11, (50, 72), 0.34, hw_green)


def pp_green(rng):
    """Common polypody: a fresh green."""
    return _mix(rgb(74, 136, 52), rgb(122, 180, 74), rng.random()) * rng.uniform(0.95, 1.05)


def pp_env(sb):
    """How long a polypody's lobes are up its blade (0 = the lowest pair, 1 = the tip), as a share of the longest:
    nearly parallel-sided, drawn in only near its tip."""
    return np.interp(sb, [0.0, 0.12, 0.55, 0.85, 1.0], [0.8, 1.0, 0.92, 0.5, 0.08])


FERN_PP = dict(col=pp_green, costa=(rgb(132, 156, 76), rgb(140, 184, 88)), fine=False, env=pp_env, pinna_c=PP_PINNA, frond_c=PP_FROND, stipe_c=PP_STIPE, s0=0.3, npaint=17, wk=0.3, rows=2, r0=0.0024, droop=0.25)


def paint_polypody(cv, rng):
    stem_skin(cv, rng, PP_STIPE, [(0.0, rgb(136, 116, 74)), (0.3, rgb(124, 142, 72)), (1.0, rgb(116, 160, 72))], k=12, amp=0.08, rough=0.5, ridges=1)  # straw at its foot, then green
    paint_leaf(cv, rng, PP_PINNA, strap(), rgb(72, 134, 52), rgb(120, 178, 74), rgb(152, 196, 100), nside=9, slope=0.6, rough=0.45, strength=0.5)
    sub = cell_canvas(PP_FROND)  # a whole frond (the lower levels'): lobes to alternate sides of the rachis, joined along it by their broad feet
    w, h = PP_FROND[2] - PP_FROND[0], PP_FROND[3] - PP_FROND[1]
    p, ln, n = np.array([w / 2, h - PAD]), h - 2 * PAD - 6, FERN_PP["npaint"]
    for j in range(n):
        sb = (j + 0.5) / n * 0.95
        L = (w / 2 - PAD - 2) * float(pp_env(sb))
        for s in (-1, 1):
            b = p - np.array([0.0, ln * sb + s * 2.5])
            c = pp_green(rng)
            e = b + _d(s * (1.4 - 0.35 * sb)) * L * rng.uniform(0.92, 1.0)
            sub.capsule(b, e, max(ln / n * 0.42, 2.5), max(ln / n * 0.3, 2.0), c * 0.95, c, hamp=1.3, rough=0.45, shade=0.15)
            sub.capsule(b, b + (e - b) * 0.85, 0.7, 0.4, c * 1.15, c * 1.1, hamp=0.5, rough=0.45, shade=0.0)
    sub.leaf(p - np.array([0.0, ln * 0.92]), 0.0, ln * 0.08, 7.0, pp_green(rng), hamp=1.2, rough=0.45)
    sub.capsule(p, p - np.array([0.0, ln * 0.94]), 1.7, 0.8, *FERN_PP["costa"], hamp=1.6, rough=0.5)
    blit(cv, sub, PP_FROND)


def sand_col(n1, n2):
    """Blown dune sand: pale yellow-grey, a little paler than the dune's own ground; dark grains in it."""
    return mx(mx(rgb(198, 187, 160), rgb(216, 206, 182), 0.5 + 0.25 * n1 + 0.2 * n2), rgb(160, 148, 126), 0.45 * smoothstep(1.7, 2.3, n2))


def spots(X, Z, drops, k=1.0):
    """Where the droppings lie, looked down on (0..1)."""
    m = 0.0 * X
    for x, z, r in drops:
        m = np.maximum(m, smoothstep(r * 1.5 * k, r * 0.7 * k, np.hypot(X - x, Z - z)))
    return m


def paint_sand(cv, rng):
    sk = _skel("blowoutgeo_0")  # (the picture is the model's own: its scrapes and droppings are where the model has them)
    n1, n2, n3 = nz(rng, SA_TOP, 2.0, 2.0), nz(rng, SA_TOP, 1.0, 14.0), nz(rng, SA_TOP, 2.0, 3.0)

    def top(u, v):
        X, Z = (u - 0.5) / 0.47 * sk["Rm"], (v - 0.5) / 0.47 * sk["Rm"]
        hol, kick = blow_marks(sk, X, Z)
        calm = np.clip(1 - 1.5 * hol - 1.5 * kick, 0, 1)
        rp = np.sin(2 * math.pi * ((X * math.cos(sk["wind"]) + Z * math.sin(sk["wind"])) / 0.07 + 0.35 * n3)) * calm  # wind ripples, 7 cm crest to crest, wavering
        c = sand_col(n1, n2) * (1 + 0.045 * rp)[..., None]
        c = mx(c, rgb(172, 156, 124), 0.8 * hol)  # (the damp sand a scrape lays bare)
        c = mx(c, rgb(212, 198, 164), 0.5 * kick)  # (and what was kicked out of it)
        c = mx(c, DROPPING, spots(X, Z, sk["drops"]))
        return c, 1.3 * rp + 0.5 * n2 - 1.5 * hol + 0.8 * kick, 0.92
    fill(cv, SA_TOP, top)
    sub = cell_canvas(SA_FRINGE)
    m1, m2, m3 = nz(rng, SA_FRINGE, 2.0, 2.0), nz(rng, SA_FRINGE, 1.0, 14.0), nz(rng, SA_FRINGE, 2.0, 3.0)
    u, v = uvgrid(sub)
    rp = np.sin(2 * math.pi * (u * 6.0 + 0.35 * m3))
    sub.rgb[:], sub.a[:], sub.rough[:] = sand_col(m1, m2) * (1 + 0.04 * rp)[..., None], 1.0, 0.92
    sub.hgt[:] = 1.0 * rp + 0.5 * m2
    fringe_cut(sub, rng, SA_FRINGE, SAND, at=0.5, wid=0.3)
    blit(cv, sub, SA_FRINGE)
    n1 = streaks(rng, *px(DROP), 3)
    fill(cv, DROP, lambda u, v: (mx(rgb(112, 86, 58), rgb(158, 128, 90), 0.5 + 0.4 * n1), 1.0 * n1, 0.92))  # a dropping: chewed fibre, dry


def paint_burrow(cv, rng):
    sk = _skel("burrowgeo_0")
    n1, n2, n3 = nz(rng, BU_TOP, 2.0, 2.0), nz(rng, BU_TOP, 1.0, 14.0), nz(rng, BU_TOP, 2.0, 5.0)

    def top(u, v):  # the mound looked down on: fresh spoil, yellower than the weathered sand; darker damp sand thrown out in a fan before the hole; the floor of its cutting and the runs trodden hard
        X, Z = (u - 0.5) / 0.47 * sk["Rm"], (v - 0.5) / 0.47 * sk["Rm"]
        a, l = X * sk["d"][0] + Z * sk["d"][2], X * sk["s"][0] + Z * sk["s"][2]
        t = a - BU_A0
        c = mx(rgb(200, 187, 154), rgb(220, 206, 172), 0.5 + 0.3 * n1 + 0.2 * n2)
        fan = smoothstep(0.0, 0.1, t) * smoothstep(0.46, 0.2, t) * smoothstep(1.0, 0.4, np.abs(l) / (0.07 + 0.45 * np.clip(t, 0, 1)))
        c = mx(c, rgb(172, 148, 110), 0.7 * fan * np.clip(0.55 + 0.5 * n3, 0, 1))
        cutw = smoothstep(0.1, 0.055, np.abs(l)) * smoothstep(-0.02, 0.02, t) * smoothstep(0.3, 0.15, t)
        c = mx(c, rgb(158, 138, 106), 0.7 * cutw)
        run = np.maximum(smoothstep(0.045, 0.02, np.abs(l - 0.1 - 0.5 * (t - 0.2) ** 2)), smoothstep(0.045, 0.02, np.abs(l + 0.06 + 0.9 * (t - 0.2)))) * smoothstep(0.18, 0.3, t)
        c = mx(c, rgb(178, 164, 136), 0.75 * run)
        c = mx(c, rgb(160, 148, 126), 0.45 * smoothstep(1.7, 2.3, n2))
        c = mx(c, DROPPING, spots(X, Z, sk["drops"]))
        return c, 0.8 * n1 + 0.6 * n2 - 1.0 * run - 0.8 * cutw, 0.92
    fill(cv, BU_TOP, top)
    m1, m2 = nz(rng, BU_HOLE, 2.0, 2.0), nz(rng, BU_HOLE, 1.2, 8.0)

    def hole(u, v):  # the hole looked into: shadow (a deep brown; not black), its roof the darkest; damp sand round its lip
        rho = np.hypot(u - 0.5, v - 0.5) / 0.48 * (1 + 0.06 * m1)
        c = mx(rgb(74, 58, 46), rgb(116, 94, 72), smoothstep(0.25, 0.8, rho + 0.25 * (0.5 - v)) + 0.06 * m2)
        c = mx(c, rgb(176, 158, 126), smoothstep(0.84, 1.0, rho + 0.03 * m2))
        return c, -2.0 * (1 - np.clip(rho, 0, 1)) + 0.4 * m2, 0.95, (rho < 1.0).astype(np.float32)
    fill(cv, BU_HOLE, hole)


def build_dunesgeo_textures():
    rng = np.random.default_rng(8517)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_pine(cv, rng)
    paint_moss(cv, rng)
    paint_sedge(cv, rng)
    paint_greyhair(cv, rng)
    paint_rose(cv, rng)
    paint_willow(cv, rng)
    paint_bugloss(cv, rng)
    paint_pansy(cv, rng)
    paint_hawkweed(cv, rng)
    paint_polypody(cv, rng)
    paint_sand(cv, rng)
    paint_burrow(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# under a black pine; the moss carpet: a thin mat and what lies on it
# ----------------------------------------------------------------------------------------------
_FULL, _SKEL = {}, {}


def _skel(name):
    """A model's skeleton (made once: the atlas's sand and burrow are painted from theirs)."""
    if name not in _SKEL:
        skel, emit, seed, par = KINDS[name]
        _SKEL[name] = skel(seed, **par)
    return _SKEL[name]


def litter_skel(seed, R, H, nfasc, ncone, ntwig, nbark):
    """A sheet a centimetre thick (the needle mat is its skin, its edge cut out); on it fallen fascicles, each a
    surface of its own lying flat; the cones lying on their sides, sunk a little into it; a twig across it; flakes
    of bark."""
    rng = np.random.default_rng(seed)
    m = Crust(rng, R, H, 1)
    m.soft = True
    fasc = [flatbit(rng, m, 0.97 * rng.random() ** 0.6, rng.uniform(0.11, 0.15), 0.4) for _ in range(nfasc)]
    cones, twigs = [], []
    for i in range(ncone):
        c, L = m.pt(0.15 + 0.5 * math.sqrt((i + 0.3) / ncone), 1.0 + i * GA + rng.normal(0, 0.3)), (0.078, 0.064, 0.055)[i % 3]
        az = rng.uniform(0, 6.28)
        cones.append(dict(c=np.array([c[0], 0.0, c[2]]), d=dirh(az), sd=dirh(az + 1.57) * rng.choice([-1, 1]), L=L, r=L * rng.uniform(0.3, 0.34)))
    for i in range(ntwig):
        az, L = rng.uniform(0, 6.28), rng.uniform(0.42, 0.6)
        c, d, sd = m.pt(rng.uniform(0.1, 0.4), rng.uniform(0, 6.28)), dirh(az), dirh(az + 1.57)
        r = rng.uniform(0.0045, 0.006)
        twigs.append(dict(pts=[c + d * L * (f - 0.5) + sd * L * b + UP * (0.004 + r) for f, b in ((0.0, 0.0), (0.35, rng.normal(0, 0.04)), (0.7, rng.normal(0, 0.04)), (1.0, rng.normal(0, 0.05)))], r=r))
    barks = [flatbit(rng, m, 0.8 * rng.random() ** 0.6, rng.uniform(0.05, 0.1), 0.8, lift=(0.005, 0.009)) for _ in range(nbark)]
    return dict(m=m, fasc=fasc, cones=cones, twigs=twigs, barks=barks)


# A lying cone's outline from its stalk's end to its tip: (how far along it, its radius there).
PN_PROF = {"": ((0.0, 0.35), (0.12, 0.8), (0.3, 1.0), (0.5, 0.95), (0.7, 0.74), (0.87, 0.42), (1.0, 0.0)), "_mid": ((0.0, 0.45), (0.3, 1.0), (0.65, 0.8), (1.0, 0.0)), "_far": ((0.0, 0.6), (0.4, 1.0), (1.0, 0.0))}


def litter(sk, lod):
    mb = MeshBuilder()
    m, nf = sk["m"], len(sk["fasc"])
    mat(mb, m, PN_TOP, PN_FRINGE, lod, sheet_spec(lod))
    k = {"": 1.0, "_mid": 1.35, "_far": 1.5}[lod]
    for i, it in enumerate(sk["fasc"]):
        if lod == "" or (lod == "_mid" and i % 3 == 0) or (lod == "_far" and i % every(nf, 2) == 0):
            lay(mb, it, PN_FASC[it["var"]], k, flip=i % 2 == 1)
    for i, it in enumerate(sk["barks"]):
        if lod == "" or (lod == "_mid" and i % 2 == 0):
            lay(mb, it, PN_BARK[it["var"]], k)
    for i, cn in enumerate(sk["cones"]):
        c, d, sd, L, r = cn["c"], cn["d"], cn["sd"], cn["L"], cn["r"]
        if lod == "_far" and i > 0:  # (flat on the mat: nothing of it stands up)
            piece(mb, c - d * L * 0.55 + UP * 0.012, d, UP, L * 1.1, L * 0.66, PN_CONETOP, droop=0.0, rows=2)
            continue
        a = c - d * L * 0.5 + UP * r * 0.82  # (its axis a little bent)
        prof = PN_PROF[lod]
        gtube(mb, [a + d * L * f + sd * L * 0.05 * math.sin(math.pi * f) for f, _ in prof], [r * w for _, w in prof], {"": 10, "_mid": 5, "_far": 4}[lod],
              PN_CONE if lod == "" else mid_of(PN_CONE, 0.6), 0.0, 1.0, close=True)
    for tw in sk["twigs"]:
        if lod == "":
            gtube(mb, tw["pts"], [tw["r"], tw["r"] * 0.85, tw["r"] * 0.7, tw["r"] * 0.5], 4, PN_TWIG, 0.0, 1.0)
        elif lod == "_mid":
            for a, b in ((0, 2), (2, 3)):
                strip(mb, tw["pts"][a], tw["pts"][b], tw["r"] * 2.6, UP, mid_of(PN_TWIG, 0.5, 0.5))
    return mb


def moss_skel(seed, R, H, ntuft, nneedle):
    """The sheet again, a centimetre thick (the moss is its skin); in it (in one) low tufts of reindeer lichen;
    a few fallen pine needles on it."""
    rng = np.random.default_rng(seed)
    m = Crust(rng, R, H, 1)
    m.soft = True
    tufts = []
    for i in range(ntuft):
        c = m.pt(0.12 + 0.6 * math.sqrt((i + 0.4) / ntuft), 0.6 + i * GA + rng.normal(0, 0.3))
        tufts.append(dict(c=c, r=rng.uniform(0.04, 0.07), spin=rng.uniform(0, 6.28)))
    return dict(m=m, tufts=tufts, needles=[flatbit(rng, m, 0.85 * rng.random() ** 0.6, rng.uniform(0.1, 0.14), 0.4) for _ in range(nneedle)])


def moss(sk, lod):
    mb = MeshBuilder()
    mat(mb, sk["m"], MS_TOP, MS_FRINGE, lod, sheet_spec(lod))
    for i, t in enumerate(sk["tufts"]):  # (a low dome of lichen at every level: nothing of it stands up)
        sides, dome, k = {"": (9, 0.016, 1.0), "_mid": (5, 0.014, 1.1), "_far": (4, 0.012, 1.3)}[lod]
        if lod != "_far" or i % 2 == 0:
            disc(mb, t["c"] + UP * 0.002, UP, t["r"] * k / CL_R, CL_TUFT, sides=sides, dome=dome, a0=t["spin"])
    for i, it in enumerate(sk["needles"]):
        if lod == "" or (lod == "_mid" and i % 3 == 0) or (lod == "_far" and i % 4 == 0):
            lay(mb, it, PN_FASC[it["var"]], {"": 1.0, "_mid": 1.35, "_far": 1.4}[lod], flip=i % 2 == 1)
    top = THIN["dunemossgeo"] - 0.002
    mb.verts = [(x, min(y, top), z) for x, y, z in mb.verts]  # (nowhere 4 cm thick)
    return mb


# ----------------------------------------------------------------------------------------------
# sand sedge; grey hair-grass
# ----------------------------------------------------------------------------------------------
def sandsedge_skel(seed, L, ntuft):
    """A runner under the sand, nearly straight; up out of it at even steps the shoots, the youngest (towards its
    growing end) the smallest: each a few stiff blades out of one foot, nearly upright, arching a little; every
    third with a flowering stalk standing over them."""
    rng = np.random.default_rng(seed)
    tufts = []
    for i in range(ntuft):
        f = (i + 0.5) / ntuft
        o = np.array([(f - 0.5) * L * 0.97 + rng.normal(0, 0.006), 0.0, 0.03 * math.sin(f * 3.0 + 1.0) + rng.normal(0, 0.005)])
        size = 0.62 + 0.38 * (1 - f) ** 0.7
        blades = []
        for k in range(int(rng.integers(4, 7))):
            out = dirh(rng.uniform(0, 6.28))
            el0 = math.radians(rng.uniform(4, 24))
            blades.append(dict(ctl=arch(rng, o + out * 0.004, out, el0, el0 + math.radians(rng.uniform(5, 32)), rng.uniform(0.16, 0.26) * size), out=out, w=0.0075, roll=rng.normal(0, 0.25), var=int(rng.random() < 0.3)))
        spike = dict(d=unit(UP + dirh(rng.uniform(0, 6.28)) * rng.uniform(0.04, 0.2)), h=rng.uniform(0.22, 0.29) * size, spin=rng.uniform(0, 6.28)) if i % 3 == 1 else None
        tufts.append(dict(o=o, blades=blades, spike=spike, H=max(b["ctl"][3][1] for b in blades) * 1.08, d=unit(UP + dirh(rng.uniform(0, 6.28)) * 0.08), spin=rng.uniform(0, 6.28)))
    return dict(tufts=tufts)


def sandsedge(sk, lod):
    mb = MeshBuilder()
    T = sk["tufts"]
    for i, t in enumerate(T):
        v = 1 if t["spike"] else 0
        if lod == "":
            for b in t["blades"]:
                lamina(mb, b, lod, SS_BLADE[b["var"]], rows=4, cols=3, fold=0.5)
        elif lod == "_mid":  # the tuft's picture on two surfaces crossed, and three of its blades
            cross2(mb, t["o"], t["d"], t["H"], t["H"] * 0.8, SS_TUFT[v], SS_TUFT[0], t["spin"], rows=(3, 2), flip=i % 2 == 1)
            for b in t["blades"][:3]:
                lamina(mb, dict(b, w=b["w"] * 1.6), lod, SS_BLADE[b["var"]], mid=(3, 2), mid_k=1.0, fold=0.0)
        else:
            cross2(mb, t["o"], t["d"], t["H"] * 1.05, t["H"] * 1.1, SS_TUFT[v], SS_TUFT[0], t["spin"], rows=(2, 2), flip=i % 2 == 1)
        if t["spike"] and lod != "_far":
            sp = t["spike"]
            cross2(mb, t["o"], sp["d"], sp["h"], sp["h"] * 64 / 224 * (1.0 if lod == "" else 1.4), SS_SPIKE, SS_SPIKE, sp["spin"], droop=0.04, rows=(3, 2) if lod == "" else (2, 2))
    line = [t["o"] + UP * 0.003 for t in T]  # the runner, where the wind has laid it bare
    if lod == "":
        gtube(mb, line, [0.0024] * len(line), 3, WL_STEM, 0.0, 1.0)
    elif lod == "_mid":
        for a, b in zip(line[:-1:4], line[4::4]):
            strip(mb, a, b, 0.007, UP, mid_of(WL_STEM, 0.5, 0.5))
    return mb


def greyhair_skel(seed, R, H, ntuft, npan):
    """A tussock: tufts of bristles out of a foot a hand across, upright in its middle and leaning out all round,
    close; among them the panicles' stems, half as tall again."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    tufts, pans = [], []
    for i in range(ntuft):
        q, az = math.sqrt((i + 0.5) / ntuft), a0 + i * GA + rng.normal(0, 0.3)
        tufts.append(dict(o=dirh(az) * R * 0.45 * q, d=unit(UP + dirh(az + rng.normal(0, 0.4)) * (0.08 + 0.85 * q * rng.uniform(0.7, 1.2))), L=H * rng.uniform(0.8, 1.05) * (1 - 0.3 * q),
                          spin=rng.uniform(0, 6.28), droop=rng.uniform(0.0, 0.15)))
    for i in range(npan):
        az = a0 + 1.0 + i * GA
        pans.append(dict(o=dirh(az) * R * 0.3 * rng.random(), d=unit(UP + dirh(az) * rng.uniform(0.08, 0.5)), L=H * rng.uniform(1.25, 1.6), spin=rng.uniform(0, 6.28)))
    return dict(tufts=tufts, pans=pans)


def greyhair(sk, lod):
    mb = MeshBuilder()
    nt = len(sk["tufts"])
    step, rows, wk = {"": (1, (4, 3), 1.0), "_mid": (2, (2, 2), 1.3), "_far": (every(nt, 9), (2, 2), 2.0)}[lod]
    for i, t in enumerate(sk["tufts"]):
        if i % step == 0:
            cross2(mb, t["o"], t["d"], t["L"], t["L"] * 0.375 * wk, GH_TUFT, GH_TUFT, t["spin"], droop=t["droop"], rows=rows, flip=i % 2 == 1)
    for i, t in enumerate(sk["pans"]):
        W = t["L"] * 128 / 224
        if lod == "":
            cross2(mb, t["o"], t["d"], t["L"], W, GH_PANICLE, GH_PANICLE, t["spin"], droop=0.05, rows=(3, 2), flip=i % 2 == 1)
        elif (lod == "_mid" and i % 2 == 0) or (lod == "_far" and i % 4 == 0):
            e1, _ = perp(t["d"], dirh(t["spin"]) + UP * 0.013)
            piece(mb, t["o"], t["d"], e1, t["L"], W * (1.2 if lod == "_mid" else 1.6), GH_PANICLE, droop=0.05, rows=3 if lod == "_mid" else 2)
    return mb


# ----------------------------------------------------------------------------------------------
# burnet rose; creeping willow: thickets of thin stems
# ----------------------------------------------------------------------------------------------
ROSE = dict(stem=RO_STEM, spray=RO_SPRAY, r0=0.0042, far=18)
WILLOW = dict(stem=WL_STEM, spray=WL_SPRAY, r0=0.0036, far=30)


def thicket_skel(seed, R, nstem, nspray, Ls, lean, spread, sprayL, nfl, nhip, kind):
    """Thin woody stems: the rose's up out of the sand all over its patch (it suckers), nearly upright; the willow's
    out of its middle, sprawling. Up each, all round it, leafy shoots going out and up, one at its end; (the rose)
    a flower at the end of some shoots, facing up, and hips on short stalks on others."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems, flat_ = [], []
    for i in range(nstem):
        q, az = (i + 0.5) / nstem, a0 + i * GA + rng.normal(0, 0.2)
        out = dirh(az + rng.normal(0, 0.5))
        ln = math.radians(lean[0] + (lean[1] - lean[0]) * q + rng.normal(0, 4))
        pts = stalk_pts(dirh(az) * R * spread * math.sqrt(q), out, ln, rng.uniform(*Ls) * (1 - 0.2 * q), bow=0.12, n=5, side=rng.normal(0, 0.05))
        for p in pts[1:]:
            p[1] = max(p[1], 0.012)
        sprays, z0 = [], rng.uniform(0, 6.28)
        for k in range(nspray):
            f, el = 0.28 + 0.62 * k / max(nspray - 1, 1), math.radians(rng.uniform(18, 58))
            sprays.append(dict(p=along(pts, f), d=unit(dirh(z0 + k * GA) * math.cos(el) + UP * math.sin(el)), L=rng.uniform(*sprayL) * (1 - 0.3 * f), var=int(rng.integers(2)), spin=rng.uniform(0, 6.28), droop=rng.uniform(0.05, 0.3)))
        sprays.append(dict(p=pts[-2], d=unit(pts[-1] - pts[-2] + UP * 0.02), L=rng.uniform(*sprayL), var=int(rng.integers(2)), spin=rng.uniform(0, 6.28), droop=0.15))
        stems.append(dict(pts=pts, out=out, sprays=sprays))
        flat_ += sprays
    order = sorted(range(len(flat_)), key=lambda j: -(flat_[j]["p"][1] + flat_[j]["d"][1] * flat_[j]["L"]))
    fls, hips = [], []
    for j in order[:nfl * 2:2]:  # (the flowers on the highest shoots, where they are seen)
        s = flat_[j]
        c = s["p"] + s["d"] * s["L"] * 0.9 + UP * 0.008
        fls.append(dict(c=c, n=unit(UP * 0.75 + unit(np.array([c[0], 0.0, c[2]]) + dirh(rng.uniform(0, 6.28)) * 0.15) * 0.65), r=rng.uniform(0.02, 0.024), spin=rng.uniform(0, 6.28)))
    for j in order[1:nhip * 2:2]:
        s = flat_[j]
        hips.append(dict(c=s["p"] + s["d"] * s["L"] * rng.uniform(0.35, 0.75) + UP * 0.012, up=unit(UP + s["d"]), r=rng.uniform(0.008, 0.0095)))
    return dict(stems=stems, fls=fls, hips=hips, n=len(flat_), **kind)


def thicket(sk, lod):
    mb = MeshBuilder()
    C, r0, j = sk["spray"], sk["r0"], 0
    for i, st in enumerate(sk["stems"]):
        pts = st["pts"]
        if lod == "":
            gtube(mb, pts, list(np.linspace(r0, r0 * 0.45, len(pts))), 4, sk["stem"], 0.0, 1.0)
        elif lod == "_mid":
            for a, b in ((0, 2), (2, 4)):
                strip(mb, pts[a], pts[b], r0 * 2.6, np.cross(st["out"], UP), mid_of(sk["stem"], 0.5, 0.5))
        for sp in st["sprays"]:
            j += 1
            L, W = sp["L"], sp["L"] * 0.5
            if lod == "":
                cross2(mb, sp["p"], sp["d"], L, W, C[sp["var"]], C[1 - sp["var"]], sp["spin"], droop=sp["droop"], rows=(3, 2), flip=j % 2 == 1)
            elif lod == "_mid" and j % 2 == 0:
                cross2(mb, sp["p"], sp["d"], L * 1.3, W * 1.3, C[sp["var"]], C[1 - sp["var"]], sp["spin"], droop=sp["droop"], rows=(2, 2), flip=j % 4 == 0)
            elif lod == "_far" and j % every(sk["n"], sk["far"]) == 0:
                e1, _ = perp(sp["d"], dirh(sp["spin"]) + UP * 0.013)
                piece(mb, sp["p"] - sp["d"] * L * 0.3, sp["d"], e1, L * 2.0, W * 2.2, C[sp["var"]], droop=0.1, rows=2, flip=j % 2 == 1)
    for i, f in enumerate(sk["fls"]):
        c, n, r = f["c"], f["n"], f["r"]
        if lod == "":  # five petals, cupped; the boss of stamens
            e1, e2 = perp(n, dirh(f["spin"]) + UP * 0.01)
            for k in range(5):
                e = e1 * math.cos(k * 2 * math.pi / 5) + e2 * math.sin(k * 2 * math.pi / 5)
                leaf4(mb, c, unit(e + n * 0.45), unit(n - e * 0.45), r, r, RO_PETAL, bend=0.25, cup=0.25)
            disc(mb, c + n * 0.002, n, r * 0.34, mid_of(RO_FACE, 0.32), sides=5, dome=r * 0.15)
        else:
            disc(mb, c, n, r * (1.1 if lod == "_mid" else 1.5), RO_FACE, sides=6 if lod == "_mid" else 4, dome=-r * 0.2, a0=f["spin"])
    for i, h in enumerate(sk["hips"]):
        if lod == "":
            orb(mb, h["c"], h["r"], RO_HIP, up=h["up"], sides=5, tall=1.1, spin=i)
        elif lod == "_mid" and i % 2 == 0:
            orb(mb, h["c"], h["r"] * 1.25, mid_of(RO_HIP, 0.6), up=h["up"], sides=3, tall=1.1, spin=i)
    return mb


# ----------------------------------------------------------------------------------------------
# viper's bugloss; hawkweed; dune pansy: a rosette or a clump, and what stands out of it
# ----------------------------------------------------------------------------------------------
def rosette(rng, n, L, wk, a0, el=(60, 86)):
    """Leaves out of one root, every way: the first the innermost, shortest and most upright; the last lying on the sand."""
    out = []
    for i in range(n):
        az, q = a0 + i * GA + rng.normal(0, 0.12), (i + 0.5) / n
        o, el0 = dirh(az), math.radians(el[0] + (el[1] - el[0]) * q + rng.normal(0, 3))
        ll = (L[0] + (L[1] - L[0]) * q) * rng.uniform(0.9, 1.1)
        out.append(dict(ctl=arch(rng, o * 0.008 + UP * 0.003, o, el0, el0 + math.radians(rng.uniform(4, 16)), ll), out=o, w=ll * wk, roll=rng.normal(0, 0.15)))
    return out


def bugloss_skel(seed, hs, nleaf, nfl):
    """A rosette of long rough leaves flat on the sand; out of it the stems, stout, nearly upright; smaller leaves
    up each one's lower third; above them its spike, flowers standing out of it all round on its short side
    branches, each a small funnel facing out and a little up."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    leaves = rosette(rng, nleaf, (0.13, 0.21), 0.25, a0)
    spikes = []
    for i, h in enumerate(hs):
        az = a0 + 0.7 + i * 2.3
        out = dirh(az + rng.normal(0, 0.4))
        pts = stalk_pts(dirh(az) * (0.028 if i else 0.0), out, math.radians(rng.uniform(3, 9) + 5 * i), h, bow=0.05, n=5, side=rng.normal(0, 0.02))
        fl, sl, z0 = [], [], rng.uniform(0, 6.28)
        for k in range(nfl):
            g = k / (nfl - 1)
            nrm = unit(dirh(z0 + k * GA) * 0.92 + UP * 0.38)
            fl.append(dict(c=along(pts, 0.36 + 0.58 * g) + nrm * h * (0.055 * (1 - 0.6 * g) + 0.008), n=nrm, r=rng.uniform(0.008, 0.01)))
        for k in range(7):
            el = math.radians(rng.uniform(25, 55))
            o2 = dirh(z0 + 1.0 + k * GA)
            sl.append(dict(p=along(pts, 0.05 + 0.3 * k / 6), d=unit(o2 * math.cos(el) + UP * math.sin(el)), nr=unit(UP * math.cos(el) - o2 * math.sin(el)), L=rng.uniform(0.075, 0.11) * (1 - 0.4 * k / 6)))
        spikes.append(dict(pts=pts, out=out, fl=fl, sl=sl, spin=rng.uniform(0, 6.28)))
    return dict(leaves=leaves, spikes=spikes, rr=0.19)


def bugloss(sk, lod):
    mb = MeshBuilder()
    if lod == "_far":  # (the rosette's picture on a shallow funnel, and a few of its leaves)
        e1, e2 = perp(UP, dirh(0.3))
        funnel(mb, UP * 0.004, UP, e1, e2, sk["rr"], 0.1, BG_ROSETTE, 8)
    for i, lf in enumerate(sk["leaves"]):
        if lod != "_far" or i % 4 == 3:
            lamina(mb, lf, lod, BG_LEAF, far_k=1.2, rows=5, cols=3, mid=(3, 3), mid_k=1.15, fold=0.2, droop=0.1)
    for i, sp in enumerate(sk["spikes"]):
        pts = sp["pts"]
        b = along(pts, 0.3)
        d, Lc = unit(pts[-1] - b), float(np.linalg.norm(pts[-1] - b)) * 1.03
        if lod == "":
            gtube(mb, pts, list(np.linspace(0.0046, 0.002, len(pts))), 5, BG_STEM, 0.0, 1.0)
            cross2(mb, b, d, Lc, Lc * 0.375, BG_SPIKE, BG_SPIKE, sp["spin"], rows=(4, 3))
        elif lod == "_mid":
            gtube(mb, [pts[0], pts[2], pts[4]], [0.005, 0.004, 0.0025], 3, mid_of(BG_STEM, 0.5, 0.5), 0.0, 1.0)
            cross2(mb, b, d, Lc, Lc * 0.375 * 1.15, BG_SPIKE, BG_SPIKE, sp["spin"], rows=(3, 2))
        else:
            strip(mb, pts[0], b, 0.014, sp["out"], mid_of(BG_STEM, 0.5, 0.5))
            cross2(mb, b, d, Lc, Lc * 0.375 * 1.5, BG_SPIKE, BG_SPIKE, sp["spin"], rows=(2, 2))
        for k, f in enumerate(sp["fl"]):
            if lod == "":
                disc(mb, f["c"], f["n"], f["r"], BG_FLOWER, sides=5, dome=-f["r"] * 0.7, hint=np.cross(UP, f["n"]))
            elif lod == "_mid" and k % 2 == 0:
                disc(mb, f["c"], f["n"], f["r"] * 1.5, BG_FLOWER, sides=3, dome=-f["r"] * 0.5, hint=np.cross(UP, f["n"]))
        for s in sp["sl"]:
            if lod == "":
                leaf4(mb, s["p"], s["d"], s["nr"], s["L"], s["L"] * 0.25, BG_LEAF, bend=-0.15, cup=0.3)
            elif lod == "_mid":
                leaf1(mb, s["p"], s["d"], s["nr"], s["L"] * 1.15, s["L"] * 0.32, BG_LEAF)
    return mb


def hawkweed_skel(seed, hs, nleaf):
    """A rosette of hairy leaves flat on the sand; out of it wiry leafless stems, nearly upright, bowing; a head at
    the end of each, facing up; some fork, a second smaller head lower down."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems = []
    for i, h in enumerate(hs):
        az = a0 + 0.5 + i * GA
        out = dirh(az + rng.normal(0, 0.3))
        pts = stalk_pts(dirh(az) * 0.008, out, math.radians(rng.uniform(4, 16)), h, bow=0.1, n=5, side=rng.normal(0, 0.04))
        heads, br = [dict(c=pts[-1], up=unit(pts[-1] - pts[-2]), r=rng.uniform(0.013, 0.0155))], None
        if i % 2 == 0:
            b, o2 = along(pts, 0.62), dirh(az + 2.0)
            br = [b, b + (UP * 0.7 + o2 * 0.5) * h * 0.12, b + (UP * 0.85 + o2 * 0.38) * h * 0.26]
            heads.append(dict(c=br[-1], up=unit(br[-1] - br[-2]), r=rng.uniform(0.0105, 0.0125)))
        stems.append(dict(pts=pts, out=out, br=br, heads=heads))
    return dict(leaves=rosette(rng, nleaf, (0.07, 0.125), 0.3, a0), stems=stems, rr=0.115)


def hawkweed(sk, lod):
    mb = MeshBuilder()
    if lod == "_far":
        e1, e2 = perp(UP, dirh(0.3))
        funnel(mb, UP * 0.004, UP, e1, e2, sk["rr"], 0.1, HW_ROSETTE, 8)
    else:
        for lf in sk["leaves"]:
            lamina(mb, lf, lod, HW_LEAF, rows=5, cols=3, mid=(3, 3), mid_k=1.15, fold=0.15, droop=0.1)
    for i, st in enumerate(sk["stems"]):
        pts = st["pts"]
        if lod == "":
            gtube(mb, pts, list(np.linspace(0.0022, 0.0013, len(pts))), 4, HW_STEM, 0.0, 1.0)
            if st["br"]:
                gtube(mb, st["br"], [0.0014, 0.0012, 0.0011], 3, HW_STEM, 0.5, 1.0)
        elif lod == "_mid":
            gtube(mb, [pts[0], pts[2], pts[4]], [0.0028, 0.0022, 0.0016], 3, mid_of(HW_STEM, 0.5, 0.5), 0.0, 1.0)
            if st["br"]:
                strip(mb, st["br"][0], st["br"][2], 0.004, st["out"], mid_of(HW_STEM, 0.5, 0.7))
        else:
            strip(mb, pts[0], pts[-1], 0.008, st["out"], mid_of(HW_STEM, 0.5, 0.5))
        for j, hd in enumerate(st["heads"]):
            c, up, r = hd["c"], hd["up"], hd["r"]
            if lod == "":  # the head: its florets a shallow dome; under them the involucre, a little urn
                disc(mb, c + up * r * 0.3, up, r, HW_HEAD, sides=10, dome=r * 0.22, a0=i)
                orb(mb, c - up * r * 0.2, r * 0.45, HW_BUD, up=up, sides=6, tall=1.5)
            elif lod == "_mid":
                disc(mb, c + up * r * 0.3, up, r * 1.15, HW_HEAD, sides=6, dome=r * 0.22, a0=i)
                orb(mb, c - up * r * 0.2, r * 0.5, mid_of(HW_BUD, 0.6), up=up, sides=3, tall=1.5)
            else:
                disc(mb, c + up * r * 0.3, unit(up + st["out"] * 0.5), r * 1.6, HW_HEAD, sides=4, dome=r * 0.3, a0=i)
    return mb


def pansy_skel(seed, R, nleaf, nfl):
    """A low clump of small leaves, the outer lying on the sand; out of it short thin stalks, bowing, each with one
    flower at its end, its face turned out and up."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    leaves, fls = [], []
    for i in range(nleaf):
        q, az = math.sqrt((i + 0.5) / nleaf), a0 + i * GA + rng.normal(0, 0.3)
        out, el = dirh(az + rng.normal(0, 0.5)), math.radians(rng.uniform(12, 65) * (1 - 0.5 * q))
        leaves.append(dict(p=dirh(az) * R * 0.55 * q + UP * rng.uniform(0.0, 0.022) * (1 - q), d=unit(out * math.cos(el) + UP * math.sin(el)), nr=unit(UP * math.cos(el) - out * math.sin(el)), L=rng.uniform(0.032, 0.05)))
    for i in range(nfl):
        q, az = math.sqrt((i + 0.5) / nfl), a0 + 0.9 + i * GA
        out = dirh(az + rng.normal(0, 0.3))
        pts = stalk_pts(dirh(az) * R * 0.42 * q, out, math.radians(rng.uniform(5, 28)), rng.uniform(0.075, 0.13) * (1 - 0.25 * q), bow=0.2, n=4, side=rng.normal(0, 0.05))
        n = unit(dirh(az + rng.normal(0, 0.6)) * 0.8 + UP * 0.6)
        fls.append(dict(pts=pts, out=out, n=n, c=pts[-1] + n * 0.004, r=rng.uniform(0.0135, 0.0165), var=int(i % 3 == 1)))
    return dict(leaves=leaves, fls=fls)


def pansy(sk, lod):
    mb = MeshBuilder()
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if lod == "":
            leaf4(mb, lf["p"], lf["d"], lf["nr"], lf["L"], lf["L"] * 0.6, PA_LEAF, bend=-0.2, cup=0.3)
        elif lod == "_mid" and i % 3 != 0:
            leaf4(mb, lf["p"], lf["d"], lf["nr"], lf["L"] * 1.15, lf["L"] * 0.72, PA_LEAF, bend=-0.2, cup=0.3)
        elif lod == "_far" and i % every(nl, 10) == 0:
            leaf1(mb, lf["p"], lf["d"], lf["nr"], lf["L"] * 2.2, lf["L"] * 1.5, PA_LEAF)
    for i, f in enumerate(sk["fls"]):
        pts, n, r = f["pts"], f["n"], f["r"]
        if lod == "":
            gtube(mb, pts, [0.0013, 0.0012, 0.0011, 0.001], 3, HW_STEM, 0.0, 1.0)
        elif lod == "_mid":
            gtube(mb, [pts[0], pts[2], pts[3]], [0.0018, 0.0016, 0.0014], 3, mid_of(HW_STEM, 0.5, 0.5), 0.0, 1.0)
        elif i < 3:
            strip(mb, pts[0], pts[-1], 0.006, f["out"], mid_of(HW_STEM, 0.5, 0.5))
        sides, k = {"": (10, 1.0), "_mid": (6, 1.1), "_far": (4, 1.35)}[lod]
        disc(mb, f["c"], n, r * k, PA_FACE[f["var"]], sides=sides, dome=-r * 0.15, hint=np.cross(UP, n))
    return mb


# ----------------------------------------------------------------------------------------------
# blown sand; a rabbit's burrow: skins over the ground
# ----------------------------------------------------------------------------------------------
BL_SPEC = {"": (40, [0.78 * i / 14 for i in range(15)] + [0.84, 0.9, 0.95, 1.0], 14), "_mid": (20, [0.0, 0.15, 0.3, 0.45, 0.6, 0.72, 0.82, 0.91, 1.0], 5), "_far": (8, [0.0, 0.4, 0.72, 1.0], 2)}


def blowout_skel(seed, R, nscrape, ndrop, nblade):
    """Bare sand the wind has rippled; in it a rabbit's scrapes, each a shallow hollow with the sand it kicked out in
    a low heap behind it; droppings, in a latrine or two and scattered; dead marram blades blown onto it."""
    rng = np.random.default_rng(seed)
    lob = lobs(rng, 0.14, (2, 3, 5))
    scrapes, drops, blades = [], [], []
    for i in range(nscrape):
        th, q = 0.8 + i * 2 * math.pi / nscrape + rng.normal(0, 0.25), rng.uniform(0.3, 0.46)
        scrapes.append((R * q * math.cos(th), R * q * math.sin(th), rng.uniform(0.085, 0.115), th + 1.9 + rng.normal(0, 0.3)))
    lat = [(R * 0.34 * math.cos(a), R * 0.34 * math.sin(a)) for a in (2.4, 5.2)]
    for i in range(ndrop):
        if i < ndrop * 0.75:
            cx, cz = lat[i % 2]
            x, z = cx + rng.normal(0, 0.05), cz + rng.normal(0, 0.05)
        else:
            a, q = rng.uniform(0, 6.28), 0.6 * math.sqrt(rng.random())
            x, z = R * q * math.cos(a), R * q * math.sin(a)
        drops.append((x, z, rng.uniform(0.005, 0.0062)))
    for i in range(nblade):
        a, q, L = rng.uniform(0, 6.28), 0.6 * math.sqrt(rng.random()), rng.uniform(0.18, 0.3)
        blades.append(dict(x=R * q * math.cos(a), z=R * q * math.sin(a), d=dirh(rng.uniform(0, 6.28)), L=L, W=L * 0.2))
    return dict(R=R, lob=lob, Rm=R * (1 + sum(abs(a) for _, a, _ in lob)), scrapes=scrapes, drops=drops, blades=blades, wind=rng.uniform(0, 3.14))


def blow_marks(sk, X, Z):
    """How far in a scrape a point is, and how far on the heap kicked out of one (each 0..1)."""
    hol, kick = 0.0 * X, 0.0 * X
    for sx, sz, sr, az in sk["scrapes"]:
        hol = np.maximum(hol, np.exp(-((X - sx) ** 2 + (Z - sz) ** 2) / (sr * 0.55) ** 2))
        a, l = (X - sx) * math.cos(az) + (Z - sz) * math.sin(az) - sr * 1.5, -(X - sx) * math.sin(az) + (Z - sz) * math.cos(az)
        kick = np.maximum(kick, np.exp(-(a / (sr * 0.8)) ** 2 - (l / (sr * 0.6)) ** 2))
    return hol, kick


def blowout(sk, lod):
    mb = MeshBuilder()

    def hf(x, z, q):
        if lod == "_far":
            return 0.01 + 0.026 * math.exp(-((q - 0.45) / 0.2) ** 2)  # (a low swell where the heaps are; its middle on the ground)
        hol, kick = (float(v) for v in blow_marks(sk, x, z))
        return 0.015 + 0.003 * math.sin(x * 7.0 + 1.0) * math.cos(z * 5.0) - 0.012 * hol + 0.017 * kick * (1 - hol)
    g = skin(mb, lod, sk["R"], sk["lob"], hf, SA_TOP, SA_FRINGE, spec=BL_SPEC[lod])
    for i, (x, z, r) in enumerate(sk["drops"]):
        if lod == "":
            orb(mb, np.array([x, g(x, z) + r * 0.55, z]), r, DROP, sides=5, tall=0.85, spin=i)
        elif lod == "_mid" and i % 2 == 0:  # (flat on the sand: the picture under it is the same pellet)
            disc(mb, np.array([x, g(x, z) + 0.002, z]), UP, r * 1.5, mid_of(DROP, 0.6), sides=3, dome=r * 0.8, a0=i)
    for i, b in enumerate(sk["blades"]):
        if lod == "" or (lod == "_mid" and i % 2 == 0) or (lod == "_far" and i % 4 == 0):
            k = {"": 1.0, "_mid": 1.3, "_far": 2.0}[lod]
            lay(mb, dict(p=np.array([b["x"], g(b["x"], b["z"]) + 0.006, b["z"]]), d=b["d"], nr=UP, L=b["L"], W=b["W"] * k), MR_BLADE, 1.0, rows=3 if lod == "" else 2, flip=i % 2 == 1)
    top = THIN["blowoutgeo"] - 0.002
    mb.verts = [(x, min(y, top), z) for x, y, z in mb.verts]  # (nowhere 4 cm thick)
    return mb


BU_A0 = 0.05  # the hole's mouth: how far from the mound's middle, the way it faces
BU_FLOOR = 0.045  # the height of the cutting's floor at the mouth (the hole goes down into the mound from there, not under the ground)
BU_SPEC = {"": (40, [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.36, 0.42, 0.48, 0.55, 0.62, 0.7, 0.78, 0.85, 0.9, 0.95, 1.0], 13), "_mid": (20, [0.0, 0.12, 0.24, 0.36, 0.5, 0.64, 0.78, 0.9, 1.0], 6),
           "_far": (8, [0.0, 0.3, 0.55, 0.8, 1.0], 3)}


def burrow_skel(seed, R, H, az, ndrop):
    """A heap of the sand a rabbit has dug out, its top behind the hole; before the hole a cutting trodden into the
    heap's side, and a fan of thrown-out sand; the hole itself goes back and down into the heap from the cutting's
    end. Droppings before it and on the heap's flanks."""
    rng = np.random.default_rng(seed)
    lob = lobs(rng, 0.1, (2, 3))
    d, s = dirh(az), dirh(az + math.pi / 2)
    lumps = [(R * 0.45 * math.cos(a), R * 0.45 * math.sin(a), rng.uniform(0.05, 0.08), rng.uniform(0.01, 0.022)) for a in (rng.uniform(0, 6.28) + k * 1.4 for k in range(4))]
    drops = []
    for i in range(ndrop):
        a, l = (rng.uniform(0.1, 0.25), rng.normal(0, 0.035)) if i % 3 else (rng.uniform(-0.1, 0.2), rng.choice([-1, 1]) * rng.uniform(0.14, 0.24))
        p = d * (BU_A0 + a) + s * l
        drops.append((p[0], p[2], rng.uniform(0.005, 0.0062)))
    return dict(R=R, H=H, lob=lob, Rm=R * (1 + sum(abs(a) for _, a, _ in lob)), d=d, s=s, lumps=lumps, drops=drops)


def burrow_mound(sk, x, z):
    """The heap as it was thrown up, before the cutting."""
    a, l = x * sk["d"][0] + z * sk["d"][2], x * sk["s"][0] + z * sk["s"][2]
    y = 0.015 + sk["H"] * math.exp(-1.15 * (((a + 0.07) / (0.56 * sk["R"])) ** 2 + (l / (0.6 * sk["R"])) ** 2))
    y += sum(h * math.exp(-((x - bx) ** 2 + (z - bz) ** 2) / (2 * r * r)) for bx, bz, r, h in sk["lumps"])
    return y + 0.03 * math.exp(-((a - 0.3) / 0.12) ** 2 - (l / 0.15) ** 2)


def burrow_hf(sk, pit):
    """The heap with the cutting in it; `pit`: and the hole itself, open above (the near level's: a lid of the
    heap's own sand is laid over it, and a lining of shadow in it)."""
    a_in = BU_A0 - 0.17 if pit else BU_A0

    def hf(x, z, q):
        a, l = x * sk["d"][0] + z * sk["d"][2], x * sk["s"][0] + z * sk["s"][2]
        t = a - BU_A0
        half = 0.06 + 0.1 * min(max(t / 0.25, 0.0), 1.0)
        w = (1 - float(smoothstep(half, half + 0.035, abs(l)))) * float(smoothstep(a_in - 0.03, a_in, a)) * (1 - float(smoothstep(0.2, 0.34, t)))
        y = burrow_mound(sk, x, z)
        return y * (1 - w) + min(y, max(BU_FLOOR + 0.3 * min(t, 0.0) - 0.02 * min(max(t / 0.3, 0.0), 1.0), 0.006)) * w
    return hf


def burrow(sk, lod):
    mb = MeshBuilder()
    d, s = sk["d"], sk["s"]
    g = skin(mb, lod, sk["R"], sk["lob"], burrow_hf(sk, lod == ""), BU_TOP, SA_FRINGE, spec=BU_SPEC[lod])
    c, n = d * BU_A0 + UP * (BU_FLOOR + 0.055), unit(d * 0.92 + UP * 0.38)
    if lod == "":
        disc(mb, c, n, 0.072, BU_HOLE, sides=12, dome=-0.15, hint=np.cross(UP, n))  # the lining: a cone of shadow going back and down
        pl = lambda p: cuv(BU_TOP, 0.5 + 0.47 * p[0] / sk["Rm"], 0.5 + 0.47 * p[2] / sk["Rm"])
        e1, e2 = perp(n, np.cross(UP, n))  # the mouth's arch: a collar of sand from the lining's edge back into the heap round its top and sides (its ends go down under the cutting's floor)
        angs = np.linspace(-1.1, math.pi + 1.1, 13)
        P = [[c + n * 0.012 + (e1 * math.cos(a) + e2 * math.sin(a)) * 0.066 for a in angs], [c - n * 0.04 + (e1 * math.cos(a) + e2 * math.sin(a)) * 0.13 for a in angs]]
        surf(mb, P, [[pl(p) for p in row] for row in P], hint=[[unit(n + (p - c) * 4.0) for p in row] for row in P])
        P = [[(lambda p: p + UP * (burrow_mound(sk, p[0], p[2]) + 0.002))(d * a + s * l) for l in np.linspace(-0.11, 0.11, 5)] for a in np.linspace(BU_A0 - 0.215, BU_A0 + 0.012, 6)]  # the lid: the heap's own top, over the hole
        e = 0.012  # (its normals the heap's own, as the skin's are: no crease where they meet)
        slope = lambda p: unit(np.array([-(burrow_mound(sk, p[0] + e, p[2]) - burrow_mound(sk, p[0] - e, p[2])) / (2 * e), 1.0, -(burrow_mound(sk, p[0], p[2] + e) - burrow_mound(sk, p[0], p[2] - e)) / (2 * e)]))
        surf(mb, P, [[pl(p) for p in row] for row in P], N=[[slope(p) for p in row] for row in P])
    else:  # (the hole's picture on the cutting's end wall)
        disc(mb, c + n * (0.02 if lod == "_mid" else 0.03), n, 0.068 if lod == "_mid" else 0.08, BU_HOLE, sides=8 if lod == "_mid" else 5, dome=-0.01, hint=np.cross(UP, n))
    for i, (x, z, r) in enumerate(sk["drops"]):
        if lod == "":
            orb(mb, np.array([x, g(x, z) + r * 0.55, z]), r, DROP, sides=5, tall=0.85, spin=i)
        elif lod == "_mid" and i % 2 == 0:
            disc(mb, np.array([x, g(x, z) + 0.002, z]), UP, r * 1.5, mid_of(DROP, 0.6), sides=3, dome=r * 0.8, a0=i)
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "pinelittergeo_0": (litter_skel, litter, 7101, dict(R=0.6, H=0.012, nfasc=70, ncone=3, ntwig=0, nbark=0)),
    "pinelittergeo_1": (litter_skel, litter, 7112, dict(R=0.58, H=0.012, nfasc=56, ncone=2, ntwig=1, nbark=9)),
    "dunemossgeo_0": (moss_skel, moss, 7201, dict(R=0.5, H=0.011, ntuft=0, nneedle=9)),
    "dunemossgeo_1": (moss_skel, moss, 7212, dict(R=0.52, H=0.011, ntuft=8, nneedle=4)),
    "sandsedgegeo_0": (sandsedge_skel, sandsedge, 7301, dict(L=1.2, ntuft=12)),
    "greyhairgeo_0": (greyhair_skel, greyhair, 7401, dict(R=0.1, H=0.2, ntuft=100, npan=9)),
    "burnetrosegeo_0": (thicket_skel, thicket, 7501, dict(R=0.5, nstem=16, nspray=6, Ls=(0.26, 0.42), lean=(3, 28), spread=0.8, sprayL=(0.16, 0.24), nfl=7, nhip=9, kind=ROSE)),
    "creepingwillowgeo_0": (thicket_skel, thicket, 7601, dict(R=0.6, nstem=14, nspray=7, Ls=(0.4, 0.58), lean=(42, 76), spread=0.2, sprayL=(0.18, 0.26), nfl=0, nhip=0, kind=WILLOW)),
    "buglossgeo_0": (bugloss_skel, bugloss, 7701, dict(hs=(0.76, 0.62, 0.52), nleaf=15, nfl=12)),
    "pansygeo_0": (pansy_skel, pansy, 7801, dict(R=0.1, nleaf=60, nfl=8)),
    "hawkweedgeo_0": (hawkweed_skel, hawkweed, 7901, dict(hs=(0.46, 0.4, 0.36, 0.32, 0.3), nleaf=12)),
    "polypodygeo_0": (fern_skel, fern, 7951, dict(H=0.34, nfrond=14, npair=14, el=(14, 62), bend=(28, 70), hwk=0.11, kind=FERN_PP)),
    "blowoutgeo_0": (blowout_skel, blowout, 7961, dict(R=0.72, nscrape=3, ndrop=32, nblade=8)),
    "burrowgeo_0": (burrow_skel, burrow, 7971, dict(R=0.42, H=0.22, az=1.1, ndrop=26)),
}


def _box(mb):
    v = np.array(mb.verts, float)
    return v.min(0), v.max(0)


def build(name, lod=""):
    """The model at one level. The full one lies or stands as it was made; the others are set into its bounding
    box (they are the same skeleton, so by little), so that all three have one origin and one size."""
    emit, sk = KINDS[name][1], _skel(name)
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


ATLASES = {ATLAS: build_dunesgeo_textures}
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
    # ground and nothing of it under it (the game lets a model go 12 cm down: none of these goes down at all); what
    # lies on the ground touching it all across its footprint, and no thicker than it may be.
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
            if box[lod][1] != 0.0 or box[lod][1] < DEEPEST:
                ok = False
                print("   FAIL: %s%s: its lowest point is at %.3f m" % (name, lod, box[lod][1]))
            if name.startswith(FLAT):  # in each third by third of its footprint that it reaches, something within 15 mm of y = 0
                pos = bu.accessor(j, b, pr["attributes"]["POSITION"]).astype(np.float64)
                f = np.clip(((pos[:, [0, 2]] - box[""][[0, 2]]) / (box[""][[3, 5]] - box[""][[0, 2]]) * 3).astype(int), 0, 2)
                low = [pos[(f[:, 0] == a) & (f[:, 1] == c), 1].min() for a in range(3) for c in range(3) if ((f[:, 0] == a) & (f[:, 1] == c)).sum() >= 3]
                if max(low) > 0.015:
                    ok = False
                    print("   FAIL: %s%s does not lie on the ground: lowest points by ninth %s" % (name, lod, np.round(low, 3).tolist()))
            thin = THIN.get(name.split("_")[0])
            if thin is not None and box[lod][4] > thin:
                ok = False
                print("   FAIL: %s%s is %.1f mm thick, over %.0f mm" % (name, lod, box[lod][4] * 1000, thin * 1000))
        s = box[""][3:] - box[""][:3]
        print("%-20s %.2f x %.3f x %.2f m (x, y, z), all three levels" % (name, *s))
    # What they are for: the pine litter russet to grey-brown, close to the ground's under the pines, its edge broken
    # up, what is left of it at its rim the ground's own colour; its cones yellow-brown; the moss olive, frosted
    # grey, its rim the sand's; the lichen pale grey-green; the sedge and the hair-grass grey-green and blue-grey;
    # the rose and polypody fresh green, the willow silvery; the rose's petals cream, never pure white, its hips a
    # deep plum but not black; the bugloss's flowers blue, the pansy's violet and yellow, the hawkweed's yellow; the
    # blown sand pale, its rim the dune's; the burrow's hole a shadow-brown. Nothing near black anywhere.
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
    edge = lambda r, ground, tol: np.abs(cm(upper(r)) - np.asarray(ground, np.float64) * 255).sum() < tol and cover(r) < 0.75 and cover((r[0], r[1], r[2], r[1] + 50)) < 0.15
    green = lambda m, k=1.15: m[1] > m[0] * k and m[1] > m[2] * 1.4
    brown = lambda m: m[0] > m[1] > m[2]
    sandy = lambda m, tol: np.abs(m - np.asarray(SAND, np.float64) * 255).sum() < tol
    cells = [PN_CONE, PN_TWIG, RO_STEM, WL_STEM, BG_STEM, HW_STEM, PP_STIPE, MR_BLADE, RO_PETAL, RO_HIP, HW_HEAD, HW_BUD, BG_FLOWER, DROP, RO_FACE, BG_SPIKE, BG_LEAF, HW_LEAF, PP_PINNA, PP_FROND, GH_TUFT,
             PN_TOP, PN_FRINGE, MS_TOP, MS_FRINGE, GH_PANICLE, SA_TOP, SA_FRINGE, BU_TOP, BU_HOLE, CL_TUFT, PA_LEAF, SS_SPIKE, PN_CONETOP, BG_ROSETTE, HW_ROSETTE] + SS_BLADE + PN_FASC + PN_BARK + PA_FACE + RO_SPRAY + WL_SPRAY + SS_TUFT
    worst = max(cells, key=dark)
    pt, pe, pc, pf, pb = cm(PN_TOP), cm(upper(PN_FRINGE)), cm(PN_CONE), cm(PN_FASC[0]), cm(PN_BARK[0])
    mo, cl, sb, st, gh, gp = cm(MS_TOP), cm(CL_TUFT), cm(SS_BLADE[0]), cm(SS_SPIKE), cm(GH_TUFT), cm(GH_PANICLE)
    ro, rp, rh, wl, bl, bf, bs = cm(RO_SPRAY[0]), cm(RO_PETAL), cm(RO_HIP), cm(WL_SPRAY[0]), cm(BG_LEAF), cm(BG_FLOWER), cm(BG_SPIKE)
    pa, py, hh, hl, pp, sa, bu_, bh, dr = cm(mid_of(PA_FACE[0], 0.5, 0.75)), cm(mid_of(PA_FACE[1], 0.4, 0.28)), cm(HW_HEAD), cm(HW_LEAF), cm(PP_PINNA), cm(SA_TOP), cm(BU_TOP), cm(mid_of(BU_HOLE, 0.4)), cm(DROP)
    for what, m, good in (("nothing near black", cm(worst), dark(worst) < 0.03),
                          ("pine litter", pt, brown(pt) and pt[0] > pt[2] * 1.35 and 300 < pt.sum() < 420 and np.abs(pt - np.asarray(GROUND_PN) * 255).sum() < 110),
                          ("pine litter's rim", pe, edge(PN_FRINGE, GROUND_PN, 40)),
                          ("pine needles", pf, brown(pf) and pf[0] > pf[2] * 1.3 and pf.sum() > 320), ("pine cone", pc, brown(pc) and pc[0] > pc[2] * 1.5 and 360 < pc.sum() < 500),
                          ("pine bark", pb, brown(pb) and 330 < pb.sum() < 480),
                          ("dune moss", mo, mo[1] >= mo[0] and mo[1] > mo[2] * 1.25 and 300 < mo.sum() < 470 and mo[1] < mo[0] * 1.2),
                          ("moss's rim", cm(upper(MS_FRINGE)), edge(MS_FRINGE, SAND, 24)),
                          ("reindeer lichen", cl, cl.min() > 120 and cl.max() - cl.min() < 50 and cl.sum() > 440),
                          ("sand sedge", sb, green(sb, 1.1) and sb.sum() > 330 and sb[1] < sb[0] * 1.45), ("sedge's spike", st, st[0] > st[2] * 1.3 and st.sum() > 300),
                          ("grey hair-grass", gh, gh[1] > gh[0] and gh[2] > gh[0] * 0.98 and gh.max() - gh.min() < 40 and gh.sum() > 420),
                          ("its panicles", gp, gp[0] > gp[1] * 0.98 and gp.max() - gp.min() < 45 and gp.sum() > 430),
                          ("burnet rose", ro, green(ro, 1.12) and 250 < ro.sum() < 360), ("rose petal", rp, rp.min() > 195 and rp[0] > rp[2] + 12 and white(RO_PETAL) < 0.01),
                          ("rose hip", rh, rh[0] > rh[1] * 1.3 and 170 < rh.sum() < 300 and dark(RO_HIP) < 0.03),
                          ("creeping willow", wl, wl[1] > wl[0] and wl[1] > wl[2] and wl.max() - wl.min() < 60 and wl.sum() > 340),
                          ("bugloss leaf", bl, green(bl) and bl.sum() > 270), ("bugloss flower", bf, bf[2] > 180 and bf[2] > bf[0] * 1.5 and bf[2] > bf[1] * 1.5),
                          ("bugloss spike", bs, bs[2] > bs[0] and bs.sum() > 300),
                          ("pansy, violet", pa, pa[2] > 180 and pa[2] > pa[1] * 1.4 and pa[2] > pa[0] * 1.3), ("pansy, yellow", py, py[0] > 215 and py[1] > 180 and py[2] < 150),
                          ("hawkweed head", hh, hh[0] > 225 and hh[1] > 185 and hh[2] < 90), ("hawkweed leaf", hl, green(hl, 1.1) and hl.sum() > 300),
                          ("polypody", pp, green(pp, 1.3) and pp.sum() > 270),
                          ("blown sand", sa, sa.min() > 150 and sa[0] > sa[1] > sa[2] and sandy(sa, 45) and white(SA_TOP) < 0.01), ("sand's rim", cm(upper(SA_FRINGE)), edge(SA_FRINGE, SAND, 16)),
                          ("burrow's spoil", bu_, bu_.min() > 140 and brown(bu_) and sandy(bu_, 60)),
                          ("burrow's hole", bh, brown(bh) and 170 < bh.sum() < 290 and dark(BU_HOLE) < 0.03), ("dropping", dr, brown(dr) and 280 < dr.sum() < 400)):
        print("%-22s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"pinelittergeo": (-58, 36), "dunemossgeo": (-58, 36), "sandsedgegeo": (-58, 18), "greyhairgeo": (-58, 16), "burnetrosegeo": (-58, 18), "creepingwillowgeo": (-58, 20), "buglossgeo": (-58, 12),
        "pansygeo": (-58, 26), "hawkweedgeo": (-58, 14), "polypodygeo": (-58, 20), "blowoutgeo": (-58, 36), "burrowgeo": (-58, 24)}
SHADE = ("pinelittergeo", "polypodygeo")  # (these lie or stand on the needle-brown ground under the pines; the rest on the dune's sand)
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("pinelittergeo_0", "pinelittergeo_1"), 38, 0.15), (("dunemossgeo_0", "dunemossgeo_1"), 38, 0.15), (("blowoutgeo_0", "burrowgeo_0"), 30, 0.15),
    (("burnetrosegeo_0", "creepingwillowgeo_0"), 18, 0.15), (("sandsedgegeo_0", "greyhairgeo_0"), 14, 0.12), (("buglossgeo_0", "hawkweedgeo_0", "pansygeo_0"), 14, 0.22),
    (("polypodygeo_0",), 20, 0.12),
]
_FLOOR = [False]  # (which ground the next preview has: the open dune's sand, or the pines' needles)


def floor(sc):
    """Under them the game's ground there: the dune's pale sand, or the needle-brown under the pines."""
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.552, 0.479, 0.332, 1) if _FLOOR[0] else (0.216, 0.133, 0.068, 1)
    if _FLOOR[0]:
        sc.view_settings.exposure = -0.5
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
        path = "/tmp/dunesgeo_row_%s.png" % kinds[0]
        _FLOOR[0] = not kinds[0].startswith(SHADE)
        xs = wg.render_row(names, path, W if len(kinds) > 1 else W // 2, el, gap)
        im = Image.open(path).convert("RGB")
        if im.width < W:  # (a row of one model: half the width, set in the middle)
            wide = Image.new("RGB", (W, im.height), (24, 22, 18))
            wide.paste(im, ((W - im.width) // 2, 0))
            xs, im = [(x * im.width + (W - im.width) // 2) / W for x in xs], wide
        dr = ImageDraw.Draw(im)
        for name, x in zip(names, xs):
            j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
            tris = j["accessors"][j["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            label = "%s  %d tris" % (name, tris)
            room = min(abs(x - o) for o in xs if o != x) * W - 12  # (to the next model's label)
            if dr.textlength(label, font=font) > room:
                label = "%s %d" % (name.replace("geo_0", ""), tris)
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
        build_dunesgeo_textures()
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
        bu.PLANTS, wg.woodland = PLANTS, floor
        try:
            if "lineup" not in args:
                for name in PLANTS:
                    if sel(name) and (names or not name.endswith(("_mid", "_far"))):
                        az, el = VIEW[name.split("_")[0]]
                        _FLOOR[0] = not name.startswith(SHADE)
                        wg.render_one(name, az=az, el=el)
            if not names or "lineup" in args:
                render_lineup(os.path.join(PREV, ATLAS + "_lineup.png"))
        finally:
            bu.PLANTS, wg.woodland = saved


if __name__ == "__main__":
    main()
