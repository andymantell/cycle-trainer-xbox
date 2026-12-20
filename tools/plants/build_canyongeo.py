# build_canyongeo.py - the small things of a red rock canyon's floor (the Colorado Plateau, Utah: pinyon and juniper,
# sagebrush, red sandstone) as real geometry, for where the rider is close enough (1 to 10 m, at a cyclist's eye
# height) to see a picture on a card for what it is. After photographs of each (iNaturalist, Utah):
#   pricklypeargeo_0/1  plains prickly pear (Opuntia polyacantha): a low clump, 0.3 - 0.6 m across and 15 - 25 cm
#                       tall, of flat oval blue-green pads, a tuft of spines at every areole. _0 with a few pale
#                       yellow cup flowers on its pads' edges; _1 without, some pads wrinkled and flushed purple.
#   claretcupgeo_0      claret cup (Echinocereus triglochidiatus): a mound, 25 - 40 cm, of ribbed cylindrical stems,
#                       spiny; several scarlet cup flowers.
#   globemallowgeo_0    scarlet globemallow (Sphaeralcea): a loose clump, 30 - 50 cm, of grey-green felted lobed
#                       leaves; upright stems with orange-apricot cup flowers up them.
#   mormonteageo_0      Mormon tea (Ephedra viridis): a broom, 0.6 - 1 m, of many jointed upright leafless stems,
#                       bright yellow-green, off grey shreddy wood.
#   blackbrushgeo_0     blackbrush (Coleogyne ramosissima): a dense rounded shrub, 0.5 - 0.8 m, of ash-grey twigs set
#                       square to each other and ending in spines; small grey-green leaves in bundles.
#   ricegrassgeo_0      Indian ricegrass (Achnatherum hymenoides): a tuft, 40 - 60 cm, of fine rolled straw-tan
#                       leaves; very airy seed heads, forking and forking again, a plump pale seed at each end.
#   paintbrushgeo_0     desert paintbrush (Castilleja chromosa): a few stems, 20 - 35 cm, in a clump; narrow
#                       grey-green leaves, the bracts at their tops cut in three and scarlet from the middle out.
#   crustgeo_0/1        biological soil crust (cryptobiotic): a soft, knobbly mat 0.8 - 1.1 m across and 3 cm
#                       high at most (a tiny city of round lumps), dark chocolate to grey-brown, red sand between
#                       the knobs, moss in tufts; over the outer quarter of its radius it comes down to nothing and
#                       goes over to the sand (SAND), its last knobs cut out singly. _1 flecked with lichens
#                       (Psora's orange and pink scales, white-rimmed; Collema's black). It lies flat: the game
#                       tilts it to the slope and sets it on the ground, not into it.
#   slabgeo_0/1         weathered sandstone flakes laid flat, red to buff: 2 - 4 broken slabs, 0.3 - 0.8 m and
#                       5 - 15 cm thick, cross-bedded layers in their edges, desert varnish streaked over them, a
#                       layer broken off here and there; _1 smaller rubble.
#   snaggeo_0           a dead juniper limb lying, 1 - 1.5 m: twisted, fluted, weathered silver-grey, its branches
#                       broken to points; shreds of bark still on it.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump
# (the blackbrush's far level, an outline drawn solid, sits inside the box: see INSIDE):
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles; 3000 at most)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "canyongeo". Skins the geometry is wrapped in (a cactus stem's rib, stalks, petals, a grass blade, the
# crust, the stone's bedding face and its layered edge, the limb's wood), and cut-out cells where the detail is finer
# than triangles can afford: a pad whole with its spines (the mesh keeps inside its outline, the far level draws
# the cell), tufts of spines, a spray of Mormon tea, a blackbrush twig, a tuft of ricegrass and its seed head, a
# paintbrush's bract, a globemallow leaf; and, for the lower levels, whole flowers and whole flowering stems.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_canyongeo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_canyongeo.py textures     # only the atlas
#     python3 -I tools/plants/build_canyongeo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_canyongeo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_canyongeo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_canyongeo.py lineup       # only the line-up
#     python3 -I tools/plants/build_canyongeo.py models previews snaggeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{pricklypeargeo_0/1,claretcupgeo_0,globemallowgeo_0,mormonteageo_0,blackbrushgeo_0,
#                         ricegrassgeo_0,paintbrushgeo_0,crustgeo_0/1,slabgeo_0/1,snaggeo_0}{,_mid,_far}.glb
#     game/assets/plants/textures/canyongeo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, canyongeo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_meadowgeo.py, build_fjordgeo.py, build_moorgeo.py (whose shrub the blackbrush is, and whose
# blades the ricegrass's are), build_alpinegeo.py (whose mound the crust is, and whose cut stones the slabs are) and
# build_woodgeo.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0,
# material "plant:canyongeo", no images embedded, baseColorFactor = mean linear colour of the atlas's opaque texels,
# DirectX normal maps, UVs inside [0,1] and kept inside their cells (the lower levels' skins to a smaller middle).
# Smooth normals. The crust touches y = 0 all across its footprint. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
import build_alpinegeo as ag  # noqa: E402  (Mound, tiled(), octa(): what a stone is cut from)
import build_moorgeo as mg  # noqa: E402  (the shrub, arc(), arch(), blades(), cross2())
import build_fjordgeo as fg  # noqa: E402  (palmate())
import build_meadowgeo as md  # noqa: E402  (petals(), quad(), every())
from build_plants import Canvas, MeshBuilder, fbm, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import PAD, _d, blit, cell_canvas, cubic, cuv, dirh, disc, fill, gauss, gtube, mid_of, perp, piece, ramp, ring, spindle, strip, surf  # noqa: E402
from build_woodfloor2 import fcoef, fsum, mx, over, px, streaks  # noqa: E402
from build_alpinegeo import Mound, dot, flat, leaf1, leaf4, nz, octa, paint_fringe, tiled  # noqa: E402
from build_moorgeo import arc, arch, blades, cross2, shrub_far, shrub_inside, shrub_skel, shrub_wood, stem_skin  # noqa: E402
from build_fjordgeo import palmate  # noqa: E402
from build_meadowgeo import every, petals, quad  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "canyongeo"
LINEUP_COPY = "/mnt/project-files/canyongeo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LOOSE = {"": 1.0, "_mid": 2.4, "_far": 4.0}  # (how much bigger a mound's skin is laid on at the lower levels: their big triangles each inside one tile of it)
LODS = ("", "_mid", "_far")
NEAR = {"pricklypeargeo": (1000, 3000), "claretcupgeo": (1000, 3000), "globemallowgeo": (1000, 3000), "mormonteageo": (1000, 3000), "blackbrushgeo": (1000, 3000),
        "ricegrassgeo": (1000, 3000), "paintbrushgeo": (600, 3000), "crustgeo": (1000, 3000), "slabgeo": (600, 3000), "snaggeo": (600, 3000)}
FLAT = ("crustgeo",)  # (these lie on the ground: their lowest points are at y = 0 all across them)
INSIDE = ("blackbrushgeo",)  # (their far level is smaller than the full model's box, as an airy plant's solid outline is: inside it, not filling it)
MOUND = FLAT  # (... but under their middle, where they are a mound)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# A prickly pear's pad, whole (cut out: its outline is pad_hw(); its foot at the bottom): blue-green; wrinkled and
# flushed purple. A claret cup's rib (opaque: the ridge up the cell's middle, a furrow at each edge).
PP_PAD = [(0, 0, 128, 160), (128, 0, 256, 160)]
CC_RIB = (256, 0, 320, 160)
# Stalks (opaque; a cell's bottom is the part's base): globemallow's, Mormon tea's jointed stem, a blackbrush twig
# (and Mormon tea's old wood), a ricegrass culm, a paintbrush stem, a cactus flower's tube.
GM_STEM = (320, 0, 352, 160)
EP_STEM = (352, 0, 384, 160)
BB_TWIG = (384, 0, 416, 160)
RG_STEM = (416, 0, 448, 160)
PB_STEM = (448, 0, 480, 160)
CC_TUBE = (480, 0, 512, 160)
# Petals: a prickly pear's, a claret cup's, a globemallow's. A paintbrush's leaf.
PP_PETAL = (512, 0, 576, 80)
CC_PETAL = (512, 80, 576, 160)
GM_PETAL = (576, 0, 640, 80)
PB_LEAF = (576, 80, 640, 160)
# The flowers' middles; and, cut out, for the lower levels, each flower looked into.
PP_CENTRE = (640, 0, 704, 64)
CC_CENTRE = (704, 0, 768, 64)
GM_CENTRE = (768, 0, 832, 64)
PP_FLOWER = (832, 0, 896, 64)
CC_FLOWER = (896, 0, 960, 64)
GM_FLOWER = (960, 0, 1024, 64)
# Cut out (the base at the bottom): a tuft of spines off a pad, off a claret cup; a paintbrush's bracts. A
# globemallow bud (opaque); the limb's broken end.
PP_SPINES = (640, 64, 704, 160)
CC_SPINES = (704, 64, 768, 160)
PB_BRACT = [(768, 64, 832, 160), (832, 64, 896, 160)]
GM_BUD = (896, 64, 960, 160)
SN_END = (960, 64, 1024, 160)
# Cut out (the base at the bottom): a spray of Mormon tea; a blackbrush twig, in leaf and nearly bare; a tuft of
# ricegrass; for the far level a whole globemallow stem and a whole paintbrush. A ricegrass leaf (opaque).
EP_SPRAY = [(0, 160, 128, 384), (128, 160, 256, 384)]
BB_SHOOT = [(256, 160, 384, 384), (384, 160, 512, 384)]
RG_TUFT = [(512, 160, 640, 384), (640, 160, 768, 384)]
GM_SPRAY = (768, 160, 864, 384)
PB_SPRAY = (864, 160, 960, 384)
RG_BLADE = [(960, 160, 992, 384), (992, 160, 1024, 384)]
# Cut out: a ricegrass seed head (the culm's end at the bottom); the blackbrush's inside, a mass of twigs; a
# globemallow leaf (its stalk's end at the bottom); shreds of juniper bark. The litter at a ricegrass's foot (opaque).
RG_PANICLE = [(0, 384, 160, 576), (160, 384, 320, 576)]
BB_MASS = (320, 384, 512, 576)
GM_LEAF = [(512, 384, 608, 480), (512, 480, 608, 576)]
RG_THATCH = (608, 384, 736, 512)
SN_SHRED = [(736, 384, 800, 512), (800, 384, 864, 512)]
# The crust's edge, going over to the sand (the crust at the bottom, sand over it higher up, and cut out to nothing at the top).
CR_FRINGE = [(608, 512, 800, 576), (800, 512, 992, 576)]
# Looked down on (opaque, mirrored: they tile): the crust, bare and flecked with lichens; a slab's bedding face, red
# and buff. A slab's edge (its layers); the limb's wood (once round it across the cell, the grain winding).
CR_TOP = [(0, 576, 224, 800), (224, 576, 448, 800)]
SL_TOP = [(448, 576, 672, 800), (672, 576, 896, 800)]
SL_SIDE = [(0, 800, 256, 896), (0, 896, 256, 992)]
SN_WOOD = (256, 800, 512, 1024)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def pad_hw(t):
    """A pad's half-width (1 at its widest) at t of the way from its foot to its end: an egg, broader past the middle."""
    t = np.clip(t, 0.0, 1.0)
    return 2 * np.sqrt(t * (1 - t)) * (0.62 + 0.38 * t) / 0.84


def pad_outline(a):
    """The same outline by the angle a round it from its foot: (across, in half-widths; along, 0 to 1)."""
    t = (1 - math.cos(a)) / 2
    return math.sin(a) * (0.62 + 0.38 * t) / 0.84, t


def spines(sub, rng, p, n, L, ang0=0.0, spread=7.0, w=0.8, pale=rgb(226, 220, 200), dark=rgb(150, 112, 84)):
    """A tuft of spines out of an areole: straight, sharp, pale, the stoutest brown towards their feet."""
    p = np.asarray(p, float)
    for _ in range(n):
        a = rng.uniform(0, 6.28) if spread > 3.2 else ang0 + rng.normal(0, spread)
        c = _mix(pale, dark, rng.random() ** 2.5)
        sub.capsule(p, p + _d(a) * rng.uniform(*L), w, w * 0.35, _mix(c, dark, 0.4), c, hamp=1.2, rough=0.5, shade=0.1)


def looked_into(cv, rect, npet, c0, c1, eye, wid=0.3, k0=0.2, rough=0.5, eye_r=0.2, whorls=1):
    """A flower looked into (the lower levels'): its petals round its middle."""
    sub = cell_canvas(rect)
    w = rect[2] - rect[0]
    c, R = np.array([w / 2, w / 2]), w / 2 - PAD - 1.0
    for wh in range(whorls):
        Rw = R * (1.0 - 0.22 * wh)
        for k in range(npet):
            e = _d(0.3 + (k + 0.5 * wh) * 2 * math.pi / npet)
            sub.capsule(c + e * Rw * k0, c + e * Rw * (1 - wid), Rw * wid * 0.5, Rw * wid, c0 * (1 + 0.05 * wh), c1 * (1 + 0.05 * wh), hamp=0.8, rough=rough, shade=0.0)
    dot(sub, c, R * eye_r, eye, hamp=1.5)
    blit(cv, sub, rect)


def paint_pricklypear(cv, rng):
    for i, rect in enumerate(PP_PAD):
        n1, n2 = nz(rng, rect, 2.2, 1.0), nz(rng, rect, 1.2, 6.0)

        def skin(u, v, i=i, n1=n1, n2=n2):  # glaucous blue-green, a little yellower where it is oldest; its rim rounded
            edge = np.abs(u - 0.5) * 2 / np.maximum(pad_hw(v), 1e-3)
            c = mx(rgb(98, 134, 108), rgb(142, 170, 134), 0.5 + 0.3 * n1)
            c = c * (1 - 0.14 * np.clip(edge, 0, 1) ** 3)[..., None]
            hg = 1.6 * np.sqrt(np.clip(1 - edge * edge, 0, 1)) + 0.3 * n2
            if i == 1:  # in drought and cold: wrinkled across, flushed purple from its rim and its end
                wr = np.sin((v * 20 + 1.1 * n1 + 0.5 * np.sin(u * 9)) * 2 * math.pi)
                c = mx(c, rgb(146, 92, 122), 0.8 * smoothstep(0.25, 1.05, 0.7 * np.clip(edge, 0, 1) + 0.5 * v + 0.3 * n1))
                c = c * (1 + 0.09 * wr)[..., None]
                hg = hg + 0.9 * wr
            return c, hg, 0.55, smoothstep(1.0, 0.95, edge) * (v > 0.005) * (v < 0.995)
        fill(cv, rect, skin)
        sub = cell_canvas(rect)  # its areoles, in slanting rows: a tan tuft of glochids, the spines out and down from it
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for r in range(9):
            t = 0.1 + 0.84 * r / 8
            m = max(1, int(round(float(pad_hw(t)) * 3.4)))
            for k in range(m):
                fx = 0.0 if m == 1 else (-1 + 2 * (k + 0.5 * (r % 2)) / m) * 0.84
                if abs(fx) > 0.86:
                    continue
                p = np.array([w / 2 + fx * float(pad_hw(t)) * w / 2, h * (1 - t)]) + rng.normal(0, 1.0, 2)
                spines(sub, rng, p, int(rng.integers(4, 8)), (8, 20), math.pi + 0.5 * fx, 0.9, w=0.75)
                dot(sub, p, 2.0, _mix(rgb(176, 136, 88), rgb(212, 178, 126), rng.random()), hamp=1.5)
        for a in np.linspace(0.6, 2 * math.pi - 0.6, 15):  # (and round its rim, standing out of the outline)
            x, t = pad_outline(a)
            p = np.array([w / 2 + x * w / 2 * 0.93, h * (0.45 - (t - 0.55) * 0.93)])
            spines(sub, rng, p, int(rng.integers(4, 7)), (7, 15), math.atan2(x * w / 2, (t - 0.55) * h), 0.6, w=0.75)
            dot(sub, p, 1.8, rgb(196, 160, 108), hamp=1.5)
        over(cv, sub, rect)
    for rect, n, L, pale in ((PP_SPINES, 9, (38, 82), rgb(232, 226, 208)), (CC_SPINES, 13, (44, 84), rgb(214, 204, 180))):  # a tuft of spines from the side
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        spines(sub, rng, (w / 2, h - PAD), n, L, 0.0, 0.42, w=1.25, pale=pale)
        dot(sub, (w / 2, h - PAD - 1), 3.0, rgb(196, 166, 118), hamp=1.5)
        blit(cv, sub, rect)

    def petal(u, v):  # pale lemon, satin; greenish at its foot, fine lines up it
        c = ramp(v, [(0.0, rgb(196, 204, 96)), (0.25, rgb(236, 226, 110)), (1.0, rgb(246, 238, 150))])
        return c * (1 - 0.05 * np.sin((u - 0.5) * 2 * math.pi * 6) ** 2)[..., None], 1.0 * gauss(u - 0.5, 0.25), 0.4
    fill(cv, PP_PETAL, petal)
    for rect, base, stamen, eye in ((PP_CENTRE, rgb(226, 206, 84), (rgb(224, 190, 60), rgb(246, 226, 110)), rgb(112, 150, 60)),
                                    (CC_CENTRE, rgb(206, 196, 120), (rgb(206, 150, 170), rgb(240, 214, 220)), rgb(120, 168, 70)),
                                    (GM_CENTRE, rgb(232, 196, 70), (rgb(232, 190, 60), rgb(250, 226, 120)), rgb(226, 200, 96))):
        sub = cell_canvas(rect)  # the stamens massed round the stigma
        c0 = np.array([32.0, 32.0])
        flat(sub, base, 0.6)
        for rr, n in ((25, 24), (18, 18), (11, 12)):
            for k in range(n):
                dot(sub, c0 + _d(k * 2 * math.pi / n + rr) * rr, 2.6, _mix(stamen[0], stamen[1], rng.random()), hamp=2.0)
        dot(sub, c0, 6.5, eye, hamp=2.5)
        blit(cv, sub, rect)
    looked_into(cv, PP_FLOWER, 9, rgb(232, 222, 104), rgb(246, 238, 150), rgb(222, 196, 70), wid=0.3, whorls=2, eye_r=0.26)


def paint_claretcup(cv, rng):
    n1 = nz(rng, CC_RIB, 2.0, 2.0)

    def rib(u, v):  # the ridge up its middle, swollen at each areole; dull green, darker in the furrows
        ridge = 1 - np.abs(u - 0.5) * 2
        knob = 0.5 + 0.5 * np.cos((v * 7 - 0.5) * 2 * math.pi)
        c = mx(rgb(58, 88, 56), rgb(126, 156, 104), smoothstep(0.0, 1.0, ridge) * (0.75 + 0.25 * knob) + 0.1 * n1)
        return c, 2.2 * ridge ** 0.8 + 0.8 * knob * ridge + 0.2 * n1, 0.6
    fill(cv, CC_RIB, rib)
    sub = cell_canvas(CC_RIB)  # the areoles down the ridge: white wool, the spines all round and across the furrows
    w, h = CC_RIB[2] - CC_RIB[0], CC_RIB[3] - CC_RIB[1]
    for k in range(7):
        p = np.array([w / 2, h * (1 - (k + 0.5) / 7)])
        spines(sub, rng, p, 9, (13, 30), w=0.85, pale=rgb(218, 208, 184), dark=rgb(120, 96, 80))
        dot(sub, p, 2.6, rgb(226, 220, 204), hamp=1.5)
    over(cv, sub, CC_RIB)

    def petal(u, v):  # scarlet, waxy; paler and yellower in the throat
        c = ramp(v, [(0.0, rgb(226, 190, 120)), (0.2, rgb(226, 96, 52)), (0.45, rgb(212, 40, 28)), (1.0, rgb(224, 50, 34))])
        return c * (1 + 0.05 * gauss(u - 0.4, 0.12))[..., None], 1.0 * gauss(u - 0.5, 0.25), 0.3
    fill(cv, CC_PETAL, petal)
    stem_skin(cv, rng, CC_TUBE, [(0.0, rgb(92, 120, 70)), (0.5, rgb(140, 96, 60)), (1.0, rgb(196, 52, 36))], k=8, amp=0.1, rough=0.55, ridges=4)
    looked_into(cv, CC_FLOWER, 9, rgb(206, 40, 28), rgb(228, 54, 36), rgb(206, 210, 120), wid=0.3, rough=0.3, eye_r=0.24)


def gm_green(rng):
    return _mix(rgb(118, 138, 110), rgb(164, 178, 146), rng.random()) * rng.uniform(0.92, 1.06)


def gm_orange(rng):
    return _mix(rgb(226, 100, 44), rgb(242, 140, 80), rng.random())


def rosette(sub, rng, p, r, col, eye, n=5):
    """A small flower painted whole: its petals round its eye."""
    p, a0 = np.asarray(p, float), rng.uniform(0, 6.28)
    for k in range(n):
        e = _d(a0 + k * 2 * math.pi / n)
        sub.capsule(p + e * r * 0.2, p + e * r * 0.6, r * 0.25, r * 0.42, col * 0.92, col, hamp=1.0, rough=0.5, shade=0.0)
    dot(sub, p, r * 0.2, eye, hamp=1.5)


def paint_globemallow(cv, rng):
    stem_skin(cv, rng, GM_STEM, [(0.0, rgb(124, 108, 86)), (0.2, rgb(132, 146, 112)), (1.0, rgb(152, 168, 132))], k=8, amp=0.08, rough=0.7)

    def petal(u, v):  # orange-apricot, deeper lines from its foot; a little paler there
        c = ramp(v, [(0.0, rgb(238, 170, 96)), (0.18, rgb(230, 106, 48)), (1.0, rgb(240, 132, 72))])
        lines = np.abs(np.sin((u - 0.5) * 2 * math.pi * 4)) ** 6 * smoothstep(0.9, 0.2, v)
        return mx(c, rgb(206, 80, 36), 0.35 * lines), 1.0 * gauss(u - 0.5, 0.25), 0.55
    fill(cv, GM_PETAL, petal)
    n1 = nz(rng, GM_BUD, 2.0, 2.0)

    def bud(u, v):  # the felted calyx, its five teeth; the petals' orange furled out of its top
        c = ramp(v, [(0.0, rgb(128, 144, 112)), (0.55, rgb(156, 170, 136)), (0.72, rgb(218, 122, 64)), (1.0, rgb(230, 104, 48))])
        return c * (1 + 0.06 * n1 - 0.08 * np.abs(np.sin(u * 2 * math.pi * 2.5)) ** 8 * (v < 0.6))[..., None], 0.5 * n1, 0.7
    fill(cv, GM_BUD, bud)
    looked_into(cv, GM_FLOWER, 5, rgb(228, 102, 46), rgb(242, 136, 76), rgb(240, 206, 90), wid=0.42, k0=0.1, eye_r=0.16)
    for rect in GM_LEAF:  # a leaf: three scalloped lobes, the middle one longest; grey with felt
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        tone = rng.uniform(0.92, 1.05)
        palmate(sub, rng, (w / 2, h - PAD - 2), (h - 2 * PAD - 4) * 0.97, [(-0.95 + rng.normal(0, 0.06), 0.62), (0.0, 1.0), (0.95 + rng.normal(0, 0.06), 0.62)],
                lambda: gm_green(rng) * tone, rgb(176, 188, 158), wid=0.52, teeth=(0.4, 0.58, 0.76), rough=0.75)
        blit(cv, sub, rect)
    sub = cell_canvas(GM_SPRAY)  # a whole stem (the far level's): leaves below, the flowers up its top half
    w, h = GM_SPRAY[2] - GM_SPRAY[0], GM_SPRAY[3] - GM_SPRAY[1]
    p, ln = np.array([w / 2, h - PAD]), h - 2 * PAD - 12
    sub.capsule(p, p - np.array([0.0, ln]), 2.2, 1.2, rgb(132, 140, 108), rgb(150, 166, 130), hamp=1.5, rough=0.7)
    for i in range(9):
        q, s = p - np.array([0.0, ln * (0.04 + 0.5 * i / 8)]), (1 if i % 2 else -1)
        for da, k in ((-0.6, 0.62), (0.0, 1.0), (0.6, 0.62)):
            L = rng.uniform(26, 34) * (1 - 0.04 * i) * k
            sub.leaf(q, s * rng.uniform(0.8, 1.2) + da, L, L * 0.55, gm_green(rng), hamp=1.5, rough=0.75, rib=0.15)
    for i in range(11):
        f = 0.5 + 0.5 * i / 10
        q = p - np.array([(1 if i % 2 else -1) * rng.uniform(5, 13) * (1.2 - 0.5 * f), ln * f])
        if f > 0.9:
            sub.capsule(q, q - np.array([0.0, 7.0]), 3.6, 2.4, gm_green(rng), gm_orange(rng), hamp=1.5, rough=0.6)
        else:
            rosette(sub, rng, q, rng.uniform(11, 13.5), gm_orange(rng), rgb(240, 206, 90))
    blit(cv, sub, GM_SPRAY)


def ep_green(rng):
    return _mix(rgb(150, 170, 68), rgb(196, 204, 100), rng.random()) * rng.uniform(0.92, 1.05)


def ep_stem(sub, rng, p, ang, n, seg, depth, w, h):
    """A Mormon tea stem from the side: straight joints end to end, a brown node between; side stems in twos and
    threes from the nodes, turning upright beside it."""
    p = np.asarray(p, float)
    for i in range(n):
        q = p + _d(ang) * seg * rng.uniform(0.8, 1.1)
        if not (6 < q[0] < w - 6 and q[1] > 6):
            return
        c = ep_green(rng) * (0.86 + 0.14 * min(1.0, (i + 2 * depth) / 5))
        sub.capsule(p, q, 2.0 - 0.25 * depth, 1.8 - 0.25 * depth, c * 0.9, c, hamp=1.5, rough=0.6)
        if i < n - 1:
            dot(sub, q, 2.3 - 0.25 * depth, rgb(124, 98, 60), hamp=1.8)
            if depth < 3 and rng.random() < 0.8:
                for s in rng.permutation([-1, 1])[: int(rng.integers(1, 3))]:
                    ep_stem(sub, rng, q, ang + s * rng.uniform(0.2, 0.46), n - i - 1 + int(rng.integers(0, 2)), seg * 0.92, depth + 1, w, h)
        ang = ang * 0.7 + rng.normal(0, 0.05)
        p = q


def paint_mormontea(cv, rng):
    n1 = streaks(rng, *px(EP_STEM), 10)

    def stem(u, v):  # yellow-green, finely furrowed; at each joint a brown ring (its leaves: two scales)
        j = gauss(((v * 4) % 1.0) - 0.5, 0.03)
        c = mx(rgb(144, 162, 66), rgb(186, 196, 96), 0.5 + 0.3 * n1)
        c = mx(c, rgb(116, 90, 56), 0.85 * j)
        return c * (1 + 0.05 * np.sin(u * 2 * math.pi * 5))[..., None], 0.8 * n1 + 1.5 * j, 0.6
    fill(cv, EP_STEM, stem)
    for rect in EP_SPRAY:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for k in range(3):
            ep_stem(sub, rng, (w / 2 + (k - 1) * 7.0, h - PAD), (k - 1) * 0.22 + rng.normal(0, 0.06), 7, (h - 2 * PAD) / 7.4, 0, w, h)
        blit(cv, sub, rect)


def bb_green(rng):
    return _mix(rgb(78, 92, 70), rgb(124, 132, 100), rng.random())


def bb_twig(sub, rng, p, ang, ln, depth, leafy, w, h, dark=1.0):
    """A blackbrush twig from the side: ash-grey, its side twigs in pairs square to it, each ending in a spine; at
    the joints, bundles of small narrow leaves."""
    p = np.asarray(p, float)
    q = p + _d(ang) * ln
    if not (5 < q[0] < w - 5 and 5 < q[1] < h - 5):
        return
    c = _mix(rgb(60, 55, 52), rgb(140, 134, 126), rng.random()) * dark
    n = max(1, int(ln / (22 - 4 * depth)))
    for i in range(1, n + 1):
        f = (i - 0.3) / (n + 0.3)
        b = p + _d(ang) * ln * f
        for s in (-1, 1):
            if depth < 2 and rng.random() < 0.88:
                bb_twig(sub, rng, b, ang + s * math.radians(rng.uniform(55, 88)), min(52.0, ln * (1 - 0.5 * f) * rng.uniform(0.3, 0.5)) if depth == 0 else ln * rng.uniform(0.3, 0.5), depth + 1, leafy, w, h, dark)
            if rng.random() < leafy:
                for _ in range(3):
                    sub.leaf(b, ang + s * rng.uniform(0.3, 1.7), rng.uniform(6, 10), 3.0, bb_green(rng) * dark, hamp=1.2, rough=0.6, rib=0.0)
    sub.capsule(p, q, 2.9 - 0.8 * depth, 0.45, c * 0.82, c, hamp=1.5, rough=0.85)


def paint_blackbrush(cv, rng):
    stem_skin(cv, rng, BB_TWIG, [(0.0, rgb(66, 58, 54)), (0.5, rgb(104, 98, 92)), (1.0, rgb(132, 126, 118))], k=12, amp=0.16, rough=0.85)
    for i, rect in enumerate(BB_SHOOT):
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        bb_twig(sub, rng, (w / 2, h - PAD), rng.normal(0, 0.03), h - 2 * PAD - 8, 0, 0.45 if i == 0 else 0.1, w, h)
        blit(cv, sub, rect)
    sub = cell_canvas(BB_MASS)  # its inside: twigs every way, in shadow
    w = BB_MASS[2] - BB_MASS[0]
    for k in range(60):
        a = rng.uniform(0, 6.28)
        bb_twig(sub, rng, np.array([w / 2, w / 2]) + _d(rng.uniform(0, 6.28)) * 48 * math.sqrt(rng.random()), a, rng.uniform(36, 60), 0, 0.3, w, w, dark=0.5 + 0.45 * k / 60)
    blit(cv, sub, BB_MASS)


def rg_straw(rng):
    return _mix(rgb(170, 144, 96), rgb(226, 208, 160), rng.random())


def rg_green(rng):
    return _mix(rgb(112, 128, 84), rgb(160, 164, 108), rng.random())


def rg_branch(sub, rng, p, ang, ln, depth, w, h):
    """A ricegrass seed head's branch: hair-fine, kinked, forking in two again and again; at each last end a plump
    pale spikelet, the dark seed showing in it."""
    q = np.clip(p + _d(ang + rng.normal(0, 0.12)) * ln, [5, 5], [w - 5, h - 5])
    c = _mix(rgb(186, 166, 116), rgb(226, 212, 166), rng.random())
    sub.capsule(p, q, 0.8 - 0.07 * depth, 0.72 - 0.07 * depth, c, c, hamp=0.8, rough=0.6)
    if depth >= 4 or ln < 9:
        sub.leaf(q, ang + rng.normal(0, 0.4), rng.uniform(7.5, 10), 5.0, _mix(rgb(222, 210, 170), rgb(246, 240, 216), rng.random()), hamp=1.5, rough=0.5, rib=0.0)
        dot(sub, q + _d(ang) * 4.5, 1.4, rgb(100, 78, 54))
        return
    for s in (-1, 1):
        rg_branch(sub, rng, q, ang + s * rng.uniform(0.28, 0.72), ln * rng.uniform(0.56, 0.8), depth + 1, w, h)


def paint_ricegrass(cv, rng):
    stem_skin(cv, rng, RG_STEM, [(0.0, rgb(166, 142, 96)), (1.0, rgb(216, 198, 148))], k=10, amp=0.08, rough=0.6)
    for rect, stops in ((RG_BLADE[0], [(0.0, rgb(168, 140, 92)), (0.5, rgb(206, 184, 132)), (1.0, rgb(226, 210, 164))]),
                        (RG_BLADE[1], [(0.0, rgb(150, 132, 88)), (0.3, rgb(122, 138, 90)), (0.8, rgb(158, 162, 108)), (1.0, rgb(210, 192, 140))])):
        stem_skin(cv, rng, rect, stops, k=14, amp=0.1, rough=0.55, ridges=2)
    for i, rect in enumerate(RG_TUFT):  # the leaves from the side: fine, rolled, most of them straw; some bent over
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for k in range(70):
            a = float(np.clip(rng.normal(0, 0.24), -0.6, 0.6))
            c = rg_straw(rng) if rng.random() > 0.2 + 0.15 * i else rg_green(rng)
            L = (h - 2 * PAD - 6) * rng.uniform(0.45, 1.0) * (1 - 0.35 * abs(a))
            arc(sub, (w / 2 + rng.normal(0, w * 0.07), h - PAD), a, L, np.sign(a) * rng.uniform(0.0, 0.45) + rng.normal(0, 0.1), 1.5, c * (0.66 + 0.34 * k / 70), c * 1.04, hamp=1.3, rough=0.5)
        blit(cv, sub, rect)
    for rect in RG_PANICLE:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        p, ang = np.array([w / 2, h - PAD]), rng.normal(0, 0.05)
        for k in range(5):  # the culm's end, a pair of branches at each joint up it
            q = p + _d(ang) * (h - 2 * PAD) * (0.2 if k == 0 else 0.15)
            sub.capsule(p, q, 1.0, 0.9, rgb(200, 182, 134), rgb(216, 200, 152), hamp=1.0, rough=0.6)
            for s in (-1, 1):
                rg_branch(sub, rng, q, ang + s * rng.uniform(0.45, 0.95), rng.uniform(28, 44) * (1 - 0.1 * k), 1, w, h)
            p, ang = q, ang + rng.normal(0, 0.1)
        rg_branch(sub, rng, p, ang, 22.0, 3, w, h)
        blit(cv, sub, rect)
    sub = cell_canvas(RG_THATCH)  # the old leaves at its foot, looked down on
    w = RG_THATCH[2] - RG_THATCH[0]
    flat(sub, rgb(120, 92, 62), 0.85, nz(rng, RG_THATCH, 2.0, 2.0), 0.25)
    for k in range(700):
        c = rg_straw(rng) * (0.6 + 0.4 * k / 700)
        arc(sub, rng.uniform(-6, w + 6, 2), rng.uniform(0, 6.28), rng.uniform(14, 34), rng.normal(0, 0.6), 1.5, c * 0.8, c, n=4, hamp=1.2, rough=0.6)
    blit(cv, sub, RG_THATCH)


def pb_green(rng):
    return _mix(rgb(96, 118, 84), rgb(142, 156, 114), rng.random())


def pb_red(rng):
    return _mix(rgb(214, 38, 26), rgb(236, 72, 40), rng.random())


def pb_bract(sub, rng, p, ang, L, red=0.0, sc=1.0):
    """A paintbrush bract: cut in three, the middle lobe longest; green at its foot, scarlet from the middle out."""
    p = np.asarray(p, float)
    g, r0, r1 = _mix(pb_green(rng), rgb(176, 64, 44), red), _mix(rgb(176, 78, 50), pb_red(rng), 0.5 + 0.5 * red), pb_red(rng)
    m = p + _d(ang) * L * 0.42
    for s in (-1, 1):
        sub.capsule(m, m + _d(ang + s * rng.uniform(0.42, 0.6)) * L * rng.uniform(0.4, 0.52), 3.6 * sc, 2.6 * sc, r0, pb_red(rng), hamp=1.3, rough=0.5)
    sub.capsule(p, m, 4.2 * sc, 5.4 * sc, g, r0, hamp=1.4, rough=0.5)
    sub.capsule(m, p + _d(ang) * (L - 3.2 * sc), 5.4 * sc, 3.2 * sc, r0, r1, hamp=1.4, rough=0.5)


def paint_paintbrush(cv, rng):
    stem_skin(cv, rng, PB_STEM, [(0.0, rgb(108, 84, 70)), (0.35, rgb(118, 112, 88)), (1.0, rgb(152, 100, 86))], k=8, amp=0.08, rough=0.65)
    n1 = nz(rng, PB_LEAF, 2.0, 2.0)

    def leaf(u, v):  # narrow, grey-green, a little hairy; the midrib sunk and pale
        c = mx(rgb(94, 116, 82), rgb(142, 156, 114), 0.5 + 0.3 * n1 + 0.15 * v)
        return mx(c, rgb(170, 180, 140), 0.5 * gauss(u - 0.5, 0.035)), 1.0 * np.abs(u - 0.5) * 2 + 0.3 * n1, 0.65
    fill(cv, PB_LEAF, leaf)
    for i, rect in enumerate(PB_BRACT):
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        pb_bract(sub, rng, (w / 2, h - PAD - 4), 0.0, h - 2 * PAD - 6, red=0.15 + 0.6 * i, sc=1.5)
        blit(cv, sub, rect)
    sub = cell_canvas(PB_SPRAY)  # a whole stem (the far level's)
    w, h = PB_SPRAY[2] - PB_SPRAY[0], PB_SPRAY[3] - PB_SPRAY[1]
    p, ln = np.array([w / 2, h - PAD]), h - 2 * PAD - 30
    sub.capsule(p, p - np.array([0.0, ln]), 2.6, 1.8, rgb(112, 96, 78), rgb(150, 104, 88), hamp=1.5, rough=0.65)
    for i in range(13):
        q = p - np.array([0.0, ln * (0.06 + 0.6 * i / 12)])
        sub.leaf(q, (1 if i % 2 else -1) * rng.uniform(0.5, 0.95), rng.uniform(32, 42), 6.5, pb_green(rng), hamp=1.5, rough=0.65, rib=0.2)
    for i in range(24):
        f = 0.66 + 0.34 * i / 23
        q = p - np.array([rng.normal(0, 2.0), ln * f])
        pb_bract(sub, rng, q, (1 if i % 2 else -1) * rng.uniform(0.1, 0.75) * (1.25 - 0.8 * (f - 0.66) / 0.34), rng.uniform(26, 34), red=0.3 + 0.7 * i / 23)
    blit(cv, sub, PB_SPRAY)


SAND = rgb(184, 122, 74)  # the canyon floor's red sand: what the crust's edge fades to


def knobs(rng, h, w, s, r=(0.6, 0.9)):
    """A field (h x w, 0..1) of round-topped knobs about `s` pixels apart, shouldering into each other."""
    hf = np.zeros((h, w), np.float32)
    for gy in range(-1, h // s + 2):
        for gx in range(-1, w // s + 2):
            cx, cy = (gx + 0.5 + rng.uniform(-0.4, 0.4)) * s, (gy + 0.5 + rng.uniform(-0.4, 0.4)) * s
            rr, am = s * rng.uniform(*r), rng.uniform(0.55, 1.0)
            x0, x1, y0, y1 = max(int(cx - rr), 0), min(int(cx + rr) + 2, w), max(int(cy - rr), 0), min(int(cy + rr) + 2, h)
            if x0 >= x1 or y0 >= y1:
                continue
            d2 = ((np.arange(x0, x1) - cx) ** 2)[None, :] + ((np.arange(y0, y1) - cy) ** 2)[:, None]
            hf[y0:y1, x0:x1] = np.maximum(hf[y0:y1, x0:x1], am * np.clip(1 - d2 / (rr * rr), 0, 1) ** 0.8)
    return hf


def crust_skin(rng, rect):
    """The crust looked down on: knobs of 2 cm with smaller ones on and between them (soft lumps, a tiny city of
    them), dark chocolate to grey-brown, their tops weathered paler; the red sand caught between them."""
    h, w = (int(x) for x in px(rect))
    hf = np.maximum(knobs(rng, h, w, 16 * SS), 0.62 * knobs(rng, h, w, 7 * SS))
    n1, n3 = fbm(rng, h, w, 2.2, 2.0), fbm(rng, h, w, 0.8, 24.0)
    c = ramp(hf + 0.05 * n3, [(0.0, rgb(160, 108, 68)), (0.14, rgb(120, 82, 56)), (0.3, rgb(80, 55, 42)), (0.62, rgb(100, 73, 57)), (1.0, rgb(136, 110, 90))])
    c = mx(c, rgb(84, 76, 70), 0.35 * smoothstep(0.2, 1.6, n1) * smoothstep(0.2, 0.5, hf))  # (greyer in patches: the oldest of it)
    return c * (1 + 0.07 * n3 + 0.06 * n1)[..., None], hf


def paint_crust(cv, rng):
    for i, rect in enumerate(CR_TOP):
        c, hf = crust_skin(rng, rect)
        fill(cv, rect, lambda u, v: (c, 2.4 * hf, 0.95))
        sub = cell_canvas(rect)
        ww = rect[2] - rect[0]
        for _ in range(7 + 4 * i):  # moss: dark green-black tufts, in the lee of the knobs
            c0 = rng.uniform(8, ww - 8, 2)
            for _ in range(int(rng.integers(5, 14))):
                dot(sub, c0 + rng.normal(0, 4.0, 2), rng.uniform(1.2, 2.8), _mix(rgb(30, 40, 26), rgb(52, 62, 36), rng.random()), hamp=2.0, rough=0.9)
        for _ in range(3 + 9 * i):  # Collema: black-brown, swollen
            c0 = rng.uniform(8, ww - 8, 2)
            for _ in range(int(rng.integers(3, 8))):
                dot(sub, c0 + rng.normal(0, 3.5, 2), rng.uniform(1.2, 2.6), _mix(rgb(36, 34, 30), rgb(56, 52, 44), rng.random()), hamp=2.0, rough=0.6)
        for k in range(3 + 19 * i):  # Psora: small scales in clusters, orange to brick-pink, each with a white rim; a few yellow
            c0, kind = rng.uniform(10, ww - 10, 2), rng.random()
            for _ in range(int(rng.integers(3, 8 + 10 * i))):
                p, r = c0 + rng.normal(0, 4.0 + 2.0 * i, 2), rng.uniform(1.0, 2.3)
                body = _mix(rgb(196, 100, 56), rgb(222, 142, 80), rng.random()) if kind < 0.6 else _mix(rgb(168, 112, 96), rgb(200, 148, 128), rng.random()) if kind < 0.9 else rgb(210, 178, 70)
                dot(sub, p, r + 0.7, rgb(226, 220, 206), hamp=1.2, rough=0.8)
                dot(sub, p + rng.normal(0, 0.25, 2), r, body, hamp=1.6, rough=0.8)
        for _ in range(40 + 240 * i):  # and white crusts, in flecks
            dot(sub, rng.uniform(0, ww, 2), rng.uniform(0.6, 1.7), _mix(rgb(196, 190, 176), rgb(230, 226, 212), rng.random()), hamp=1.0, rough=0.85)
        over(cv, sub, rect)
    # Its edge, from the crust (the cell's bottom) out: sand filling between the knobs and blown over them, and
    # then (cut out) only the knobs, fewer and fewer, the ground itself between them.
    for rect in CR_FRINGE:
        c, hf = crust_skin(rng, rect)
        h, w = hf.shape
        n1, n2 = fbm(rng, h, w, 2.4, 1.0), fbm(rng, h, w, 2.0, 3.0)

        def edge(u, v, c=c, hf=hf, n1=n1, n2=n2):
            t = smoothstep(0.04, 0.6, v + 0.07 * n1 + 0.3 * (0.45 - hf)) * (0.82 + 0.18 * smoothstep(0.5, 0.2, hf))
            gone = (v + 0.09 * n1 - 0.3) / 0.6  # (how high a knob must stand to show still: none does at the cell's top)
            a = smoothstep(gone - 0.1, gone + 0.1, hf + 0.06 * n2) * smoothstep(0.93, 0.86, v)
            return mx(c, SAND * (1 + 0.05 * n2)[..., None], t), 2.4 * hf * (1 - t), 0.95, a
        fill(cv, rect, edge)


def paint_slab(cv, rng):
    for kind, rect in enumerate(SL_TOP):
        h, w = (int(x) for x in px(rect))
        n1, n2, n3, n4, n5 = fbm(rng, h, w, 2.4, 1.0), fbm(rng, h, w, 1.0, 12.0), fbm(rng, h, w, 2.6, 2.0), fbm(rng, h, w, 2.2, 2.0), fbm(rng, h, w, 0.7, 30.0)
        run = streaks(rng, h, w, 9, 2.0, 2.0)

        def top(u, v, kind=kind, n1=n1, n2=n2, n3=n3, n4=n4, n5=n5, run=run):
            # a bedding face: the laminae worn through show as bands that wander like contours; sand-grained; hairline
            # cracks; desert varnish (blue-black to brown) in patches and in streaks where the water runs off it
            band = np.sin((n1 * 2.2 + u * 1.5 + v * 0.6) * 2 * math.pi)
            if kind == 0:
                c = mx(rgb(160, 78, 50), rgb(206, 122, 82), 0.5 + 0.22 * band + 0.2 * n4)
                c = mx(c, rgb(226, 176, 132), 0.6 * smoothstep(1.3, 1.9, n3 + 0.5 * n2))  # (bleached spots)
                varn = 0.85 * smoothstep(0.35, 1.25, 0.7 * n3 + 0.8 * run + 0.25 * n2)
            else:
                c = mx(rgb(190, 142, 100), rgb(232, 200, 160), 0.5 + 0.22 * band + 0.2 * n4)
                c = mx(c, rgb(206, 128, 96), 0.55 * smoothstep(0.4, 1.4, n3))  # (stained pink)
                varn = 0.7 * smoothstep(0.7, 1.5, 0.6 * n3 + 0.9 * run + 0.25 * n2)
            c = c * (1 + 0.07 * n5)[..., None]
            c = mx(c, mx(rgb(44, 34, 34), rgb(92, 56, 40), 0.5 + 0.4 * n4), varn)
            crack = smoothstep(0.035, 0.0, np.abs(n4 + 0.3 * n1))
            c = mx(c, rgb(70, 40, 30), 0.7 * crack)
            return c, 0.7 * band + 0.5 * n5 + 0.5 * n1 - 2.5 * crack, 0.9 - 0.25 * varn
        fill(cv, rect, top)
    for kind, rect in enumerate(SL_SIDE):
        h, w = (int(x) for x in px(rect))
        n1, n2, n5 = fbm(rng, h, w, 2.2, 1.0), fbm(rng, h, w, 1.2, 8.0), fbm(rng, h, w, 0.7, 30.0)
        run = streaks(rng, h, w, 8, 2.0, 3.0)
        slope = [rng.uniform(0.5, 1.1), -rng.uniform(0.3, 0.8), rng.uniform(0.15, 0.5)]

        def side(u, v, kind=kind, n1=n1, n2=n2, n5=n5, run=run, slope=slope):
            # its broken edge: three sets of thin layers, each set's aslant its own way (cross-bedding) and cut off
            # by the next; the harder layers stand out; varnish down from the top
            y = v * 3 + 0.1 * np.sin(u * 2 * math.pi * 2) + 0.06 * n1
            s = np.clip(np.floor(y), 0, 2).astype(int)
            f = y - np.floor(y)
            lam = np.sin((f * 5.5 + np.take(slope, s) * u * 3.0 + 0.12 * n1) * 2 * math.pi)
            part = smoothstep(0.07, 0.0, np.minimum(f, 1 - f))
            if kind == 0:
                c = mx(rgb(150, 70, 46), rgb(212, 132, 90), 0.5 + 0.3 * lam + 0.12 * n2)
            else:
                c = mx(rgb(182, 132, 92), rgb(234, 204, 164), 0.5 + 0.3 * lam + 0.12 * n2)
            c = c * (1 + 0.07 * n5)[..., None]
            c = mx(c, rgb(84, 48, 36), 0.6 * part)
            varn = (0.75 if kind == 0 else 0.5) * smoothstep(0.5, 1.4, run + 1.6 * (v - 0.55) + 0.3 * n2)
            c = mx(c, rgb(52, 38, 36), varn)
            return c, 1.3 * lam - 2.0 * part + 0.5 * n5, 0.9
        fill(cv, rect, side)


def sheared(rng, rect, k, turns=1, beta=2.0, fmin=1.0):
    """Grain drawn out along V and winding once round the cell (`turns`) from its bottom to its top: it tiles both ways."""
    h, w = (int(x) for x in px(rect))
    g = streaks(rng, h, w, k, beta, fmin)
    return np.stack([np.roll(g[i], int(round(i * turns * w / h))) for i in range(h)])


def paint_snag(cv, rng):
    g1, g2, g3, g4 = sheared(rng, SN_WOOD, 14, 1, 1.6, 3.0), sheared(rng, SN_WOOD, 24, 1, 1.0, 6.0), sheared(rng, SN_WOOD, 7, 1, 2.4, 1.0), sheared(rng, SN_WOOD, 40, 1, 0.8, 10.0)
    n1 = nz(rng, SN_WOOD, 2.4, 1.0)

    def wood(u, v):  # weathered silver, the grain winding round it; long dark checks; tan where it is less bleached;
        # strips of the stringy red-brown bark left on it
        c = mx(rgb(120, 118, 114), rgb(204, 202, 194), 0.5 + 0.26 * g1 + 0.14 * g4)
        c = mx(c, rgb(162, 136, 106), 0.55 * smoothstep(0.2, 1.4, n1))
        check = smoothstep(0.1, 0.0, np.abs(g2))
        c = mx(c, rgb(58, 52, 48), 0.8 * check)
        bark = smoothstep(0.95, 1.3, g3 + 0.25 * n1)
        c = mx(c, mx(rgb(98, 62, 44), rgb(160, 114, 84), 0.5 + 0.35 * g4), bark)
        return c, (0.9 * g1 + 0.5 * g4 - 2.2 * check) * (1 - bark) + bark * (2.0 + 1.2 * g4), 0.85
    fill(cv, SN_WOOD, wood)
    for rect in SN_SHRED:  # bark coming away in long fibrous strips
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for k in range(16):
            a = rng.normal(0, 0.16)
            c = _mix(rgb(104, 70, 50), rgb(168, 128, 98), rng.random()) if rng.random() < 0.7 else _mix(rgb(120, 114, 106), rgb(176, 170, 160), rng.random())
            arc(sub, (w / 2 + rng.normal(0, 9), h - PAD), a, (h - 2 * PAD - 4) * rng.uniform(0.45, 1.0), np.sign(a) * rng.uniform(0.0, 0.5), rng.uniform(1.6, 4.2), c * 0.8, c, hamp=1.5, rough=0.9, taper=0.6)
        blit(cv, sub, rect)
    n2, n3 = nz(rng, SN_END, 1.4, 4.0), nz(rng, SN_END, 2.2, 1.0)

    def end(u, v):  # where it broke: splintered, greyed, cracks out from its heart
        r, th = np.hypot(u - 0.5, v - 0.5), np.arctan2(v - 0.5, u - 0.5)
        c = mx(rgb(118, 108, 96), rgb(190, 180, 162), 0.5 + 0.3 * n2 + 0.15 * np.sin(r * 60 + 2 * n3))
        crack = np.abs(np.sin(th * 3.5 + 1.5 * n3)) ** 24 * smoothstep(0.02, 0.2, r)
        return mx(c, rgb(52, 46, 42), 0.8 * crack), 1.5 * n2 - 2.5 * crack, 0.9
    fill(cv, SN_END, end)


def build_canyongeo_textures():
    rng = np.random.default_rng(7243)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_pricklypear(cv, rng)
    paint_claretcup(cv, rng)
    paint_globemallow(cv, rng)
    paint_mormontea(cv, rng)
    paint_blackbrush(cv, rng)
    paint_ricegrass(cv, rng)
    paint_paintbrush(cv, rng)
    paint_crust(cv, np.random.default_rng(7244))
    # (the crust was repainted, with numbers of its own: the slabs and the limb are painted from where they were before)
    rng.bit_generator.state = {"bit_generator": "PCG64", "state": {"state": 35762998788544711835095398957504026798, "inc": 278053930169982104040319690980760515759}, "has_uint32": 0, "uinteger": 776551145}
    paint_slab(cv, rng)
    paint_snag(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: small parts
# ----------------------------------------------------------------------------------------------
def cup(mb, fl, lod, petal, centre, top, tube=None, npet=8, depth=0.7, wid=0.36, whorls=2):
    """A cup flower on its tube: two rings of petals, the inner more upright, the stamens' boss in it. Lower
    down, its picture looked into, and across that, so that it is not lost from the side; far off, the picture."""
    b, n, r = fl["b"], fl["n"], fl["r"]
    e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.013)
    c = b + n * fl.get("tube", 0.0)
    if lod == "":
        if tube is not None:
            gtube(mb, [b, c], [r * 0.26, r * 0.38], 5, tube, 0.0, 1.0)
        for wh in range(whorls):
            a = wh * math.pi / npet
            f1, f2 = e1 * math.cos(a) + e2 * math.sin(a), e2 * math.cos(a) - e1 * math.sin(a)
            petals(mb, c, n, f1, f2, r * (1 - 0.14 * wh), petal, depth * (1 + 0.35 * wh), notch=-0.02, sh=0.82, wid=wid, npet=npet)
        disc(mb, c + n * r * 0.1, n, r * 0.3, centre, 6, dome=r * 0.16, hint=e1, uvr=0.46)
    elif lod == "_mid":
        if tube is not None:
            strip(mb, b, c, r * 0.6, e1, mid_of(tube, 0.5, 0.6))
        quad(mb, c + n * r * depth * 0.45, e1, e2, r * 1.1, top, n)
        quad(mb, c + n * r * 0.4, e1, n, r * 0.9, top, unit(e2 + n * 0.5))
    else:
        quad(mb, c + n * r * depth * 0.4, e1, e2, r * 1.45, mid_of(top, 0.9), n)


# ----------------------------------------------------------------------------------------------
# prickly pear
# ----------------------------------------------------------------------------------------------
def pricklypear_skel(seed, nbase, npad, nflower, purple, spread=0.13, size=(0.1, 0.13)):
    """Pads standing out of the sand, leaning every way; a pad or two grown from the upper rim of each, and from
    some of those again. The flowers on the rims of the youngest."""
    rng = np.random.default_rng(seed)
    pads = []

    def add(b, d, n, L, gen):
        pads.append(dict(b=np.asarray(b, float), d=unit(d), n=unit(n), L=L, W=L * rng.uniform(0.66, 0.84), T=L * rng.uniform(0.11, 0.15), var=int(rng.random() < purple), gen=gen, kids=0))
        return pads[-1]

    def rim(pd, a, k=1.0):
        x, t = pad_outline(a)
        s = np.cross(pd["d"], pd["n"])
        return pd["b"] + pd["d"] * pd["L"] * (0.55 + (t - 0.55) * k) + s * pd["W"] * 0.5 * x * k, unit(s * x * pd["W"] * 0.5 + pd["d"] * (t - 0.55) * pd["L"])

    a0 = rng.uniform(0, 6.28)
    for i in range(nbase):
        az = a0 + i * GA + rng.normal(0, 0.3)
        lean = math.radians(rng.uniform(12, 62))
        d = UP * math.cos(lean) + dirh(az + rng.normal(0, 0.5)) * math.sin(lean)
        add(dirh(az) * spread * math.sqrt((i + 0.3) / nbase) - UP * 0.012, d, perp(unit(d), dirh(az + rng.uniform(-1.4, 1.4)) + UP * 0.2)[0], rng.uniform(*size), 0)
    k = 0
    while len(pads) < npad:
        par = pads[k % len(pads)]
        k += 1
        if par["gen"] > 1 or par["kids"] >= 2 or (par["gen"] == 1 and rng.random() < 0.6):
            continue
        p, rad = rim(par, math.pi + (1 if par["kids"] else -1) * rng.uniform(0.15, 1.0), 0.97)
        d = unit(rad * 0.8 + UP * rng.uniform(0.2, 0.8) + par["n"] * rng.normal(0, 0.35))
        s = np.cross(par["d"], par["n"])
        add(p - d * 0.004, d, perp(d, par["n"] + s * rng.normal(0, 0.7))[0], par["L"] * rng.uniform(0.72, 0.98), par["gen"] + 1)
        par["kids"] += 1
    flowers = []
    young = sorted(range(len(pads)), key=lambda i: (-pads[i]["gen"], pads[i]["kids"], i))
    for i in range(nflower):
        pd = pads[young[i % len(young)]]
        p, rad = rim(pd, math.pi + rng.normal(0, 0.45) + (0.9 if i >= len(young) else 0.0), 0.96)
        n = unit(rad * 0.7 + UP * 0.6 + pd["n"] * rng.normal(0, 0.2))
        flowers.append(dict(b=p - n * 0.003, n=n, r=rng.uniform(0.027, 0.034), tube=rng.uniform(0.02, 0.028), spin=rng.uniform(0, 6.28)))
    return dict(pads=pads, flowers=flowers, rim=rim)


def cladode(mb, pd, lod, rng, rim):
    """A pad: a lens inside the outline its cell is cut to; far off, the cell on a square."""
    b, d, n, L, W, T = pd["b"], pd["d"], pd["n"], pd["L"], pd["W"], pd["T"]
    s = np.cross(d, n)
    cell = PP_PAD[pd["var"]]
    if lod == "_far":
        surf(mb, [[b - s * W / 2, b + s * W / 2], [b + d * L - s * W / 2, b + d * L + s * W / 2]], [[cuv(cell, 0, 0), cuv(cell, 1, 0)], [cuv(cell, 0, 1), cuv(cell, 1, 1)]], N=[[n, n], [n, n]])
        if pd["gen"] == 0:  # (and, for the ones that stand in the sand, its thickness: something to see edge on)
            strip(mb, b, b + d * L * 0.92, T * 1.6, s, mid_of(cell, 0.3))
        return
    NA, ks = (12, (0.0, 0.62, 1.0)) if lod == "" else (6, (0.0, 1.04))
    for sg in (1, -1):
        P, UV, N = [], [], []
        for k in ks:
            row, uv, nr = [], [], []
            for j in range(NA):
                x, t = pad_outline(2 * math.pi * (j + 0.5) / NA)
                rad = unit(s * x * W * 0.5 + d * (t - 0.55) * L)
                bulge = math.sqrt(max(0.0, 1 - min(k, 1.0) ** 2))
                row.append(b + d * L * (0.55 + (t - 0.55) * k) + s * W * 0.5 * x * k + n * sg * T * 0.5 * bulge)
                uv.append(cuv(cell, 0.5 + 0.5 * x * k * 0.95, 0.55 + (t - 0.55) * k * 0.95))
                nr.append(unit(n * sg * (bulge + 0.15) + rad * k))
            P.append(row)
            UV.append(uv + [uv[0]])
            N.append(nr)
        surf(mb, P, UV, wrap=True, N=N)
    for a in (np.linspace(0.9, 2 * math.pi - 0.9, 8) if lod == "" else (2.0, math.pi, 2 * math.pi - 2.0)):  # the spines off its rim
        p, rad = rim(pd, a + rng.normal(0, 0.1), 0.97)
        ds = unit(rad + n * rng.normal(0, 0.4))
        piece(mb, p, ds, perp(ds, n if rng.random() < 0.6 else np.cross(rad, n))[0], rng.uniform(0.022, 0.032), 0.02, PP_SPINES, droop=0.0, rows=2, flip=rng.random() < 0.5)
    if lod == "":
        for sg in (1, -1):  # and off its faces
            for _ in range(3):
                p, rad = rim(pd, rng.uniform(0.6, 5.7), rng.uniform(0.3, 0.7))
                ds = unit(n * sg + rad * rng.normal(0, 0.5) - UP * 0.3)
                piece(mb, p + n * sg * T * 0.35, ds, perp(ds, d + s * rng.normal(0, 0.6))[0], rng.uniform(0.018, 0.028), 0.018, PP_SPINES, droop=0.0, rows=2)


def pricklypear(sk, lod):
    mb = MeshBuilder()
    rng = np.random.default_rng(31)
    for pd in sk["pads"]:
        cladode(mb, pd, lod, rng, sk["rim"])
    for fl in sk["flowers"]:
        cup(mb, fl, lod, PP_PETAL, PP_CENTRE, PP_FLOWER, tube=CC_TUBE if lod == "" else None, npet=8, depth=0.6, wid=0.38)
    return mb


# ----------------------------------------------------------------------------------------------
# claret cup
# ----------------------------------------------------------------------------------------------
def claretcup_skel(seed, R, nstem, nflower):
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems = []
    for i in range(nstem):  # stems crowded into a mound: the middle ones tallest, the outer leaning out
        q, az = 0.86 * math.sqrt((i + 0.4) / nstem), a0 + i * GA + rng.normal(0, 0.15)
        a = unit(UP + dirh(az) * q * rng.uniform(0.25, 0.7) + rng.normal(0, 0.05, 3) * [1, 0, 1])
        stems.append(dict(b=dirh(az) * R * q - UP * 0.005, a=a, r=rng.uniform(0.03, 0.04) * (1 - 0.15 * q), h=rng.uniform(0.1, 0.165) * (1 - 0.42 * q * q), spin=rng.uniform(0, 6.28), az=az, q=q))
    flowers = []
    order = sorted(range(nstem), key=lambda i: -stems[i]["h"])
    for k in range(nflower):  # the flowers out of the stems' shoulders, looking up and out
        st = stems[order[k % (nstem - 2)]]
        az = st["az"] + rng.normal(0, 0.9) + (2.2 if k >= nstem - 2 else 0.0)
        rad = perp(st["a"], dirh(az))[0]
        n = unit(rad * rng.uniform(0.35, 0.8) + UP)
        flowers.append(dict(b=st["b"] + st["a"] * st["h"] * rng.uniform(0.76, 0.9) + rad * st["r"] * 0.55, n=n, r=rng.uniform(0.024, 0.03), tube=rng.uniform(0.03, 0.042), spin=rng.uniform(0, 6.28)))
    return dict(stems=stems, flowers=flowers, R=R)


def ribbed(mb, st, lod, k=1.0):
    """A claret cup stem: eight ribs, the cell across each (and mirrored across the next); a blunt top. Lower down
    its ribs are the skin's."""
    b, ax, R, H = st["b"], st["a"], st["r"] * k, st["h"] * (1 + 0.15 * (k - 1))
    e1, e2 = perp(ax, dirh(st["spin"]) + UP * 0.013)
    cols, fs, rs, us = {"": (16, (0.0, 0.5, 0.82, 0.95, 1.0), (0.9, 1.0, 0.92, 0.6, 0.0), (0.0, 0.5, 1.0, 0.5)),
                        "_mid": (6, (0.0, 0.8, 1.0), (0.95, 0.9, 0.0), (0.0, 1.0)), "_far": (4, (0.0, 0.75, 1.0), (1.0, 0.9, 0.0), (0.0, 1.0))}[lod]
    P, UV, hint = [], [], []
    for f, r in zip(fs, rs):
        rad = [e1 * math.cos(2 * math.pi * j / cols) + e2 * math.sin(2 * math.pi * j / cols) for j in range(cols)]
        P.append([b + ax * H * f + rad[j] * R * r * (0.8 if lod == "" and j % 2 == 0 else 1.0) for j in range(cols)])
        UV.append([cuv(CC_RIB, us[j % len(us)], f * 0.98) for j in range(cols + 1)])
        hint.append([unit(rad[j] + ax * (0.3 + 2.0 * (r < 0.7))) for j in range(cols)])
    surf(mb, P, UV, hint=hint, wrap=True)
    return e1, e2


def claretcup(sk, lod):
    mb = MeshBuilder()
    rng = np.random.default_rng(32)
    sts = sk["stems"]
    keep = set(range(len(sts))) if lod != "_far" else set(sorted(range(len(sts)), key=lambda i: -sts[i]["h"] * (1.3 if sts[i]["q"] > 0.6 else 1.0))[:5])
    for i, st in enumerate(sts):
        if i not in keep:
            continue
        e1, e2 = ribbed(mb, st, lod, k=1.0 if lod != "_far" else 1.35)
        if lod == "_far":
            continue
        top = st["b"] + st["a"] * st["h"] * 0.96
        if lod == "":  # the spines standing off its ridges, and in a tuft on top: its outline is of them
            cross2(mb, top, st["a"], 0.03, 0.03, CC_SPINES, CC_SPINES, st["spin"], rows=(2, 2))
            for j in range(7):
                a = 2 * math.pi * ((2 * j + 1) % 16 + 1 - (2 * j + 1) % 2) / 16 + (j // 4) * 0.785
                rad = e1 * math.cos(a) + e2 * math.sin(a)
                f = rng.uniform(0.3, 0.86)
                ds = unit(rad + st["a"] * rng.normal(0.1, 0.4))
                piece(mb, st["b"] + st["a"] * st["h"] * f + rad * st["r"] * 0.9, ds, perp(ds, st["a"] if j % 2 else np.cross(rad, st["a"]))[0], rng.uniform(0.024, 0.034), 0.028, CC_SPINES, droop=0.0, rows=2, flip=j % 2 == 1)
        else:
            piece(mb, top - st["a"] * 0.005, st["a"], e1, 0.04, 0.04, CC_SPINES, droop=0.0, rows=2)
    for i, fl in enumerate(sk["flowers"]):
        if lod == "_far" and i % 2 and i > 2:
            continue
        cup(mb, fl, lod, CC_PETAL, CC_CENTRE, CC_FLOWER, tube=CC_TUBE if lod != "_far" else None, npet=8, depth=1.0, wid=0.34)
    return mb


# ----------------------------------------------------------------------------------------------
# globemallow
# ----------------------------------------------------------------------------------------------
def globemallow_skel(seed, H, nstem, nleaf, nflower, nbasal):
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems, leaves, flowers = [], [], []

    def leaf(base, az, S, el):
        d = dirh(az) * math.cos(el) + UP * math.sin(el)
        leaves.append(dict(p=base, d=d, nr=unit(UP - d * np.dot(UP, d) + rng.normal(0, 0.25, 3)), S=S, var=int(rng.integers(2))))

    for i in range(nbasal):
        az = a0 + i * GA
        leaf(dirh(az) * rng.uniform(0.01, 0.05) + UP * rng.uniform(0.01, 0.05), az + rng.normal(0, 0.3), rng.uniform(0.04, 0.055), math.radians(rng.uniform(10, 45)))
    for i in range(nstem):  # the stems up and out from the root's crown; leaves up their lower half, the flowers up the rest
        az = a0 + 0.6 + i * 2 * math.pi / nstem + rng.normal(0, 0.25)
        lean = math.radians(rng.uniform(4, 14) if i < 3 else rng.uniform(12, 34))
        axis, out = UP * math.cos(lean) + dirh(az) * math.sin(lean), dirh(az)
        h = H * (rng.uniform(0.85, 1.0) if i < 3 else rng.uniform(0.55, 0.9))
        b = out * 0.03 * (i >= 3) + out * 0.008
        pts = [b + axis * h * f - out * h * 0.07 * math.sin(math.pi * f) for f in (0.0, 0.33, 0.67, 1.0)]
        stems.append(dict(pts=pts, az=az))
        at = lambda f, pts=pts: pts[min(int(f * 3), 2)] + (pts[min(int(f * 3), 2) + 1] - pts[min(int(f * 3), 2)]) * (f * 3 - min(int(f * 3), 2))
        z0 = rng.uniform(0, 6.28)
        for k in range(nleaf):
            f = 0.08 + 0.52 * k / (nleaf - 1)
            leaf(at(f), z0 + k * GA, rng.uniform(0.032, 0.046) * (1 - 0.45 * f), math.radians(rng.uniform(5, 45)))
        for k in range(nflower):
            f = 0.52 + 0.48 * k / (nflower - 1)
            za = z0 + 1.0 + k * GA
            n = unit(dirh(za) * rng.uniform(0.6, 1.0) + axis * rng.uniform(0.4, 0.9))
            p = at(f)
            flowers.append(dict(p=p, b=p + n * rng.uniform(0.006, 0.012), n=n, r=rng.uniform(0.0115, 0.015), spin=rng.uniform(0, 6.28), bud=f > 0.9 or rng.random() < 0.18))
    return dict(stems=stems, leaves=leaves, flowers=flowers)


def globemallow(sk, lod):
    mb = MeshBuilder()
    if lod == "_far":  # each stem whole, on a bent sheet along it; some crossed
        for i, st in enumerate(sk["stems"]):
            a, b = st["pts"][0], st["pts"][3]
            d, L = unit(b - a), float(np.linalg.norm(b - a)) * 1.06
            e1, e2 = perp(d, dirh(st["az"] + 1.57) + UP * 0.013)
            piece(mb, a, d, e1, L, L * 0.32, GM_SPRAY, droop=-0.05, rows=3, flip=i % 2 == 1)
            if i % 2 == 0:
                piece(mb, a, d, e2, L, L * 0.32, GM_SPRAY, droop=0.0, rows=2)
        return mb
    for i, st in enumerate(sk["stems"]):
        if lod == "":
            gtube(mb, st["pts"], [0.0034, 0.0029, 0.0023, 0.0015], 4, GM_STEM, 0.0, 1.0)
        else:
            for a, b in ((0, 2), (2, 3)):
                strip(mb, st["pts"][a], st["pts"][b], 0.007, dirh(st["az"] + 1.57), mid_of(GM_STEM, 0.5, 0.6))
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_mid" and i % 2:
            continue
        k = 1.0 if lod == "" else 1.3
        piece(mb, lf["p"], lf["d"], unit(lf["nr"] - lf["d"] * np.dot(lf["nr"], lf["d"])), lf["S"] * k, lf["S"] * k, GM_LEAF[lf["var"]], droop=0.18, rows=3 if lod == "" else 2, flip=i % 2 == 1)
    for i, fl in enumerate(sk["flowers"]):
        n, r = fl["n"], fl["r"]
        e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.013)
        if fl["bud"]:
            if lod == "":
                spindle(mb, fl["p"], fl["b"] + n * 0.011, 0.0042, 3, GM_BUD, fat=0.5)
            continue
        if lod == "":  # five broad petals, a shallow cup; the stamens' column in it
            petals(mb, fl["b"], n, e1, e2, r, GM_PETAL, 0.5, notch=-0.02, sh=0.72, wid=0.52)
            spindle(mb, fl["b"] - n * r * 0.1, fl["b"] + n * r * 0.55, r * 0.14, 3, mid_of(GM_CENTRE, 0.6), fat=0.6)
        else:
            quad(mb, fl["b"] + n * r * 0.25, e1, e2, r * 1.2, GM_FLOWER, n)
    return mb


# ----------------------------------------------------------------------------------------------
# Mormon tea
# ----------------------------------------------------------------------------------------------
def mormontea_skel(seed, R, H, nmain, nstem, nspray):
    """Grey woody branches up and out from the foot; off them the green stems, all standing, a broom: each stem
    modelled, and between them sprays of more."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    mains = []
    for k in range(nmain):
        az = a0 + k * 2 * math.pi / nmain + rng.normal(0, 0.2)
        out = dirh(az)
        b, e = out * 0.025, out * R * rng.uniform(0.25, 0.42) + UP * H * rng.uniform(0.22, 0.36)
        mains.append(dict(ctl=[b, b + out * R * 0.12 + UP * 0.02, e * [0.8, 0.55, 0.8], e], r=rng.uniform(0.009, 0.014), az=az))

    def top(i, n):
        q, az = 0.95 * math.sqrt((i + 0.5) / n), a0 + i * GA + rng.normal(0, 0.15)
        return q, az, dirh(az) * R * q * rng.uniform(0.85, 1.0) + UP * H * (1 - 0.4 * q * q) * rng.uniform(0.72, 1.0)

    stems = []
    for i in range(nstem):
        q, az, tip = top(i, nstem)
        mn = min(mains, key=lambda m: abs(((az - m["az"] + math.pi) % (2 * math.pi)) - math.pi))
        base = cubic(mn["ctl"], [rng.uniform(0.35, 1.0)])[0][0]
        mid = (base + tip) / 2 + dirh(az) * rng.uniform(-0.02, 0.05) + rng.normal(0, 0.012, 3)
        stems.append(dict(pts=[base, mid, tip], r=rng.uniform(0.0017, 0.0023), az=az))
    sprays = []
    for i in range(nspray):
        q, az, tip = top(i, nspray)
        d = unit(UP + dirh(az) * q * rng.uniform(0.35, 0.75) + rng.normal(0, 0.08, 3))
        base = tip - d * rng.uniform(0.26, 0.38) * H / 0.8
        base[1] = max(base[1], 0.02)
        sprays.append(dict(p=base, d=unit(tip - base), L=float(np.linalg.norm(tip - base)), spin=rng.uniform(0, 6.28), var=int(rng.integers(2)), bend=rng.uniform(-0.06, 0.08)))
    return dict(mains=mains, stems=stems, sprays=sprays)


def mormontea(sk, lod):
    mb = MeshBuilder()
    for mn in sk["mains"]:
        if lod == "_far":
            strip(mb, mn["ctl"][0], mn["ctl"][3], mn["r"] * 3.0, dirh(mn["az"] + 1.57), mid_of(BB_TWIG, 0.5, 0.3))
            continue
        ts = np.linspace(0, 1, 4) if lod == "" else [0.0, 0.5, 1.0]
        pts, _ = cubic(mn["ctl"], ts)
        gtube(mb, pts, [mn["r"] * (1 - 0.45 * t) for t in ts], 4 if lod == "" else 3, BB_TWIG if lod == "" else mid_of(BB_TWIG, 0.5, 0.3), 0.0, 0.7)
    for i, st in enumerate(sk["stems"]):
        if lod == "":
            gtube(mb, st["pts"], [st["r"], st["r"] * 0.9, 0.0], 3, EP_STEM, 0.0, 1.0, close=True)
        elif lod == "_mid" and i % 5 == 0:
            strip(mb, st["pts"][0], st["pts"][2], 0.006, dirh(st["az"] + 1.57), mid_of(EP_STEM, 0.6, 0.5))
    ns = len(sk["sprays"])
    for i, sp in enumerate(sk["sprays"]):
        if lod == "_far" and i % every(ns, 13):
            continue
        k = {"": 1.0, "_mid": 1.12, "_far": 1.7}[lod]
        if lod == "":
            cross2(mb, sp["p"], sp["d"], sp["L"], sp["L"] * 0.46, EP_SPRAY[sp["var"]], EP_SPRAY[1 - sp["var"]], sp["spin"], droop=sp["bend"], rows=(3, 2), flip=i % 2 == 1)
        else:
            e1, _ = perp(sp["d"], dirh(sp["spin"]) + UP * 0.013)
            p = sp["p"] - sp["d"] * sp["L"] * (k - 1) * 0.8
            piece(mb, p * [1, 0, 1] + UP * max(p[1], 0.01), sp["d"], e1, sp["L"] * k, sp["L"] * 0.57 * k, EP_SPRAY[sp["var"]], droop=sp["bend"], rows=3, flip=i % 2 == 1)
    return mb


# ----------------------------------------------------------------------------------------------
# blackbrush
# ----------------------------------------------------------------------------------------------
def bb_cell(t):
    return BB_SHOOT[1 if t["kind"] == "bare" else 0]


def blackbrush(sk, lod):
    mb = MeshBuilder()
    if lod == "_far":
        shrub_far(mb, sk, BB_MASS, BB_TWIG, bb_cell, 14)
        return mb
    shrub_wood(mb, sk, lod, BB_TWIG, BB_TWIG)
    for i, t in enumerate(sk["tips"]):
        p, a, L = t["p"], t["a"], t["L"]
        if lod == "":
            cross2(mb, p, a, L, L * 0.57, bb_cell(t), BB_SHOOT[1], t["spin"], droop=t["bend"], flip=i % 2 == 1)
        else:
            e1, _ = perp(a, dirh(t["spin"]) + UP * 0.013)
            piece(mb, p, a, e1, L * 1.08, L * 0.62, bb_cell(t), droop=t["bend"], rows=2, flip=i % 2 == 1)
    shrub_inside(mb, sk, lod, BB_MASS, n=16)
    return mb


# ----------------------------------------------------------------------------------------------
# Indian ricegrass
# ----------------------------------------------------------------------------------------------
def ricegrass_skel(seed, Rb, H, nblade, nculm):
    rng = np.random.default_rng(seed)
    m = Mound(rng, Rb, 0.03, nbump=4, lob=0.1, power=0.4, low=0.75)
    a0 = rng.uniform(0, 6.28)
    bl = []
    for i in range(nblade):  # the leaves: fine, rolled, standing and arching out a little
        q, th = 0.92 * math.sqrt((i + 0.5) / nblade), i * GA + rng.normal(0, 0.2)
        p0 = m.pt(q, th, lift=-0.004)
        out = dirh(math.atan2(p0[2], p0[0]) + rng.normal(0, 0.35)) if q > 0.12 else dirh(rng.uniform(0, 6.28))
        el0 = math.radians(max(2.0, 4 + 34 * q + rng.normal(0, 8)))
        el1 = el0 + math.radians(rng.uniform(12, 75))
        bl.append(dict(ctl=arch(rng, p0, out, el0, el1, H * rng.uniform(0.4, 0.75) * (1 - 0.15 * q)), out=out, w=rng.uniform(0.0024, 0.0038), cell=RG_BLADE[int(rng.random() < 0.3)], rows=4, roll=rng.normal(0, 0.5)))
    culms = []
    for i in range(nculm):  # the culms, past the leaves; a seed head at each one's end, as wide as it is long
        az = a0 + i * GA + rng.normal(0, 0.2)
        lean, out = math.radians(rng.uniform(3, 26)), dirh(az)
        a = UP * math.cos(lean) + out * math.sin(lean)
        b, h = out * Rb * rng.uniform(0.0, 0.6) + UP * 0.01, H * rng.uniform(0.6, 0.8)
        pts = [b + a * h * f + out * h * 0.1 * f * f for f in (0.0, 0.4, 0.75, 1.0)]
        culms.append(dict(pts=pts, d=unit(pts[3] - pts[2]), L=H * rng.uniform(0.3, 0.42), spin=rng.uniform(0, 6.28), var=int(rng.integers(2)), az=az))
    ends = np.array([cubic(b["ctl"], [0.7, 1.0])[0] for b in bl]).reshape(-1, 3)
    return dict(m=m, blades=bl, culms=culms, Rb=Rb, H=H, top=float(ends[:, 1].max()))


def ricegrass(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    if lod != "_far":
        N, qs = {"": (12, [0.0, 0.35, 0.65, 0.9, 1.0]), "_mid": (7, [0.0, 0.6, 1.0])}[lod]
        m.shell(mb, RG_THATCH if lod == "" else mid_of(RG_THATCH, 0.6), N, qs, tile=(0.14 * LOOSE[lod], 0.14 * LOOSE[lod]), rim=0.97)
    if lod == "":
        blades(mb, sk["blades"])
    else:  # the leaves in fans (a cut-out), each turned about its length so that no two are in one plane
        n = 40 if lod == "_mid" else 9
        rng = np.random.default_rng(78)
        for i in range(n):
            q, th = 0.9 * math.sqrt((i + 0.5) / n), i * GA
            out = dirh(th)
            el = math.radians(5 + 36 * q)
            d, nr = out * math.sin(el) + UP * math.cos(el), UP * math.sin(el) - out * math.cos(el)
            tw = rng.uniform(-0.9, 0.9)
            nr = nr * math.cos(tw) + np.cross(d, nr) * math.sin(tw)
            ln = sk["top"] * rng.uniform(0.9, 1.12) * (1.1 if lod == "_far" else 1.0)
            piece(mb, m.pt(q * 0.8, th, lift=-0.008), d, nr, ln, ln * (0.5 if lod == "_mid" else 0.66), RG_TUFT[i % 2], droop=0.12 + 0.2 * q, rows=3, flip=i % 3 == 1)
    nc = len(sk["culms"])
    for i, cu in enumerate(sk["culms"]):
        if lod == "_far" and i % every(nc, 6):
            continue
        pts, d, L = cu["pts"], cu["d"], cu["L"]
        base = pts[3] - d * L * 0.22
        if lod == "":
            gtube(mb, pts, [0.0014, 0.0012, 0.001, 0.0008], 3, RG_STEM, 0.0, 1.0)
            cross2(mb, base, d, L, L * 0.83, RG_PANICLE[cu["var"]], RG_PANICLE[1 - cu["var"]], cu["spin"], droop=0.05, rows=(2, 2))
            e1, e2 = perp(d, dirh(cu["spin"] + 0.8) + UP * 0.013)
            piece(mb, base + d * L * 0.1, unit(d + e1 * 0.3), unit(e2 - d * 0.1), L * 0.8, L * 0.66, RG_PANICLE[cu["var"]], droop=0.1, rows=2, flip=True)
        else:
            k = 1.0 if lod == "_mid" else 1.35
            strip(mb, pts[0], pts[3], 0.004 * k, dirh(cu["az"] + 1.57), mid_of(RG_STEM, 0.5, 0.6))
            e1, e2 = perp(d, dirh(cu["spin"]) + UP * 0.013)
            piece(mb, base, d, e1, L * k, L * 0.83 * k, RG_PANICLE[cu["var"]], droop=0.05, rows=2)
            if lod == "_mid" and i % 2 == 0:
                piece(mb, base, d, e2, L, L * 0.83, RG_PANICLE[1 - cu["var"]], droop=0.0, rows=2, flip=True)
    return mb


# ----------------------------------------------------------------------------------------------
# desert paintbrush
# ----------------------------------------------------------------------------------------------
def paintbrush_skel(seed, H, nstem, nleaf, nbract):
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems = []
    for i in range(nstem):  # the stems out of the root's crown, leaning out at the foot, then standing
        az = a0 + i * 2 * math.pi / nstem + rng.normal(0, 0.3)
        out, h = dirh(az), H * (rng.uniform(0.86, 1.0) if i < 2 else rng.uniform(0.58, 0.92))
        lean = rng.uniform(0.08, 0.5) if i else 0.05
        b = out * 0.012
        pts = [b, b + out * h * lean * 0.5 + UP * h * 0.3, b + out * h * lean * 0.8 + UP * h * 0.66, b + out * h * lean * 0.9 + UP * h]
        at = lambda f, pts=pts: cubic(pts, [f])[0][0]
        axis = unit(pts[3] - pts[2])
        z0 = rng.uniform(0, 6.28)
        leaves, bracts = [], []
        for k in range(nleaf):
            f, za = 0.1 + 0.56 * k / (nleaf - 1), z0 + k * GA
            el = math.radians(rng.uniform(25, 62))
            d = dirh(za) * math.cos(el) + UP * math.sin(el)
            leaves.append(dict(p=at(f), d=d, nr=unit(UP - d * np.dot(UP, d) + dirh(za) * -0.3), L=rng.uniform(0.03, 0.05) * (1 - 0.3 * f), bend=rng.uniform(-0.25, 0.05)))
        for k in range(nbract):  # the bracts up its top third, closer and more upright towards the top
            f, za = 0.68 + 0.32 * k / (nbract - 1), z0 + 2.0 + k * GA
            rad = perp(axis, dirh(za))[0]
            d = unit(axis * (0.55 + 1.3 * (f - 0.68) / 0.32) + rad * rng.uniform(0.55, 0.9))
            bracts.append(dict(p=at(min(f, 0.995)), d=d, nr=unit(axis - d * np.dot(axis, d)), L=rng.uniform(0.022, 0.033), var=int(k > nbract * 0.45 and rng.random() < 0.7)))
        stems.append(dict(pts=pts, leaves=leaves, bracts=bracts, az=az))
    return dict(stems=stems)


def paintbrush(sk, lod):
    mb = MeshBuilder()
    for i, st in enumerate(sk["stems"]):
        pts = st["pts"]
        if lod == "_far":  # the stem whole, on two sheets crossed along it
            d, L = unit(pts[3] - pts[0]), float(np.linalg.norm(pts[3] - pts[0])) * 1.1
            e1, e2 = perp(d, dirh(st["az"] + 1.57) + UP * 0.013)
            piece(mb, pts[0], d, e1, L, L * 0.3, PB_SPRAY, droop=-0.06, rows=3, flip=i % 2 == 1)
            if i % 2 == 0:
                piece(mb, pts[0], d, e2, L, L * 0.3, PB_SPRAY, droop=0.0, rows=2)
            continue
        if lod == "":
            p4, _ = cubic(pts, [0.0, 0.33, 0.67, 1.0])
            gtube(mb, p4, [0.0028, 0.0025, 0.0021, 0.0016], 4, PB_STEM, 0.0, 1.0)
        else:
            p3, _ = cubic(pts, [0.0, 0.5, 1.0])
            gtube(mb, p3, [0.0036, 0.003, 0.0022], 3, mid_of(PB_STEM, 0.5, 0.6), 0.0, 1.0)
        for k, lf in enumerate(st["leaves"]):
            if lod == "":
                leaf4(mb, lf["p"], lf["d"], lf["nr"], lf["L"], 0.0065, PB_LEAF, bend=lf["bend"], cup=0.3)
            elif k % 2 == 0:
                leaf1(mb, lf["p"], lf["d"], lf["nr"], lf["L"] * 1.15, 0.011, PB_LEAF)
        for k, br in enumerate(st["bracts"]):
            if lod == "_mid" and k % 2:
                continue
            s = 1.0 if lod == "" else 1.4
            piece(mb, br["p"], br["d"], br["nr"], br["L"] * s, br["L"] * 0.62 * s, PB_BRACT[br["var"]], droop=-0.12, rows=3 if lod == "" else 2, flip=k % 2 == 1)
    return mb


# ----------------------------------------------------------------------------------------------
# soil crust
# ----------------------------------------------------------------------------------------------
TAPER = 0.76  # from here out (of its radius) a crust comes down to nothing, and its colour goes over to the sand's


class Crust(Mound):
    """A crust: a thin mat with an uneven outline, 3 cm at most, all soft round lumps (the knobs on them are its
    skin's), coming down to nothing over the outer fifth of its radius and more."""

    def __init__(self, rng, R, H, nlump):
        Mound.__init__(self, rng, R, H, nbump=0, lob=0.2)
        self.soft, L = False, []
        for i in range(nlump):
            x, z = self.xz(0.97 * math.sqrt((i + 0.5) / nlump), i * GA + rng.normal(0, 0.3))
            L.append((x, z, rng.uniform(0.022, 0.036), rng.uniform(0.4, 1.0)))
        self.lumps = np.array(L)

    def q(self, x, z):
        c, s = math.cos(self.rot), math.sin(self.rot)
        u, w = (x * c + z * s) / self.ax, (-x * s + z * c) / self.az
        th = np.arctan2(w, u)
        return np.hypot(u, w) / (1 + sum(a * np.cos(k * th + p) for k, a, p in self.on))

    def height(self, x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        q = self.q(x, z)
        if self.soft:  # (the lower levels: the lumps are too small for their triangles, which would stand up as facets)
            lump = 0.55
        else:
            lx, lz, lr, la = self.lumps.T
            lump = (la * np.exp(-((x[..., None] - lx) ** 2 + (z[..., None] - lz) ** 2) / (2 * lr * lr))).max(-1)
        return self.H * (1 - smoothstep(TAPER, 0.97, q)) * (0.78 + 0.22 * np.clip(1 - q * q, 0, 1)) * (0.3 + 0.7 * lump)


def crust_skel(seed, R, H, nlump, lichen):
    rng = np.random.default_rng(seed)
    return dict(m=Crust(rng, R, H, nlump), lichen=lichen)


def crust(sk, lod):
    """Rings of points from its middle out, six more in each than in the last (so that its triangles are all of a
    size). Inside TAPER its skin is laid on from above, tiled; the rings from there out carry the edge's cell
    round it (mirrored tile by tile), the crust at the cell's bottom and the sand at its top."""
    mb = MeshBuilder()
    m, top, edge = sk["m"], CR_TOP[sk["lichen"]], CR_FRINGE[sk["lichen"]]
    # (rings; the first of the edge's; tiles of the edge round it; the skin's tile, m; how much of its cell)
    qs, i0, M, tile, part = {"": ([TAPER * i / 17 for i in range(18)] + [0.81, 0.86, 0.91, 0.955, 1.0], 17, 10, 0.3, 1.0),
                             "_mid": ([0.0, 0.14, 0.28, 0.42, 0.55, 0.68, TAPER, 0.9, 1.0], 6, 8, 0.6, 0.9),
                             "_far": ([0.0, 0.45, TAPER, 1.0], 2, 4, 2.6 * m.R, 0.8)}[lod]  # (the far level's skin in one piece: no triangle of it a facet)
    m.soft = lod != ""
    V, tris = [], []  # a point: where, its normal, how far out, its bearing
    rows = []
    for i, q in enumerate(qs):
        n = max(1, 6 * i)
        row = []
        for j in range(n):
            th = 2 * math.pi * (j + 0.5 * (i % 2)) / n
            p = m.pt(q, th)
            p[1] = 0.0 if i == len(qs) - 1 else p[1] + 0.003  # (its last knobs, cut out, a hair clear of the ground they would flicker in; the rim, where nothing is drawn, on it)
            row.append(len(V))
            V.append((p, m.normal(p, e=0.006 if lod == "" else 0.03), q, th))
        rows.append(row)
    for i in range(len(qs) - 1):
        a, b = rows[i], rows[i + 1]
        na, nb, ia, ib = len(a), len(b), 0, 0
        tha = lambda k: (k + 0.5 * (i % 2)) / na
        thb = lambda k: (k + 0.5 * ((i + 1) % 2)) / nb
        if i == 0:
            tris += [(i + 1, (a[0], b[j], b[(j + 1) % nb])) for j in range(nb)]
            continue
        while ia < na or ib < nb:  # (round both rings together, stepping on whichever is behind)
            if ib < nb and (ia >= na or thb(ib) + thb(ib + 1) <= tha(ia) + tha(ia + 1)):
                tris.append((i + 1, (a[ia % na], b[ib % nb], b[(ib + 1) % nb])))
                ib += 1
            else:
                tris.append((i, (a[ia % na], b[ib % nb], a[(ia + 1) % na])))
                ia += 1
    tmp = MeshBuilder()
    cr, sr = (math.cos(m.rot + 0.5), math.sin(m.rot + 0.5)) if lod != "_far" else (1.0, 0.0)  # (the skin's mirror lines not along the patch's own)
    for lowest, t in tris:
        P, Nn = [V[k][0] for k in t], [V[k][1] for k in t]
        if np.cross(P[1] - P[0], P[2] - P[0])[1] < 0:
            t, P, Nn = t[::-1], P[::-1], Nn[::-1]
        if min(V[k][2] for k in t) < qs[i0] - 1e-9:
            tmp.tri([tmp.vert(x) for x in P], [((x[0] * cr - x[2] * sr) / tile + 6.5, (x[0] * sr + x[2] * cr) / tile + 4.5) for x in P], Nn)
            continue
        th0 = V[t[0]][3]
        u = np.array([(th0 + (V[k][3] - th0 + math.pi) % (2 * math.pi) - math.pi) / (2 * math.pi) * M for k in t])
        k = math.floor(u.mean())
        u = np.clip(u - k, 0.0, 1.0)
        u = 1.0 - u if k % 2 else u
        mb.tri([mb.vert(x) for x in P], [cuv(edge, uu, (V[kk][2] - qs[i0]) / (1 - qs[i0])) for uu, kk in zip(u, t)], Nn)
    tiled(mb, tmp, top if part == 1.0 else mid_of(top, part))
    return mb


# ----------------------------------------------------------------------------------------------
# sandstone slabs
# ----------------------------------------------------------------------------------------------
def slab_new(rng, size, thick, kind, pos, sink=None):
    """A flake of sandstone `size` long and `thick` thick: a ball cut flat above and below (it split along its
    bedding), broken round its edge (each break a flat face, a little off upright), a corner or two knocked off;
    where a layer has come away from its top, a step."""
    top, bot = rng.uniform(0.3, 0.42), rng.uniform(0.3, 0.42)
    planes = [(UP, top), (-UP, bot)]
    a0, nc = rng.uniform(0, 6.28), int(rng.integers(5, 8))
    for k in range(nc):
        planes.append((unit(dirh(a0 + k * 2 * math.pi / nc + rng.normal(0, 0.35)) + UP * rng.normal(0, 0.22)), rng.uniform(0.5, 0.8)))
    for k in range(int(rng.integers(1, 4))):
        planes.append((unit(dirh(rng.uniform(0, 6.28)) + UP * rng.uniform(0.5, 1.1)), rng.uniform(0.62, 0.74)))
    steps = [(rng.uniform(0, 6.28), rng.uniform(-0.25, 0.35), rng.uniform(0.2, 0.42) * top, rng.uniform(0, 6.28)) for _ in range(int(size > 0.3) + int(rng.random() < 0.5))]
    sc = np.array([size * 0.5 / 0.85, thick / (top + bot), size * 0.5 / 0.85 * rng.uniform(0.62, 0.9)])
    sink = rng.uniform(0.006, 0.02) if sink is None else sink
    return dict(planes=planes, steps=steps, top=top, bot=bot, sc=sc, yaw=rng.uniform(0, 6.28), kax=dirh(rng.uniform(0, 6.28)), phi=rng.normal(0, 0.035), a0=a0,
                pos=np.array([pos[0], bot * sc[1] - sink, pos[2]]), kind=kind, size=size, thick=thick, uvo=rng.uniform(0, 4, 2))


def slab_xf(st, V):
    V = np.asarray(V, float) * st["sc"]
    c, s = math.cos(st["yaw"]), math.sin(st["yaw"])
    V = V @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
    k, ph = st["kax"], st["phi"]
    return V * math.cos(ph) + np.cross(k, V) * math.sin(ph) + np.outer(V @ k, k) * (1 - math.cos(ph)) + st["pos"]


def slab_mesh(st, level):
    V, T = octa(level)
    for n, d in st["planes"]:
        V = V - np.outer(np.maximum(V @ n - d, 0), n)
    for az, c0, drop, ph in st["steps"]:
        e = dirh(az)
        on = (V[:, 1] > st["top"] - 1e-6) & (V @ e + 0.08 * np.sin(6 * (V @ np.cross(e, UP)) + ph) > c0)
        V[on, 1] -= drop
    return slab_xf(st, V), T


def slab_prism(st, n):
    """The same flake far off: its outline in `n` sides, its top flat; or (n = 0) a low four-sided point."""
    top, bot = st["top"], st["bot"]
    rg = []
    for j in range(max(n, 4)):
        e = dirh(st["a0"] + 2 * math.pi * j / max(n, 4))
        rg.append(e * min([0.97 * math.sqrt(1 - top * top)] + [d / float(pn @ e) for pn, d in st["planes"][2:] if pn[1] < 0.6 and float(pn @ e) > 0.15]))
    if n == 0:
        return slab_xf(st, [UP * top] + [p - UP * bot for p in rg]), [(0, 1 + j, 1 + (j + 1) % 4) for j in range(4)]
    V = [UP * top] + [p + UP * top for p in rg] + [p * 1.04 - UP * bot for p in rg]
    T = [(0, 1 + j, 1 + (j + 1) % n) for j in range(n)]
    for j in range(n):
        T += [(1 + j, 1 + n + j, 1 + n + (j + 1) % n), (1 + j, 1 + n + (j + 1) % n, 1 + (j + 1) % n)]
    return slab_xf(st, V), T


def slab_faces(mb, V, T, st, lod, crease=0.9):
    """A flake's triangles: what is under the ground cut off flat and left out; normals smooth over each face and
    breaking at an edge; its bedding faces skinned from above, its broken edges with the layers, level with it."""
    V = V.copy()
    V[:, 1] = np.maximum(V[:, 1], 0.0)
    ctr = V.mean(0)
    k, ph = st["kax"], st["phi"]
    upv = UP * math.cos(ph) + np.cross(k, UP) * math.sin(ph)
    faces = []
    for t in T:
        p = V[list(t)]
        g = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(g) < 1e-10 or p[:, 1].max() < 1e-6:
            continue
        if np.dot(g, p.mean(0) - ctr) < 0:
            t, g = (t[0], t[2], t[1]), -g
        faces.append((t, g))
    at = {}
    for i, (t, g) in enumerate(faces):
        for v in t:
            at.setdefault(v, []).append(i)
    sm = {"": 1.0, "_mid": 0.5, "_far": 0.3}[lod]
    tops, sides = MeshBuilder(), MeshBuilder()
    for t, g in faces:
        fn = unit(g)
        nrm = [unit(sum(faces[i][1] for i in at[v] if np.dot(unit(faces[i][1]), fn) > crease)) for v in t]
        if abs(float(np.dot(fn, upv))) > 0.55:
            uv = [((V[v][0] - ctr[0]) / 0.5 + st["uvo"][0] + 8, (V[v][2] - ctr[2]) / 0.5 + st["uvo"][1] + 8) for v in t]
            tops.tri([tops.vert(V[v]) for v in t], uv, nrm)
        else:
            tg = unit(np.cross(upv, fn))
            uv = [(float(np.dot(V[v] - ctr, tg)) / 0.55 + st["uvo"][0] + 8.5, float(np.clip(0.1 + (float(np.dot(V[v] - st["pos"], upv)) + st["bot"] * st["sc"][1]) / 0.2, 0.02, 0.98)) + 8) for v in t]
            sides.tri([sides.vert(V[v]) for v in t], uv, nrm)
    tiled(mb, tops, SL_TOP[st["kind"]] if lod == "" else mid_of(SL_TOP[st["kind"]], sm), fit=lod != "")
    tiled(mb, sides, SL_SIDE[st["kind"]] if lod == "" else mid_of(SL_SIDE[st["kind"]], sm), fit=lod != "")


def slab_skel(seed, sizes, ratio, R, kind, lean=None, other=0.2):
    rng = np.random.default_rng(seed)
    sts = []
    for i, s in enumerate(sizes):
        kd = kind if rng.random() > other else 1 - kind
        thick = float(np.clip(s * rng.uniform(*ratio), 0.045, 0.15))
        if i == lean:  # one lies with its edge up on the biggest
            big = sts[0]
            e = dirh(rng.uniform(0, 6.28))
            st = slab_new(rng, s, thick, kd, big["pos"] - e * (0.36 * big["size"] + 0.2 * s), sink=0.004)
            st["kax"], st["phi"] = np.cross(e, UP), math.asin(min(0.5, big["thick"] * 0.95 / (0.8 * s)))
            st["pos"][1] = thick * 0.5 + math.sin(st["phi"]) * 0.4 * s - 0.004
            sts.append(st)
            continue
        for tries in range(400):
            p = dirh(rng.uniform(0, 6.28)) * (R - 0.35 * s) * rng.random() ** 0.6 if sts else np.array([rng.normal(0, 0.03), 0.0, rng.normal(0, 0.03)])
            dist = [float(np.linalg.norm((p - o["pos"]) * [1, 0, 1])) / (s + o["size"]) for o in sts]
            if not sts or (min(dist) > 0.43 and (min(dist) < 0.62 or tries > 300)):
                sts.append(slab_new(rng, s, thick, kd, p))
                break
    return dict(stones=sts)


def slabs(sk, lod):
    mb = MeshBuilder()
    for i, st in enumerate(sk["stones"]):
        s = st["size"]
        if lod == "_far":
            V, T = slab_prism(st, 6 if s > 0.45 else 5 if s > 0.3 else 4 if s > 0.2 else 0)
        else:
            level = (3 if s > 0.3 else 2 if s > 0.12 else 1) if lod == "" else (2 if s > 0.25 else 1 if s > 0.12 else 0)
            V, T = slab_mesh(st, level)
        slab_faces(mb, V, T, st, lod)
    return mb


# ----------------------------------------------------------------------------------------------
# a dead juniper limb
# ----------------------------------------------------------------------------------------------
def snag_skel(seed, L, nbranch, nshred):
    rng = np.random.default_rng(seed)
    n = 17
    wob = fcoef(rng, (1, 2, 3), 0.06 * L)
    radii = [0.066 * (1 - 0.74 * i / (n - 1)) + 0.012 + 0.03 * math.exp(-(i / (n - 1)) / 0.07) for i in range(n)]
    pts = []
    for i in range(n):  # it lies on its butt and on its far third, its middle arched clear, its end lifting
        f = i / (n - 1)
        pts.append(np.array([L * (f - 0.5), radii[i] * 0.8 + 0.1 * math.sin(math.pi * min(f / 0.72, 1.0)) ** 2 + 1.5 * max(0.0, f - 0.72) ** 2, fsum(wob, math.pi * f)]))

    def at(t):
        i = min(int(t * (n - 1)), n - 2)
        f = t * (n - 1) - i
        return pts[i] * (1 - f) + pts[i + 1] * f, unit(pts[i + 1] - pts[i]), radii[i] * (1 - f) + radii[i + 1] * f

    branches = []
    for k in range(nbranch):  # its branches: broken to points, the short ones snapped stubs; some stand, most lie
        t = 0.2 + 0.7 * (k + rng.uniform(-0.3, 0.3)) / (nbranch - 1)
        b0, fwd, r0 = at(t)
        sw = np.array([-fwd[2], 0.0, fwd[0]])
        up, s, stub = k % 3 == 1, 1 if k % 2 else -1, rng.random() < 0.25
        ln = L * rng.uniform(0.2, 0.38) * (1.1 - 0.5 * t) * (0.3 if stub else 1.0)
        hd = unit(fwd * rng.uniform(0.2, 0.8) + sw * s + UP * (rng.uniform(0.6, 1.3) if up else rng.uniform(0.0, 0.25)))
        bend = unit(np.cross(hd, UP)) * rng.normal(0, 1.0) + UP * rng.normal(0, 0.4) * up
        rb = r0 * rng.uniform(0.34, 0.48)
        bpts, brad = [], []
        for j in range(5):
            g = j / 4
            rj = rb * (1 - 0.82 * g) + 0.002
            p = b0 + hd * ln * g + bend * math.sin(math.pi * g) * ln * 0.14
            if not up:
                p[1] = max(rj + 0.001, b0[1] * (1 - 1.8 * g) + ln * 0.1 * math.sin(math.pi * g))
            bpts.append(p)
            brad.append(rj)
        twigs = []
        for q in range(0 if stub else 2):
            g = rng.uniform(0.3, 0.8)
            j = min(int(g * 4), 3)
            base = bpts[j] + (bpts[j + 1] - bpts[j]) * (g * 4 - j)
            dn = unit(hd * 0.5 + np.cross(UP, hd) * (1 if q % 2 else -1) * 0.9 + UP * rng.uniform(0.0, 0.5))
            tl = rng.uniform(0.08, 0.17)
            end = base + dn * tl
            end[1] = max(end[1], 0.004)
            twigs.append(dict(pts=[base, base + dn * tl * 0.5 + rng.normal(0, 0.008, 3), end], r=brad[j] * 0.5))
        branches.append(dict(pts=bpts, radii=brad, twigs=twigs, up=up))
    shreds = []
    for k in range(nshred):  # shreds of bark hanging off its sides and lying under it
        t, a = rng.uniform(0.04, 0.85), rng.choice([-1, 1]) * rng.uniform(0.5, 2.2)
        c, fwd, r = at(t)
        e1, e2 = perp(fwd, UP)
        rad = e1 * math.cos(a) + e2 * math.sin(a)
        d = unit(fwd * rng.uniform(-0.7, 0.7) + rad * 0.5 - UP * 0.7)
        shreds.append(dict(p=c + rad * r * 0.85, d=d, nr=perp(d, rad)[0], L=rng.uniform(0.08, 0.17), var=int(rng.integers(2))))
    return dict(pts=pts, radii=radii, branches=branches, shreds=shreds, tw=rng.uniform(2.0, 3.4) * rng.choice([-1, 1]),
                flutes=[(3, 0.15, rng.uniform(0, 6.28)), (5, 0.07, rng.uniform(0, 6.28)), (2, 0.1, rng.uniform(0, 6.28))])


def trunk(mb, sk, idx, sides, cell, lap):
    """The limb's trunk: fluted, the flutes winding round it along its length; drawn to a point at its end. The
    wood is laid on once to every `lap` rings (it tiles along it)."""
    pts, radii, n = sk["pts"], sk["radii"], len(sk["pts"])
    P, R = [], []
    for k, i in enumerate(idx):
        t = unit(pts[idx[min(k + 1, len(idx) - 1)]] - pts[idx[max(k - 1, 0)]])
        e1, e2 = perp(t, UP)
        f = i / (n - 1)
        row, rad = [], []
        for j in range(sides):
            a = 2 * math.pi * j / sides
            e = e1 * math.cos(a) + e2 * math.sin(a)
            rr = 0.0 if i == n - 1 else radii[i] * (1 + sum(am * math.cos(m * (a - sk["tw"] * f) + ph) for m, am, ph in sk["flutes"]))
            row.append(pts[i] + e * rr)
            rad.append(e if i < n - 1 else t)
        P.append(row)
        R.append(rad)
    P, R = np.array(P), np.array(R)
    nr = len(idx)
    N = np.zeros_like(P)
    for k in range(nr):  # (its normals from the whole of it, so that no seam shows where the wood begins again)
        for j in range(sides):
            g = np.cross(P[k, (j + 1) % sides] - P[k, j - 1], P[min(k + 1, nr - 1), j] - P[max(k - 1, 0), j])
            g = g if np.dot(g, R[k, j]) > 0 else -g
            N[k, j] = unit(g) if np.linalg.norm(g) > 1e-12 and k < nr - 1 else R[k, j]
    for a in range(0, nr - 1, lap):
        ch = list(range(a, min(a + lap, nr - 1) + 1))
        surf(mb, P[ch], [[cuv(cell, j / sides, (k - a) / lap) for j in range(sides + 1)] for k in ch], wrap=True, N=N[ch])


def snag(sk, lod):
    mb = MeshBuilder()
    pts, radii = sk["pts"], sk["radii"]
    n = len(pts)
    if lod == "":
        trunk(mb, sk, list(range(n)), 12, SN_WOOD, 8)
        disc(mb, pts[0], unit(pts[0] - pts[1]), radii[0] * 1.08, SN_END, 12, dome=0.012, hint=UP)  # where it broke off
    elif lod == "_mid":
        trunk(mb, sk, list(range(0, n, 2)), 6, mid_of(SN_WOOD, 0.6), 4)
        disc(mb, pts[0], unit(pts[0] - pts[1]), radii[0] * 1.08, mid_of(SN_END, 0.7), 6, dome=0.012, hint=UP)
    else:
        trunk(mb, sk, list(range(0, n, 4)), 4, mid_of(SN_WOOD, 0.3), 4)
    wood = SN_WOOD if lod == "" else mid_of(SN_WOOD, 0.5 if lod == "_mid" else 0.3)
    for br in sk["branches"]:
        if lod == "":
            gtube(mb, br["pts"], br["radii"], 6, wood, 0.0, 0.6, close=True)
        elif lod == "_mid":
            gtube(mb, br["pts"][::2], [r * 1.1 for r in br["radii"][::2]], 4, wood, 0.0, 1.0, close=True)
        else:
            gtube(mb, br["pts"][::4], [br["radii"][0] * 1.2, 0.0], 3, wood, 0.0, 1.0, close=True)
        for tw in br["twigs"]:
            if lod == "":
                gtube(mb, tw["pts"], [tw["r"], tw["r"] * 0.7, 0.0], 4, wood, 0.2, 0.5, close=True)
            elif lod == "_mid":
                gtube(mb, [tw["pts"][0], tw["pts"][2]], [tw["r"] * 1.2, 0.0], 3, wood, 0.0, 1.0, close=True)
    for i, sh in enumerate(sk["shreds"]):
        if lod == "_far" or (lod == "_mid" and i % 2):
            continue
        piece(mb, sh["p"], sh["d"], sh["nr"], sh["L"], sh["L"] * 0.5, SN_SHRED[sh["var"]], droop=0.25, rows=3 if lod == "" else 2, flip=i % 2 == 1)
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "pricklypeargeo_0": (pricklypear_skel, pricklypear, 5101, dict(nbase=7, npad=17, nflower=5, purple=0.08, spread=0.13)),
    "pricklypeargeo_1": (pricklypear_skel, pricklypear, 5112, dict(nbase=5, npad=12, nflower=0, purple=0.6, spread=0.1, size=(0.085, 0.115))),
    "claretcupgeo_0": (claretcup_skel, claretcup, 5201, dict(R=0.13, nstem=12, nflower=8)),
    "globemallowgeo_0": (globemallow_skel, globemallow, 5301, dict(H=0.44, nstem=10, nleaf=9, nflower=8, nbasal=12)),
    "mormonteageo_0": (mormontea_skel, mormontea, 5401, dict(R=0.4, H=0.82, nmain=6, nstem=190, nspray=40)),
    "blackbrushgeo_0": (shrub_skel, blackbrush, 5501, dict(R=0.36, H=0.6, nmain=7, nshoot=140, flower=0.0, nfl=0, dead=0.3, L=(0.14, 0.21), erect=0.6)),
    "ricegrassgeo_0": (ricegrass_skel, ricegrass, 5601, dict(Rb=0.07, H=0.46, nblade=170, nculm=16)),
    "paintbrushgeo_0": (paintbrush_skel, paintbrush, 5701, dict(H=0.3, nstem=7, nleaf=13, nbract=18)),
    "crustgeo_0": (crust_skel, crust, 5801, dict(R=0.5, H=0.034, nlump=130, lichen=0)),
    "crustgeo_1": (crust_skel, crust, 5812, dict(R=0.48, H=0.03, nlump=120, lichen=1)),
    "slabgeo_0": (slab_skel, slabs, 5901, dict(sizes=[0.74, 0.52, 0.42, 0.17, 0.13, 0.1], ratio=(0.15, 0.22), R=0.5, kind=0, lean=2)),
    "slabgeo_1": (slab_skel, slabs, 5912, dict(sizes=[0.33, 0.28, 0.25, 0.21, 0.18, 0.15, 0.13, 0.11, 0.1, 0.08], ratio=(0.24, 0.42), R=0.36, kind=1, lean=3, other=0.35)),
    "snaggeo_0": (snag_skel, snag, 6001, dict(L=1.3, nbranch=6, nshred=14)),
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
    if name.startswith(INSIDE) and lod == "_far":  # (the same origin; inside the box, drawn in about the origin if a lobe reaches out of it, never stretched to it)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = min(1.0, float(np.nanmin(np.concatenate([np.where(lo < flo, flo / lo, 1.0), np.where(hi > fhi, fhi / hi, 1.0)]))))
        if k < 1.0:
            mb.verts = [tuple(float(c) * k for c in v) for v in mb.verts]
            mb = finish_plant(mb)
            lo, hi = _box(mb)
        assert lo[1] == 0.0 and (lo >= flo - 1e-6).all() and (hi <= fhi + 1e-6).all() and ((hi - lo) > 0.6 * (fhi - flo)).all(), (name + lod, "is not inside the full model's box", lo, hi, flo, fhi)
        return mb
    k = (fhi - flo) / np.maximum(hi - lo, 1e-9)
    assert 0.5 < k.min() and k.max() < 2.0, (name + lod, "does not fill the full model's box", k)
    mb.verts = [tuple(float(c) for c in (np.array(v) - lo) * k + flo) for v in mb.verts]
    return finish_plant(mb)


ATLASES = {ATLAS: build_canyongeo_textures}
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
    # ground touching it all across its footprint.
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
            inside = name.startswith(INSIDE) and lod == "_far"  # (on the ground, in the box, and most of its size)
            if inside and box[lod][1] == 0.0 and (box[lod][:3] >= box[""][:3] - 2e-3).all() and (box[lod][3:] <= box[""][3:] + 2e-3).all() and ((box[lod][3:] - box[lod][:3]) > 0.6 * (box[""][3:] - box[""][:3])).all():
                pass
            elif np.abs(box[lod] - box[""]).max() > 2e-3:
                ok = False
                print("   FAIL: %s%s is not in the full model's box: %s vs %s" % (name, lod, box[lod].round(3).tolist(), box[""].round(3).tolist()))
            if name.startswith(FLAT):  # in each third by third of its footprint that it reaches, something within 15 mm of y = 0
                pos = bu.accessor(j, b, pr["attributes"]["POSITION"]).astype(np.float64)  # (but under the middle of a mound, a patch)
                f = np.clip(((pos[:, [0, 2]] - box[""][[0, 2]]) / (box[""][[3, 5]] - box[""][[0, 2]]) * 3).astype(int), 0, 2)
                low = [pos[(f[:, 0] == a) & (f[:, 1] == c), 1].min() for a in range(3) for c in range(3)
                       if ((f[:, 0] == a) & (f[:, 1] == c)).sum() >= 3 and not (name.startswith(MOUND) and a == 1 and c == 1)]
                if box[lod][1] != 0.0 or max(low) > 0.015:
                    ok = False
                    print("   FAIL: %s%s does not lie on the ground: lowest points by ninth %s" % (name, lod, np.round(low, 3).tolist()))
        s = box[""][3:] - box[""][:3]
        print("%-18s %.2f x %.2f x %.2f m (x, y, z), all three levels%s" % (name, *s, " (the far one inside it: %.2f x %.2f x %.2f m)" % tuple(box["_far"][3:] - box["_far"][:3]) if name.startswith(INSIDE) else ""))
    # What they are for: the pads blue-green (and the wrinkled one flushed purple), the prickly pear's flower pale
    # yellow, the claret cup's scarlet, the globemallow's orange; Mormon tea yellow-green; blackbrush ash-grey;
    # ricegrass straw; the paintbrush's bracts red; the crust a mid dark brown (and its lichens paler on it); the slabs red and
    # buff; the limb silver-grey.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    cm = lambda r: wg.cell_mean(r, alb, mask)
    p0, p1, pp, cr, cp, gp, gl = cm(PP_PAD[0]), cm(PP_PAD[1]), cm(PP_PETAL), cm(CC_RIB), cm(CC_PETAL), cm(GM_PETAL), cells_mean(GM_LEAF, alb, mask)
    ep, bt, rb, pb, c0, c1 = cm(EP_STEM), cm(BB_TWIG), cm(RG_BLADE[0]), cells_mean(PB_BRACT, alb, mask), cm(CR_TOP[0]), cm(CR_TOP[1])
    s0, s1, sw = cm(SL_TOP[0]), cm(SL_TOP[1]), cm(SN_WOOD)
    dark = max(float((alb[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4].sum(-1) < 110).mean()) for r in CR_TOP)  # (a mid dark brown, never near-black: but its moss and Collema)
    for what, m, good in (("prickly pear pad", p0, p0[1] > p0[0] * 1.15 and p0[2] > p0[0] * 0.9 and p0[1] > 125), ("its pad in drought", p1, p1[0] > p0[0] and p1[1] < p0[1]),
                          ("prickly pear petal", pp, pp[0] > 215 and pp[1] > 205 and pp[2] < 170), ("claret cup rib", cr, cr[1] > cr[0] and cr[1] > cr[2]),
                          ("claret cup petal", cp, cp[0] > 195 and cp[1] < 95 and cp[2] < 75), ("globemallow petal", gp, gp[0] > 215 and 95 < gp[1] < 160 and gp[2] < 110),
                          ("globemallow leaf", gl, gl[1] > gl[0] and gl[1] > gl[2] and gl[2] > 0.72 * gl[1]), ("Mormon tea stem", ep, ep[1] > ep[0] and ep[1] > ep[2] * 1.6 and ep[0] > 130),
                          ("blackbrush twig", bt, bt.sum() < 400 and bt.max() - bt.min() < 30), ("ricegrass leaf", rb, rb[0] > 175 and rb[0] > rb[1] > rb[2]),
                          ("paintbrush bract", pb, pb[0] > 175 and pb[1] < 110 and pb[2] < 90), ("soil crust", c0, 200 < c0.sum() < 290 and c0[0] > c0[1] > c0[2] and dark < 0.02),
                          ("lichened crust", c1, c0.sum() < c1.sum() < c0.sum() + 60), ("red slab", s0, s0[0] > s0[1] * 1.35 and s0[1] > s0[2] and 110 < s0[0] < 205),
                          ("buff slab", s1, s1[0] > 165 and s1[0] > s1[1] > s1[2] and s1[1] > s0[1] + 20), ("limb's wood", sw, abs(sw[0] - sw[2]) < 32 and 115 < sw.mean() < 190)):
        print("%-18s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"pricklypeargeo": (-58, 20), "claretcupgeo": (-58, 22), "globemallowgeo": (-58, 14), "mormonteageo": (-58, 12), "blackbrushgeo": (-58, 14), "ricegrassgeo": (-58, 12),
        "paintbrushgeo": (-58, 14), "crustgeo": (-58, 30), "slabgeo": (-58, 26), "snaggeo": (-70, 22)}
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("pricklypeargeo_0", "pricklypeargeo_1"), 18, 0.08), (("claretcupgeo_0", "paintbrushgeo_0"), 16, 0.26), (("globemallowgeo_0", "ricegrassgeo_0"), 12, 0.3),
    (("mormonteageo_0", "blackbrushgeo_0"), 12, 0.2), (("crustgeo_0", "crustgeo_1"), 28, 0.12), (("slabgeo_0", "slabgeo_1"), 24, 0.12), (("snaggeo_0",), 22, 0.15),
]


def canyon(sc):
    """Red sand under them."""
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.479, 0.195, 0.069, 1)  # (SAND)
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
        path = "/tmp/canyongeo_row_%s.png" % kinds[0]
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
        build_canyongeo_textures()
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
        bu.PLANTS, wg.woodland = PLANTS, canyon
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
