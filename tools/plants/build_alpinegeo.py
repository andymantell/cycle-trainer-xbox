# build_alpinegeo.py - the Alpine stage's ground-level detail as real geometry, for where the rider is close enough
# (1 to 10 m, at a cyclist's eye height) to see a picture on a card for what it is. After photographs of each
# (alpenrose in flower, bilberry in leaf and in berry, mountain avens on limestone, houseleek rosettes in a crack,
# dwarf juniper's needles and berries, map lichen on granite, a moss campion cushion, spruce cones and bark):
#   alpenrosegeo_0/1  alpenrose (Rhododendron ferrugineum): a domed shrub, 0.5 - 0.9 m. Woody stems forking up from the
#                     foot; at every shoot's end a rosette of leathery leaves, glossy dark above, rust-brown beneath
#                     (some are turned over); trusses of pink-red funnel flowers, five-lobed, on the outer shoots.
#   bilberrygeo_0/1   bilberry (Vaccinium myrtillus): a patch of thin green angular stems, zigzag, twiggy; small oval
#                     toothed leaves set alternately along every twig; a few dark blue bloomed berries under them.
#   campiongeo_0      moss campion (Silene acaulis): a dense lumpy cushion of tiny leaves, tight to the ground; pink
#                     five-petalled flowers sitting on it, thickest on its top and sunny side.
#   dryasgeo_0        mountain avens (Dryas octopetala): a low mat creeping over the ground, small dark scalloped
#                     leaves; white eight-petalled flowers with yellow middles on short stalks.
#   houseleekgeo_0    houseleek (Sempervivum): rosettes of different sizes, every fleshy pointed red-tipped leaf modelled,
#                     the young ones on their runners, in a crack between two stones, on grit.
#   junipergeo_0      dwarf juniper (Juniperus communis nana): a prostrate mat, 1.2 m across; branches along the ground,
#                     the prickly sprays standing off them (a spray's needles are a cut-out, on crossed bent
#                     surfaces); blue-black berries.
#   conegeo_0/1       under the spruces: fallen Norway spruce cones (long, scaled), twigs, on a bed of brown needles
#                     that thins out into the ground.
#   limbgeo_0         a dead spruce limb lying on the ground: grey bark, its side branches, the last rusty needles.
#   screegeo_0/1      scree: angular chips of limestone and gneiss, 5 - 25 cm, solid, lying on the ground.
#   cobblegeo_0/1     a granite cobble, part buried: mostly bare speckled stone; on its upper faces small rosettes of
#                     map lichen (dull yellow-green, a thin black line round each) and thin pale grey-green crusts;
#                     damp and soiled where it meets the ground.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump
# (the alpenrose's far level, an airy shrub's outline drawn solid, sits inside the box: see INSIDE):
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "alpinegeo". Skins the geometry is wrapped in (leaves, petals, stems, cone scales, bark, stone, the
# cushions' and mats' own surface: opaque, the shape is the mesh's), and cut-out cells where the detail is finer
# than triangles can afford: a bilberry and an avens leaf's teeth, a juniper spray's needles, a dead twig's
# needles, the fringes that a mat, a cushion and a bed of needles thin out into; and, for the lower levels, a
# whole flower and a whole rosette looked down on.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_alpinegeo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_alpinegeo.py textures     # only the atlas
#     python3 -I tools/plants/build_alpinegeo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_alpinegeo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_alpinegeo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_alpinegeo.py lineup       # only the line-up
#     python3 -I tools/plants/build_alpinegeo.py models previews screegeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{alpenrosegeo_0/1,bilberrygeo_0/1,campiongeo_0,dryasgeo_0,houseleekgeo_0,junipergeo_0,
#                         conegeo_0/1,limbgeo_0,screegeo_0/1,cobblegeo_0/1}{,_mid,_far}.glb
#     game/assets/plants/textures/alpinegeo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, alpinegeo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_woodfloor2.py and build_woodgeo.py (whose surfaces, tubes and cells these are made with): Y
# up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material
# "plant:alpinegeo", no images embedded, baseColorFactor = mean linear colour of the atlas's opaque texels,
# DirectX normal maps, UVs inside [0,1] and kept inside their cells (the lower levels' skins to a smaller middle).
# Smooth normals (a stone's are smooth over each of its faces and break at its edges: it is angular). What lies on
# the ground (cones, limb, scree, cobbles, the avens' mat, the campion's cushion) touches y = 0 all across its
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
from build_plants import Canvas, MeshBuilder, fbm, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import PAD, _d, blit, cell_canvas, cubic, cuv, dirh, disc, fill, gauss, gtube, mid_of, perp, piece, ramp, ring, spindle, strip, surf  # noqa: E402
from build_woodfloor2 import fcoef, fsum, mx, over, px, streaks, tri  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "alpinegeo"
LINEUP_COPY = "/mnt/project-files/alpinegeo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LODS = ("", "_mid", "_far")
NEAR = {"alpenrosegeo": (1000, 3000), "bilberrygeo": (1000, 3000), "campiongeo": (1000, 3000), "dryasgeo": (1000, 3000), "houseleekgeo": (1000, 3000),
        "junipergeo": (1000, 3000), "conegeo": (600, 2000), "limbgeo": (1000, 3000), "screegeo": (300, 1500), "cobblegeo": (300, 1500)}
FLAT = ("conegeo", "screegeo", "limbgeo", "cobblegeo", "dryasgeo", "campiongeo")  # (these lie on the ground: their lowest points are at y = 0 all across them)
INSIDE = ("alpenrosegeo",)  # (their far level is smaller than the full model's box, as an airy shrub's solid outline is: inside it, not filling it)
MOUND = ("cobblegeo", "dryasgeo", "campiongeo")  # (... but under their middle, where they are a mound)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Skins (opaque; a cell's bottom is the part's base). Alpenrose: a leaf from above (its midrib up the middle), from
# beneath (rust), the corolla (tube below, lobes above), the stem (old wood below, the year's shoot above).
AR_LEAF = (0, 0, 64, 160)
AR_UNDER = (64, 0, 128, 160)
AR_PETAL = (128, 0, 192, 128)
AR_STEM = (192, 0, 224, 160)
# Bilberry: the angular green stem; two leaves, cut out (oval, saw-toothed); a berry (U round it, its crown on top).
BB_STEM = (224, 0, 256, 160)
BB_LEAF = [(256, 0, 304, 96), (304, 0, 352, 96)]
BB_BERRY = (256, 96, 304, 144)
JN_BERRY = (304, 96, 352, 144)
# Mountain avens: a leaf, cut out (scalloped); the flower's middle looked into; a petal; its stalk. Moss campion: a petal.
DR_LEAF = (352, 0, 400, 96)
DR_CENTRE = (352, 96, 400, 144)
DR_PETAL = (400, 0, 448, 80)
CA_PETAL = (400, 80, 448, 144)
DR_STALK = (992, 64, 1024, 160)
# Houseleek: a leaf (green, red-tipped), an outer one (flushed).
HL_LEAF = [(448, 0, 512, 160), (512, 0, 576, 160)]
# Spruce: a cone's scales (U round it, V from its stalk to its tip), brown and weathered; a twig's bark; juniper's bark.
CONE = [(576, 0, 704, 160), (704, 0, 832, 160)]
TWIG = (832, 0, 864, 160)
JN_STEM = (864, 0, 896, 160)
# For the mid and far levels, cut out: a campion flower, an avens flower and a houseleek rosette looked down on.
CA_FLOWER = (896, 0, 960, 64)
DR_FLOWER = (960, 0, 1024, 64)
HL_ROSETTE = (896, 64, 992, 160)
# A cobble's granite with its lichens, unrolled from its top (the middle) down to the ground (the rim).
GRANITE = [(0, 160, 256, 416), (256, 160, 512, 416)]
# The spruces' fallen needles (opaque, mirrored: tiles); what a shrub is inside its outer leaves (cut out: ragged).
NEEDLES = (512, 160, 704, 352)
AR_MASS = (704, 160, 896, 352)
# Fringes, cut out (solid at the bottom, thinning to nothing at the top): a campion cushion's, an avens mat's, the needles'.
CA_FRINGE = (512, 352, 704, 416)
DR_FRINGE = (704, 352, 896, 416)
NEEDLE_FRINGE = [(832, 608, 928, 800), (928, 608, 1024, 800)]
# A dead spruce twig with what is left of its needles, cut out (its base at the bottom).
DEAD_SPRAY = [(896, 160, 1024, 416), (0, 800, 160, 1024)]
# Stone (opaque, mirrored: tiles): limestone, gneiss, limestone flecked with lichens, rusty gneiss.
ROCK = [(0, 416, 192, 608), (192, 416, 384, 608), (384, 416, 576, 608), (512, 800, 704, 992)]
# The campion cushion's and the avens mat's own surface (opaque, mirrored); juniper's needles massed (likewise, with holes).
CA_CUSHION = (576, 416, 768, 608)
DR_MAT = (768, 416, 960, 608)
JN_MAT = (336, 608, 528, 800)
# Juniper sprays, cut out (the base at the bottom); bilberry sprays likewise (for the mid and far levels, and inside).
JN_SPRIG = [(0, 608, 112, 800), (112, 608, 224, 800), (224, 608, 336, 800)]
BB_SPRAY = [(528, 608, 680, 800), (680, 608, 832, 800)]
# Grit and soil in a crack, cut out (ragged); the dead limb's grey bark (U round it).
GRAVEL = (160, 800, 384, 1024)
LIMB_BARK = (384, 800, 512, 1024)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def nz(rng, rect, beta=2.0, fmin=1.0, **kw):
    h, w = px(rect)
    return fbm(rng, int(h), int(w), beta, fmin, **kw)


def flat(sub, col, rough=0.7, noise=None, amp=0.1):
    """Fill a cell's canvas: opaque, one colour (varied by `noise`)."""
    c = np.broadcast_to(np.asarray(col, np.float32), sub.rgb.shape).copy()
    if noise is not None:
        c *= (1 + amp * noise)[..., None]
    sub.rgb[:], sub.a[:], sub.rough[:] = c, 1.0, rough
    sub.hgt[:] = 0.0 if noise is None else 0.6 * noise


def dot(sub, p, r, col, hamp=1.0, rough=0.7):
    sub.capsule(p, p, r, r, col, col, hamp=hamp, rough=rough, shade=0.0)


def ar_green(rng):
    return _mix(rgb(26, 60, 28), rgb(66, 108, 42), rng.random()) * rng.uniform(0.9, 1.08)


def paint_alpenrose(cv, rng):
    n1, n2 = nz(rng, AR_LEAF, 2.2, 1.0), nz(rng, AR_LEAF, 1.2, 6.0)

    def leaf(u, v):  # leathery, dark and glossy: a pale sunk midrib, faint side veins, the edge rolled under
        x = np.abs(u - 0.5)
        c = mx(rgb(28, 64, 28), rgb(62, 106, 40), 0.5 + 0.3 * n1 + 0.2 * (v - 0.5))
        rib = gauss(u - 0.5, 0.028)
        veins = np.abs(np.sin((v * 8 + x * 4.5) * math.pi)) ** 10 * smoothstep(0.03, 0.12, x)
        c = c * (1 + 0.03 * n2 - 0.07 * veins - 0.18 * smoothstep(0.36, 0.5, x))[..., None]
        c = mx(c, rgb(132, 164, 80), 0.75 * rib)
        c = mx(c, rgb(120, 96, 44), 0.5 * smoothstep(0.94, 1.0, v))
        return c, -2.5 * rib + 3.0 * (1 - (2 * x) ** 2) - 0.4 * veins, 0.22
    fill(cv, AR_LEAF, leaf)

    def under(u, v):  # beneath: felted with rust-brown scales, the midrib standing pale
        c = mx(rgb(128, 70, 32), rgb(190, 122, 62), 0.5 + 0.28 * n1 + 0.12 * n2)
        rib = gauss(u - 0.5, 0.035)
        c = mx(c, rgb(190, 176, 104), 0.8 * rib)
        return c, 2.0 * rib + 0.5 * n2, 0.85
    fill(cv, AR_UNDER, under)
    n3 = nz(rng, AR_PETAL, 1.2, 5.0)

    def petal(u, v):  # the tube deep rose-red, the lobes pink and paler at their edges; darker dots in the throat
        c = ramp(v, [(0.0, rgb(160, 24, 62)), (0.45, rgb(206, 40, 90)), (0.8, rgb(228, 70, 122)), (1.0, rgb(240, 112, 156))])
        spots = smoothstep(1.2, 1.7, n3) * smoothstep(0.75, 0.4, v)
        c = c * (1 - 0.12 * gauss(u - 0.5, 0.05) - 0.3 * spots)[..., None]
        return c, 1.0 * gauss(u - 0.5, 0.12), 0.48
    fill(cv, AR_PETAL, petal)
    n4 = streaks(rng, *px(AR_STEM), 6)

    def stem(u, v):  # grey-brown and flaking; the year's shoot at the top red-brown, then green
        c = ramp(v, [(0.0, rgb(88, 76, 64)), (0.55, rgb(104, 84, 62)), (0.8, rgb(122, 80, 48)), (1.0, rgb(110, 122, 58))])
        return c * (1 + 0.14 * n4)[..., None], 1.2 * n4, 0.8
    fill(cv, AR_STEM, stem)
    # what the shrub is inside its outer leaves: leaves over leaves, dark; solid in the middle, ragged at the rim
    sub = cell_canvas(AR_MASS)
    w = AR_MASS[2] - AR_MASS[0]
    c0 = np.array([w / 2, w / 2])
    dot(sub, c0, 0.3 * w, rgb(14, 28, 14), hamp=0.0)
    for k in range(330):
        p = c0 + _d(rng.uniform(0, 6.28)) * 0.41 * w * rng.random() ** 0.6
        L = rng.uniform(20, 28)
        dark = 0.45 + 0.55 * k / 330  # (the deep ones first, darker)
        col = ar_green(rng) * dark if rng.random() > 0.07 else rgb(150, 86, 40) * dark
        sub.leaf(p, rng.uniform(0, 6.28), L, L * 0.36, col, hamp=1.5, rough=0.5, rib=0.2)
    blit(cv, sub, AR_MASS)


def bb_green(rng):
    return _mix(rgb(70, 132, 44), rgb(132, 186, 70), rng.random()) * rng.uniform(0.92, 1.06)


def bb_twig(sub, rng, p, ang, ln, depth):
    """A bilberry twig painted small: zigzag, a leaf at every joint on alternate sides, side twigs likewise."""
    n = max(3, int(ln / 11))
    side = int(rng.choice([-1, 1]))
    p = np.asarray(p, float)
    for i in range(n):
        a = ang + side * 0.24
        q = p + _d(a) * ln / n
        r = (1.3 if depth else 0.9) * (1 - 0.4 * i / n)
        sub.capsule(p, q, r, r * 0.9, rgb(88, 128, 52), rgb(108, 152, 62), hamp=0.8, rough=0.5)
        L = rng.uniform(15, 21)
        sub.leaf(q, a - side * math.radians(rng.uniform(40, 68)), L, L * 0.64, bb_green(rng), hamp=1.0, rough=0.4, rib=0.14)
        if depth and i >= 1 and rng.random() < 0.8:
            bb_twig(sub, rng, q, a + side * math.radians(rng.uniform(34, 56)), ln * rng.uniform(0.34, 0.5) * (1 - 0.4 * i / n), depth - 1)
        p, side = q, -side
    L = rng.uniform(14, 19)
    sub.leaf(p, ang + rng.normal(0, 0.2), L, L * 0.62, bb_green(rng), hamp=1.0, rough=0.4, rib=0.14)


def berry_skin(dark, bloom, n):
    def fn(u, v):  # blue-black under a pale waxy bloom; the calyx's ring on top
        c = mx(dark, bloom, 0.45 + 0.3 * n + 0.2 * np.sin(v * math.pi))
        crown = smoothstep(0.8, 0.9, v)
        return mx(c, dark * 0.6, 0.8 * crown), -1.5 * crown, 0.5
    return fn


def paint_bilberry(cv, rng):
    n1 = streaks(rng, *px(BB_STEM), 8)

    def stem(u, v):  # green, ridged (it is three-cornered), brown and woody at the foot
        c = ramp(v, [(0.0, rgb(104, 84, 54)), (0.15, rgb(98, 112, 54)), (0.4, rgb(86, 134, 52)), (1.0, rgb(104, 152, 60))])
        ridge = np.sin(u * 2 * math.pi * 3)
        return c * (1 + 0.1 * ridge + 0.05 * n1)[..., None], 1.5 * ridge, 0.5
    fill(cv, BB_STEM, stem)
    for i, rect in enumerate(BB_LEAF):
        h, w = px(rect)
        n2 = fbm(rng, h, w, 2.0, 1.0)

        def leaf(u, v, i=i, n2=n2, w=w):  # oval, widest below the middle, pointed, finely saw-toothed; net-veined, thin
            x = np.abs(u - 0.5) * 2
            hw = 0.9 * np.sin(np.pi * np.clip(v, 0, 1) ** 0.85) ** 0.62
            teeth = 0.07 * np.abs(((v * 10) % 1.0) - 0.4)
            alpha = np.clip((hw - teeth - x) * w / 2 + 0.5, 0, 1) * (v > 0.012)
            c = mx(rgb(72, 136, 44), rgb(128, 184, 70), 0.5 + 0.3 * n2 + 0.25 * (i == 1))
            rib = gauss(u - 0.5, 0.03)
            veins = np.abs(np.sin((v * 6 + x * 1.6) * math.pi)) ** 12 * (x > 0.06)
            c = c * (1 - 0.1 * veins + 0.06 * x)[..., None]
            c = mx(c, rgb(168, 206, 110), 0.6 * rib)
            if i == 1:  # (one touched with red at its edge, as they are in the sun)
                c = mx(c, rgb(176, 84, 52), 0.55 * smoothstep(0.25, 0.0, hw - x) * smoothstep(0.3, 0.8, v))
            return c, -1.5 * rib - 0.5 * veins + 1.2 * (1 - x * x), 0.42, alpha
        fill(cv, rect, leaf)
    fill(cv, BB_BERRY, berry_skin(rgb(24, 28, 58), rgb(92, 108, 160), nz(rng, BB_BERRY, 2.0, 2.0)))
    fill(cv, JN_BERRY, berry_skin(rgb(30, 34, 56), rgb(118, 128, 158), nz(rng, JN_BERRY, 2.0, 2.0)))
    for rect in BB_SPRAY:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        bb_twig(sub, rng, (w / 2, h - PAD), 0.0, (h - 2 * PAD) * 0.84, 2)
        blit(cv, sub, rect)


def ca_green(rng):
    return _mix(rgb(62, 104, 40), rgb(122, 160, 62), rng.random()) * rng.uniform(0.9, 1.08)


def rosettes(sub, rng, n, pos, r, col, leaves=7, rough=0.6):
    """Tiny leaf rosettes looked down on: what a cushion plant's surface is made of."""
    for _ in range(n):
        p, a0, rr, c = np.asarray(pos(), float), rng.uniform(0, 6.28), rng.uniform(*r), col()
        for k in range(leaves):
            sub.leaf(p, a0 + k * 2 * math.pi / leaves + rng.normal(0, 0.1), rr, rr * 0.42, c * rng.uniform(0.86, 1.1), hamp=1.6, rough=rough, rib=0.2)
        dot(sub, p, rr * 0.2, c * 1.15, hamp=2.0, rough=rough)


def paint_fringe(cv, rng, rect, stamp, n, solid=0.3):
    """A fringe: `stamp(sub, p)` strewn thick at the cell's bottom, thinning to nothing at its top."""
    sub = cell_canvas(rect)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    for _ in range(n):
        f = rng.random() ** 2.6
        if f > solid and abs(rng.random() - 0.5) * 2 > 1.0 - 0.5 * (f - solid) / (1 - solid) and rng.random() < 0.6:
            continue  # (its top corners emptier than its middle: tongues, not a band)
        stamp(sub, (rng.uniform(2, w - 2), h - 1 - f * (h - 12)))
    over(cv, sub, rect)


def paint_campion(cv, rng):
    sub = cell_canvas(CA_CUSHION)
    w = CA_CUSHION[2] - CA_CUSHION[0]
    flat(sub, rgb(40, 62, 28), 0.7, nz(rng, CA_CUSHION, 2.0, 2.0), 0.2)
    col = lambda: ca_green(rng) if rng.random() > 0.06 else rgb(132, 110, 60)
    rosettes(sub, rng, 1250, lambda: (rng.uniform(-4, w + 4), rng.uniform(-4, w + 4)), (4.2, 6.6), col)
    blit(cv, sub, CA_CUSHION)

    def petal(u, v):  # from the flower's eye (pale) out to the notched tip
        c = ramp(v, [(0.0, rgb(250, 226, 238)), (0.22, rgb(236, 130, 186)), (1.0, rgb(224, 92, 162))])
        notch = gauss(u - 0.5, 0.05) * smoothstep(0.7, 1.0, v)
        return c * (1 - 0.3 * notch)[..., None], 1.0 * gauss(u - 0.5, 0.2), 0.55
    fill(cv, CA_PETAL, petal)
    sub = cell_canvas(CA_FLOWER)
    c0 = np.array([32.0, 32.0])
    for k in range(5):
        e = _d(0.3 + k * 2 * math.pi / 5)
        sub.capsule(c0 + e * 5, c0 + e * 20, 3.0, 8.5, rgb(238, 140, 192), rgb(224, 92, 162), hamp=0.8, rough=0.55, shade=0.0)
    dot(sub, c0, 4.0, rgb(250, 228, 238))
    blit(cv, sub, CA_FLOWER)
    paint_fringe(cv, rng, CA_FRINGE, lambda s, p: rosettes(s, rng, 1, lambda: p, (4.2, 6.6), col), 300)


def dr_green(rng):
    return _mix(rgb(30, 68, 30), rgb(70, 116, 46), rng.random()) * rng.uniform(0.9, 1.08)


def dr_leaves(sub, rng, p):
    """A few avens leaves painted small: dark, oblong; now and then a dead brown one, or one turned over (white)."""
    for _ in range(3):
        L = rng.uniform(9, 13)
        t = rng.random()
        col = dr_green(rng) if t > 0.1 else (rgb(120, 84, 50) if t > 0.015 else rgb(190, 196, 180))
        sub.leaf(np.asarray(p, float) + rng.normal(0, 3.0, 2), rng.uniform(0, 6.28), L, L * 0.5, col, hamp=1.6, rough=0.35, rib=0.22)


def paint_dryas(cv, rng):
    h, w = px(DR_LEAF)
    n1 = fbm(rng, h, w, 2.0, 1.0)

    def leaf(u, v):  # oblong, the edge scalloped, a vein sunk to every scallop: wrinkled, dark, shining
        x = np.abs(u - 0.5) * 2
        sc = np.cos(v * 2 * math.pi * 6.5)
        hw = 0.8 * np.sin(np.pi * np.clip(v * 0.94 + 0.03, 0, 1)) ** 0.45 * (1 - 0.13 * (0.5 - 0.5 * sc))
        alpha = np.clip((hw - x) * w / 2 + 0.5, 0, 1) * (v > 0.012)
        c = mx(rgb(30, 70, 30), rgb(66, 114, 44), 0.5 + 0.3 * n1)
        fold = 0.5 + 0.5 * np.cos((v * 6.5 + x * 0.7) * 2 * math.pi)
        rib = gauss(u - 0.5, 0.035)
        c = c * (0.86 + 0.24 * fold * smoothstep(0.05, 0.3, x))[..., None]
        c = mx(c, rgb(120, 150, 76), 0.6 * rib)
        return c, 2.0 * fold * smoothstep(0.05, 0.3, x) - 2.0 * rib, 0.3, alpha
    fill(cv, DR_LEAF, leaf)

    def petal(u, v):  # white, the faintest cream at its foot
        c = ramp(v, [(0.0, rgb(236, 236, 196)), (0.25, rgb(248, 248, 240)), (1.0, rgb(252, 252, 248))])
        lines = np.sin((u - 0.5) * 2 * math.pi * 5) ** 2 * 0.03
        return c * (1 - lines)[..., None], 1.0 * gauss(u - 0.5, 0.25), 0.6
    fill(cv, DR_PETAL, petal)
    sub = cell_canvas(DR_CENTRE)
    flat(sub, rgb(214, 170, 34), 0.7)
    for k in range(70):  # the boss of stamens
        dot(sub, np.array([24.0, 24.0]) + _d(k * GA) * 21 * math.sqrt((k + 0.5) / 70), rng.uniform(1.6, 2.4), _mix(rgb(236, 190, 30), rgb(250, 226, 80), rng.random()), hamp=2.0)
    dot(sub, (24.0, 24.0), 4.5, rgb(170, 176, 60), hamp=2.0)
    blit(cv, sub, DR_CENTRE)
    sub = cell_canvas(DR_FLOWER)
    c0 = np.array([32.0, 32.0])
    for k in range(8):
        e = _d(0.2 + k * math.pi / 4)
        sub.capsule(c0 + e * 6, c0 + e * 21, 4.0, 7.0, rgb(240, 240, 228), rgb(252, 252, 248), hamp=0.8, rough=0.6, shade=0.0)
    dot(sub, c0, 7.5, rgb(232, 186, 34), hamp=1.5)
    blit(cv, sub, DR_FLOWER)
    n2 = streaks(rng, *px(DR_STALK), 6)
    fill(cv, DR_STALK, lambda u, v: (ramp(v, [(0.0, rgb(112, 78, 60)), (0.5, rgb(132, 104, 70)), (1.0, rgb(126, 138, 80))]) * (1 + 0.08 * n2)[..., None], 0.6 * n2, 0.7))
    sub = cell_canvas(DR_MAT)
    w = DR_MAT[2] - DR_MAT[0]
    flat(sub, rgb(34, 36, 22), 0.8, nz(rng, DR_MAT, 2.0, 2.0), 0.25)
    for _ in range(22):  # its woody stems, creeping under the leaves
        p, a = rng.uniform(0, w, 2), rng.uniform(0, 6.28)
        sub.capsule(p, p + _d(a) * rng.uniform(20, 50), 1.6, 1.0, rgb(92, 70, 50), rgb(110, 86, 60), hamp=1.5, rough=0.8)
    for _ in range(820):
        dr_leaves(sub, rng, rng.uniform(-4, w + 4, 2))
    blit(cv, sub, DR_MAT)
    paint_fringe(cv, rng, DR_FRINGE, lambda s, p: dr_leaves(s, rng, p), 190)


def paint_houseleek(cv, rng):
    for i, rect in enumerate(HL_LEAF):
        h, w = px(rect)
        n1, n2 = fbm(rng, h, w, 2.2, 1.0), fbm(rng, h, w, 1.2, 8.0)

        def leaf(u, v, i=i, n1=n1, n2=n2):  # fleshy: pale at the foot, grey-green, the point dark red; a pale hairy edge
            x = np.abs(u - 0.5) * 2
            c = ramp(v, [(0.0, rgb(196, 206, 160)), (0.14, rgb(128, 162, 98)), (0.55, rgb(104, 146, 84)), (1.0, rgb(96, 136, 76))])
            if i == 1:
                c = mx(c, rgb(150, 84, 78), 0.5 * smoothstep(0.2, 0.9, v + 0.2 * n1))
            tip = smoothstep(0.78, 0.94, v + 0.035 * n1 + 0.08 * (1 - x))
            c = mx(c, rgb(122, 34, 44), 0.92 * tip)
            c = c * (1 + 0.04 * n2 + 0.1 * (1 - x * x))[..., None]
            c = mx(c, rgb(210, 214, 190), 0.5 * smoothstep(0.8, 1.0, x))
            return c, 3.0 * (1 - x * x), 0.38
        fill(cv, rect, leaf)
    sub = cell_canvas(HL_ROSETTE)
    c0 = np.array([48.0, 48.0])
    for k in range(34):  # the outer leaves first
        f = 1 - k / 34
        a = k * GA
        L = 14 + 26 * f
        p = c0 + _d(a) * 3
        col = _mix(rgb(96, 138, 78), rgb(128, 164, 100), rng.random())
        sub.leaf(p, a, L, L * 0.42, col, hamp=2.0, rough=0.4, rib=0.0)
        sub.capsule(p + _d(a) * L * 0.84, p + _d(a) * L * 0.99, L * 0.07, 0.5, rgb(122, 34, 44), rgb(110, 30, 40), hamp=2.0, rough=0.4)
    blit(cv, sub, HL_ROSETTE)


def jn_shoot(sub, rng, p, ang, ln, depth=1):
    """A juniper shoot from the side: needles in threes standing off it, sharp, a pale band down each one's upper face."""
    p = np.asarray(p, float)
    n = max(3, int(ln / 5.0))
    size = min(1.0, 0.55 + ln / 220.0)
    for i in range(n):
        f = (i + 0.5) / n
        q = p + _d(ang) * ln * f
        nl = rng.uniform(23, 31) * size * (1 - 0.3 * f)
        for s in (-1, 1, 0):
            a = ang + s * math.radians(rng.uniform(46, 78)) + (rng.normal(0, 0.3) if s == 0 else 0.0)
            L = nl * (0.6 if s == 0 else 1.0)
            col = _mix(rgb(48, 88, 44), rgb(108, 150, 74), rng.random())
            sub.capsule(q, q + _d(a) * L, 2.0 * size, 0.35, col * 0.82, col, hamp=1.2, rough=0.45)
            if rng.random() < 0.55:
                sub.capsule(q + _d(a) * L * 0.12, q + _d(a) * L * 0.78, 0.7 * size, 0.2, rgb(172, 200, 184), rgb(180, 206, 190), hamp=1.5, rough=0.5, shade=0.0)
    sub.capsule(p, p + _d(ang) * ln * 0.97, 1.7, 0.7, rgb(118, 88, 56), rgb(124, 138, 72), hamp=1.4, rough=0.7)
    if depth:
        for k in range(int(rng.integers(2, 4))):
            f = rng.uniform(0.18, 0.6)
            s = 1 if k % 2 else -1
            jn_shoot(sub, rng, p + _d(ang) * ln * f, ang + s * math.radians(rng.uniform(28, 44)), ln * rng.uniform(0.42, 0.58) * (1 - 0.5 * f), depth - 1)


def paint_juniper(cv, rng):
    for rect in JN_SPRIG:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        jn_shoot(sub, rng, (w / 2, h - PAD), rng.normal(0, 0.04), (h - 2 * PAD) * 0.88)
        blit(cv, sub, rect)
    n1 = streaks(rng, *px(JN_STEM), 10)
    fill(cv, JN_STEM, lambda u, v: (mx(rgb(86, 56, 40), rgb(140, 100, 72), 0.5 + 0.35 * n1), 1.5 * n1, 0.85))
    sub = cell_canvas(JN_MAT)  # needles massed: dark between them, a few holes
    w = JN_MAT[2] - JN_MAT[0]
    hole = nz(rng, JN_MAT, 2.0, 3.0)
    flat(sub, rgb(22, 34, 20), 0.7, hole, 0.2)
    sub.a[:] = smoothstep(1.25, 1.05, hole)
    sub.rgb *= sub.a[..., None]
    sub.rough *= sub.a
    sub.hgt *= sub.a
    for k in range(2600):
        p, a, L = rng.uniform(-6, w + 6, 2), rng.uniform(0, 6.28), rng.uniform(9, 14)
        col = _mix(rgb(40, 78, 38), rgb(104, 146, 72), rng.random()) * (0.6 + 0.4 * k / 2600)
        sub.capsule(p, p + _d(a) * L, 1.1, 0.3, col * 0.85, col, hamp=1.2, rough=0.45)
    blit(cv, sub, JN_MAT)


def needle_col(rng):
    return _mix(rgb(104, 64, 34), rgb(178, 130, 76), rng.random()) if rng.random() > 0.1 else rgb(138, 128, 112) * rng.uniform(0.85, 1.1)


def needle(sub, rng, p, ln=(9, 14)):
    p, a, L = np.asarray(p, float), rng.uniform(0, 6.28), rng.uniform(*ln)
    c = needle_col(rng)
    sub.capsule(p, p + _d(a) * L, 0.8, 0.45, c * 0.9, c, hamp=1.2, rough=0.7)


def paint_spruce(cv, rng):
    for i, rect in enumerate(CONE):
        h, w = px(rect)
        n1 = fbm(rng, h, w, 2.0, 2.0)
        tone = rng.random((16, 8)).astype(np.float32)
        dark, light, pale = [(rgb(94, 56, 30), rgb(178, 126, 70), rgb(206, 166, 110)), (rgb(84, 68, 54), rgb(150, 130, 106), rgb(178, 164, 142))][i]

        def cone(u, v, n1=n1, tone=tone, dark=dark, light=light, pale=pale):  # scales in staggered rows, each lapping over the next towards the tip
            q = v * 12
            k = np.floor(q)
            cy = q - k
            pp = u * 8 + 0.5 * (k % 2)
            cx = pp - np.floor(pp) - 0.5
            t = tone[k.astype(int) % 16, np.floor(pp).astype(int) % 8]
            gap = smoothstep(-0.06, 0.06, cy - (1 - 0.62 * (2 * cx) ** 2))  # (past a scale's rounded end: the next one's foot, in its shadow)
            c = mx(dark, light, 0.12 + 0.78 * cy ** 1.4 + 0.2 * (t - 0.5))
            c = c * ((1 - 0.62 * gap - 0.4 * smoothstep(0.2, 0.0, cy)) * (1 + 0.06 * n1))[..., None]
            c = mx(c, pale, 0.6 * smoothstep(-0.22, -0.05, cy - (1 - 0.62 * (2 * cx) ** 2)) * (1 - gap))
            return c, 3.5 * cy * (1 - 0.85 * gap), 0.6
        fill(cv, rect, cone)
    n2, n3 = streaks(rng, *px(TWIG), 5), nz(rng, TWIG, 1.0, 6.0)
    fill(cv, TWIG, lambda u, v: (mx(rgb(82, 66, 52), rgb(140, 118, 92), 0.5 + 0.25 * n2 + 0.2 * n3), 1.0 * n2 + 1.5 * n3, 0.85))  # (its pegs, where the needles sat)
    sub = cell_canvas(NEEDLES)
    w = NEEDLES[2] - NEEDLES[0]
    flat(sub, rgb(50, 36, 24), 0.85, nz(rng, NEEDLES, 2.0, 2.0), 0.25)
    for k in range(2400):
        needle(sub, rng, rng.uniform(-8, w + 8, 2))
    blit(cv, sub, NEEDLES)
    for rect in NEEDLE_FRINGE:
        paint_fringe(cv, rng, rect, lambda s, p: [needle(s, rng, np.asarray(p) + rng.normal(0, 4.0, 2)) for _ in range(3)], 300, solid=0.15)
    # the limb's bark: grey, in small round scales, cracked between; patches where it has dropped off the silver wood; lichen
    h, w = px(LIMB_BARK)
    n1, n2, n3, n4 = fbm(rng, h, w, 2.0, 2.0), fbm(rng, h, w, 1.4, 7.0), fbm(rng, h, w, 2.4, 1.0, sx=3.0), fbm(rng, h, w, 1.0, 10.0)
    grain = streaks(rng, h, w, 12)

    def bark(u, v):
        crack = smoothstep(0.16, 0.0, np.abs(n2))
        c = mx(rgb(92, 88, 82), rgb(156, 152, 142), 0.5 + 0.28 * n1 + 0.1 * n4)
        c = mx(c, rgb(50, 44, 38), 0.8 * crack)
        bare = smoothstep(0.9, 1.2, n3)
        c = mx(c, mx(rgb(150, 142, 126), rgb(196, 190, 174), 0.5 + 0.4 * grain), bare)
        c = mx(c, rgb(150, 172, 140), 0.8 * smoothstep(1.5, 1.9, n4 + 0.5 * n1) * (1 - bare))
        return c, (1.2 * n1 - 2.5 * crack) * (1 - bare) + bare * (0.8 * grain - 2.0), 0.85
    fill(cv, LIMB_BARK, bark)
    for rect in DEAD_SPRAY:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        wood = lambda: _mix(rgb(96, 84, 70), rgb(140, 126, 106), rng.random())

        def clad(a, b, ang, r=(7, 11)):  # rusty needles still on a twig, standing off it all round
            n = int(np.linalg.norm(b - a) / 2.6)
            for i in range(n):
                q = a + (b - a) * (i + rng.random()) / n
                na = ang + rng.choice([-1, 1]) * math.radians(rng.uniform(40, 85))
                c = _mix(rgb(132, 62, 24), rgb(196, 116, 50), rng.random())
                sub.capsule(q, q + _d(na) * rng.uniform(*r), 0.9, 0.4, c * 0.9, c, hamp=1.0, rough=0.7)
        p, ang, top = np.array([w / 2, h - PAD]), rng.normal(0, 0.03), (h - 2 * PAD) * 0.93
        for k in range(9):
            f = 0.1 + 0.8 * k / 8
            s = 1 if k % 2 else -1
            b0 = p + _d(ang) * top * f
            a = ang + s * math.radians(rng.uniform(44, 62))
            ln = min((w / 2 - PAD - 8) / abs(math.sin(a - ang)), top * (1 - f) * 0.75 + 14) * rng.uniform(0.75, 1.0)
            b1 = b0 + _d(a) * ln
            if rng.random() < 0.72:
                clad(b0 + (b1 - b0) * rng.uniform(0.1, 0.4), b1, a)
            sub.capsule(b0, b1, 1.5, 0.7, wood(), wood(), hamp=1.5, rough=0.85)
        clad(p + _d(ang) * top * 0.6, p + _d(ang) * top, ang)
        sub.capsule(p, p + _d(ang) * top, 2.6, 0.9, wood(), wood(), hamp=2.0, rough=0.85)
        blit(cv, sub, rect)


def paint_rock(cv, rng, rect, kind):
    """Stone: 0 limestone (pale, hairline cracks, a calcite vein), 1 gneiss (banded), 2 limestone flecked with
    lichens (black and white crusts, a spot of orange), 3 gneiss stained with rust."""
    h, w = px(rect)
    n1, n2, n3, n4 = fbm(rng, h, w, 2.4, 1.0), fbm(rng, h, w, 1.0, 10.0), fbm(rng, h, w, 2.6, 2.0), fbm(rng, h, w, 2.2, 3.0)

    def fn(u, v):
        if kind in (1, 3):
            band = np.sin((v * 5 + u * 1.5 + 0.5 * n1 + 0.12 * n3) * 2 * math.pi) * (0.6 + 0.4 * np.sin((v * 17 + 0.6 * n4) * 2 * math.pi))
            c = mx(rgb(70, 72, 80), rgb(186, 182, 172), 0.5 + 0.42 * band + 0.1 * n1)
            hg = 0.8 * band + 0.6 * n1
        else:
            c = mx(rgb(134, 133, 126), rgb(204, 202, 192), 0.5 + 0.3 * n1)
            hg = 1.2 * n1
        c = c * (1 + 0.05 * n2)[..., None]
        crack = smoothstep(0.045, 0.0, np.abs(n3))
        c = mx(c, rgb(50, 48, 46), 0.7 * crack)
        hg = hg - 2.5 * crack + 0.3 * n2
        if kind == 0:
            c = mx(c, rgb(234, 232, 224), 0.8 * smoothstep(0.03, 0.0, np.abs(n4)))
        if kind == 3:
            c = mx(c, rgb(152, 102, 66), 0.6 * smoothstep(0.3, 1.3, n4))
        if kind == 2:
            c = mx(c, rgb(42, 42, 40), 0.9 * smoothstep(0.9, 1.25, n4 + 0.6 * n2))
            c = mx(c, rgb(220, 220, 206), 0.9 * smoothstep(1.0, 1.35, -n4 + 0.5 * n2))
            c = mx(c, rgb(214, 148, 36), smoothstep(1.7, 2.0, n2 + 0.8 * n1))
        return c, hg, 0.85
    fill(cv, rect, fn)


def paint_granite(cv, rng, rect, rim, cm, nclus, ngrey):
    """A cobble's skin unrolled from its top (the cell's middle) to the ground (`rim`: how far out that is, as a
    fraction of the cell's half-width, at equal steps round it; `cm`: a centimetre, as a fraction of the cell's
    width): speckled granite, most of it bare. On its upper, weathered faces, to one side more than the other, a
    few clusters of map lichen (Rhizocarpon geographicum): rosettes 1 - 4 cm across, ragged, dull yellow-green
    tiles, a thin black line round each and black between the tiles (some are nearly all black); and thin pale
    grey-green crusts, dotted black. Damp and dark towards the ground, a little green, soil on it where it goes in."""
    h, w = px(rect)
    n1, n2 = fbm(rng, h, w, 2.2, 1.0), fbm(rng, h, w, 1.6, 5.0)
    s1, s2, s3 = (fbm(rng, h, w, 0.7, 14.0) for _ in range(3))
    tiles = fbm(rng, h, w, 1.0, 26.0)
    rim = np.asarray(rim, float)
    rim_at = lambda a: float(np.interp(a % (2 * math.pi), np.arange(len(rim) + 1) * 2 * math.pi / len(rim), np.append(rim, rim[0]))) * 0.5
    side = rng.uniform(0, 6.28)  # (the weather side)
    crusts, maps = [], []
    for _ in range(ngrey):
        a, q = side + rng.normal(0, 1.6), rng.uniform(0.0, 0.62)
        crusts.append((0.5 + q * rim_at(a) * math.cos(a), 0.5 + q * rim_at(a) * math.sin(a), cm * rng.uniform(1.6, 4.6), fcoef(rng, (2, 3, 5), 0.3), rng.uniform(0.45, 0.8)))
    for k in range(nclus + 3):  # clusters, and three on their own
        a, q = side + rng.normal(0, 1.0 if k < nclus else 2.0), rng.uniform(0.06, 0.58 if k < nclus else 0.7)
        c0 = np.array([0.5 + q * rim_at(a) * math.cos(a), 0.5 + q * rim_at(a) * math.sin(a)])
        for _ in range(int(rng.integers(3, 9)) if k < nclus else 1):
            c = c0 + rng.normal(0, 2.3 * cm, 2)
            maps.append((c[0], c[1], cm * (0.6 + 1.5 * rng.random() ** 1.5), fcoef(rng, (2, 3, 5), 0.3), rng.uniform(0.62, 0.92), rng.uniform(0.9, 2.1) if rng.random() < 0.7 else rng.uniform(0.2, 0.7)))

    def fn(u, v):
        c = mx(rgb(146, 142, 136), rgb(192, 188, 180), 0.5 + 0.25 * n1)
        c = mx(c, rgb(228, 222, 212), 0.9 * smoothstep(0.7, 1.2, s1))  # feldspar
        c = mx(c, rgb(118, 116, 114), 0.7 * smoothstep(0.8, 1.3, s2))  # quartz
        c = mx(c, rgb(36, 34, 34), smoothstep(1.05, 1.45, s3))  # biotite
        hg = 0.5 * n1 + 0.4 * s1 - 0.4 * s3
        for cx, cy, R, co, op in crusts:  # (thin: the stone's grain shows through, and their edges fade and break up)
            x, y = u - cx, v - cy
            th = np.arctan2(y, x)
            d = np.hypot(x, y) / (R * (1 + sum(a * np.cos(k * th + p) for k, a, p in co)))
            inside = smoothstep(1.0, 0.5, d + 0.3 * n2 + 0.14 * s1)
            lc = mx(rgb(168, 178, 158), rgb(210, 214, 196), 0.5 + 0.3 * s2)
            lc = mx(lc, rgb(50, 50, 46), 0.8 * smoothstep(1.3, 1.6, s3 + 0.3 * tiles))
            c = mx(c, lc, op * inside)
        for cx, cy, R, co, op, yel in maps:
            x, y = u - cx, v - cy
            th = np.arctan2(y, x)
            d = np.hypot(x, y) / (R * (1 + sum(a * np.cos(k * th + p) for k, a, p in co))) + 0.09 * s1
            lw = min(0.45, max(0.16, 0.22 * cm / R))  # (the black line round it: 2 mm or so)
            inside = smoothstep(1.0, 0.9, d)
            black = np.maximum(smoothstep(1 - 1.5 * lw, 1 - lw, d), 0.6 * smoothstep(0.12, 0.0, np.abs(tiles)))
            black = np.maximum(black, smoothstep(yel - 0.3, yel, s2 + 0.4 * tiles + 0.9))  # (where the tiles have not grown over the black yet)
            lc = mx(mx(rgb(188, 186, 112), rgb(142, 148, 88), 0.5 + 0.35 * n2 + 0.3 * s3), rgb(30, 30, 27), black)
            c = mx(c, lc, op * inside)
            hg = hg + inside * (0.5 - 0.8 * black)
        x, y = u - 0.5, v - 0.5
        th = np.arctan2(y, x) % (2 * math.pi)
        q = np.hypot(x, y) / (np.interp(th, np.arange(len(rim) + 1) * 2 * math.pi / len(rim), np.append(rim, rim[0])) * 0.5) + 0.05 * n1  # (0 on top, 1 at the ground)
        c = c * (1 - 0.3 * smoothstep(0.7, 1.0, q + 0.05 * n2))[..., None]  # damp
        c = mx(c, rgb(62, 70, 46), 0.25 * smoothstep(0.76, 0.9, q) * smoothstep(1.02, 0.94, q))  # (a film of algae above the soil)
        c = mx(c, rgb(64, 54, 41), 0.8 * smoothstep(0.92, 1.01, q + 0.03 * s1 + 0.03 * n2))  # soil splashed and washed onto it
        return c, hg, 0.8
    fill(cv, rect, fn)


def paint_gravel(cv, rng):
    h, w = px(GRAVEL)
    n1, n2 = fbm(rng, h, w, 2.2, 2.0), fbm(rng, h, w, 1.0, 8.0)

    def soil(u, v):  # dark soil, its edge ragged
        r = np.hypot(u - 0.5, v - 0.5)
        return mx(rgb(52, 44, 34), rgb(96, 84, 66), 0.5 + 0.3 * n1 + 0.2 * n2), 1.0 * n2, 0.9, smoothstep(0.44, 0.4, r + 0.05 * n1 + 0.03 * n2)
    fill(cv, GRAVEL, soil)
    sub = cell_canvas(GRAVEL)
    w = GRAVEL[2] - GRAVEL[0]
    for _ in range(420):  # grit
        p = np.array([w / 2, w / 2]) + _d(rng.uniform(0, 6.28)) * 0.46 * w * rng.random() ** 0.7
        r = rng.uniform(1.2, 4.2)
        g = _mix(rgb(112, 110, 104), rgb(204, 200, 190), rng.random())
        sub.capsule(p, p + rng.normal(0, r * 0.6, 2), r, r * rng.uniform(0.6, 1.0), g * 0.85, g, hamp=2.5, rough=0.85)
    over(cv, sub, GRAVEL)


def build_alpinegeo_textures():
    rng = np.random.default_rng(4471)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_alpenrose(cv, rng)
    paint_bilberry(cv, rng)
    paint_campion(cv, rng)
    paint_dryas(cv, rng)
    paint_houseleek(cv, rng)
    paint_juniper(cv, rng)
    paint_spruce(cv, rng)
    for k, rect in enumerate(ROCK):
        paint_rock(cv, rng, rect, k)
    for k, (rect, nclus, ngrey) in enumerate(zip(GRANITE, (8, 3), (9, 5))):
        sk = cobble_skel(KINDS["cobblegeo_%d" % k][2], **KINDS["cobblegeo_%d" % k][3])
        _, run, length = cobble_grid(sk, 48, 11)
        k_uv = 0.48 * (1 - 2 * PAD / (rect[2] - rect[0]))  # (see cobble(): how its skin is laid in the cell)
        paint_granite(cv, rng, rect, 2 * k_uv * run[-1], 0.01 * k_uv / length, nclus, ngrey)
    paint_gravel(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: leaves, berries, mounds, stones
# ----------------------------------------------------------------------------------------------
def tri3(mb, P, UV, N):
    """One triangle, wound to agree with its normals."""
    g = np.cross(P[1] - P[0], P[2] - P[0])
    if np.linalg.norm(g) < 1e-11:
        return
    o = (0, 1, 2) if np.dot(g, N[0] + N[1] + N[2]) >= 0 else (0, 2, 1)
    mb.tri([mb.vert(P[i]) for i in o], [tuple(UV[i]) for i in o], [N[i] for i in o])


def leaf4(mb, base, d, nr, L, W, rect, bend=0.0, cup=0.4, rows=((0.0, 0.0), (0.3, 0.92), (0.68, 0.84), (1.0, 0.0))):
    """A leaf in four triangles: a point, two rows of two, a point; along `d`, its upper face to `nr`, bent along
    its length (`bend` > 0 lifts its tip), its normals leaning out to its edges (`cup`: they are rolled under)."""
    base = np.asarray(base, float)
    side = unit(np.cross(d, nr))
    nr = np.cross(side, d)
    P, UV, N = [], [], []
    for f, w in rows:
        c = base + d * L * f + nr * bend * L * f * f
        n = unit(nr - d * 2 * bend * f)
        P.append([c - side * W * 0.5 * w, c + side * W * 0.5 * w])
        UV.append([cuv(rect, 0.5 - 0.5 * w, f), cuv(rect, 0.5 + 0.5 * w, f)])
        N.append([unit(n - side * cup), unit(n + side * cup)])
    surf(mb, P, UV, N=N)


def leaf1(mb, base, d, nr, L, W, rect):
    """A leaf in one triangle (the lower levels')."""
    base = np.asarray(base, float)
    side = unit(np.cross(d, nr))
    nr = np.cross(side, d)
    b = base + d * L * 0.1
    tri3(mb, [b - side * W * 0.5, b + side * W * 0.5, base + d * L], [cuv(rect, 0.1, 0.25), cuv(rect, 0.9, 0.25), cuv(rect, 0.5, 0.95)],
         [unit(nr - side * 0.4), unit(nr + side * 0.4), nr])


def fleshy(mb, base, d, nr, L, W, rect, bend=0.12, thick=0.2, cols=3):
    """A houseleek's leaf: broad at the foot, broadest past the middle, drawn to a point; its back rounded (`thick`)."""
    base = np.asarray(base, float)
    side = unit(np.cross(d, nr))
    nr = np.cross(side, d)
    P, UV = [], []
    for f, w in ((0.0, 0.6), (0.58, 1.0), (1.0, 0.0)):
        c = base + d * L * f + nr * bend * L * f * f
        row, uv = [], []
        for j in range(cols):
            q = -1 + 2 * j / (cols - 1)
            row.append(c + side * q * W * 0.5 * w + nr * thick * W * w * (1 - q * q) * (0.5 if f == 0 else 1.0))
            uv.append(cuv(rect, 0.5 + 0.5 * q * max(w, 0.0), f))
        P.append(row)
        UV.append(uv)
    surf(mb, P, UV, hint=nr)


def ball(mb, c, r, rect, up=UP, sides=4):
    """A berry: eight triangles."""
    c = np.asarray(c, float)
    e1, e2 = perp(unit(up), np.array([1.0, 0.0, 0.3]))
    P = [[c + up * r] * sides, ring(c, e1, e2, r, sides), [c - up * r] * sides]
    UV = [[cuv(rect, j / sides, f) for j in range(sides + 1)] for f in (0.95, 0.5, 0.05)]
    surf(mb, P, UV, hint=[[up] * sides, [p - c for p in P[1]], [-up] * sides], wrap=True)


def tiled(mb, tmp, cell, fit=False):
    """Move tmp's triangles into mb, their UVs (given in tiles of a skin that is mirrored so that it tiles) set
    into `cell`: each triangle whole in the tile its middle is in, so that none is folded over a mirror line. A
    corner past the tile's edge is held at it; or (`fit`: the lower levels' big triangles) the triangle is drawn
    in about its middle until it is inside, so that the skin is not smeared along it."""
    for t, uv, n in zip(tmp.tris, tmp.uvs, tmp.nrm):
        c = np.array(uv, float)
        k = np.floor(c.mean(0))
        if fit:
            m = c.mean(0)
            room = np.minimum(m - k, k + 1 - m).min()
            c = m + (c - m) * min(1.0, room / max(np.abs(c - m).max(), 1e-9))
        loc = np.clip(c - k, 0.0, 1.0)
        loc = np.where(k % 2 == 1, 1.0 - loc, loc)
        mb.tri([mb.vert(tmp.verts[i]) for i in t], [cuv(cell, a, b) for a, b in loc], n)


class Mound:
    """A lumpy cushion or mat with an uneven outline: how high it stands at (x, z), points on it, a skin over it."""

    def __init__(self, rng, R, H, nbump=6, lob=0.16, power=0.62, low=0.45):
        self.R, self.H, self.power, self.low = R, H, power, low
        self.ax, self.az, self.rot = R * rng.uniform(0.9, 1.0), R * rng.uniform(0.72, 0.88), rng.uniform(0, 3.14)
        self.on = fcoef(rng, (2, 3, 4, 6), lob)
        self.bumps = [(0.0, 0.0, 0.5 * R, 1.0)]
        for _ in range(nbump):
            a, r = rng.uniform(0, 6.28), R * rng.uniform(0.25, 0.72)
            self.bumps.append((r * math.cos(a), r * 0.75 * math.sin(a), R * rng.uniform(0.26, 0.42), rng.uniform(0.6, 0.98)))

    def xz(self, q, th):
        rho = q * (1 + fsum(self.on, th))
        u, w = rho * math.cos(th) * self.ax, rho * math.sin(th) * self.az
        c, s = math.cos(self.rot), math.sin(self.rot)
        return u * c - w * s, u * s + w * c

    def height(self, x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        c, s = math.cos(self.rot), math.sin(self.rot)
        u, w = (x * c + z * s) / self.ax, (-x * s + z * c) / self.az
        th = np.arctan2(w, u)
        q = np.hypot(u, w) / (1 + sum(a * np.cos(k * th + p) for k, a, p in self.on))
        lump = self.low + 0.0 * q
        for bx, bz, br, bh in self.bumps:  # (pillows: round-topped, creases where they meet)
            lump = np.maximum(lump, bh * (self.low + (1 - self.low) * np.sqrt(np.clip(1 - ((x - bx) ** 2 + (z - bz) ** 2) / (br * br), 0, 1))))
        return self.H * np.clip(1 - q * q, 0, 1) ** self.power * lump

    def pt(self, q, th, lift=0.0, k=1.0):
        x, z = self.xz(q, th)
        return np.array([x, float(self.height(x, z)) * k + lift, z])

    def normal(self, p, e=0.008):
        gx = (float(self.height(p[0] + e, p[2])) - float(self.height(p[0] - e, p[2]))) / (2 * e)
        gz = (float(self.height(p[0], p[2] + e)) - float(self.height(p[0], p[2] - e))) / (2 * e)
        return unit(np.array([-gx, 1.0, -gz]))

    def shell(self, mb, cell, N, qs, tile=(0.17, 0.23), k=1.0, lift=0.0, rim=0.93):
        """Its skin: laid on by how far over it a point is from its top (not from above: its sides are not smeared),
        mirrored so that it tiles. A ring at or past `rim` is on the ground."""
        ths = [2 * math.pi * j / N for j in range(N)]
        P = [[self.pt(q, th, lift, k) * ([1, 1, 1] if q < rim else [1, 0, 1]) for th in ths] for q in qs]
        run = np.cumsum([[0.0] * N] + [[float(np.linalg.norm(P[i][j] - P[i - 1][j])) for j in range(N)] for i in range(1, len(qs))], axis=0)
        UV = [[(run[i][j % N] * math.cos(ths[j % N]) / tile[0] + 7.3, run[i][j % N] * math.sin(ths[j % N]) / tile[1] + 5.1) for j in range(N + 1)] for i in range(len(qs))]
        tmp = MeshBuilder()
        surf(tmp, P, UV, hint=UP, wrap=True)
        tiled(mb, tmp, cell, fit=N < 16)

    def fringe(self, mb, cells, n, lod, q0=0.76, reach=(1.05, 1.16), seed=1):
        """Its edge: cut-out pieces off its skirt, out onto the ground, thinning."""
        rng = np.random.default_rng(seed)
        for kk in range(n):
            th, rc, var, flip = kk * 2 * math.pi / n + rng.normal(0, 0.05), rng.uniform(*reach), int(rng.integers(len(cells))), rng.random() < 0.5
            if lod != "" and kk % 2:
                continue
            dth = 2 * math.pi / (n // (1 if lod == "" else 2)) * (0.72 if lod == "" else 0.8)
            rows = [(q0, -0.003), (0.5 * (q0 + 1.0) + 0.02, 0.005 + 0.002 * (kk % 3)), (rc, 0.002 + 0.001 * (kk % 2))]  # (its inner edge tucked under the skin)
            if lod == "_far":
                rows = [rows[0], rows[2]]
            P, UV = [], []
            for i, (q, lf) in enumerate(rows):
                f = i / (len(rows) - 1)
                a, b = self.pt(q, th - dth), self.pt(q, th + dth)
                if q > 0.96:
                    a[1] = b[1] = 0.0
                P.append([a + UP * lf, b + UP * lf])
                UV.append([cuv(cells[var], 1.0 if flip else 0.0, f), cuv(cells[var], 0.0 if flip else 1.0, f)])
            surf(mb, P, UV, hint=UP)


_OCTA = {}


def octa(level):
    """A ball of 8, 32 or 128 triangles (an octahedron, its faces split `level` times): what a stone is cut from."""
    if level not in _OCTA:
        V = [np.array(v, float) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
        T = [(0 if sx > 0 else 1, 2 if sy > 0 else 3, 4 if sz > 0 else 5) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
        for _ in range(level):
            mid, T2 = {}, []

            def m(a, b):
                key = (min(a, b), max(a, b))
                if key not in mid:
                    V.append(unit(V[a] + V[b]))
                    mid[key] = len(V) - 1
                return mid[key]
            for a, b, c in T:
                ab, bc, ca = m(a, b), m(b, c), m(c, a)
                T2 += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
            T = T2
        _OCTA[level] = (np.array(V), T)
    return _OCTA[level][0].copy(), _OCTA[level][1]


def stone_new(rng, size, flatness=(0.32, 0.62), ncut=(5, 9), kind=0):
    """An angular chip `size` long: a ball cut by planes (each cut a flat face), then flattened; where it lies."""
    planes = []
    for _ in range(int(rng.integers(*ncut))):
        n = unit(rng.normal(0, 1, 3) * [1.0, 0.7, 1.0])
        planes.append((n, rng.uniform(0.36, 0.82)))
    planes += [(UP, rng.uniform(0.55, 0.85)), (-UP, rng.uniform(0.55, 0.85))]  # (a chip has two flat sides: it split along the bedding)
    return dict(planes=planes, sc=np.array([1.0, rng.uniform(*flatness), rng.uniform(0.58, 0.9)]) * size * 0.5 / 0.85, yaw=rng.uniform(0, 6.28), tilt=rng.normal(0, 0.16, 2),
                sink=rng.uniform(0.1, 0.4), kind=kind, uvo=rng.uniform(0, 4, 2), size=size, pos=np.zeros(3))


def stone_mesh(st, level, cut=True, lie=True):
    V, T = octa(level)
    if cut:
        for n, d in st["planes"]:
            V = V - np.outer(np.maximum(V @ n - d, 0), n)
    V = V * st["sc"]
    if lie:
        (tx, tz), cy = st["tilt"], st["sc"][1] * (1 - st["sink"]) * 0.8
        c, s = math.cos(tx), math.sin(tx)
        V = V @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T
        c, s = math.cos(tz), math.sin(tz)
        V = V @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    else:
        cy = 0.0
    c, s = math.cos(st["yaw"]), math.sin(st["yaw"])
    V = V @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
    return V + st["pos"] + UP * cy, T


def solid(mb, V, T, cell, uvo=(0.0, 0.0), span=0.24, crease=0.9):
    """A stone's triangles: what is under the ground cut off flat and left out; normals smooth over each face
    and breaking at an edge sharper than `crease` (a cosine); the skin laid on each face from the side it most faces."""
    V = V.copy()
    V[:, 1] = np.maximum(V[:, 1], 0.0)
    ctr = V.mean(0)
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
    ext = float(np.abs(V - ctr).max())
    span = max(span, 2.1 * ext)  # (the whole stone inside one tile of its skin; a small one in a part of it)
    off = 0.5 + (np.asarray(uvo) / 4.0 - 0.5) * (1 - 2.1 * ext / span)
    tmp = MeshBuilder()
    for t, g in faces:
        fn = unit(g)
        ax = int(np.argmax(np.abs(fn)))
        a, b = [(2, 1), (0, 2), (0, 1)][ax]
        nrm, uv = [], []
        for v in t:
            n = sum(faces[i][1] for i in at[v] if np.dot(unit(faces[i][1]), fn) > crease)
            nrm.append(unit(n))
            q = V[v] - ctr
            uv.append((q[a] / span + off[0], q[b] / span + off[1]))
        tmp.tri([tmp.vert(V[v]) for v in t], uv, nrm)
    tiled(mb, tmp, cell)


def stone(mb, st, lod, big=0.2, small=0.095):
    """A chip at one level: 128, 32 or 8 triangles to cut it from by its size; far off (and the small ones sooner), a low four-sided point."""
    cell = ROCK[st["kind"]]
    s = st["size"]
    if lod == "_far" or (lod == "_mid" and s <= small):
        V, T = stone_mesh(st, 0, cut=False, lie=False)
        V[:, 1] *= 1.45 * (1 - 0.5 * st["sink"])
        solid(mb, V, T, mid_of(cell, 0.3 if lod == "_far" else 0.5), st["uvo"])
        return
    level = (2 if s > big else 1 if s > small else 0) - (1 if lod == "_mid" else 0)
    V, T = stone_mesh(st, max(level, 0))
    solid(mb, V, T, cell if lod == "" else mid_of(cell, 0.5), st["uvo"], span=0.24 if lod == "" else 0.5)


# ----------------------------------------------------------------------------------------------
# alpenrose
# ----------------------------------------------------------------------------------------------
def ar_dome(sk, phi, az, k=1.0):
    """A point on the shrub's dome: `phi` from its top, `az` round it."""
    r = sk["R"] * (1 + fsum(sk["on"], az)) * k
    return np.array([r * math.sin(phi) * math.cos(az), sk["H"] * (0.14 + 0.86 * math.cos(phi)) * k, r * math.sin(phi) * math.sin(az)])


def alpenrose_skel(seed, R, H, nmain, nshoot, ntruss):
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    sk = dict(R=R, H=H, on=fcoef(rng, (1, 2, 3), 0.12), a0=a0)
    maz = [a0 + 0.4 + k * 2 * math.pi / nmain + rng.normal(0, 0.15) for k in range(nmain)]
    tips = []
    for i in range(nshoot):  # the shoots' ends, over the dome from its top down to its skirt
        phi = math.radians(6 + 86 * ((i + 0.5) / nshoot) ** 0.62)
        az = a0 + i * GA + rng.normal(0, 0.12)
        p = ar_dome(sk, phi, az, rng.uniform(0.88, 1.0))
        axis = unit(UP * (0.5 + 0.7 * math.cos(phi)) + dirh(az) * math.sin(phi) * 0.95 + rng.normal(0, 0.1, 3))
        n, s0 = int(rng.integers(13, 16)), rng.uniform(0, 6.28)
        leaves = [dict(az=s0 + j * GA, el=math.radians(38 + 64 * (j / (n - 1)) ** 0.7 + rng.normal(0, 8)), back=0.11 * (j / (n - 1)) ** 1.3, L=rng.uniform(0.054, 0.07) * (0.78 + 0.22 * j / (n - 1)),
                       under=rng.random() < 0.1, bend=rng.uniform(-0.2, 0.02)) for j in range(n)]  # (the youngest stand round the bud, the older lie out and hang)
        main = min(range(nmain), key=lambda m: abs(((az - maz[m] + math.pi) % (2 * math.pi)) - math.pi))
        tips.append(dict(p=p, a=axis, az=az, phi=phi, leaves=leaves, truss=None, main=main))
    cand = [t for t in tips if math.radians(12) < t["phi"] < math.radians(74)]  # trusses on the top and the shoulders
    for i in rng.choice(len(cand), size=min(ntruss, len(cand)), replace=False):
        nf = int(rng.integers(5, 8))
        cand[int(i)]["truss"] = [dict(pol=math.radians(16 + 64 * math.sqrt((k + 0.3) / nf)), az=k * GA + rng.normal(0, 0.2), L=rng.uniform(0.024, 0.03), spin=rng.uniform(0, 1.2))
                                 for k in range(nf)]
    mains = []
    for k in range(nmain):
        mine = [t for t in tips if t["main"] == k]
        if not mine:
            continue
        b = dirh(maz[k]) * 0.035
        M = np.mean([t["p"] for t in mine], axis=0) * [0.5, 0.42, 0.5]
        mains.append(dict(ctl=[b, b + (M - b) * [0.55, 0.1, 0.55], b + (M - b) * [0.85, 0.6, 0.85], M], r=0.008 + 0.0012 * len(mine)))  # (lying out from the foot, then rising)
        for t in mine:
            ln = float(np.linalg.norm(t["p"] - M))
            t["ctl"] = [M, M + (t["p"] - M) * 0.4 - UP * 0.03 * ln, t["p"] - t["a"] * ln * 0.4, t["p"]]
    sk.update(tips=tips, mains=mains)
    return sk


def corolla(mb, q, fd, f1, L, spin):
    """An alpenrose flower: a funnel of five joined petals, their free lobes spread at its mouth."""
    f2 = np.cross(fd, f1)
    r = L * 0.42
    rd = lambda th: f1 * math.cos(th) + f2 * math.sin(th)
    th = [spin + j * 2 * math.pi / 5 for j in range(5)]
    mouth = [q + fd * L * 0.78 + rd(t) * r for t in th]
    surf(mb, [[q] * 5, mouth], [[cuv(AR_PETAL, 0.5, 0.0)] * 6, [cuv(AR_PETAL, j % 2, 0.6) for j in range(6)]], wrap=True,
         N=[[unit(rd(t) - fd * 0.6) for t in th], [unit(rd(t) + fd * 0.3) for t in th]])
    for j in range(5):
        k, tm = (j + 1) % 5, th[j] + math.pi / 5
        tri3(mb, [mouth[j], mouth[k], q + fd * L * 1.02 + rd(tm) * r * 2.1], [cuv(AR_PETAL, j % 2, 0.6), cuv(AR_PETAL, (j + 1) % 2, 0.6), cuv(AR_PETAL, 0.5, 1.0)],
             [unit(rd(th[j]) * 0.5 + fd), unit(rd(th[k]) * 0.5 + fd), unit(rd(tm) * 0.3 + fd)])


def alpenrose(sk, lod):
    mb = MeshBuilder()
    R, a0 = sk["R"], sk["a0"]
    if lod == "_far":
        # What the mid level is from 15 m on: not a solid, but lobes of dark leaves with ragged edges (the cut-out of
        # the shrub's inside: three sheets standing across each other, off its middle and of different heights, and
        # some lying on the dome), open at the foot, where the stems show; a point of pink for each truss; a few
        # big leaves standing out of the outline. It sits inside the full model's box: it is not stretched to it.
        H = sk["H"]
        for mn in sk["mains"]:
            b, M = mn["ctl"][0], mn["ctl"][3]
            strip(mb, b, M, mn["r"] * 3.2, unit((M - b) * [1, 0, 1]), mid_of(AR_STEM, 0.5, 0.3))
        for k in range(3):
            az = a0 + 0.5 + k * math.pi / 3 + 0.25 * math.sin(k * 2.3 + a0)
            along, nr = dirh(az), dirh(az + math.pi / 2)
            r1, r0 = (float(np.linalg.norm(ar_dome(sk, math.radians(78), az + x)[[0, 2]])) for x in (0.0, math.pi))  # (the dome's reach this way and the other)
            y0, top, f = (0.1, 0.2, 0.14)[k] * H, (0.84, 0.7, 0.92)[k] * H, (0.9, 0.84, 0.74)[k]
            piece(mb, along * (r1 - r0) * 0.5 + nr * R * 0.08 * (k - 1) + UP * y0, UP, nr, top - y0, (r1 + r0) * f, AR_MASS, droop=0.08 * (1 - 2 * (k % 2)), rows=3, flip=k == 1)
        for k in range(8):
            az, ph = a0 + 1.1 + k * GA, math.radians((72, 50, 30, 66, 44, 76, 56, 36)[k])
            lo, hi = ar_dome(sk, ph + 0.3, az, 0.8), ar_dome(sk, ph - 0.3, az, 0.84)
            d = unit(hi - lo)
            nr = dirh(az) * math.sin(ph) + UP * math.cos(ph)
            piece(mb, lo, d, unit(nr - d * np.dot(nr, d)), float(np.linalg.norm(hi - lo)) * 1.1, R * 0.78, AR_MASS, droop=0.16, rows=2, flip=k % 2 == 1)
        for i, t in enumerate(sk["tips"]):
            e1, e2 = perp(t["a"], dirh(t["az"]) + UP * 0.01)
            if i % 4 == 2:
                lf = t["leaves"][5]
                rad = e1 * math.cos(lf["az"]) + e2 * math.sin(lf["az"])
                d = unit(t["a"] * math.cos(lf["el"]) + rad * math.sin(lf["el"]))
                leaf1(mb, t["p"] * 0.9, d, unit(t["a"] - d * np.dot(t["a"], d)), lf["L"] * 2.4, lf["L"] * 1.1, mid_of(AR_LEAF, 0.3))
            if t["truss"]:
                c, r = t["p"] * 0.96, 0.03
                surf(mb, [[c - e1 * r, c + e2 * r], [c - e2 * r, c + e1 * r]], [[cuv(mid_of(AR_PETAL, 0.3, 0.7), fx, fy) for fx in (0, 1)] for fy in (0, 1)], hint=t["a"])
        return mb
    for mn in sk["mains"]:
        ts = np.linspace(0, 1, 5) if lod == "" else [0.0, 0.5, 1.0]
        pts, _ = cubic(mn["ctl"], ts)
        gtube(mb, pts, [mn["r"] * (1 - 0.45 * t) for t in ts], 5 if lod == "" else 3, AR_STEM if lod == "" else mid_of(AR_STEM, 0.5, 0.3), 0.0, 0.55)
    for i, t in enumerate(sk["tips"]):
        p, a = t["p"], t["a"]
        e1, e2 = perp(a, dirh(t["az"]) + UP * 0.01)
        if lod == "":
            gtube(mb, [t["ctl"][0], p], [0.0055, 0.0034], 3, AR_STEM, 0.45, 1.0)
        elif i % 2 == 0:
            strip(mb, t["ctl"][0], p, 0.009, unit(np.cross(p - t["ctl"][0], dirh(t["az"] + 1.57))), mid_of(AR_STEM, 0.5, 0.6))
        for j, lf in enumerate(t["leaves"]):
            rad = e1 * math.cos(lf["az"]) + e2 * math.sin(lf["az"])
            d = unit(a * math.cos(lf["el"]) + rad * math.sin(lf["el"]))
            nr = unit(a - d * np.dot(a, d))
            base = p - a * lf["back"] + rad * 0.003
            if lod == "":
                leaf4(mb, base, d, nr, lf["L"], lf["L"] * 0.4, AR_UNDER if lf["under"] else AR_LEAF, bend=lf["bend"], cup=0.5, rows=((0.0, 0.0), (0.45, 1.0), (1.0, 0.0)))
            elif j % 5 == 1:
                leaf1(mb, base, d, nr, lf["L"] * 1.5, lf["L"] * 0.8, mid_of(AR_LEAF, 0.5))
        for k, fl in enumerate(t["truss"] or []):
            rad = e1 * math.cos(fl["az"]) + e2 * math.sin(fl["az"])
            fd = unit(a * math.cos(fl["pol"]) + rad * math.sin(fl["pol"]))
            q = p + a * 0.006 + fd * 0.014
            f1, f2 = perp(fd, a + rad * 0.01)
            if lod == "":
                corolla(mb, q, fd, f1, fl["L"], fl["spin"])
            elif k % 2 == 0:  # a three-sided funnel, bigger for the ones left out
                rg = ring(q + fd * fl["L"] * 1.1, f1, f2, fl["L"] * 0.85, 3, fl["spin"])
                surf(mb, [[q] * 3, rg], [[cuv(mid_of(AR_PETAL, 0.4, 0.7), j / 3, f) for j in range(4)] for f in (0.0, 1.0)], wrap=True,
                     N=[[unit(x - q - fd * fl["L"] * 0.2) for x in rg]] * 2)
    for k in range(14):  # what is inside the outer leaves: more leaves, dark
        az, ph = a0 + k * GA, math.radians((74, 58, 36)[k % 3])
        lo, hi = ar_dome(sk, ph + 0.3, az, 0.78), ar_dome(sk, ph - 0.3, az, 0.8)
        d = unit(hi - lo)
        nr = dirh(az) * math.sin(ph) + UP * math.cos(ph)
        piece(mb, lo, d, unit(nr - d * np.dot(nr, d)), float(np.linalg.norm(hi - lo)) * 1.1, R * 0.66, AR_MASS, droop=0.16, rows=3 if lod == "" else 2, flip=k % 2 == 1)
    return mb


# ----------------------------------------------------------------------------------------------
# bilberry
# ----------------------------------------------------------------------------------------------
def bilberry_skel(seed, R, H, nstem, nberry):
    rng = np.random.default_rng(seed)
    on, a0 = fcoef(rng, (2, 3, 5), 0.18), rng.uniform(0, 6.28)
    stems, hang = [], []
    for i in range(nstem):
        q, az = math.sqrt((i + 0.5) / nstem), a0 + i * GA + rng.normal(0, 0.2)
        base = dirh(az) * R * 0.84 * q * (1 + fsum(on, az))
        h = H * (1.0 - 0.42 * q * q) * rng.uniform(0.8, 1.0)
        axis = unit(UP + dirh(az + rng.normal(0, 0.6)) * (0.08 + 0.34 * q) + rng.normal(0, 0.06, 3) * [1, 0, 1])
        nn, zig = 4, rng.uniform(0, 6.28)
        pts = [base + axis * h * j / nn + dirh(zig + j * 2.6) * 0.011 * (0 < j < nn) for j in range(nn + 1)]
        twigs = []
        for j in range(1, nn + 2):  # a twig from every joint; the stem's end forks into two
            node = pts[min(j, nn)]
            ta = zig + j * 2.6 + rng.normal(0, 0.3)
            el = math.radians(rng.uniform(18, 50) if j < nn else rng.uniform(40, 70))
            tl = h * rng.uniform(0.3, 0.5) * (1.12 - 0.13 * j)
            td = dirh(ta) * math.cos(el) + UP * math.sin(el)
            sw = unit(np.cross(UP, td))
            n = max(2, int(tl / 0.0145))
            leaves = []
            for k in range(n):  # the leaves alternate, held out flat to the light
                s = 1 if k % 2 else -1
                d = unit(td * 0.5 + sw * s * 0.85 + UP * rng.uniform(-0.1, 0.25))
                nr = UP + rng.normal(0, 0.22, 3)
                leaves.append(dict(p=node + td * tl * (k + 0.7) / n, d=d, nr=unit(nr - d * np.dot(nr, d)), L=rng.uniform(0.021, 0.028), var=int(rng.random() < 0.3)))
            d = unit(td + UP * 0.1)
            leaves.append(dict(p=node + td * tl, d=d, nr=unit(UP - d * np.dot(UP, d)), L=rng.uniform(0.02, 0.026), var=0))
            twigs.append(dict(a=node, b=node + td * tl, leaves=leaves))
            hang.append(node + td * tl * rng.uniform(0.3, 0.8) - UP * 0.011 + sw * rng.normal(0, 0.004))
        stems.append(dict(pts=pts, twigs=twigs, h=h, axis=axis, spin=rng.uniform(0, 3.14), var=int(rng.integers(2))))
    berries = [hang[int(i)] for i in rng.choice(len(hang), size=nberry, replace=False)]
    return dict(stems=stems, berries=berries, R=R, H=H, a0=a0)


def bilberry(sk, lod):
    mb = MeshBuilder()
    R, H = sk["R"], sk["H"]
    for i, st in enumerate(sk["stems"]):
        pts, h = st["pts"], st["h"]
        if lod == "":
            gtube(mb, pts, [0.0029 - 0.0003 * j for j in range(len(pts))], 3, BB_STEM, 0.0, 0.8)
            for tw in st["twigs"]:
                e1, _ = perp(unit(tw["b"] - tw["a"]), UP + dirh(i) * 0.3)
                strip(mb, tw["a"], tw["b"], 0.0024, e1, BB_STEM, 0.5, 1.0)
                for lf in tw["leaves"]:
                    piece(mb, lf["p"], lf["d"], lf["nr"], lf["L"], lf["L"] * 0.64, BB_LEAF[lf["var"]], droop=0.16, rows=2)
            continue
        if lod == "_far" and i % 2:
            continue
        e1, e2 = perp(st["axis"], dirh(st["spin"]))
        t0 = len(mb.tris)
        if lod == "_mid":
            # The stem a thread; its twigs and leaves one side of a spray (airy at its outer edge), the leaves the
            # size the full model's are and no more of them in all: the full model is mostly air, and so is this.
            # On every third stem another lying out on top.
            strip(mb, pts[0], pts[2], 0.005, e1, mid_of(BB_STEM, 0.5, 0.3))
            fxr = ((0.0, 0.56), (0.44, 1.0))[(i // 2) % 2]
            piece(mb, pts[0] + st["axis"] * h * 0.14 + (e2, e1)[i % 2] * h * 0.37 * (fxr[0] + fxr[1] - 1), st["axis"], (e1, e2)[i % 2], h * 1.1, h * 0.37, BB_SPRAY[st["var"]], droop=0.12, rows=3, fxr=fxr)
            t0 = len(mb.tris) - 4
            if i % 3 == 0:
                top = unit(e1 + st["axis"] * 0.25)
                piece(mb, pts[-1] - top * h * 0.4, top, unit(st["axis"] - top * np.dot(st["axis"], top)), h * 0.75, h * 0.3, BB_SPRAY[1 - st["var"]], droop=0.2, rows=2, fxr=(0.3, 0.7))
        else:
            piece(mb, pts[0] + st["axis"] * h * 0.14, st["axis"], e1, h * 1.6, h * 0.96, BB_SPRAY[st["var"]], droop=0.1, rows=2)
        for t in range(t0, len(mb.tris)):  # (lit as the leaves in it are, which lie flat to the sky, not as the sheet stands)
            mb.nrm[t] = [tuple(unit(np.array(n) * 0.6 + UP)) for n in mb.nrm[t]]
    if lod == "":
        for c in sk["berries"]:
            ball(mb, c, 0.0058, BB_BERRY)
    for k in range(8):  # low inside the patch: more of it, at all slants
        az, tilt = sk["a0"] + k * math.pi / 4 + 0.3 * math.sin(k * 2.7), 0.35 + 0.25 * (1 + math.sin(k * 1.9 + 1.0))
        d = dirh(az) * math.cos(tilt) + UP * math.sin(tilt)
        piece(mb, dirh(az) * R * (0.05 + 0.1 * (k % 3)) + UP * 0.01, d, UP * math.cos(tilt) - dirh(az) * math.sin(tilt), R * (0.5 + 0.12 * (k % 3)), R * 0.5, BB_SPRAY[k % 2],
              droop=0.2 + 0.1 * (k % 2), rows=2, flip=k % 3 == 0)
    return mb


# ----------------------------------------------------------------------------------------------
# moss campion, mountain avens
# ----------------------------------------------------------------------------------------------
def campion_skel(seed, R, H, nflower):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, H, nbump=5, lob=0.09, power=0.55, low=0.62)
    sun, flowers = rng.uniform(0, 6.28), []
    while len(flowers) < nflower:  # thickest on its top and its sunny side
        q, th = 0.88 * math.sqrt(rng.random()), rng.uniform(0, 6.28)
        if rng.random() < (1 - 0.55 * q) * (0.62 + 0.38 * math.cos(th - sun)) * 1.2:
            flowers.append(dict(q=q, th=th, r=rng.uniform(0.0056, 0.0072), spin=rng.uniform(0, 6.28), tilt=rng.normal(0, 0.22, 3)))
    return dict(m=m, flowers=flowers)


def campion(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (28, [0.0, 0.14, 0.28, 0.42, 0.56, 0.68, 0.79, 0.88, 0.94]), "_mid": (14, [0.0, 0.3, 0.55, 0.78, 0.94]), "_far": (7, [0.0, 0.55, 0.94])}[lod]
    m.shell(mb, CA_CUSHION if lod == "" else mid_of(CA_CUSHION, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.085, 0.1))
    m.fringe(mb, [CA_FRINGE], 18, lod, q0=0.86, reach=(1.01, 1.06))
    for i, fl in enumerate(sk["flowers"]):
        if (lod == "_mid" and i % 3) or (lod == "_far" and i % 6):
            continue
        p = m.pt(fl["q"], fl["th"])
        n = unit(m.normal(p) + fl["tilt"])
        e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.01)
        if lod == "":  # five petals, each widening from the eye to its notched end, the flower a shallow funnel
            c, rf = p + n * 0.0025, fl["r"]
            for k in range(5):
                a = k * 2 * math.pi / 5
                e = lambda t: e1 * math.cos(t) + e2 * math.sin(t)
                tri3(mb, [c, c + e(a - 0.4) * rf + n * rf * 0.45, c + e(a + 0.4) * rf + n * rf * 0.45], [cuv(CA_PETAL, 0.5, 0.0), cuv(CA_PETAL, 0.0, 1.0), cuv(CA_PETAL, 1.0, 1.0)],
                     [unit(n - e(a) * 0.3)] * 3)
        elif lod == "_far":  # a fleck of pink
            rf, cell, n = fl["r"] * 2.1, mid_of(CA_PETAL, 0.3, 0.6), m.normal(p)
            e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.01)
            tri3(mb, [p + n * 0.003 + (e1 * math.cos(a) + e2 * math.sin(a)) * rf for a in (0.0, 2.1, 4.2)], [cuv(cell, 0, 0), cuv(cell, 1, 0), cuv(cell, 0.5, 1)], [n] * 3)
        else:  # (the whole flower looked down on, bigger for the ones left out)
            rf, cell = fl["r"] * 1.8, CA_FLOWER
            c = p + n * 0.006
            surf(mb, [[c - e1 * rf - e2 * rf, c + e1 * rf - e2 * rf], [c - e1 * rf + e2 * rf, c + e1 * rf + e2 * rf]], [[cuv(cell, 0, 0), cuv(cell, 1, 0)], [cuv(cell, 0, 1), cuv(cell, 1, 1)]],
                 N=[[n, n], [n, n]])
    return mb


def dryas_skel(seed, R, nleaf, nflower):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, 0.05, nbump=6, lob=0.24, power=0.5, low=0.55)
    leaves = [dict(q=0.97 * math.sqrt(rng.random()), th=rng.uniform(0, 6.28), az=rng.uniform(0, 6.28), el=math.radians(rng.uniform(8, 48)), L=rng.uniform(0.023, 0.031)) for _ in range(nleaf)]
    flowers = [dict(q=0.82 * math.sqrt((k + 0.5) / nflower), th=k * GA + rng.normal(0, 0.3), h=rng.uniform(0.03, 0.085), lean=rng.normal(0, 0.16, 3) * [1, 0, 1], r=rng.uniform(0.0145, 0.018),
                    spin=rng.uniform(0, 6.28), cup=rng.uniform(0.15, 0.5)) for k in range(nflower)]
    return dict(m=m, leaves=leaves, flowers=flowers)


def dryas(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (22, [0.0, 0.2, 0.4, 0.58, 0.74, 0.86, 0.94]), "_mid": (12, [0.0, 0.4, 0.72, 0.94]), "_far": (7, [0.0, 0.6, 0.94])}[lod]
    m.shell(mb, DR_MAT if lod == "" else mid_of(DR_MAT, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.26, 0.3))
    m.fringe(mb, [DR_FRINGE], 20, lod, q0=0.78, reach=(1.06, 1.2))
    for i, lf in enumerate(sk["leaves"]):  # leaves standing off the mat
        if lod == "_far" or (lod == "_mid" and i % 5):
            continue
        p = m.pt(lf["q"], lf["th"])
        n = m.normal(p)
        e1, _ = perp(n, dirh(lf["az"]) + UP * 0.01)
        d = unit(e1 * math.cos(lf["el"]) + n * math.sin(lf["el"]))
        k = 1.0 if lod == "" else 1.7
        piece(mb, p + n * 0.002, d, unit(n - d * np.dot(n, d)), lf["L"] * k, lf["L"] * 0.52 * k, DR_LEAF, droop=0.2, rows=2)
    for i, fl in enumerate(sk["flowers"]):
        if lod == "_far" and i % 2:
            continue
        p = m.pt(fl["q"], fl["th"])
        ax = unit(UP + fl["lean"])
        c = p + ax * fl["h"]
        n = unit(ax + fl["lean"] * 0.8)
        e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.01)
        r = fl["r"]
        if lod == "":
            gtube(mb, [p, c], [0.0013, 0.001], 3, DR_STALK, 0.0, 1.0)
            for k in range(8):  # eight petals, cupped
                a = k * math.pi / 4
                e, sd = e1 * math.cos(a) + e2 * math.sin(a), e2 * math.cos(a) - e1 * math.sin(a)
                lift = lambda f: n * r * fl["cup"] * f * f
                b, md, tp = c + e * r * 0.16, c + e * r * 0.62 + lift(0.62), c + e * r * (1.0 if k % 2 else 0.93) + lift(1.0)
                surf(mb, [[b, b], [md - sd * r * 0.25, md + sd * r * 0.25], [tp, tp]],
                     [[cuv(DR_PETAL, 0.5, 0.0)] * 2, [cuv(DR_PETAL, 0.0, 0.6), cuv(DR_PETAL, 1.0, 0.6)], [cuv(DR_PETAL, 0.5, 1.0)] * 2],
                     N=[[n, n], [unit(n - sd * 0.35 - e * 0.2), unit(n + sd * 0.35 - e * 0.2)], [unit(n - e * 0.4)] * 2])
            disc(mb, c + n * 0.0005, n, r * 0.3, DR_CENTRE, 6, dome=r * 0.16, hint=e1, uvr=0.46)
        else:  # the whole flower looked down on, on its stalk
            k = 1.15 if lod == "_mid" else 1.3
            if lod == "_mid":
                strip(mb, p, c, 0.004, e1, mid_of(DR_STALK, 0.4))
            cell = DR_FLOWER if lod == "_mid" else mid_of(DR_FLOWER, 0.8)
            surf(mb, [[c - (e1 + e2) * r * k, c + (e1 - e2) * r * k], [c - (e1 - e2) * r * k, c + (e1 + e2) * r * k]], [[cuv(cell, 0, 0), cuv(cell, 1, 0)], [cuv(cell, 0, 1), cuv(cell, 1, 1)]],
                 N=[[n, n], [n, n]])
    return mb


# ----------------------------------------------------------------------------------------------
# houseleek
# ----------------------------------------------------------------------------------------------
def houseleek_skel(seed, nros, npebble):
    rng = np.random.default_rng(seed)
    sizes = [0.078, 0.062, 0.052, 0.043, 0.035, 0.028, 0.022, 0.018][:nros]
    ros = []
    for R in sizes:  # along the crack (it runs along X), the big one in the middle, the offsets crowding it
        for _ in range(200):
            c = np.array([rng.uniform(-0.2, 0.2), 0.0, rng.normal(0, 0.035)]) if ros else np.zeros(3)
            if all(np.linalg.norm(c - o["c"]) > (R + o["R"]) * 0.82 for o in ros) and (not ros or min(np.linalg.norm(c - o["c"]) - (R + o["R"]) for o in ros) < 0.02):
                break
        away = unit(c - np.mean([o["c"] for o in ros], axis=0) + [1e-6, 0, 0]) if ros else np.zeros(3)
        n = int(20 + 330 * R)
        ros.append(dict(c=c, R=R, axis=unit(UP + away * 0.3 + rng.normal(0, 0.08, 3) * [1, 0, 1]), n=n, spin=rng.uniform(0, 6.28), jit=rng.normal(0, 1, (n, 3))))
    rocks = []
    for s in (-1, 1):  # the two stones it is between
        st = stone_new(rng, rng.uniform(0.24, 0.3), flatness=(0.3, 0.38), kind=0 if s < 0 else 2)
        st["yaw"], st["sink"], st["sc"][2] = rng.normal(0, 0.15), 0.5, st["sc"][0] * 0.42
        st["pos"] = np.array([rng.normal(0, 0.03), 0.0, s * (0.07 + st["sc"][2] * 0.8)])
        rocks.append(st)
    grit = []
    for _ in range(npebble):
        st = stone_new(rng, rng.uniform(0.014, 0.04), flatness=(0.5, 0.8), ncut=(3, 6), kind=int(rng.choice([0, 0, 1, 2])))
        st["pos"] = np.array([rng.uniform(-0.24, 0.24), 0.0, rng.normal(0, 0.045)])
        grit.append(st)
    return dict(ros=ros, rocks=rocks, grit=grit)


def houseleek(sk, lod):
    mb = MeshBuilder()
    P = [[np.array([x, 0.003 + 0.004 * (i == 1 and j == 1), z]) for j, x in enumerate((-0.27, 0.0, 0.27))] for i, z in enumerate((-0.13, 0.0, 0.13))]  # the grit and soil in the crack
    if lod == "_far":
        P = [[P[0][0], P[0][2]], [P[2][0], P[2][2]]]
    nn = len(P) - 1
    surf(mb, P, [[cuv(GRAVEL, j / nn, i / nn) for j in range(nn + 1)] for i in range(nn + 1)], hint=UP)
    for st in sk["rocks"]:
        stone(mb, st, lod, big=0.1)
    for i, st in enumerate(sk["grit"]):
        if lod == "" or (lod == "_mid" and i % 2 == 0):
            stone(mb, st, "_mid" if lod == "" else "_far")
    for ro in sk["ros"]:
        c, R, ax = ro["c"] + UP * 0.004, ro["R"], ro["axis"]
        e1, e2 = perp(ax, dirh(ro["spin"]))
        if lod == "_far":
            disc(mb, c + ax * R * 0.1, ax, R * 1.05, HL_ROSETTE, 5, dome=R * 0.4, a0=ro["spin"], hint=e1, uvr=0.47)
            continue
        n = ro["n"]
        for k in range(n):  # from the heart (upright, shut) out to the oldest leaves (lying out flat)
            if lod == "_mid" and k % 2 == 0:
                continue
            f = k / (n - 1)
            a = k * GA
            rad = e1 * math.cos(a) + e2 * math.sin(a)
            el = math.radians(76 - 62 * f ** 0.6 + 5 * ro["jit"][k][0])
            L = R * (0.46 + 0.56 * f) * (1 + 0.05 * ro["jit"][k][1])
            d = rad * math.cos(el) + ax * math.sin(el)
            nr = ax * math.cos(el) - rad * math.sin(el)
            base = c + rad * R * 0.07 * f + ax * R * 0.3 * (1 - f) ** 1.5
            cell = HL_LEAF[1 if f > 0.7 else 0]
            if lod == "":
                fleshy(mb, base, d, nr, L, L * (0.66 - 0.14 * f), cell, bend=0.14)
            else:
                leaf4(mb, base, d, nr, L, L * 0.85, mid_of(cell, 0.7), bend=0.14, cup=-0.3, rows=((0.0, 0.0), (0.55, 1.0), (1.0, 0.0)))
    return mb


# ----------------------------------------------------------------------------------------------
# dwarf juniper
# ----------------------------------------------------------------------------------------------
def juniper_skel(seed, R, H, nmain, nsprig, nberry):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, H, nbump=7, lob=0.2, power=0.5, low=0.5)
    mains = []
    for k in range(nmain):  # branches along the ground from the middle, turning up at their ends
        az, pts = k * 2 * math.pi / nmain + rng.normal(0, 0.2), []
        for j in range(5):
            q = 0.04 + 0.8 * j / 4 * rng.uniform(0.8, 1.0)
            p = m.pt(q, az + 0.25 * math.sin(j * 1.3 + k))
            pts.append(np.array([p[0], max(0.012, p[1] * (0.2 + 0.14 * j)), p[2]]))
        mains.append(dict(pts=pts, radii=[0.013 - 0.002 * j for j in range(5)]))
    sprigs = []
    for i in range(nsprig):
        q, th = 0.99 * math.sqrt((i + 0.5) / nsprig), i * GA + rng.normal(0, 0.15)
        p = m.pt(q, th, k=0.8)
        n, out = m.normal(p), dirh(math.atan2(p[2], p[0]))
        d = unit(n * rng.uniform(0.5, 1.0) + out * rng.uniform(0.3, 1.1) * (0.4 + q) + rng.normal(0, 0.25, 3)) if q < 0.86 else unit(out + UP * rng.uniform(-0.05, 0.4) + rng.normal(0, 0.2, 3))
        sprigs.append(dict(p=p + UP * (0.012 if q > 0.86 else 0.0), d=d, L=rng.uniform(0.095, 0.145), var=int(rng.integers(3)), spin=rng.uniform(0, 6.28), bend=rng.uniform(-0.12, 0.1)))
    berries = [sprigs[int(i)] for i in rng.choice(nsprig * 2 // 3, size=nberry, replace=False)]
    berries = [b["p"] + b["d"] * b["L"] * rng.uniform(0.25, 0.6) + rng.normal(0, 0.006, 3) for b in berries]
    return dict(m=m, mains=mains, sprigs=sprigs, berries=berries)


def juniper(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (18, [0.0, 0.25, 0.5, 0.72, 0.9, 1.0]), "_mid": (12, [0.0, 0.4, 0.75, 1.0]), "_far": (8, [0.0, 0.5, 0.85, 1.0])}[lod]
    m.shell(mb, JN_MAT if lod == "" else mid_of(JN_MAT, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.3, 0.3), k=0.72 if lod != "_far" else 0.95, rim=0.95)
    if lod == "":
        for mn in sk["mains"]:
            gtube(mb, mn["pts"], mn["radii"], 4, JN_STEM, 0.0, 1.0)
        for c in sk["berries"]:
            ball(mb, c, 0.0042, JN_BERRY)
    step = {"": 1, "_mid": 4, "_far": 20}[lod]
    for i, sp in enumerate(sk["sprigs"]):
        if i % step:
            continue
        k = {"": 1.0, "_mid": 1.55, "_far": 2.6}[lod]
        e1, e2 = perp(sp["d"], dirh(sp["spin"]) + UP * 0.01)
        base, L = sp["p"] - sp["d"] * 0.012 * k, sp["L"] * k
        piece(mb, base, sp["d"], e1, L, L * 0.58, JN_SPRIG[sp["var"]], droop=sp["bend"], rows=3 if lod == "" else 2)
        if lod != "_far":
            piece(mb, base, sp["d"], e2, L, L * 0.58, JN_SPRIG[(sp["var"] + 1) % 3], droop=0.0, rows=2)
    return mb


# ----------------------------------------------------------------------------------------------
# under the spruces: cones, twigs, needles; a dead limb
# ----------------------------------------------------------------------------------------------
def cone_skel(seed, R, ncone, ntwig):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, 0.012, nbump=4, lob=0.2, power=0.5, low=0.6)
    cones = []
    while len(cones) < ncone:
        c = dirh(rng.uniform(0, 6.28)) * R * 0.78 * math.sqrt(rng.random())
        if all(np.linalg.norm(c - o["c"]) > 0.075 for o in cones):
            L = rng.uniform(0.105, 0.16)
            cones.append(dict(c=c, yaw=rng.uniform(0, 6.28), L=L, r=L * rng.uniform(0.15, 0.185), bend=rng.normal(0, 0.05), pitch=rng.uniform(0.15, 0.4) if rng.random() < 0.15 else 0.0,
                              var=int(rng.random() < 0.35), roll=rng.uniform(0, 6.28)))
    twigs = []
    for _ in range(ntwig):
        p, hd, L = dirh(rng.uniform(0, 6.28)) * R * 0.7 * math.sqrt(rng.random()), rng.uniform(0, 6.28), rng.uniform(0.14, 0.38)
        r0 = 0.0028 + 0.006 * L
        pts, subs = [p + UP * (r0 + 0.008)], []
        for j in range(4):
            hd += rng.normal(0, 0.2)
            pts.append(pts[-1] + dirh(hd) * L / 4)
            if j < 3 and rng.random() < 0.7:
                ba = hd + rng.choice([-1, 1]) * rng.uniform(0.6, 1.0)
                subs.append((pts[-1], pts[-1] + dirh(ba) * L * rng.uniform(0.2, 0.4) + UP * rng.uniform(0.0, 0.02)))
        twigs.append(dict(pts=pts, radii=[r0 * (1 - 0.18 * j) for j in range(5)], subs=subs))
    return dict(m=m, cones=cones, twigs=twigs)


def cone(mb, cn, y0, lod):
    """A Norway spruce cone lying: long, blunt at its stalk, drawn in to its tip, its rings set half a scale round
    from each other and in and out, so that its outline is of scales."""
    fwd, r = dirh(cn["yaw"]), cn["r"]
    side = np.array([-fwd[2], 0.0, fwd[0]])
    ax = unit(fwd * math.cos(cn["pitch"]) + UP * math.sin(cn["pitch"]))
    mid = cn["c"] + UP * (y0 + r * 0.96 + 0.5 * cn["L"] * math.sin(cn["pitch"]))
    at = lambda t: mid + ax * (t - 0.5) * cn["L"] + side * cn["bend"] * cn["L"] * (4 * t * (1 - t) - 0.6)
    rad = lambda t: r * (min(1.0, 0.45 + 3.2 * t) * (1 - max(0.0, t - 0.45) ** 1.8 * 2.2))
    cell = CONE[cn["var"]] if lod == "" else mid_of(CONE[cn["var"]], 0.5 if lod == "_mid" else 0.3)
    if lod == "_far":  # a ridge
        a, b, top = at(0.04), at(0.96), UP * r * 0.75
        surf(mb, [[a - side * r - top, a + top, a + side * r - top], [b - side * r * 0.5 - top, b + top * 0.6, b + side * r * 0.5 - top]],
             [[cuv(cell, f, g) for f in (0.0, 0.5, 1.0)] for g in (0.0, 1.0)], hint=UP)
        return
    sides, ts = (8, [0.0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.93, 1.0]) if lod == "" else (5, [0.0, 0.22, 0.7, 1.0])
    e1, e2 = perp(ax, UP)
    P, UV, Nn = [], [], []
    for i, t in enumerate(ts):
        end = i == 0 or i == len(ts) - 1
        rr = 0.0 if end else rad(t) * (1.05 if i % 2 else 0.95)
        a0 = cn["roll"] + (math.pi / sides if i % 2 else 0.0)
        P.append(ring(at(t), e1, e2, rr, sides, a0))
        Nn.append([-ax if i == 0 else ax] * sides if end else [p - at(t) for p in P[-1]])
        UV.append([cuv(cell, (j + 0.5 * (i % 2)) / (sides + 0.5), t) for j in range(sides + 1)])
    surf(mb, P, UV, hint=Nn, wrap=True)


def cones(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (20, [0.0, 0.3, 0.55, 0.78]), "_mid": (10, [0.0, 0.45, 0.78]), "_far": (7, [0.0, 0.78])}[lod]
    m.shell(mb, NEEDLES if lod == "" else mid_of(NEEDLES, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.2, 0.2), lift=0.002)
    m.fringe(mb, NEEDLE_FRINGE, 20, lod, q0=0.7, reach=(1.06, 1.25))
    for cn in sk["cones"]:
        cone(mb, cn, float(m.height(cn["c"][0], cn["c"][2])), lod)
    for tw in sk["twigs"]:
        if lod == "":
            gtube(mb, tw["pts"], tw["radii"], 4, TWIG, 0.0, 1.0, close=True)
            for a, b in tw["subs"]:
                gtube(mb, [a, b], [tw["radii"][2] * 0.7, 0.001], 3, TWIG, 0.2, 0.8, close=True)
        elif lod == "_mid":
            gtube(mb, tw["pts"][::2], [x * 1.3 for x in tw["radii"][::2]], 3, mid_of(TWIG, 0.5), 0.0, 1.0, close=True)
    return mb


def limb_skel(seed, L, nbranch):
    rng = np.random.default_rng(seed)
    n = 13
    wob = fcoef(rng, (1, 2, 3), 0.035 * L)
    radii = [0.036 * (1 - 0.8 * i / (n - 1)) + 0.004 for i in range(n)]
    pts = [np.array([L * (i / (n - 1) - 0.5), radii[i] + 0.035 * (i / (n - 1)) ** 2, sum(a * math.cos(k * math.pi * i / (n - 1) + p) for k, a, p in wob)]) for i in range(n)]
    branches = []
    for k in range(nbranch):
        t = 0.08 + 0.84 * (k + rng.uniform(-0.48, 0.48)) / (nbranch - 1)
        i = min(int(t * (n - 1)), n - 2)
        f = t * (n - 1) - i
        b0, fwd = pts[i] * (1 - f) + pts[i + 1] * f, unit(pts[i + 1] - pts[i])
        sw = np.array([-fwd[2], 0.0, fwd[0]])
        up, s = k % 4 == 2, 1 if k % 2 else -1  # (most lie out on the ground each side: it fell on them; a few stand)
        stub = rng.random() < 0.22  # (some snapped short when it came down)
        ln = L * rng.uniform(0.1, 0.34) * (1.15 - 0.6 * t) * (0.6 if up else 1.0) * (0.3 if stub else 1.0)
        hd = unit(fwd * rng.uniform(0.2, 0.9) + sw * s * (0.35 if up else 1.0)) * [1, 0, 1]
        rb = 0.011 * (1 - 0.5 * t) + 0.003
        bpts, brad = [], []
        for j in range(5):
            g = j / 4
            p = b0 + hd * ln * g + np.cross(hd, UP) * rng.normal(0, 0.012) * (j > 0)
            rj = rb * (1 - 0.65 * g) + 0.0015
            p[1] = b0[1] + ln * 0.8 * g * (1 - 0.3 * g) if up else max(rj + 0.001, b0[1] * (1 - 2.2 * g))
            bpts.append(p)
            brad.append(rj)
        twigs = []
        for q in range(0 if stub else int(rng.integers(4, 7))):
            g = rng.uniform(0.25, 0.98)
            j = min(int(g * 4), 3)
            base = bpts[j] + (bpts[j + 1] - bpts[j]) * (g * 4 - j)
            dn = unit(hd * 0.6 + np.cross(UP, hd) * (1 if q % 2 else -1) * 0.8 + UP * (0.2 if up else 0.0))
            tl = rng.uniform(0.07, 0.16) * (1.1 - 0.5 * g)
            end = base + dn * tl
            if not up:
                end[1] = 0.005
            twigs.append(dict(a=base, b=end, r=brad[j] * 0.55, spray=rng.random() < 0.62, L=rng.uniform(0.12, 0.2), var=int(rng.integers(2)), d=dn))
        twigs.append(dict(a=bpts[3], b=bpts[4], r=0.0, spray=not stub and rng.random() < 0.8, L=rng.uniform(0.14, 0.22), var=int(rng.integers(2)), d=unit(bpts[4] - bpts[3])))
        branches.append(dict(pts=bpts, radii=brad, twigs=twigs, up=up))
    return dict(pts=pts, radii=radii, branches=branches)


def limb(sk, lod):
    mb = MeshBuilder()
    pts, radii = sk["pts"], sk["radii"]
    if lod == "":  # (the bark is laid on three times along it, turned about each time)
        for a, (v0, v1) in zip((0, 4, 8), ((0.0, 1.0), (1.0, 0.0), (0.0, 1.0))):
            gtube(mb, pts[a:a + 5], radii[a:a + 5], 8, LIMB_BARK, v0, v1, close=a == 8)
        disc(mb, pts[0], unit(pts[0] - pts[1]), radii[0], mid_of(TWIG, 0.4), 8, dome=0.004, hint=UP)  # where it tore off
    elif lod == "_mid":
        gtube(mb, pts[::3], radii[::3], 4, mid_of(LIMB_BARK, 0.6), 0.0, 1.0, close=True)
    else:
        gtube(mb, pts[::6], radii[::6], 3, mid_of(LIMB_BARK, 0.3), 0.0, 1.0, close=True)
    nsp = 0
    for bi, br in enumerate(sk["branches"]):
        if lod == "":
            gtube(mb, br["pts"], br["radii"], 4, TWIG, 0.0, 1.0, close=True)
        elif lod == "_mid":
            gtube(mb, br["pts"][::2], [r * 1.2 for r in br["radii"][::2]], 3, mid_of(TWIG, 0.5), 0.0, 1.0, close=True)
        else:
            strip(mb, br["pts"][0], br["pts"][4], br["radii"][0] * 1.5, UP if not br["up"] else np.array([0.0, 0.0, 1.0]), mid_of(TWIG, 0.3))
        for ti, tw in enumerate(br["twigs"]):
            if tw["r"] > 0:
                if lod == "":
                    gtube(mb, [tw["a"], tw["b"]], [tw["r"], tw["r"] * 0.5], 3, TWIG, 0.2, 0.7, close=True)
                elif lod == "_mid" and ti % 2 == 0:
                    strip(mb, tw["a"], tw["b"], tw["r"] * 2.6, UP if not br["up"] else np.cross(tw["d"], UP), mid_of(TWIG, 0.5))
            if not tw["spray"]:
                continue
            nsp += 1
            if lod == "_far" and nsp % 4:
                continue
            k = 1.0 if lod != "_far" else 1.6
            d = tw["d"]
            nr = UP if not br["up"] else unit(np.cross(d, np.cross(UP, d)) + dirh(bi) * 0.5)
            nr = unit(nr - d * np.dot(nr, d))
            base = tw["a"] + (tw["b"] - tw["a"]) * 0.3 + UP * 0.004
            piece(mb, base, d, nr, tw["L"] * k, tw["L"] * 0.56 * k, DEAD_SPRAY[tw["var"]], droop=0.04, rows=3 if lod == "" else 2)
            if lod == "":
                piece(mb, base, d, np.cross(d, nr), tw["L"], tw["L"] * 0.56, DEAD_SPRAY[1 - tw["var"]], droop=0.0, rows=2)
    return mb


# ----------------------------------------------------------------------------------------------
# scree, cobbles
# ----------------------------------------------------------------------------------------------
def scree_skel(seed, R, n, rock):
    rng = np.random.default_rng(seed)
    sizes = sorted(0.05 * 5.0 ** (rng.random(n) ** 1.5), reverse=True)  # 5 to 25 cm: a few big, many small
    stones = []
    for s in sizes:
        for _ in range(80):
            p = dirh(rng.uniform(0, 6.28)) * (R - 0.4 * s) * rng.random() ** 0.7
            if all(np.linalg.norm(p - o["pos"]) > (s + o["size"]) * 0.34 for o in stones):
                t = rng.random()
                st = stone_new(rng, s, kind=2 if t < 0.25 else (rock if t < 0.9 else (3 if rock == 1 else 1)))
                st["pos"] = p
                stones.append(st)
                break
    return dict(stones=stones)


def scree(sk, lod):
    mb = MeshBuilder()
    sts = sk["stones"]
    keep = set(range(len(sts)))
    if lod == "_far":  # the biggest, and whichever lie outermost
        keep = set(range(min(14, len(sts)))) | {int(np.argmax([s * st["pos"][a] for st in sts])) for a in (0, 2) for s in (-1, 1)}
    for i, st in enumerate(sts):
        if i in keep:
            stone(mb, st, lod)
    return mb


def cobble_skel(seed, D, hk, cell):
    rng = np.random.default_rng(seed)
    sc = np.array([D / 2, D / 2 * hk, D / 2 * rng.uniform(0.74, 0.9)])
    return dict(sc=sc, lumps=[(rng.normal(0, 1, 3) * rng.uniform(1.4, 2.8), rng.uniform(0.04, 0.085), rng.uniform(0, 6.28)) for _ in range(6)],
                planes=[(unit(rng.normal(0, 1, 3) + UP * 0.3), rng.uniform(0.8, 0.93)) for _ in range(4)], yaw=rng.uniform(0, 6.28), cy=sc[1] * 0.42, cell=cell)


def cobble_pt(sk, phi, th):
    d = np.array([math.sin(phi) * math.cos(th), math.cos(phi), math.sin(phi) * math.sin(th)])
    p = d * (1 + sum(a * math.cos(float(np.dot(w, d)) + ph) for w, a, ph in sk["lumps"]))
    for n, dd in sk["planes"]:  # (worn flats)
        p = p - n * max(float(np.dot(p, n)) - dd, 0.0)
    p = p * sk["sc"]
    c, s = math.cos(sk["yaw"]), math.sin(sk["yaw"])
    return np.array([p[0] * c + p[2] * s, p[1] + sk["cy"], -p[0] * s + p[2] * c])


def cobble_grid(sk, N, nr):
    """The cobble's surface as rings of points from its top down to the ground, how far down it each point is (0 to
    1 on the longest way down), and that longest way's length."""
    P = []
    for j in range(N):
        th = 2 * math.pi * j / N
        lo, hi = math.pi / 2, math.pi  # where this side of it goes into the ground
        for _ in range(26):
            md = 0.5 * (lo + hi)
            lo, hi = (md, hi) if cobble_pt(sk, md, th)[1] > 0 else (lo, md)
        P.append([cobble_pt(sk, lo * (i / (nr - 1)) ** 0.9, th) for i in range(nr)])
    P = [[P[j][i] for j in range(N)] for i in range(nr)]
    for p in P[-1]:
        p[1] = 0.0
    run = np.cumsum([[0.0] * N] + [[float(np.linalg.norm(P[i][j] - P[i - 1][j])) for j in range(N)] for i in range(1, nr)], axis=0)
    return P, run / run[-1].max(), float(run[-1].max())


def cobble(sk, lod):
    mb = MeshBuilder()
    N, nr = {"": (28, 11), "_mid": (16, 8), "_far": (10, 4)}[lod]
    P, run, _ = cobble_grid(sk, N, nr)
    UV = [[cuv(sk["cell"], 0.5 + 0.48 * run[i][j % N] * math.cos(2 * math.pi * j / N), 0.5 + 0.48 * run[i][j % N] * math.sin(2 * math.pi * j / N)) for j in range(N + 1)] for i in range(nr)]
    surf(mb, P, UV, hint=UP, wrap=True)
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "alpenrosegeo_0": (alpenrose_skel, alpenrose, 8101, dict(R=0.5, H=0.78, nmain=7, nshoot=56, ntruss=10)),
    "alpenrosegeo_1": (alpenrose_skel, alpenrose, 8112, dict(R=0.44, H=0.52, nmain=6, nshoot=46, ntruss=7)),
    "bilberrygeo_0": (bilberry_skel, bilberry, 8201, dict(R=0.4, H=0.29, nstem=30, nberry=22)),
    "bilberrygeo_1": (bilberry_skel, bilberry, 8212, dict(R=0.38, H=0.2, nstem=28, nberry=10)),
    "campiongeo_0": (campion_skel, campion, 8301, dict(R=0.19, H=0.1, nflower=210)),
    "dryasgeo_0": (dryas_skel, dryas, 8401, dict(R=0.27, nleaf=330, nflower=20)),
    "houseleekgeo_0": (houseleek_skel, houseleek, 8501, dict(nros=7, npebble=22)),
    "junipergeo_0": (juniper_skel, juniper, 8601, dict(R=0.55, H=0.3, nmain=9, nsprig=330, nberry=16)),
    "conegeo_0": (cone_skel, cones, 8701, dict(R=0.4, ncone=11, ntwig=5)),
    "conegeo_1": (cone_skel, cones, 8712, dict(R=0.38, ncone=7, ntwig=7)),
    "limbgeo_0": (limb_skel, limb, 8801, dict(L=2.1, nbranch=19)),
    "screegeo_0": (scree_skel, scree, 8901, dict(R=0.58, n=40, rock=0)),
    "screegeo_1": (scree_skel, scree, 8912, dict(R=0.55, n=38, rock=1)),
    "cobblegeo_0": (cobble_skel, cobble, 9001, dict(D=0.56, hk=0.6, cell=GRANITE[0])),
    "cobblegeo_1": (cobble_skel, cobble, 9012, dict(D=0.36, hk=0.7, cell=GRANITE[1])),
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


ATLASES = {ATLAS: build_alpinegeo_textures}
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
                pos = bu.accessor(j, b, pr["attributes"]["POSITION"]).astype(np.float64)  # (but under the middle of a cobble, a cushion, a mat)
                f = np.clip(((pos[:, [0, 2]] - box[""][[0, 2]]) / (box[""][[3, 5]] - box[""][[0, 2]]) * 3).astype(int), 0, 2)
                low = [pos[(f[:, 0] == a) & (f[:, 1] == c), 1].min() for a in range(3) for c in range(3)
                       if ((f[:, 0] == a) & (f[:, 1] == c)).sum() >= 3 and not (name.startswith(MOUND) and a == 1 and c == 1)]
                if box[lod][1] != 0.0 or max(low) > 0.015:
                    ok = False
                    print("   FAIL: %s%s does not lie on the ground: lowest points by ninth %s" % (name, lod, np.round(low, 3).tolist()))
        s = box[""][3:] - box[""][:3]
        print("%-16s %.2f x %.2f x %.2f m (x, y, z), all three levels%s" % (name, *s, " (the far one inside it: %.2f x %.2f x %.2f m)" % tuple(box["_far"][3:] - box["_far"][:3]) if name.startswith(INSIDE) else ""))
    # What they are for: the alpenrose's flowers rose-red and its leaves dark; the bilberry a fresher green; the
    # campion pink; the avens white; the needles brown; the stone grey; the map lichen yellow-green on the granite.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    ap, al, bl = wg.cell_mean(AR_PETAL, alb, mask), wg.cell_mean(AR_LEAF, alb, mask), cells_mean(BB_LEAF, alb, mask)
    cp, dp, nd = wg.cell_mean(CA_PETAL, alb, mask), wg.cell_mean(DR_PETAL, alb, mask), wg.cell_mean(NEEDLES, alb, mask)
    rk, gr = cells_mean(ROCK[:2], alb, mask), cells_mean(GRANITE, alb, mask)
    g = [int(c) for c in GRANITE[0]]
    cell = alb[g[1]:g[3], g[0]:g[2]]
    lichen = (cell[..., 1] > 95) & (cell[..., 1] - cell[..., 2] > 28) & (cell[..., 0] - cell[..., 2] > 20)  # (dull yellow-green; the stone is grey)
    lichen = lichen.sum() / (lichen | (cell.mean(-1) > 110)).sum()  # (of the stone: the cell's corners, past where it meets the ground, are soil)
    for what, m, good in (("alpenrose flower", ap, ap[0] > 190 and ap[1] < 100 and ap[2] > ap[1]), ("alpenrose leaf", al, al[1] > al[0] * 1.3 and al.sum() < 260),
                          ("bilberry leaf", bl, bl[1] > bl[0] * 1.3 and bl[1] > al[1] * 1.4), ("campion petal", cp, cp[0] > 210 and cp[2] > cp[1] * 1.2),
                          ("avens petal", dp, dp.min() > 225), ("spruce needles", nd, nd[0] > nd[1] * 1.2 > nd[2] * 1.5),
                          ("scree stone", rk, np.ptp(rk) < 16 and 120 < rk.mean() < 190), ("granite and lichen", gr, np.ptp(gr[:2]) < 14 and 0.003 < lichen < 0.08)):
        print("%-18s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    print("map lichen covers %.1f%% of the first cobble's skin above the soil" % (100 * lichen))
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"alpenrosegeo": (-58, 16), "bilberrygeo": (-58, 20), "campiongeo": (-58, 24), "dryasgeo": (-58, 28), "houseleekgeo": (-80, 36), "junipergeo": (-58, 20),
        "conegeo": (-58, 34), "limbgeo": (-80, 30), "screegeo": (-58, 28), "cobblegeo": (-58, 20)}
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("alpenrosegeo_0", "alpenrosegeo_1"), 14, 0.1), (("bilberrygeo_0", "bilberrygeo_1"), 18, 0.08), (("campiongeo_0", "houseleekgeo_0"), 26, 0.05),
    (("dryasgeo_0", "junipergeo_0"), 22, 0.08), (("conegeo_0", "conegeo_1"), 34, 0.06), (("limbgeo_0",), 30, 0.1), (("screegeo_0", "screegeo_1"), 28, 0.08),
    (("cobblegeo_0", "cobblegeo_1"), 20, 0.08),
]


def alpine(sc):
    """Thin dark mountain soil under them, not the woods' leaf mould."""
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.1, 0.09, 0.065, 1)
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
        path = "/tmp/alpinegeo_row_%s.png" % kinds[0]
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
        build_alpinegeo_textures()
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
        bu.PLANTS, wg.woodland = PLANTS, alpine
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
