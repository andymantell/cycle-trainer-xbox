# build_medgeo.py - the small things of a Mediterranean field edge, verge and garrigue (the Val d'Orcia's clay hills,
# Provence's lavender country) as real geometry, for where the rider is close enough (1 to 10 m, at a cyclist's eye
# height) to see a picture on a card for what it is. After photographs of each (iNaturalist, Tuscany and Provence):
#   poppygeo_0/1        corn poppy (Papaver rhoeas): bristly stems, each with one scarlet flower of four crumpled
#                       petals (a dark blotch at each one's foot, the dark stamens round a green capsule), or a
#                       nodding bud, or a ribbed seed capsule under its rayed lid; cut leaves low down. _0 a clump,
#                       to 60 cm; _1 a looser drift of several plants, to 70 cm, some of its petals fallen.
#   rosemarygeo_0       wild rosemary: a dense rounded shrub, 0.6 - 0.9 m, of upright shoots set with needle leaves,
#                       dark green above and pale beneath, sprinkled with pale blue-lilac flowers.
#   thymegeo_0          wild thyme: a cushion 20 - 30 cm across and 10 - 20 cm high, of tiny grey-green leaves; its
#                       sprigs standing out of it all over, pale pink-white heads at their ends.
#   cistusgeo_0         grey-leaved cistus (Cistus albidus): a rounded shrub, 0.5 - 0.8 m, of felted grey-green
#                       leaves in pairs; a scatter of crumpled magenta-pink flowers, yellow in the middle.
#   broomgeo_0          Spanish broom (Spartium junceum): a clump, 1.2 - 1.8 m, of upright rush-like green stems, all
#                       but leafless; bright yellow pea flowers up their upper parts.
#   fennelgeo_0         wild fennel: stems of 1 - 1.6 m, feathery thread-like leaves low down, flat yellow umbels on
#                       top (some brown: gone to seed).
#   chicorygeo_0        chicory: a sparse, stiff plant, 0.5 - 0.9 m, its branches standing off at wide angles; few
#                       leaves; clear sky-blue flowers sitting along the stems.
#   kermesgeo_0         kermes oak (Quercus coccifera): a dense shrub, 0.6 - 1 m, of small spiny holly-like leaves,
#                       glossy dark green (never black).
#   asphodelgeo_0       branched asphodel: a rosette of long strap leaves; a branched spike, 0.7 - 1 m, of white star
#                       flowers, a brown line down each tepal, the striped buds above them.
#   limestonegeo_0/1    pale grey-cream limestone: _0 a weathered stone of an outcrop, half sunk, pitted, grey and
#                       orange lichens on it; _1 a scatter of smaller stones, 5 - 20 cm.
#   clodgeo_0           the Val d'Orcia's ploughed clay: a patch about 1 m across of grey-beige clods (5 - 20 cm,
#                       cracked, rounded) on a thin mat of crumbs that comes down to nothing round its edge, the last
#                       crumbs cut out singly. It lies flat: the game tilts it to the slope.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump
# (the shrubs' far level, an outline drawn solid, sits inside the box: see INSIDE):
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles; 3000 at most)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "medgeo". Skins the geometry is wrapped in (stalks, petals, a strap leaf, a capsule, the cushion, the
# stone, the clay), and cut-out cells where the detail is finer than triangles can afford: a shoot of rosemary, of
# cistus, of kermes oak; a sprig of thyme; a spray of broom; a fennel leaf, its umbellets; a poppy leaf; and, for the
# lower levels, whole flowers, whole umbels and a whole asphodel raceme.
# The game's grass stands knee high (0.4 - 0.5 m): what is to be seen flowers above that, at its real height.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_medgeo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_medgeo.py textures     # only the atlas
#     python3 -I tools/plants/build_medgeo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_medgeo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_medgeo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_medgeo.py lineup       # only the line-up
#     python3 -I tools/plants/build_medgeo.py models previews fennelgeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{poppygeo_0/1,rosemarygeo_0,thymegeo_0,cistusgeo_0,broomgeo_0,fennelgeo_0,chicorygeo_0,
#                         kermesgeo_0,asphodelgeo_0,limestonegeo_0/1,clodgeo_0}{,_mid,_far}.glb
#     game/assets/plants/textures/medgeo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, medgeo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_canyongeo.py (whose broom Mormon tea's is, and whose crust the clay's mat is),
# build_meadowgeo.py, build_moorgeo.py (whose shrub the rosemary, the cistus and the kermes oak are),
# build_alpinegeo.py (whose mound the thyme is, whose cobble the outcrop's stone, whose chips the small stones) and
# build_woodgeo.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0,
# material "plant:medgeo", no images embedded, baseColorFactor = mean linear colour of the atlas's opaque texels,
# DirectX normal maps, UVs inside [0,1] and kept inside their cells (the lower levels' skins to a smaller middle).
# Smooth normals. The clay touches y = 0 all round its footprint. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
import build_alpinegeo as ag  # noqa: E402  (Mound, tiled(), octa(), the stones)
import build_moorgeo as mg  # noqa: E402  (the shrub, arc(), arch(), cross2())
import build_meadowgeo as md  # noqa: E402  (petals(), quad(), every(), pea())
import build_canyongeo as cg  # noqa: E402  (the broom's skeleton, the crust, cup(), knobs())
from build_plants import Canvas, MeshBuilder, fbm, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import PAD, _d, blade, blit, cell_canvas, cubic, cuv, dirh, disc, fill, gauss, gtube, mid_of, perp, piece, ramp, spindle, strip, surf  # noqa: E402
from build_woodfloor2 import fcoef, mx, over, px, streaks  # noqa: E402
from build_alpinegeo import Mound, dot, flat, nz, octa, tiled, tri3  # noqa: E402
from build_moorgeo import arc, arch, blades, cross2, shrub_far, shrub_inside, shrub_skel, shrub_wood, stem_skin  # noqa: E402
from build_meadowgeo import every, petals, quad  # noqa: E402
from build_canyongeo import TAPER, Crust, cup, knobs, looked_into, rosette  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "medgeo"
LINEUP_COPY = "/mnt/project-files/medgeo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LOOSE = {"": 1.0, "_mid": 2.4, "_far": 4.0}  # (how much bigger a mound's skin is laid on at the lower levels: their big triangles each inside one tile of it)
LODS = ("", "_mid", "_far")
NEAR = {"poppygeo": (800, 3000), "rosemarygeo": (1000, 3000), "thymegeo": (600, 3000), "cistusgeo": (1000, 3000), "broomgeo": (1000, 3000), "fennelgeo": (1000, 3000),
        "chicorygeo": (700, 3000), "kermesgeo": (1000, 3000), "asphodelgeo": (1000, 3000), "limestonegeo": (600, 3000), "clodgeo": (1000, 3000)}
FLAT = ("clodgeo",)  # (these lie on the ground: their lowest points are at y = 0 all across them)
INSIDE = ("rosemarygeo", "cistusgeo", "kermesgeo")  # (their far level is smaller than the full model's box, as an airy plant's solid outline is: inside it, not filling it)
MOUND = FLAT  # (... but under their middle, where they are a mound)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Stalks (opaque; a cell's bottom is the part's base): a poppy's bristly stem, the shrubs' wood, a broom's rush stem,
# fennel's, chicory's, the asphodel's scape.
PO_STEM = (0, 0, 32, 160)
SH_WOOD = (32, 0, 64, 160)
SB_STEM = (64, 0, 96, 160)
FN_STEM = (96, 0, 128, 160)
CH_STEM = (128, 0, 160, 160)
AS_STEM = (160, 0, 192, 160)
# Petals (the foot at the bottom): a poppy's, a cistus's, a broom's, a chicory's ray (its end toothed: cut out), an
# asphodel's tepal. A poppy's bud and its capsule (opaque, round them); the flower's middle and the capsule's lid.
PO_PETAL = (192, 0, 256, 80)
CI_PETAL = (192, 80, 256, 160)
SB_PETAL = (256, 0, 320, 80)
CH_PETAL = (256, 80, 320, 160)
AS_TEPAL = (320, 0, 384, 80)
PO_BUD = (320, 80, 384, 160)
PO_CAPS = (384, 0, 448, 80)
PO_CENTRE = (384, 80, 448, 144)
# An asphodel's strap leaf (opaque): green; its end dry.
AS_LEAF = [(448, 0, 480, 160), (480, 0, 512, 160)]
# Cut out, for the lower levels, each flower looked into; a cistus's middle (opaque); a thyme head and a fennel
# umbellet looked down on (yellow; brown, in seed).
PO_FLOWER = (512, 0, 576, 64)
CI_CENTRE = (576, 0, 640, 64)
CI_FLOWER = (640, 0, 704, 64)
CH_FLOWER = (704, 0, 768, 64)
AS_FLOWER = (768, 0, 832, 64)
SB_FLOWER = (832, 0, 896, 64)
TH_HEAD = (896, 0, 960, 64)
FN_UMBELLET = [(960, 0, 1024, 64), (640, 64, 704, 128)]
# Cut out (the base at the bottom): a sprig of thyme, in flower and less so; a chicory leaf. A whole fennel umbel
# looked down on, its rays from the cell's middle (yellow; brown). An asphodel's bud (opaque, round it).
TH_SHOOT = [(512, 64, 576, 160), (576, 64, 640, 160)]
CH_LEAF = (704, 64, 768, 160)
FN_UMBEL = [(768, 64, 864, 160), (864, 64, 960, 160)]
AS_FRUIT = (960, 64, 1024, 160)
# Cut out (the base at the bottom): a rosemary shoot, in flower and not; a cistus shoot; a kermes oak twig; a whole
# asphodel raceme (the lower levels').
RM_SHOOT = [(0, 160, 112, 384), (112, 160, 224, 384)]
CI_SHOOT = [(224, 160, 352, 384), (352, 160, 480, 384)]
KM_SHOOT = [(480, 160, 608, 384), (608, 160, 736, 384)]
AS_SPIKE = (736, 160, 864, 384)
# Cut out: the shrubs' insides, a mass of shoots. The thyme's cushion looked down on (opaque, mirrored: it tiles). A
# poppy leaf (its stalk's end at the bottom).
RM_MASS = (0, 384, 192, 576)
CI_MASS = (192, 384, 384, 576)
KM_MASS = (384, 384, 576, 576)
TH_CUSHION = (576, 384, 768, 576)
PO_LEAF = [(768, 384, 832, 576), (832, 384, 896, 576)]
# Looked down on (opaque, mirrored: they tile): the small stones' limestone, bare and more lichened; the clay's
# crumbs. Cut out (the base at the bottom): a spray of broom, in flower and nearly without; a fennel leaf.
LS_TOP = [(0, 576, 224, 800), (672, 800, 896, 1024)]
CL_TOP = (224, 576, 448, 800)
SB_SPRAY = [(448, 576, 576, 800), (576, 576, 704, 800)]
FN_LEAF = [(704, 576, 864, 800), (864, 576, 1024, 800)]
# The outcrop's stone unrolled from its top (the cell's middle) to the ground (its rim). The clay mat's edge (the clay
# at the bottom, cut out to nothing at the top). A clod's skin (mirrored: it tiles).
LS_ROCK = (0, 800, 224, 1024)
CL_FRINGE = [(224, 800, 448, 864), (224, 864, 448, 928)]
CL_CLOD = (448, 800, 672, 1024)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def shoot(sub, rng, p, ang, ln, w, h, leaf, step, stem, sw=1.6, depth=1, pair=True, nside=2, extra=None, lean=(0.3, 0.55)):
    """A leafy shoot from the side: its stem, side shoots off its lower half, `leaf(sub, rng, at, ang, side, f)` at
    every joint up it (in pairs, or to one side and the other in turn), `extra(sub, rng, end, ang)` at its end."""
    p = np.asarray(p, float)
    for _ in range(4):
        q = p + _d(ang) * ln
        if 5 < q[0] < w - 5 and 5 < q[1] < h - 5:
            break
        ln *= 0.72
    else:
        return
    sub.capsule(p, q, sw, sw * 0.55, stem * 0.85, stem, hamp=1.5, rough=0.8)
    for k in range(nside if depth else 0):
        f, s = rng.uniform(0.12, 0.55), (1 if k % 2 else -1)
        shoot(sub, rng, p + _d(ang) * ln * f, ang + s * rng.uniform(*lean), ln * (1 - f) * rng.uniform(0.6, 0.95), w, h, leaf, step, stem, sw * 0.8, depth - 1, pair, nside, extra, lean)
    n = max(2, int(ln / step))
    for i in range(n):
        f = (i + 0.6) / n
        for s in ((-1, 1) if pair else ((1,) if i % 2 else (-1,))):
            leaf(sub, rng, p + _d(ang) * ln * f, ang, s, f)
    if extra is not None:
        extra(sub, rng, q, ang)


def paint_mass(cv, rng, rect, base, n, draw, gate=(1.3, 1.1)):
    """A shrub's inside: shoots every way, the deeper the darker, over what is behind them (dark, with holes)."""
    sub = cell_canvas(rect)
    w = rect[2] - rect[0]
    hole = nz(rng, rect, 2.0, 3.0)
    flat(sub, base, 0.7, hole, 0.15)
    hh, ww = sub.a.shape
    far = np.hypot((np.arange(ww)[None, :] + 0.5) / ww - 0.5, (np.arange(hh)[:, None] + 0.5) / hh - 0.5) * 2  # (no sheet's edge shows: it thins out raggedly short of the cell's)
    sub.a[:] = smoothstep(gate[0], gate[1], hole) * smoothstep(0.96, 0.72, far + 0.2 * hole)
    sub.rgb *= sub.a[..., None]
    sub.rough *= sub.a
    sub.hgt *= sub.a
    for k in range(n):  # (each shoot ends inside a round of the cell's middle, its leaves too: the mass has no straight edge)
        o, a = _d(rng.uniform(0, 6.28)) * 0.34 * w * math.sqrt(rng.random()), rng.uniform(0, 6.28)
        b = float(np.dot(o, _d(a)))
        draw(sub, rng, np.array([w / 2, w / 2]) + o, a, 0.62 + 0.38 * k / n, w, -b + math.sqrt(max(b * b - float(np.dot(o, o)) + (0.36 * w) ** 2, 0.0)))
    blit(cv, sub, rect)


def po_green(rng):
    return _mix(rgb(88, 112, 64), rgb(128, 150, 88), rng.random())


def po_red(rng):
    return _mix(rgb(214, 34, 22), rgb(240, 62, 34), rng.random())


def paint_poppy(cv, rng):
    stem_skin(cv, rng, PO_STEM, [(0.0, rgb(98, 104, 62)), (0.3, rgb(102, 124, 70)), (1.0, rgb(128, 148, 88))], k=3, amp=0.2, rough=0.7)  # (bristly: the grain short)
    n1 = nz(rng, PO_PETAL, 2.0, 2.0)

    def petal(u, v):  # scarlet, satin, crinkled in lines fanning from its foot; a dark blotch there
        c = mx(rgb(212, 32, 20), rgb(240, 62, 34), 0.5 + 0.3 * n1 + 0.2 * v)
        cr = np.sin((u - 0.5) * 2 * math.pi * 7 * (0.4 + v) + 2 * n1)
        c = c * (1 + 0.06 * cr)[..., None]
        c = mx(c, rgb(58, 36, 46), 0.92 * smoothstep(0.26, 0.12, v + 0.06 * np.cos((u - 0.5) * 6) + 0.02 * n1))
        return c, 0.8 * cr + 0.5 * n1, 0.45
    fill(cv, PO_PETAL, petal)
    n2 = nz(rng, PO_BUD, 1.0, 8.0)

    def bud(u, v):  # two green sepals, bristly; the seam between them
        c = mx(rgb(92, 116, 62), rgb(140, 160, 96), 0.5 + 0.35 * n2)
        return mx(c, rgb(70, 90, 50), 0.6 * gauss(np.abs(u - 0.5) - 0.25, 0.02)), 1.2 * n2, 0.75
    fill(cv, PO_BUD, bud)
    n3 = nz(rng, PO_CAPS, 2.0, 2.0)

    def caps(u, v):  # glaucous grey-green going to straw; faint ribs
        c = ramp(v, [(0.0, rgb(120, 132, 90)), (0.5, rgb(152, 162, 120)), (1.0, rgb(172, 168, 128))])
        rib = np.sin(u * 2 * math.pi * 5)
        return c * (1 + 0.05 * rib + 0.05 * n3)[..., None], 0.8 * rib + 0.3 * n3, 0.6
    fill(cv, PO_CAPS, caps)
    sub = cell_canvas(PO_CENTRE)  # the stamens, blue-black, massed round the capsule; its lid's rays
    c0 = np.array([32.0, 32.0])
    flat(sub, rgb(62, 42, 54), 0.6)
    for rr, n in ((26, 28), (20, 22), (14, 16)):
        for k in range(n):
            dot(sub, c0 + _d(k * 2 * math.pi / n + rr) * rr, 2.5, _mix(rgb(62, 54, 76), rgb(116, 108, 96), rng.random()), hamp=2.0)
    dot(sub, c0, 10.0, rgb(132, 152, 88), hamp=2.5)
    for k in range(9):
        sub.capsule(c0, c0 + _d(k * 2 * math.pi / 9) * 9.0, 1.1, 0.8, rgb(110, 96, 66), rgb(96, 84, 60), hamp=3.0, rough=0.6)
    blit(cv, sub, PO_CENTRE)
    sub = cell_canvas(PO_FLOWER)  # the flower looked into (the lower levels')
    w = PO_FLOWER[2] - PO_FLOWER[0]
    c0, R = np.array([w / 2, w / 2]), w / 2 - PAD - 1.0
    for k in (0, 2, 1, 3):
        e = _d(0.4 + k * math.pi / 2)
        sub.capsule(c0 + e * R * 0.12, c0 + e * R * 0.56, R * 0.3, R * 0.44, po_red(rng) * 0.95, po_red(rng), hamp=0.8, rough=0.45, shade=0.0)
    for k in range(4):
        dot(sub, c0 + _d(0.4 + k * math.pi / 2) * R * 0.27, R * 0.13, rgb(58, 36, 46))
    dot(sub, c0, R * 0.2, rgb(66, 50, 66), hamp=1.5)
    dot(sub, c0, R * 0.1, rgb(132, 152, 88), hamp=2.0)
    blit(cv, sub, PO_FLOWER)
    for rect in PO_LEAF:  # a leaf: cut to its midrib in toothed lobes, the longest past its middle
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        p, ln, tone = np.array([w / 2, h - PAD]), h - 2 * PAD - 16, rng.uniform(0.92, 1.05)
        n = 11
        for i in range(n):
            f = 0.14 + 0.8 * i / (n - 1)
            b = p - np.array([0.0, ln * f])
            for s in (-1, 1):
                a, L = s * rng.uniform(0.75, 1.1), min(26.0, (w / 2 - PAD) * 1.08) * (0.45 + 0.55 * math.sin(math.pi * min(f * 1.15, 1.0)) ** 0.8) * rng.uniform(0.85, 1.0)
                c = po_green(rng) * tone
                for g in (0.4, 0.68):
                    sub.leaf(b + _d(a) * L * g, a + rng.choice([-1, 1]) * rng.uniform(0.5, 0.8), L * 0.42, L * 0.2, c * 0.96, hamp=1.2, rough=0.6, rib=0.0)
                sub.leaf(b, a, L, L * 0.34, c, hamp=1.5, rough=0.6, rib=0.15)
        sub.leaf(p - np.array([0.0, ln * 0.9]), 0.0, ln * 0.1 + 14, 9.0, po_green(rng) * tone, hamp=1.5, rough=0.6, rib=0.15)
        sub.capsule(p, p - np.array([0.0, ln]), 1.6, 0.8, rgb(136, 152, 100), rgb(150, 166, 112), hamp=1.5, rough=0.6)
        blit(cv, sub, rect)


def rm_green(rng):
    return _mix(rgb(62, 90, 62), rgb(104, 130, 90), rng.random())


def rm_flower(sub, rng, p, a):
    """A rosemary flower from the side: two-lipped, pale blue-lilac, the lower lip spread."""
    c = _mix(rgb(166, 162, 222), rgb(208, 204, 242), rng.random())
    sub.capsule(p, p + _d(a) * 5.0, 1.8, 2.8, c * 0.93, c, hamp=1.2, rough=0.5, shade=0.0)
    for s in (-0.7, 0.7):
        sub.capsule(p + _d(a) * 4.0, p + _d(a) * 4.0 + _d(a + s) * 4.5, 2.0, 1.5, c, c, hamp=1.2, rough=0.5, shade=0.0)
    dot(sub, p + _d(a) * 4.5, 1.0, rgb(126, 114, 190))


def rm_leaf(flower, dark=1.0):
    def fn(sub, rng, b, ang, s, f):  # needles, their edges rolled under: dark and shining above, felted pale beneath
        for _ in range(2):
            c = rm_green(rng) if rng.random() > 0.22 else _mix(rgb(150, 164, 148), rgb(188, 198, 182), rng.random())
            sub.leaf(b + rng.normal(0, 0.8, 2), ang + s * rng.uniform(0.3, 1.05), rng.uniform(15, 24), 3.4, c * dark, hamp=1.3, rough=0.4, rib=0.3)
        if f > 0.3 and rng.random() < flower:
            a = ang + s * rng.uniform(0.5, 1.2)
            rm_flower(sub, rng, b + _d(a) * rng.uniform(3, 8), a)
    return fn


def rm_tip(sub, rng, q, ang):
    for k in range(6):
        sub.leaf(q, ang + (k - 2.5) * 0.3 + rng.normal(0, 0.08), rng.uniform(12, 18), 3.2, rm_green(rng) * 1.05, hamp=1.3, rough=0.4, rib=0.3)


def paint_rosemary(cv, rng):
    stem_skin(cv, rng, SH_WOOD, [(0.0, rgb(92, 78, 64)), (0.5, rgb(122, 108, 92)), (1.0, rgb(138, 126, 108))], k=12, amp=0.16, rough=0.85)
    for i, rect in enumerate(RM_SHOOT):
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        shoot(sub, rng, (w / 2, h - PAD), rng.normal(0, 0.03), h - 2 * PAD - 20, w, h, rm_leaf(0.42 if i == 0 else 0.04), 5.0, rgb(116, 104, 84), sw=1.8, nside=3, extra=rm_tip, lean=(0.14, 0.3))
        blit(cv, sub, rect)
    paint_mass(cv, rng, RM_MASS, rgb(42, 56, 42), 80, lambda sub, rng, p, a, dk, w, room: shoot(sub, rng, p, a, min(rng.uniform(40, 70), room), w, w, rm_leaf(0.05, dk), 5.0, rgb(104, 92, 76) * dk, depth=0))


def km_green(rng):
    return _mix(rgb(50, 84, 46), rgb(94, 126, 64), rng.random()) if rng.random() > 0.12 else _mix(rgb(112, 140, 70), rgb(148, 162, 86), rng.random())


def km_leaf(dark=1.0):
    def fn(sub, rng, b, ang, s, f):  # small, stiff, wavy, a spine at each tooth and at its end; glossy
        a = ang + s * rng.uniform(0.55, 1.25)
        L = rng.uniform(17, 27)
        W, c = L * rng.uniform(0.55, 0.7), km_green(rng) * dark
        b = b + _d(a) * 3.0
        for g in (0.25, 0.5, 0.75):
            for s2 in (-1, 1):
                e = b + _d(a) * L * g + _d(a + s2 * 1.5708) * W * 0.36 * math.sin(math.pi * g ** 0.75) ** 0.7
                sub.capsule(e, e + _d(a + s2 * rng.uniform(0.7, 1.2)) * rng.uniform(3.0, 4.5), 1.4, 0.3, c, _mix(c, rgb(190, 180, 120), 0.4), hamp=1.0, rough=0.35)
        sub.capsule(b + _d(a) * L * 0.9, b + _d(a) * (L + 3.5), 1.3, 0.3, c, _mix(c, rgb(190, 180, 120), 0.4), hamp=1.0, rough=0.35)
        sub.leaf(b, a, L, W, c, hamp=1.6, rough=0.3, rib=0.25)
    return fn


def paint_kermes(cv, rng):
    for i, rect in enumerate(KM_SHOOT):
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        shoot(sub, rng, (w / 2, h - PAD), rng.normal(0, 0.04), h - 2 * PAD - 26, w, h, km_leaf(), 8.5, rgb(112, 100, 86), sw=2.0, pair=False, nside=3 + i, lean=(0.4, 0.75))
        blit(cv, sub, rect)
    paint_mass(cv, rng, KM_MASS, rgb(40, 56, 38), 75, lambda sub, rng, p, a, dk, w, room: shoot(sub, rng, p, a, min(rng.uniform(36, 60), room), w, w, km_leaf(dk), 8.5, rgb(100, 90, 78) * dk, pair=False, depth=0))


def ci_green(rng):
    return _mix(rgb(138, 154, 128), rgb(186, 194, 170), rng.random())


def ci_pink(rng):
    return _mix(rgb(206, 62, 150), rgb(232, 100, 180), rng.random())


def ci_leaf(dark=1.0):
    def fn(sub, rng, b, ang, s, f):  # oval, felted grey, in pairs; smaller up the shoot
        L = rng.uniform(22, 34) * (1.1 - 0.4 * f)
        sub.leaf(b, ang + s * rng.uniform(0.5, 1.1), L, L * 0.42, ci_green(rng) * dark, hamp=1.6, rough=0.85, rib=0.22)
    return fn


def ci_tip(sub, rng, q, ang):
    for s in (-1, 1):
        sub.leaf(q, ang + s * rng.uniform(0.15, 0.4), rng.uniform(16, 22), 8.0, ci_green(rng) * 1.04, hamp=1.6, rough=0.85, rib=0.22)


def paint_cistus(cv, rng):
    n1, n2 = nz(rng, CI_PETAL, 2.0, 2.0), nz(rng, CI_PETAL, 1.2, 6.0)

    def petal(u, v):  # magenta-pink, crumpled like tissue; a touch of yellow at its foot
        c = mx(rgb(204, 58, 148), rgb(234, 104, 184), 0.5 + 0.3 * n1 + 0.15 * n2)
        c = mx(c, rgb(236, 196, 90), smoothstep(0.14, 0.02, v))
        return c * (1 + 0.07 * n2)[..., None], 1.2 * n2 + 0.6 * n1, 0.6
    fill(cv, CI_PETAL, petal)
    sub = cell_canvas(CI_CENTRE)  # the stamens, a yellow-orange boss
    c0 = np.array([32.0, 32.0])
    flat(sub, rgb(226, 176, 50), 0.6)
    for rr, n in ((25, 24), (18, 18), (11, 12)):
        for k in range(n):
            dot(sub, c0 + _d(k * 2 * math.pi / n + rr) * rr, 2.6, _mix(rgb(228, 160, 40), rgb(250, 214, 90), rng.random()), hamp=2.0)
    dot(sub, c0, 5.5, rgb(214, 196, 110), hamp=2.5)
    blit(cv, sub, CI_CENTRE)
    looked_into(cv, CI_FLOWER, 5, rgb(208, 64, 152), rgb(232, 100, 180), rgb(238, 190, 60), wid=0.44, k0=0.1, eye_r=0.2)
    for i, rect in enumerate(CI_SHOOT):
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        shoot(sub, rng, (w / 2, h - PAD), rng.normal(0, 0.04), h - 2 * PAD - 26, w, h, ci_leaf(), 15.0, rgb(150, 132, 120), sw=2.0, nside=2 + i, extra=ci_tip, lean=(0.35, 0.6))
        blit(cv, sub, rect)
    paint_mass(cv, rng, CI_MASS, rgb(70, 80, 66), 46, lambda sub, rng, p, a, dk, w, room: shoot(sub, rng, p, a, min(rng.uniform(40, 64), room), w, w, ci_leaf(dk), 15.0, rgb(128, 112, 100) * dk, depth=0, extra=ci_tip), gate=(1.1, 0.9))


def th_green(rng):
    return _mix(rgb(108, 122, 92), rgb(158, 168, 136), rng.random())


def th_pink(rng):
    return _mix(rgb(214, 170, 204), rgb(246, 228, 240), rng.random())


def th_leaf(sub, rng, b, ang, s, f):
    sub.leaf(b, ang + s * rng.uniform(0.7, 1.3), rng.uniform(5.5, 8.0), 3.8, th_green(rng), hamp=1.2, rough=0.7, rib=0.1)


def paint_thyme(cv, rng):
    for i, rect in enumerate(TH_SHOOT):
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]

        def head(sub, rng, q, ang, i=i):  # a head of small pale pink flowers
            for _ in range(11 if i == 0 else 3):
                rosette(sub, rng, q + rng.normal(0, 5.0 if i == 0 else 3.0, 2), rng.uniform(3.4, 4.8), th_pink(rng), rgb(196, 120, 170), n=4)
        shoot(sub, rng, (w / 2, h - PAD), rng.normal(0, 0.05), 62.0, w, h, th_leaf, 5.5, rgb(126, 100, 88), sw=1.2, nside=2, extra=head, lean=(0.25, 0.5))
        blit(cv, sub, rect)
    sub = cell_canvas(TH_HEAD)  # a head looked down on
    c0 = np.array([32.0, 32.0])
    for k in range(12):
        sub.leaf(c0, k * 0.55, rng.uniform(18, 25), 7.0, th_green(rng) * 0.92, hamp=1.0, rough=0.7, rib=0.1)
    for k in range(30):
        rosette(sub, rng, c0 + _d(k * GA) * 21 * math.sqrt((k + 0.5) / 30), rng.uniform(4.0, 5.4), th_pink(rng), rgb(196, 120, 170), n=4)
    blit(cv, sub, TH_HEAD)
    sub = cell_canvas(TH_CUSHION)  # the cushion: leaves by the thousand, and flowers among them
    w = TH_CUSHION[2] - TH_CUSHION[0]
    flat(sub, rgb(86, 96, 72), 0.8, nz(rng, TH_CUSHION, 2.0, 2.0), 0.15)
    for k in range(2200):
        sub.leaf(rng.uniform(-4, w + 4, 2), rng.uniform(0, 6.28), rng.uniform(5.5, 8.5), 3.8, th_green(rng) * (0.72 + 0.28 * k / 2200), hamp=1.2, rough=0.7, rib=0.1)
    for k in range(70):
        rosette(sub, rng, rng.uniform(4, w - 4, 2), rng.uniform(3.2, 4.6), th_pink(rng), rgb(196, 120, 170), n=4)
    blit(cv, sub, TH_CUSHION)


def sb_green(rng):
    return _mix(rgb(74, 118, 62), rgb(120, 154, 86), rng.random())


def sb_yellow(rng):
    return _mix(rgb(244, 196, 12), rgb(255, 224, 44), rng.random())


def sb_flower(sub, rng, p, a, sc=1.0):
    """A broom flower from the side: the standard up, the keel forward under it."""
    c = sb_yellow(rng)
    sub.capsule(p, p + _d(a) * 8.0 * sc, 2.6 * sc, 4.8 * sc, c * 0.94, c, hamp=1.2, rough=0.5, shade=0.1)
    sub.capsule(p, p + _d(a + rng.choice([-1, 1]) * 1.5) * 6.5 * sc, 2.4 * sc, 2.8 * sc, c * 0.9, c * 0.97, hamp=1.4, rough=0.5, shade=0.1)


def paint_broom(cv, rng):
    stem_skin(cv, rng, SB_STEM, [(0.0, rgb(84, 112, 66)), (1.0, rgb(112, 146, 80))], k=12, amp=0.08, rough=0.55, ridges=5)

    def petal(u, v):  # clear bright yellow
        c = ramp(v, [(0.0, rgb(238, 178, 10)), (0.3, rgb(252, 208, 16)), (1.0, rgb(255, 226, 44))])
        return c, 1.0 * gauss(u - 0.5, 0.2), 0.5
    fill(cv, SB_PETAL, petal)
    sub = cell_canvas(SB_FLOWER)  # the whole flower: the standard up, the wings and keel forward under it
    c0 = np.array([32.0, 38.0])
    sub.capsule(c0, c0 + _d(0.0) * 20, 6, 12, rgb(246, 196, 12), rgb(255, 224, 40), hamp=1.2, rough=0.5, shade=0.1)
    for a in (-2.1, 2.1, 3.14):
        sub.capsule(c0, c0 + _d(a) * 15, 5, 7, rgb(240, 184, 10), rgb(252, 212, 24), hamp=1.5, rough=0.5, shade=0.1)
    blit(cv, sub, SB_FLOWER)
    for i, rect in enumerate(SB_SPRAY):  # rush stems standing, a few forking; the flowers up their upper halves
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for k in range(7):
            a, L = (k - 3) * 0.075 + rng.normal(0, 0.025), (h - 2 * PAD - 12) * rng.uniform(0.68, 1.0)
            p0, c = np.array([w / 2 + (k - 3) * 4.0, h - PAD]), sb_green(rng)
            arc(sub, p0, a, L, 0.0, 1.7, c * 0.85, c * 1.04, n=6, hamp=1.4, rough=0.55, taper=0.5)
            if rng.random() < 0.6:
                f, s = rng.uniform(0.25, 0.55), rng.choice([-1, 1])
                arc(sub, p0 + _d(a) * L * f, a + s * 0.22, L * (1 - f) * rng.uniform(0.6, 0.85), -s * 0.2, 1.4, c * 0.9, c * 1.04, n=6, hamp=1.3, rough=0.55, taper=0.5)
            for _ in range(int(rng.integers(4, 8)) if i == 0 else int(rng.random() < 0.5)):
                f, s = rng.uniform(0.5, 0.97), rng.choice([-1, 1])
                sb_flower(sub, rng, p0 + _d(a) * L * f, a + s * rng.uniform(0.5, 1.3), sc=rng.uniform(0.95, 1.2))
        blit(cv, sub, rect)


def fn_green(rng):
    return _mix(rgb(92, 128, 66), rgb(144, 174, 98), rng.random())


def fn_seg(sub, rng, p, ang, ln, depth, w, h):
    """One division of a fennel leaf, and its own divisions; the last are threads."""
    p = np.asarray(p, float)
    q = p + _d(ang) * ln
    if not (3 < q[0] < w - 3 and 3 < q[1] < h - 3):
        return
    c = fn_green(rng)
    sub.capsule(p, q, 0.7 + 0.3 * depth, 0.6 + 0.15 * depth, c * 0.9, c, hamp=1.0, rough=0.5)
    if depth == 0:
        return
    n = max(2, int(ln / (7 + 5 * depth)))
    for i in range(n):
        f = (i + 0.7) / (n + 0.4)
        for s in (-1, 1):
            fn_seg(sub, rng, p + _d(ang) * ln * f, ang + s * rng.uniform(0.35, 0.7), ln * (1 - 0.72 * f) * rng.uniform(0.38, 0.56), depth - 1, w, h)


def fn_flowercol(rng, var):
    return _mix(rgb(222, 194, 40), rgb(248, 226, 88), rng.random()) if var == 0 else _mix(rgb(140, 112, 66), rgb(182, 156, 100), rng.random())


def paint_fennel(cv, rng):
    stem_skin(cv, rng, FN_STEM, [(0.0, rgb(112, 136, 92)), (1.0, rgb(140, 166, 112))], k=14, amp=0.08, rough=0.5, ridges=6)
    for rect in FN_LEAF:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        fn_seg(sub, rng, (w / 2, h - PAD), rng.normal(0, 0.03), h - 2 * PAD - 8, 3, w, h)
        blit(cv, sub, rect)
    for var, rect in enumerate(FN_UMBELLET):  # an umbellet looked down on: its flowers (or its seeds) on their stalks
        sub = cell_canvas(rect)
        c0 = np.array([32.0, 32.0])
        ends = [c0 + _d(k * GA) * 23 * math.sqrt((k + 0.5) / 24) for k in range(24)]
        for p in ends:
            sub.capsule(c0, p, 0.8, 0.7, rgb(150, 164, 90) if var == 0 else rgb(150, 132, 90), rgb(170, 180, 96) if var == 0 else rgb(160, 140, 96), hamp=0.8, rough=0.5)
        for p in ends:
            dot(sub, p, rng.uniform(2.8, 3.8), fn_flowercol(rng, var), hamp=1.5, rough=0.5)
        blit(cv, sub, rect)
    for var, rect in enumerate(FN_UMBEL):  # a whole umbel: the rays from its middle, an umbellet at each one's end
        sub = cell_canvas(rect)
        c0 = np.array([48.0, 48.0])
        ends = [c0 + _d(k * GA) * 36 * (0.3 + 0.7 * math.sqrt((k + 0.5) / 17)) for k in range(17)]
        for p in ends:
            sub.capsule(c0, p, 1.1, 0.9, rgb(134, 156, 96) if var == 0 else rgb(146, 130, 92), rgb(160, 176, 100) if var == 0 else rgb(160, 140, 96), hamp=1.0, rough=0.5)
        for p in ends:
            for _ in range(11):
                dot(sub, p + rng.normal(0, 3.4, 2), rng.uniform(1.6, 2.4), fn_flowercol(rng, var), hamp=1.5, rough=0.5)
        blit(cv, sub, rect)


def ch_blue(rng):
    return _mix(rgb(112, 150, 232), rgb(150, 178, 240), rng.random())


def paint_chicory(cv, rng):
    stem_skin(cv, rng, CH_STEM, [(0.0, rgb(104, 104, 76)), (0.25, rgb(96, 120, 76)), (1.0, rgb(120, 140, 88))], k=12, amp=0.1, rough=0.6, ridges=4)

    def ray(u, v):  # a strap, sky blue, paler to its foot; its end cut square in five teeth
        c = ramp(v, [(0.0, rgb(196, 210, 242)), (0.3, rgb(146, 174, 238)), (1.0, rgb(112, 150, 232))])
        c = c * (1 - 0.05 * np.sin((u - 0.5) * 2 * math.pi * 3) ** 2)[..., None]
        a = (v < 0.88 + 0.1 * np.abs(np.sin(u * math.pi * 5))) * (np.abs(u - 0.5) * 2 < 0.4 + 0.6 * smoothstep(0.0, 0.4, v))
        return c, 0.8 * np.cos((u - 0.5) * 2 * math.pi * 3), 0.5, a.astype(np.float32)
    fill(cv, CH_PETAL, ray)
    looked_into(cv, CH_FLOWER, 15, rgb(170, 192, 240), rgb(116, 152, 232), rgb(98, 124, 208), wid=0.17, k0=0.14, eye_r=0.15)
    sub = cell_canvas(CH_LEAF)  # a leaf: lance-shaped, a few coarse teeth pointing back
    w, h = CH_LEAF[2] - CH_LEAF[0], CH_LEAF[3] - CH_LEAF[1]
    p, ln, c = np.array([w / 2, h - PAD]), h - 2 * PAD - 2, _mix(rgb(84, 116, 64), rgb(112, 140, 80), 0.5)
    for f in (0.2, 0.36, 0.52, 0.68):
        for s in (-1, 1):
            sub.leaf(p - np.array([0.0, ln * f]), s * rng.uniform(1.15, 1.6), rng.uniform(13, 19) * (1.2 - f), 7.0, c * rng.uniform(0.9, 1.04), hamp=1.3, rough=0.6, rib=0.0)
    sub.leaf(p, 0.0, ln, 20.0, c, hamp=1.8, rough=0.6, rib=0.0)
    sub.capsule(p, p - np.array([0.0, ln * 0.85]), 1.5, 0.5, rgb(160, 176, 130), rgb(150, 168, 120), hamp=1.0, rough=0.6)
    blit(cv, sub, CH_LEAF)


def as_white(rng):
    return _mix(rgb(226, 222, 212), rgb(246, 243, 236), rng.random())


def as_star(sub, rng, p, r, a0=0.0, squash=1.0):
    """An asphodel flower: six white tepals in a star, a brown line down each; orange anthers."""
    p = np.asarray(p, float)
    for k in range(6):
        e = _d(a0 + k * math.pi / 3) * [1.0, squash]
        sub.capsule(p + e * r * 0.14, p + e * r * 0.78, r * 0.12, r * 0.2, as_white(rng), as_white(rng), hamp=1.0, rough=0.5, shade=0.0)
        sub.capsule(p + e * r * 0.2, p + e * r * 0.9, r * 0.035, r * 0.03, rgb(150, 104, 70), rgb(160, 112, 76), hamp=1.2, rough=0.5, shade=0.0)
    dot(sub, p, r * 0.13, rgb(226, 150, 60), hamp=1.5)


def paint_asphodel(cv, rng):
    stem_skin(cv, rng, AS_STEM, [(0.0, rgb(110, 122, 84)), (0.6, rgb(128, 124, 88)), (1.0, rgb(146, 122, 94))], k=12, amp=0.08, rough=0.55)
    for rect, stops in ((AS_LEAF[0], [(0.0, rgb(154, 164, 124)), (0.15, rgb(100, 128, 94)), (0.9, rgb(128, 152, 112)), (1.0, rgb(150, 156, 108))]),
                        (AS_LEAF[1], [(0.0, rgb(150, 160, 120)), (0.15, rgb(106, 130, 94)), (0.7, rgb(132, 150, 108)), (0.86, rgb(176, 160, 104)), (1.0, rgb(170, 140, 96))])):
        stem_skin(cv, rng, rect, stops, k=14, amp=0.1, rough=0.5, ridges=3)

    def tepal(u, v):  # white, a brown line down its middle; the least green at its foot
        c = ramp(v, [(0.0, rgb(206, 214, 170)), (0.12, rgb(238, 234, 226)), (1.0, rgb(246, 243, 236))])
        g = gauss(u - 0.5, 0.055)
        return mx(c, rgb(150, 104, 70), 0.9 * g), 1.0 * gauss(u - 0.5, 0.25) + 0.6 * g, 0.5
    fill(cv, AS_TEPAL, tepal)

    def fruit(u, v):  # a bud: white, striped brown down each tepal's back
        c = ramp(v, [(0.0, rgb(170, 176, 130)), (0.2, rgb(226, 220, 204)), (1.0, rgb(240, 236, 226))])
        return mx(c, rgb(146, 100, 68), 0.85 * np.abs(np.sin(u * math.pi * 3)) ** 12), 0.8 * np.abs(np.cos(u * math.pi * 3)), 0.5
    fill(cv, AS_FRUIT, fruit)
    sub = cell_canvas(AS_FLOWER)
    as_star(sub, rng, (32.0, 32.0), 27.0, 0.3)
    blit(cv, sub, AS_FLOWER)
    sub = cell_canvas(AS_SPIKE)  # a raceme from the side: the open flowers below, the buds crowded above them
    w, h = AS_SPIKE[2] - AS_SPIKE[0], AS_SPIKE[3] - AS_SPIKE[1]
    p, ln = np.array([w / 2, h - PAD]), h - 2 * PAD - 8
    sub.capsule(p, p - np.array([0.0, ln]), 2.4, 1.2, rgb(124, 124, 88), rgb(146, 122, 94), hamp=1.5, rough=0.55)
    for i in range(26):  # buds, from the top down
        f = 1.0 - 0.52 * i / 25
        s = 1 if i % 2 else -1
        q = p - np.array([-s * rng.uniform(1.0, 3.0), ln * f])
        a = s * rng.uniform(0.35, 0.9)
        L = rng.uniform(9, 15) * (0.6 + 0.9 * (1 - f))
        sub.capsule(q, q + _d(a) * L, 2.2, 3.0, as_white(rng) * 0.94, as_white(rng), hamp=1.4, rough=0.5)
        sub.capsule(q, q + _d(a) * L, 0.7, 0.7, rgb(150, 104, 70), rgb(150, 104, 70), hamp=1.5, rough=0.5, shade=0.0)
    for i in range(9):  # open flowers
        f, s = 0.1 + 0.44 * i / 8, (1 if i % 2 else -1)
        q = p - np.array([0.0, ln * f])
        c = q + np.array([s * rng.uniform(22, 36), -rng.uniform(4, 12)])
        sub.capsule(q, c, 0.9, 0.8, rgb(134, 128, 92), rgb(150, 140, 100), hamp=1.0, rough=0.55)
        as_star(sub, rng, c, rng.uniform(17, 21), rng.uniform(0, 1.0), squash=rng.uniform(0.6, 1.0))
    blit(cv, sub, AS_SPIKE)


def limestone(rng, rect, lichen):
    """Limestone: pale grey to cream, stained ochre here and there; pitted, hairline cracks; crusts of grey and of
    white lichen, and spots of orange. `lichen`: how much of them (0 to 1). Returns its colour and its height."""
    h, w = (int(x) for x in px(rect))
    n1, n2, n3, n4, n5 = fbm(rng, h, w, 2.4, 1.0), fbm(rng, h, w, 1.0, 10.0), fbm(rng, h, w, 2.6, 2.0), fbm(rng, h, w, 2.2, 3.0), fbm(rng, h, w, 0.8, 22.0)
    c = mx(rgb(186, 183, 172), rgb(234, 230, 216), 0.5 + 0.3 * n1 + 0.1 * n4)
    c = mx(c, rgb(216, 202, 174), 0.3 * smoothstep(0.4, 1.5, n3))
    pit = smoothstep(1.0, 1.5, n5 + 0.4 * n2)
    crack = smoothstep(0.04, 0.0, np.abs(n3))
    c = mx(c, rgb(128, 120, 106), 0.75 * pit)
    c = mx(c, rgb(108, 102, 92), 0.6 * crack)
    hg = 1.0 * n1 + 0.4 * n2 - 2.2 * pit - 2.0 * crack
    c = mx(c, mx(rgb(138, 142, 136), rgb(178, 180, 170), 0.5 + 0.4 * n5), 0.8 * smoothstep(1.2 - 0.5 * lichen, 1.6 - 0.5 * lichen, n4 + 0.5 * n2))
    c = mx(c, rgb(238, 236, 226), 0.8 * smoothstep(1.1, 1.4, -n4 + 0.5 * n2))
    c = mx(c, mx(rgb(204, 132, 40), rgb(232, 176, 64), 0.5 + 0.4 * n5), smoothstep(2.0 - 0.4 * lichen, 2.25 - 0.4 * lichen, 0.9 * n2 + 0.7 * n1 + 0.3 * n5))
    return c * (1 + 0.05 * n2)[..., None], hg, n1


def paint_limestone(cv, rng):
    for i, rect in enumerate(LS_TOP):
        c, hg, _ = limestone(rng, rect, 0.2 + 0.6 * i)
        fill(cv, rect, lambda u, v, c=c, hg=hg: (c, hg, 0.85))
    c, hg, n1 = limestone(rng, LS_ROCK, 0.7)

    def rock(u, v):  # damp and darker towards the ground, soil washed onto it where it goes in
        q = np.hypot(u - 0.5, v - 0.5) / 0.48 + 0.04 * n1
        cc = c * (1 - 0.14 * smoothstep(0.78, 1.0, q))[..., None]
        return mx(cc, rgb(136, 120, 96), 0.7 * smoothstep(0.93, 1.0, q)), hg, 0.85
    fill(cv, LS_ROCK, rock)


def crumbs(rng, rect):
    """Clay worked to crumbs, looked down on: grey-beige, the bigger crumbs paler on top."""
    h, w = (int(x) for x in px(rect))
    hf = np.maximum(knobs(rng, h, w, 11 * SS), 0.6 * knobs(rng, h, w, 5 * SS))
    n1, n3 = fbm(rng, h, w, 2.2, 2.0), fbm(rng, h, w, 0.8, 24.0)
    c = ramp(hf + 0.05 * n3, [(0.0, rgb(128, 118, 100)), (0.3, rgb(156, 146, 126)), (1.0, rgb(200, 190, 168))])
    return c * (1 + 0.06 * n1 + 0.05 * n3)[..., None], hf


def paint_clay(cv, rng):
    c, hf = crumbs(rng, CL_TOP)
    fill(cv, CL_TOP, lambda u, v: (c, 2.2 * hf, 0.95))
    h, w = (int(x) for x in px(CL_CLOD))
    n1, n3, n4, n5 = fbm(rng, h, w, 2.4, 1.0), fbm(rng, h, w, 2.4, 2.0), fbm(rng, h, w, 2.2, 3.0), fbm(rng, h, w, 0.8, 24.0)

    def clod(u, v):  # a clod's face: dry, pale, smeared by the share; cracked as it dried
        cc = mx(rgb(160, 150, 128), rgb(206, 196, 172), 0.5 + 0.3 * n1 + 0.1 * n5)
        cc = mx(cc, rgb(184, 166, 136), 0.4 * smoothstep(0.3, 1.4, n4))
        crack = np.maximum(smoothstep(0.05, 0.0, np.abs(n3)), 0.7 * smoothstep(0.035, 0.0, np.abs(n4 - 0.4 * n1)))
        return mx(cc, rgb(116, 106, 90), 0.75 * crack), 0.8 * n1 + 0.5 * n5 - 2.6 * crack, 0.95
    fill(cv, CL_CLOD, clod)
    for rect in CL_FRINGE:  # the mat's edge: from the clay (the cell's bottom) out, only its crumbs, fewer and fewer
        c2, hf2 = crumbs(rng, rect)
        m1, m2 = nz(rng, rect, 2.4, 1.0), nz(rng, rect, 2.0, 3.0)

        def edge(u, v, c2=c2, hf2=hf2, m1=m1, m2=m2):
            gone = (v + 0.09 * m1 - 0.22) / 0.62  # (how high a crumb must stand to show still: none does at the cell's top)
            return c2, 2.2 * hf2, 0.95, smoothstep(gone - 0.1, gone + 0.1, hf2 + 0.06 * m2) * smoothstep(0.93, 0.86, v)
        fill(cv, rect, edge)


def build_medgeo_textures():
    rng = np.random.default_rng(8243)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_poppy(cv, rng)
    paint_rosemary(cv, rng)
    paint_kermes(cv, rng)
    paint_cistus(cv, rng)
    paint_thyme(cv, rng)
    paint_broom(cv, rng)
    paint_fennel(cv, rng)
    paint_chicory(cv, rng)
    paint_asphodel(cv, rng)
    paint_limestone(cv, rng)
    paint_clay(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: small parts
# ----------------------------------------------------------------------------------------------
def along(pts, f):
    """A point `f` of the way along a line of points (by their number, not their lengths)."""
    n = len(pts) - 1
    i = min(int(f * n), n - 1)
    return pts[i] + (pts[i + 1] - pts[i]) * (f * n - i)


def tilted(mb, c, n, e1, e2, r, cell, k=0.7):
    """A flower's picture on a square leaning half way between facing `n` and standing: seen from above and from the side."""
    f2 = unit(e2 + n * k)
    quad(mb, c, e1, f2, r, cell, unit(np.cross(e1, f2)) * (1.0 if np.dot(np.cross(e1, f2), n) > 0 else -1.0))


# ----------------------------------------------------------------------------------------------
# corn poppy
# ----------------------------------------------------------------------------------------------
def poppy_skel(seed, H, plants, nstem, nbasal, fallen=0.0):
    """Each plant: cut leaves from the foot; stems, a leaf or two low on each, ending in a flower, a nodding bud or
    a capsule. The first stem of each is the tallest and in flower."""
    rng = np.random.default_rng(seed)
    stems, leaves, heads = [], [], []

    def leaf(base, az, L, el):
        d = dirh(az) * math.cos(el) + UP * math.sin(el)
        leaves.append(dict(p=base, d=d, nr=unit(UP - d * np.dot(UP, d) + rng.normal(0, 0.2, 3)), L=L, var=int(rng.integers(2)), droop=rng.uniform(0.1, 0.35)))

    for x, z, sc in plants:
        o = np.array([x, 0.0, z])
        a0 = rng.uniform(0, 6.28)
        for i in range(nbasal):
            az = a0 + i * GA
            leaf(o + dirh(az) * 0.012 + UP * 0.004, az + rng.normal(0, 0.2), H * sc * rng.uniform(0.22, 0.34), math.radians(rng.uniform(25, 65)))
        for i in range(nstem):
            az = a0 + 1.0 + i * 2 * math.pi / nstem + rng.normal(0, 0.3)
            kind = "flower" if i == 0 else str(rng.choice(["flower", "bud", "caps"], p=[0.56, 0.22, 0.22]))
            lean = math.radians(rng.uniform(2, 8) if i == 0 else rng.uniform(6, 19))
            axis = UP * math.cos(lean) + dirh(az) * math.sin(lean)
            h = H * sc * (rng.uniform(0.92, 1.0) if i == 0 else rng.uniform(0.56, 0.8) if kind == "bud" else rng.uniform(0.7, 0.95))
            bow = dirh(az + rng.uniform(-1, 1)) * h * rng.uniform(0.02, 0.06)
            pts = [o + dirh(az) * 0.012 * (i > 0) + axis * h * f + bow * math.sin(math.pi * f) for f in (0.0, 0.3, 0.6, 0.85, 1.0)]
            top, ax = pts[-1], unit(pts[-1] - pts[-2])
            hd = dict(kind=kind, c=top, ax=ax)
            if kind == "bud":  # its stalk bent over in a hook, the bud hanging
                side = dirh(rng.uniform(0, 6.28))
                pts += [top + ax * 0.015 + side * 0.008, top + ax * 0.018 + side * 0.022, top + ax * 0.008 + side * 0.03]
                hd.update(c=pts[-1], ax=unit(side * 0.2 - UP), r=rng.uniform(0.0065, 0.008))
            elif kind == "flower":
                keep = [True] * 4
                if rng.random() < fallen:
                    for k in rng.choice(4, size=int(rng.integers(1, 3)), replace=False):
                        keep[int(k)] = False
                hd.update(n=unit(ax + UP * 0.4 + dirh(rng.uniform(0, 6.28)) * rng.uniform(0.2, 0.75)), r=rng.uniform(0.031, 0.042) * math.sqrt(sc), spin=rng.uniform(0, 6.28), keep=keep,
                          cup=rng.uniform(0.3, 0.6), cr=rng.normal(0, 1, (4, 3, 3)))
            stems.append(dict(pts=pts, az=az))
            heads.append(hd)
            for f in (0.1, 0.26):
                leaf(along(pts[:5], f), az + rng.uniform(0, 6.28), H * rng.uniform(0.13, 0.2), math.radians(rng.uniform(30, 60)))
    return dict(stems=stems, leaves=leaves, heads=heads, nbasal=nbasal, per=nbasal + nstem * 2)


def poppy_flower(mb, fl):
    """Four petals, each a crumpled fan (the two inner smaller and more upright); the stamens' dark ring and the capsule in it."""
    c, n, r = fl["c"], fl["n"], fl["r"]
    e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.013)
    for k in range(4):
        if not fl["keep"][k]:
            continue
        a = k * math.pi / 2
        e, sd = e1 * math.cos(a) + e2 * math.sin(a), e2 * math.cos(a) - e1 * math.sin(a)
        rk, ck = r * (1.0 if k % 2 == 0 else 0.86), fl["cup"] * (1.0 if k % 2 == 0 else 1.6)
        P, UV = [], []
        for i, (f, wd) in enumerate(((0.06, 0.12), (0.55, 0.8), (1.0, 0.62))):
            row, uv = [], []
            for j, q in enumerate((-1, 0, 1)):
                ff = f - 0.2 * f * q * q * (i == 2)  # (its outer corners rounded back)
                row.append(c + e * rk * ff + sd * q * wd * rk * 0.8 + n * rk * (ck * ff * ff + 0.07 * fl["cr"][k][i][j] * (i > 0)))
                uv.append(cuv(PO_PETAL, 0.5 + 0.5 * q * wd / 0.8, ff))
            P.append(row)
            UV.append(uv)
        surf(mb, P, UV, hint=unit(n - e * 0.3))
    disc(mb, c + n * r * 0.06, n, r * 0.25, PO_CENTRE, 6, dome=r * 0.14, hint=e1, uvr=0.46)


def poppy(sk, lod):
    mb = MeshBuilder()
    stem = PO_STEM if lod == "" else mid_of(PO_STEM, 0.5, 0.6)
    for i, (st, hd) in enumerate(zip(sk["stems"], sk["heads"])):
        pts, kind, c, ax = st["pts"], hd["kind"], hd["c"], hd["ax"]
        if lod == "":
            gtube(mb, pts, [0.0027 - 0.0011 * k / (len(pts) - 1) for k in range(len(pts))], 4, PO_STEM, 0.0, 1.0)
        elif lod == "_mid":
            for a, b in ((0, 2), (2, 4)):
                strip(mb, pts[a], pts[b], 0.006, dirh(st["az"] + 1.57), stem)
        elif kind == "flower":
            strip(mb, pts[0], pts[4], 0.01, dirh(st["az"] + 1.57), stem)
        if kind == "flower":
            n, r = hd["n"], hd["r"]
            e1, e2 = perp(n, dirh(hd["spin"]) + UP * 0.013)
            if lod == "":
                poppy_flower(mb, hd)
            elif lod == "_mid":
                petals(mb, c, n, e1, e2, r * 0.95, PO_PETAL, hd["cup"], notch=0.0, sh=0.72, wid=0.6, npet=4)
                quad(mb, c + n * r * 0.1, e1, e2, r * 0.27, PO_CENTRE, n)
            else:
                tilted(mb, c + n * r * 0.2, n, e1, e2, r * 1.3, mid_of(PO_FLOWER, 0.92))
        elif kind == "bud" and lod != "_far":
            spindle(mb, c + UP * 0.002, c + ax * 0.024, hd["r"], 5 if lod == "" else 3, PO_BUD if lod == "" else mid_of(PO_BUD, 0.5))
        elif kind == "caps" and lod == "":  # an urn, its rayed lid on top
            gtube(mb, [c - ax * 0.003, c + ax * 0.004, c + ax * 0.012, c + ax * 0.017], [0.0022, 0.006, 0.0066, 0.0046], 5, PO_CAPS, 0.0, 1.0)
            disc(mb, c + ax * 0.017, ax, 0.0074, mid_of(PO_CENTRE, 0.36), 5, dome=0.0025)
        elif kind == "caps" and lod == "_mid":
            spindle(mb, c - ax * 0.003, c + ax * 0.019, 0.0066, 3, mid_of(PO_CAPS, 0.5), fat=0.6)
    for i, lf in enumerate(sk["leaves"]):
        basal = i % sk["per"] < sk["nbasal"]
        if lod == "_far" and not (basal and (i % sk["per"]) % 2 == 0):
            continue
        k = 1.0 if lod == "" else 1.12 if lod == "_mid" else 1.5
        piece(mb, lf["p"], lf["d"], lf["nr"], lf["L"] * k, lf["L"] * 0.36 * k, PO_LEAF[lf["var"]], droop=lf["droop"], rows=4 if lod == "" else 2, flip=i % 2 == 1)
    return mb


# ----------------------------------------------------------------------------------------------
# rosemary, grey-leaved cistus, kermes oak: shrubs
# ----------------------------------------------------------------------------------------------
def cistus_skel(seed, nflower, **par):
    """The shrub, and its flowers: at the ends of shoots over its top and shoulders, looking up and out."""
    sk = shrub_skel(seed, **par)
    rng = np.random.default_rng(seed + 1)
    tips = [t for t in sk["tips"] if t["phi"] < math.radians(74)]
    sk["flowers"] = []
    for i in rng.choice(len(tips), size=nflower, replace=False):
        t = tips[int(i)]
        n = unit(dirh(t["az"]) * math.sin(t["phi"]) + UP * (math.cos(t["phi"]) + 0.4) + rng.normal(0, 0.25, 3))
        sk["flowers"].append(dict(b=t["p"] + t["a"] * t["L"] * rng.uniform(0.86, 1.0) + n * 0.012, n=n, r=rng.uniform(0.022, 0.03), tube=0.0, spin=rng.uniform(0, 6.28)))
    return sk


def shrub(cellfn, other, mass, aspect, ntip):
    """A shrub's emitter: its wood, a crossed cut-out shoot at every twig's end, the mass inside; far off, its outline."""
    def emit(sk, lod):
        mb = MeshBuilder()
        if lod == "_far":
            shrub_far(mb, sk, mass, SH_WOOD, cellfn, ntip)
        else:
            shrub_wood(mb, sk, lod, SH_WOOD, SH_WOOD)
            for i, t in enumerate(sk["tips"]):
                p, a, L = t["p"], t["a"], t["L"]
                if lod == "":
                    cross2(mb, p, a, L, L * aspect, cellfn(t), other, t["spin"], droop=t["bend"], flip=i % 2 == 1)
                else:
                    e1, _ = perp(a, dirh(t["spin"]) + UP * 0.013)
                    piece(mb, p, a, e1, L * 1.08, L * aspect * 1.1, cellfn(t), droop=t["bend"], rows=2, flip=i % 2 == 1)
            shrub_inside(mb, sk, lod, mass, n=16)
        for i, fl in enumerate(sk.get("flowers", [])):  # (the cistus's: five crumpled petals, a shallow bowl)
            if lod == "_far" and i % 3:
                continue
            cup(mb, fl, lod, CI_PETAL, CI_CENTRE, CI_FLOWER, npet=5, depth=0.28, wid=0.5, whorls=1)
        return mb
    return emit


# ----------------------------------------------------------------------------------------------
# wild thyme
# ----------------------------------------------------------------------------------------------
def thyme_skel(seed, R, H, nsprig, heads):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, H, nbump=5, lob=0.14, power=0.55, low=0.6)
    sprigs = []
    for i in range(nsprig):  # sprigs standing out of the cushion all over, leaning out towards its edge
        q, th = 0.97 * math.sqrt((i + 0.5) / nsprig), i * GA + rng.normal(0, 0.2)
        p = m.pt(q, th, lift=-0.004)
        out = unit(np.array([p[0], 0.0, p[2]]) + 1e-6)
        d = unit(m.normal(p) * 0.6 + UP * 0.5 + out * 0.5 * q + rng.normal(0, 0.15, 3))
        var = int(rng.random() > heads)
        sprigs.append(dict(p=p, d=d, L=rng.uniform(0.042, 0.068) * (1 - 0.25 * q), spin=rng.uniform(0, 6.28), var=var, head=var == 0 and rng.random() < 0.8, r=rng.uniform(0.011, 0.015), bend=rng.uniform(-0.1, 0.2)))
    return dict(m=m, sprigs=sprigs)


def thyme(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (16, [0.0, 0.3, 0.55, 0.75, 0.9, 1.0]), "_mid": (8, [0.0, 0.5, 0.85, 1.0]), "_far": (6, [0.0, 0.6, 1.0])}[lod]
    m.shell(mb, TH_CUSHION if lod == "" else mid_of(TH_CUSHION, 0.6 if lod == "_mid" else 0.4), N, qs, tile=(0.11 * LOOSE[lod], 0.11 * LOOSE[lod]), rim=0.97)
    ns = len(sk["sprigs"])
    step = {"": 1, "_mid": 2, "_far": every(ns, 11)}[lod]
    k = {"": 1.0, "_mid": 1.2, "_far": 1.9}[lod]
    for i, sp in enumerate(sk["sprigs"]):
        if i % step and not (lod == "_far" and i >= ns - 4):
            continue
        p, d, L = sp["p"], sp["d"], sp["L"] * (1 + 0.5 * (k - 1))
        e1, e2 = perp(d, dirh(sp["spin"]) + UP * 0.013)
        if lod == "":
            cross2(mb, p, d, L, L * 0.66, TH_SHOOT[sp["var"]], TH_SHOOT[1], sp["spin"], droop=sp["bend"], rows=(2, 2), flip=i % 2 == 1)
        else:
            piece(mb, p, d, e1, L, L * 0.66 * k, TH_SHOOT[sp["var"]], droop=sp["bend"], rows=2, flip=i % 2 == 1)
        if sp["head"] and lod != "_far":
            quad(mb, p + d * L * 0.86, e1, e2, sp["r"] * k, TH_HEAD, d)
    return mb


# ----------------------------------------------------------------------------------------------
# Spanish broom
# ----------------------------------------------------------------------------------------------
def broom_skel(seed, nflower, **par):
    """Mormon tea's broom, taller: and pea flowers up the upper halves of its stems."""
    sk = cg.mormontea_skel(seed, **par)
    rng = np.random.default_rng(seed + 1)
    sk["flowers"] = []
    for i in rng.choice(len(sk["stems"]), size=nflower, replace=True):
        st = sk["stems"][int(i)]
        n = unit(dirh(rng.uniform(0, 6.28)) + UP * rng.uniform(0.0, 0.6))
        sk["flowers"].append(dict(c=st["pts"][1] + (st["pts"][2] - st["pts"][1]) * rng.uniform(0.1, 0.97) + n * 0.004, n=n, r=rng.uniform(0.0125, 0.016), roll=rng.normal(0, 0.5)))
    return sk


def broom(sk, lod):
    mb = MeshBuilder()
    for mn in sk["mains"]:
        if lod == "_far":
            strip(mb, mn["ctl"][0], mn["ctl"][3], mn["r"] * 4.0, dirh(mn["az"] + 1.57), mid_of(SH_WOOD, 0.5, 0.3))
            continue
        ts = np.linspace(0, 1, 4) if lod == "" else [0.0, 0.5, 1.0]
        pts, _ = cubic(mn["ctl"], ts)
        gtube(mb, pts, [mn["r"] * 1.5 * (1 - 0.45 * t) for t in ts], 4 if lod == "" else 3, SH_WOOD if lod == "" else mid_of(SH_WOOD, 0.5, 0.3), 0.0, 0.7)
    for i, st in enumerate(sk["stems"]):
        if lod == "":
            gtube(mb, st["pts"], [st["r"] * 1.25, st["r"] * 1.1, 0.0], 3, SB_STEM, 0.0, 1.0, close=True)
        elif lod == "_mid" and i % 5 == 0:
            strip(mb, st["pts"][0], st["pts"][2], 0.008, dirh(st["az"] + 1.57), mid_of(SB_STEM, 0.6, 0.5))
    ns = len(sk["sprays"])
    for i, sp in enumerate(sk["sprays"]):
        if lod == "_far" and i % every(ns, 13):
            continue
        k = {"": 1.0, "_mid": 1.12, "_far": 1.7}[lod]
        if lod == "":
            cross2(mb, sp["p"], sp["d"], sp["L"], sp["L"] * 0.5, SB_SPRAY[sp["var"]], SB_SPRAY[1 - sp["var"]], sp["spin"], droop=sp["bend"], rows=(3, 2), flip=i % 2 == 1)
        else:
            e1, _ = perp(sp["d"], dirh(sp["spin"]) + UP * 0.013)
            p = sp["p"] - sp["d"] * sp["L"] * (k - 1) * 0.8
            piece(mb, p * [1, 0, 1] + UP * max(p[1], 0.01), sp["d"], e1, sp["L"] * k, sp["L"] * 0.57 * k, SB_SPRAY[sp["var"] if lod == "_mid" else 0], droop=sp["bend"], rows=3, flip=i % 2 == 1)
    for i, fl in enumerate(sk["flowers"]):
        if lod == "":
            md.pea(mb, fl, SB_PETAL)
        elif lod == "_mid" and i % 4 == 0:
            e1, e2 = perp(fl["n"], UP + dirh(i) * 0.2)
            quad(mb, fl["c"], e1, e2, fl["r"] * 1.7, SB_FLOWER, fl["n"])
    return mb


# ----------------------------------------------------------------------------------------------
# wild fennel
# ----------------------------------------------------------------------------------------------
def fennel_skel(seed, H, nstem, nray, nbasal):
    """Stems from one root: feathery leaves from sheaths up their lower halves, branches off their upper, each
    stem and each branch ending in a flat umbel (some of them in seed)."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems, leaves, umbels, branches = [], [], [], []

    def umbel(c, ax, R):
        n = unit(ax * 0.5 + UP)
        rays = [(0.3 + 0.7 * math.sqrt((k + 0.5) / nray) * rng.uniform(0.9, 1.0), k * GA + rng.normal(0, 0.15)) for k in range(nray)]
        umbels.append(dict(b=c, n=n, R=R, spin=rng.uniform(0, 6.28), var=int(rng.random() < 0.25), rays=rays))

    def leaf(p, az, L, el):
        d = dirh(az) * math.cos(el) + UP * math.sin(el)
        leaves.append(dict(p=p, d=d, nr=unit(UP - d * np.dot(UP, d) + rng.normal(0, 0.15, 3)), L=L, var=int(rng.integers(2)), droop=rng.uniform(0.15, 0.4)))

    for i in range(nstem):
        az = a0 + i * 2 * math.pi / nstem + rng.normal(0, 0.3)
        lean = math.radians(rng.uniform(2, 6) if i == 0 else rng.uniform(5, 13))
        axis, h = UP * math.cos(lean) + dirh(az) * math.sin(lean), H * (1.0 if i == 0 else rng.uniform(0.64, 0.95))
        zig = rng.uniform(0, 6.28)
        pts = [dirh(az) * 0.02 * (i > 0) + axis * h * f + dirh(zig + j * 2.4) * 0.012 * (0 < j < 4) for j, f in enumerate((0.0, 0.25, 0.5, 0.75, 1.0))]
        stems.append(dict(pts=pts, r=0.006 * math.sqrt(h / H), az=az))
        umbel(pts[-1], unit(pts[-1] - pts[-2]), rng.uniform(0.05, 0.075))
        for k, f in enumerate((0.1, 0.24, 0.38, 0.52)):
            leaf(along(pts, f), zig + k * 2.4 + rng.normal(0, 0.3), h * rng.uniform(0.2, 0.3) * (1 - 0.6 * f), math.radians(rng.uniform(20, 55)))
        nb = int(rng.integers(2, 4))
        for k in range(nb):
            f = 0.56 + 0.34 * k / 2 + rng.uniform(-0.04, 0.04)
            start, bz, el, bl = along(pts, f), zig + k * 2.4 + rng.normal(0, 0.3), math.radians(rng.uniform(50, 68)), h * rng.uniform(0.16, 0.28) * (1.25 - f)
            d = dirh(bz) * math.cos(el) + UP * math.sin(el)
            tip = start + d * bl
            mid = start + d * bl * 0.5 + dirh(bz) * bl * 0.08
            branches.append([start, mid, tip])
            umbel(tip, unit(tip - mid), rng.uniform(0.036, 0.056))
    for i in range(nbasal):
        az = a0 + 0.7 + i * GA
        leaf(dirh(az) * 0.02 + UP * 0.01, az, H * rng.uniform(0.2, 0.3), math.radians(rng.uniform(35, 70)))
    return dict(stems=stems, leaves=leaves, umbels=umbels, branches=branches)


def umbel(mb, um, lod):
    """An umbel: its rays up and out of the stem's end to a flat top, an umbellet at each one's end. Lower down, its
    picture on a shallow funnel (the stem's end at the picture's middle): seen from above and from the side."""
    b, n, R = um["b"], um["n"], um["R"]
    e1, e2 = perp(n, dirh(um["spin"]) + UP * 0.013)
    if lod == "":
        for rho, a in um["rays"]:
            e = e1 * math.cos(a) + e2 * math.sin(a)
            end = b + n * R * (0.72 + 0.12 * (1 - rho * rho)) + e * R * rho
            strip(mb, b, end, 0.0028, np.cross(n, e) + n * 0.3, mid_of(FN_STEM, 0.5, 0.8))
            quad(mb, end, e, np.cross(n, e), R * 0.27, FN_UMBELLET[um["var"]], n)
        return
    N = 5 if lod == "_mid" else 3
    cell = FN_UMBEL[um["var"]]
    rim = [(b + n * R * 0.78 + (e1 * math.cos(a) + e2 * math.sin(a)) * R * 1.12, a) for a in (2 * math.pi * j / N for j in range(N + 1))]
    for (p0, a0), (p1, a1) in zip(rim[:-1], rim[1:]):
        tri3(mb, [b, p0, p1], [cuv(cell, 0.5, 0.5), cuv(cell, 0.5 + 0.5 * math.cos(a0), 0.5 + 0.5 * math.sin(a0)), cuv(cell, 0.5 + 0.5 * math.cos(a1), 0.5 + 0.5 * math.sin(a1))],
             [n, unit(n * 0.8 + (p0 - b) * 0.3 / R), unit(n * 0.8 + (p1 - b) * 0.3 / R)])


def fennel(sk, lod):
    mb = MeshBuilder()
    for st in sk["stems"]:
        if lod == "":
            gtube(mb, st["pts"], [st["r"] * (1 - 0.6 * k / 4) for k in range(5)], 5, FN_STEM, 0.0, 1.0)
        elif lod == "_mid":
            gtube(mb, st["pts"][::2], [st["r"] * 1.1, st["r"] * 0.9, st["r"] * 0.6], 3, mid_of(FN_STEM, 0.5, 0.6), 0.0, 1.0)
        else:
            strip(mb, st["pts"][0], st["pts"][4], st["r"] * 2.6, dirh(st["az"] + 1.57), mid_of(FN_STEM, 0.5, 0.6))
    for i, br in enumerate(sk["branches"]):
        if lod == "":
            gtube(mb, br, [0.003, 0.0026, 0.0022], 4, FN_STEM, 0.5, 1.0)
        elif lod == "_mid":
            strip(mb, br[0], br[2], 0.007, dirh(i * 1.3), mid_of(FN_STEM, 0.5, 0.6))
    for um in sk["umbels"]:
        umbel(mb, um, lod)
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far" and i % every(nl, 7):
            continue
        k = 1.0 if lod != "_far" else 1.5
        e2 = np.cross(lf["d"], lf["nr"])
        piece(mb, lf["p"], lf["d"], lf["nr"], lf["L"] * k, lf["L"] * 0.7 * k, FN_LEAF[lf["var"]], droop=lf["droop"], rows=4 if lod == "" else 3 if lod == "_mid" else 2, flip=i % 2 == 1)
        if lod == "":  # (and across it: a fennel leaf is a plume, not a fan)
            piece(mb, lf["p"], lf["d"], unit(e2 + lf["nr"] * 0.3), lf["L"] * 0.92, lf["L"] * 0.6, FN_LEAF[1 - lf["var"]], droop=0.0, rows=3, flip=i % 2 == 0)
    return mb


# ----------------------------------------------------------------------------------------------
# chicory
# ----------------------------------------------------------------------------------------------
def chicory_skel(seed, H, nstem, nbasal):
    """Stiff grooved stems, kinked at each joint; branches standing off at wide angles; the flowers sitting on the
    stems in ones and twos, open or shut; a rosette of toothed leaves on the ground, small ones at the forks."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems, branches, flowers, leaves = [], [], [], []

    def leaf(p, az, L, el):
        d = dirh(az) * math.cos(el) + UP * math.sin(el)
        leaves.append(dict(p=p, d=d, nr=unit(UP - d * np.dot(UP, d) + rng.normal(0, 0.15, 3)), L=L, droop=rng.uniform(0.05, 0.3)))

    def flower(p, ax):
        out = perp(ax, dirh(rng.uniform(0, 6.28)))[0]
        n = unit(out + ax * rng.uniform(0.2, 0.7) + UP * 0.3)
        flowers.append(dict(p=p, c=p + n * 0.009, n=n, r=rng.uniform(0.017, 0.022), spin=rng.uniform(0, 6.28), open=rng.random() < 0.62))

    for i in range(nstem):
        az = a0 + i * 2 * math.pi / nstem + rng.normal(0, 0.3)
        lean = math.radians(rng.uniform(3, 9) if i == 0 else rng.uniform(8, 20))
        axis, h = UP * math.cos(lean) + dirh(az) * math.sin(lean), H * (1.0 if i == 0 else rng.uniform(0.7, 0.93))
        zig = rng.uniform(0, 6.28)
        pts = [dirh(az) * 0.015 * (i > 0) + axis * h * f + dirh(zig + j * 2.6) * 0.014 * (0 < j < 4) for j, f in enumerate((0.0, 0.25, 0.5, 0.75, 1.0))]
        stems.append(dict(pts=pts, az=az))
        for f in (0.5, 0.64, 0.8, 0.93, 1.0):
            flower(along(pts, f), unit(pts[-1] - pts[-2]))
        for k in range(4):
            f = 0.26 + 0.17 * k + rng.uniform(-0.03, 0.03)
            start, bz, el, bl = along(pts, f), zig + k * 2.6 + rng.normal(0, 0.3), math.radians(rng.uniform(28, 52)), h * rng.uniform(0.34, 0.56) * (1.15 - f)
            d = dirh(bz) * math.cos(el) + UP * math.sin(el)
            br = [start, start + d * bl * 0.5 + UP * bl * 0.05, start + d * bl + UP * bl * 0.04]
            branches.append(br)
            leaf(start, bz, rng.uniform(0.035, 0.06), el * 0.8)
            for g in (0.45, 0.75, 1.0):
                flower(along(br, g), unit(br[2] - br[1]))
    for i in range(nbasal):
        az = a0 + i * GA
        leaf(dirh(az) * 0.012 + UP * 0.006, az, rng.uniform(0.1, 0.17), math.radians(rng.uniform(4, 28)))
    return dict(stems=stems, branches=branches, flowers=flowers, leaves=leaves)


def chicory(sk, lod):
    mb = MeshBuilder()
    for st in sk["stems"]:
        pts = st["pts"]
        if lod == "":
            gtube(mb, pts, [0.004, 0.0036, 0.0031, 0.0026, 0.002], 4, CH_STEM, 0.0, 1.0)
        elif lod == "_mid":
            gtube(mb, pts, [0.0048, 0.0042, 0.0036, 0.003, 0.0024], 3, mid_of(CH_STEM, 0.5, 0.6), 0.0, 1.0)
        else:
            strip(mb, pts[0], pts[4], 0.012, dirh(st["az"] + 1.57), mid_of(CH_STEM, 0.5, 0.6))
    for i, br in enumerate(sk["branches"]):
        if lod == "":
            gtube(mb, br, [0.0026, 0.0022, 0.0018], 4, CH_STEM, 0.4, 1.0)
        elif lod == "_mid":
            gtube(mb, br, [0.003, 0.0026, 0.002], 3, mid_of(CH_STEM, 0.5, 0.6), 0.0, 1.0)
        else:
            strip(mb, br[0], br[2], 0.009, UP, mid_of(CH_STEM, 0.5, 0.6))
    nopen, seen = sum(fl["open"] for fl in sk["flowers"]), 0
    for i, fl in enumerate(sk["flowers"]):
        c, n, r = fl["c"], fl["n"], fl["r"]
        e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.013)
        if not fl["open"]:
            if lod == "":
                spindle(mb, fl["p"], fl["p"] + n * 0.016, 0.0036, 3, mid_of(CH_STEM, 0.8, 0.7), fat=0.5)
            continue
        seen += 1
        if lod == "":  # the rays: straps, their ends square; a boss of blue stamens
            petals(mb, c, n, e1, e2, r, CH_PETAL, 0.12, notch=0.0, sh=0.9, wid=0.17, npet=13)
            disc(mb, c + n * r * 0.04, n, r * 0.2, mid_of(CH_FLOWER, 0.3), 5, dome=r * 0.1, hint=e1)
        elif lod == "_mid":
            quad(mb, c + n * r * 0.05, e1, e2, r * 1.12, CH_FLOWER, n)
            quad(mb, c, e1, n, r * 0.95, CH_FLOWER, unit(e2 + n * 0.5))
        elif seen % every(nopen, 11) == 0:
            tilted(mb, c, n, e1, e2, r * 1.9, mid_of(CH_FLOWER, 0.92))
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far" and (lf["L"] < 0.08 or i % 2):
            continue
        k = 1.0 if lod != "_far" else 1.4
        piece(mb, lf["p"], lf["d"], lf["nr"], lf["L"] * k, lf["L"] * 0.46 * k, CH_LEAF, droop=lf["droop"], rows=3 if lod == "" else 2, flip=i % 2 == 1)
    return mb


# ----------------------------------------------------------------------------------------------
# branched asphodel
# ----------------------------------------------------------------------------------------------
def asphodel_skel(seed, H, nleaf, nbranch):
    """Strap leaves from the root, the inner standing, the outer arched over; one scape, branched in its upper
    half; up each branch and up its own end a raceme: open stars below, buds above."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    leaves = []
    for i in range(nleaf):
        az, q = a0 + i * GA, (i + 0.5) / nleaf
        el0 = math.radians(max(4.0, 8 + 42 * q + rng.normal(0, 6)))
        ctl = arch(rng, dirh(az) * 0.016 * (0.3 + q) + UP * 0.003, dirh(az + rng.normal(0, 0.2)), el0, el0 + math.radians(rng.uniform(25, 80)), rng.uniform(0.32, 0.52))
        leaves.append(dict(ctl=ctl, out=dirh(az), w=rng.uniform(0.015, 0.023), cell=AS_LEAF[int(rng.random() < 0.3)], rows=5, roll=rng.normal(0, 0.25)))
    z = rng.uniform(0, 6.28)
    pts = [UP * H * f + dirh(z) * H * 0.03 * math.sin(math.pi * f) + dirh(z + 1.6) * H * 0.025 * f * f for f in (0.0, 0.3, 0.55, 0.8, 1.0)]
    lines = [[along(pts, 0.62), along(pts, 0.82), pts[-1]]]
    branches = []
    for k in range(nbranch):
        f = 0.44 + 0.3 * k / (nbranch - 1)
        start, bz, el, bl = along(pts, f), z + k * GA + rng.normal(0, 0.2), math.radians(rng.uniform(28, 46)), H * rng.uniform(0.24, 0.36) * (1.2 - f)
        d = dirh(bz) * math.sin(el) + UP * math.cos(el)
        mid = start + d * bl * 0.45 + dirh(bz) * bl * 0.06
        br = [start, mid, mid + unit(d + UP * 0.6) * bl * 0.55]
        branches.append(br)
        lines.append([along(br, 0.3), mid, br[2]])
    racemes = []
    for ln in lines:
        ax = unit(ln[2] - ln[0])
        fl, buds, z0 = [], [], rng.uniform(0, 6.28)
        nf = int(rng.integers(10, 13))
        for k in range(nf):
            f = 0.04 + 0.52 * k / (nf - 1) + rng.uniform(-0.02, 0.02)
            out = perp(ax, dirh(z0 + k * GA))[0]
            n = unit(out + ax * rng.uniform(0.1, 0.5))
            p = along(ln, f)
            fl.append(dict(p=p, c=p + n * 0.016, n=n, r=rng.uniform(0.021, 0.027), spin=rng.uniform(0, 6.28)))
        for k in range(11):
            f = 0.56 + 0.44 * k / 10
            out = perp(ax, dirh(z0 + 2.0 + k * GA))[0]
            buds.append(dict(p=along(ln, min(f, 0.999)), d=unit(ax * 0.8 + out * (0.9 - 0.5 * (f - 0.56) / 0.44)), L=rng.uniform(0.016, 0.022) * (1.4 - 0.6 * f)))
        racemes.append(dict(a=ln[0], b=ln[2], ax=ax, flowers=fl, buds=buds, spin=rng.uniform(0, 6.28)))
    return dict(leaves=leaves, pts=pts, branches=branches, racemes=racemes, z=z)


def asphodel(sk, lod):
    mb = MeshBuilder()
    nl = len(sk["leaves"])
    for i, b in enumerate(sk["leaves"]):
        if lod == "_far" and i % every(nl, 8):
            continue
        n = {"": 5, "_mid": 4, "_far": 3}[lod]
        pts, tan = cubic(b["ctl"], np.linspace(0, 1, n))
        w = b["w"] * (1.0 if lod != "_far" else 1.8)
        widths = [w * x for x in np.interp(np.linspace(0, 1, n), [0.0, 0.25, 0.7, 1.0], [0.85, 1.0, 0.7, 0.06])]
        blade(mb, pts, tan, b["out"], widths, b["cell"] if lod == "" else mid_of(b["cell"], 0.7, 0.5), cols=3 if lod == "" else 2, fold=0.35 if lod == "" else 0.0,
              roll=[b["roll"] * (0.4 + 0.6 * j / (n - 1)) for j in range(n)])
    pts = sk["pts"]
    if lod == "":
        gtube(mb, pts, [0.0058, 0.0052, 0.0045, 0.0036, 0.0022], 5, AS_STEM, 0.0, 1.0)
    elif lod == "_mid":
        gtube(mb, pts[::2], [0.0064, 0.005, 0.003], 3, mid_of(AS_STEM, 0.5, 0.6), 0.0, 1.0)
    else:
        strip(mb, pts[0], pts[4], 0.014, dirh(sk["z"]), mid_of(AS_STEM, 0.5, 0.6))
    for i, br in enumerate(sk["branches"]):
        if lod == "":
            gtube(mb, br, [0.0032, 0.0027, 0.0018], 4, AS_STEM, 0.5, 1.0)
        else:
            strip(mb, br[0], br[1], 0.007 if lod == "_mid" else 0.011, dirh(i * 1.3), mid_of(AS_STEM, 0.5, 0.6))
    for i, rc in enumerate(sk["racemes"]):
        if lod == "":
            for fl in rc["flowers"]:  # six narrow tepals in a star, a brown line down each
                e1, e2 = perp(fl["n"], dirh(fl["spin"]) + UP * 0.013)
                petals(mb, fl["c"], fl["n"], e1, e2, fl["r"], AS_TEPAL, 0.14, notch=0.0, sh=0.5, wid=0.21, npet=6)
                disc(mb, fl["c"] + fl["n"] * fl["r"] * 0.05, fl["n"], fl["r"] * 0.13, mid_of(AS_FLOWER, 0.24), 4, dome=fl["r"] * 0.12, hint=e1)
            for bd in rc["buds"]:
                spindle(mb, bd["p"], bd["p"] + bd["d"] * bd["L"], 0.0044, 3, AS_FRUIT, fat=0.55)
            continue
        L = float(np.linalg.norm(rc["b"] - rc["a"])) * 1.08
        k = 1.0 if lod == "_mid" else 1.25
        e1, e2 = perp(rc["ax"], dirh(rc["spin"]) + UP * 0.013)
        piece(mb, rc["a"], rc["ax"], e1, L, L * 0.44 * k, AS_SPIKE, droop=0.0, rows=3 if lod == "_mid" else 2, flip=i % 2 == 1)
        if lod == "_mid" or i == 0:
            piece(mb, rc["a"], rc["ax"], e2, L, L * 0.44 * k, AS_SPIKE, droop=0.0, rows=2, flip=i % 2 == 0)
        if lod == "_mid":
            for fl in rc["flowers"][::2]:
                e1, e2 = perp(fl["n"], dirh(fl["spin"]) + UP * 0.013)
                quad(mb, fl["c"], e1, e2, fl["r"] * 1.1, AS_FLOWER, fl["n"])
    return mb


# ----------------------------------------------------------------------------------------------
# limestone
# ----------------------------------------------------------------------------------------------
def outcrop_skel(seed, D, hk):
    """A weathered stone of an outcrop, a third of it in the ground: lumpy, worn in hollows, a few flats where it broke."""
    rng = np.random.default_rng(seed)
    sc = np.array([D / 2, D / 2 * hk, D / 2 * rng.uniform(0.7, 0.85)])
    lumps = [(rng.normal(0, 1, 3) * rng.uniform(1.4, 2.8), rng.uniform(0.05, 0.11), rng.uniform(0, 6.28)) for _ in range(7)]
    lumps += [(rng.normal(0, 1, 3) * rng.uniform(5.0, 9.0), rng.uniform(0.012, 0.024), rng.uniform(0, 6.28)) for _ in range(8)]
    planes = [(unit(rng.normal(0, 1, 3) + UP * 0.3), rng.uniform(0.74, 0.9)) for _ in range(6)]
    return dict(sc=sc, lumps=lumps, planes=planes, yaw=rng.uniform(0, 6.28), cy=sc[1] * 0.3, cell=LS_ROCK)


def outcrop(sk, lod):
    """Rings of points from its top down to the ground; its skin unrolled from its top (the cell's middle) to the
    ground (the cell's rim) down every side."""
    mb = MeshBuilder()
    N, nr = {"": (40, 20), "_mid": (16, 9), "_far": (10, 4)}[lod]
    P, _, _ = ag.cobble_grid(sk, N, nr)
    run = np.cumsum([[0.0] * N] + [[float(np.linalg.norm(P[i][j] - P[i - 1][j])) for j in range(N)] for i in range(1, nr)], axis=0)
    run = run / run[-1]
    UV = [[cuv(sk["cell"], 0.5 + 0.48 * run[i][j % N] * math.cos(2 * math.pi * j / N), 0.5 + 0.48 * run[i][j % N] * math.sin(2 * math.pi * j / N)) for j in range(N + 1)] for i in range(nr)]
    surf(mb, P, UV, hint=UP, wrap=True)
    return mb


def rubble_skel(seed, sizes, R):
    rng = np.random.default_rng(seed)
    stones = []
    for s in sizes:
        for _ in range(300):
            p = dirh(rng.uniform(0, 6.28)) * (R - 0.4 * s) * rng.random() ** 0.6 if stones else np.zeros(3)
            if all(np.linalg.norm(p - o["pos"]) > (s + o["size"]) * 0.44 for o in stones):
                st = ag.stone_new(rng, s, flatness=(0.5, 0.8), ncut=(4, 7), kind=int(rng.random() < 0.4))
                st["pos"] = p
                stones.append(st)
                break
    return dict(stones=stones)


def rubble(sk, lod):
    mb = MeshBuilder()
    for i, st in enumerate(sk["stones"]):
        cell, s = LS_TOP[st["kind"]], st["size"]
        level = {"": 3 if s > 0.13 else 2, "_mid": 2 if i < 3 else -1, "_far": 1 if i < 2 else -1}[lod]
        if level < 0:  # (a low four-sided point)
            V, T = ag.stone_mesh(st, 0, cut=False, lie=False)
            V[:, 1] *= 1.45 * (1 - 0.5 * st["sink"])
            ag.solid(mb, V, T, mid_of(cell, 0.3 if lod == "_far" else 0.5), st["uvo"])
            continue
        V, T = ag.stone_mesh(st, level)
        ag.solid(mb, V, T, cell if lod == "" else mid_of(cell, 0.5), st["uvo"], span=0.24 if lod == "" else 0.5, crease=0.8)
    return mb


# ----------------------------------------------------------------------------------------------
# ploughed clay
# ----------------------------------------------------------------------------------------------
def clod_skel(seed, R, H, n):
    """A thin mat of crumbs (see mat()); on it clods, the biggest towards its middle, smaller and deeper sunk
    towards its edge, none past where the mat begins to come down."""
    rng = np.random.default_rng(seed)
    m = Crust(rng, R, H, 1)
    m.soft = True
    sizes = sorted(0.05 * 4.0 ** (rng.random(n) ** 1.6), reverse=True)  # 5 to 20 cm: a few big, many small
    clods = []
    for s in sizes:
        for _ in range(200):
            p = dirh(rng.uniform(0, 6.28)) * R * 0.78 * max(0.1, 0.92 - 2.2 * (s - 0.05)) * rng.random() ** 0.6
            if float(m.q(p[0], p[2])) < 0.74 and all(np.linalg.norm(p - o["pos"]) > (s + o["size"]) * 0.4 for o in clods):
                clods.append(dict(size=s, pos=p, sc=np.array([s / 2, s / 2 * rng.uniform(0.6, 0.85), s / 2 * rng.uniform(0.7, 0.95)]), yaw=rng.uniform(0, 6.28), sink=rng.uniform(0.22, 0.42),
                                  lumps=[(rng.normal(0, 1, 3) * rng.uniform(1.5, 3.0), rng.uniform(0.05, 0.12), rng.uniform(0, 6.28)) for _ in range(5)], uvo=rng.uniform(0, 4, 2)))
                break
    return dict(m=m, clods=clods)


def clod(mb, m, cl, level, cell):
    """A clod: a ball, lumpy, lower than it is wide, sunk into the mat; all of it rounded (its normals are smooth
    right over it: it has no edges)."""
    V, T = octa(level)
    V = V * (1 + sum(a * np.cos(V @ w + ph) for w, a, ph in cl["lumps"]))[:, None] * cl["sc"] * ([1.0, 0.7, 1.0] if level == 0 else 1.0)
    c, s = math.cos(cl["yaw"]), math.sin(cl["yaw"])
    V = V @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
    y0 = float(m.height(cl["pos"][0], cl["pos"][2]))
    V[:, 1] += -V[:, 1].min() - cl["sink"] * np.ptp(V[:, 1])  # (so much of it under the mat's top; what is under is cut off)
    tmp = MeshBuilder()
    ag.solid(tmp, V + cl["pos"] * [1, 0, 1] + UP * 0.004, T, cell, cl["uvo"], span=0.3, crease=-2.0)
    for t, uv, n in zip(tmp.tris, tmp.uvs, tmp.nrm):
        mb.tri([mb.vert(np.array(tmp.verts[i]) + UP * (y0 - 0.004)) for i in t], uv, n)


def hump(mb, m, cl, n, cell):
    """A clod from further off: a low round hump in `n` sides (a top, a shoulder, a foot): nothing of it a point."""
    a, hh, b = cl["sc"] * [1.0, 2.0 * (1 - cl["sink"]), 1.0]
    c, s = math.cos(cl["yaw"]), math.sin(cl["yaw"])
    o = cl["pos"] * [1, 0, 1] + UP * (float(m.height(cl["pos"][0], cl["pos"][2])) - 0.004)
    P, UV = [], []
    for k, y in ((0.0, 1.0), (0.5, 0.88), (0.88, 0.5), (1.0, 0.0)) if n > 4 else ((0.0, 1.0), (0.68, 0.7), (1.0, 0.0)):
        row = [(k * a * math.cos(2 * math.pi * j / n), k * b * math.sin(2 * math.pi * j / n)) for j in range(n)]
        P.append([o + np.array([x * c + z * s, y * hh, -x * s + z * c]) for x, z in row])
        UV.append([cuv(cell, 0.5 + 0.48 * k * math.cos(2 * math.pi * j / n), 0.5 + 0.48 * k * math.sin(2 * math.pi * j / n)) for j in range(n + 1)])
    surf(mb, P, UV, hint=UP, wrap=True)


def mat(mb, m, top, edge, lod, spec):
    """A thin mat (cg.Crust): rings of points from its middle out, six more in each than in the last. Inside TAPER
    its skin is laid on from above, tiled; the rings from there out carry the edge's cell round it (mirrored tile
    by tile), the mat at the cell's bottom and nothing at its top. `spec`: the rings; the first of the edge's; the
    edge's tiles round it; the skin's tile, m; how much of its cell."""
    qs, i0, M, tile, part = spec
    V, tris, rows = [], [], []
    for i, q in enumerate(qs):
        n = max(1, 6 * i)
        row = []
        for j in range(n):
            th = 2 * math.pi * (j + 0.5 * (i % 2)) / n
            p = m.pt(q, th)
            p[1] = 0.0 if i == len(qs) - 1 else p[1] + 0.003
            row.append(len(V))
            V.append((p, m.normal(p, e=0.03), q, th))
        rows.append(row)
    for i in range(len(qs) - 1):
        a, b = rows[i], rows[i + 1]
        na, nb, ia, ib = len(a), len(b), 0, 0
        tha = lambda k: (k + 0.5 * (i % 2)) / na
        thb = lambda k: (k + 0.5 * ((i + 1) % 2)) / nb
        if i == 0:
            tris += [(a[0], b[j], b[(j + 1) % nb]) for j in range(nb)]
            continue
        while ia < na or ib < nb:  # (round both rings together, stepping on whichever is behind)
            if ib < nb and (ia >= na or thb(ib) + thb(ib + 1) <= tha(ia) + tha(ia + 1)):
                tris.append((a[ia % na], b[ib % nb], b[(ib + 1) % nb]))
                ib += 1
            else:
                tris.append((a[ia % na], b[ib % nb], a[(ia + 1) % na]))
                ia += 1
    tmp = MeshBuilder()
    cr, sr = (math.cos(m.rot + 0.5), math.sin(m.rot + 0.5)) if lod != "_far" else (1.0, 0.0)
    for t in tris:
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


def clods(sk, lod):
    mb = MeshBuilder()
    m, cls = sk["m"], sk["clods"]
    spec = {"": ([TAPER * i / 6 for i in range(7)] + [0.84, 0.92, 1.0], 6, 10, 0.3, 1.0),
            "_mid": ([0.0, 0.25, 0.5, TAPER, 0.9, 1.0], 3, 8, 0.6, 0.9),
            "_far": ([0.0, 0.45, TAPER, 1.0], 2, 4, 2.6 * m.R, 0.8)}[lod]
    mat(mb, m, CL_TOP, CL_FRINGE[0], lod, spec)
    for i, cl in enumerate(cls):
        if lod == "":
            clod(mb, m, cl, 2 if cl["size"] > 0.11 else 1, CL_CLOD)
        elif lod == "_mid" and i < 6:
            clod(mb, m, cl, 1, mid_of(CL_CLOD, 0.5))
        elif lod == "_mid" and i < 12:
            hump(mb, m, cl, 5, mid_of(CL_CLOD, 0.5))
        elif lod == "_far" and i < 2:
            hump(mb, m, cl, 4, mid_of(CL_CLOD, 0.3))
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "poppygeo_0": (poppy_skel, poppy, 6101, dict(H=0.6, plants=[(0.0, 0.0, 1.0), (0.075, 0.05, 0.86), (-0.06, 0.07, 0.92)], nstem=5, nbasal=5)),
    "poppygeo_1": (poppy_skel, poppy, 6112, dict(H=0.7, plants=[(0.0, 0.0, 1.0), (0.23, 0.1, 0.84), (-0.19, 0.2, 0.9), (-0.1, -0.25, 0.8), (0.2, -0.21, 0.94)], nstem=4, nbasal=4, fallen=0.55)),
    "rosemarygeo_0": (shrub_skel, shrub(lambda t: RM_SHOOT[0 if t["kind"] == "flower" else 1], RM_SHOOT[1], RM_MASS, 0.5, 14), 6201,
                      dict(R=0.42, H=0.8, nmain=7, nshoot=140, flower=0.6, nfl=0, dead=0.0, L=(0.17, 0.25), erect=1.1)),
    "thymegeo_0": (thyme_skel, thyme, 6301, dict(R=0.125, H=0.115, nsprig=150, heads=0.65)),
    "cistusgeo_0": (cistus_skel, shrub(lambda t: CI_SHOOT[t["var"]], CI_SHOOT[1], CI_MASS, 0.57, 10), 6401,
                    dict(nflower=18, R=0.42, H=0.66, nmain=7, nshoot=112, flower=0.0, nfl=0, dead=0.0, L=(0.14, 0.2), erect=0.7)),
    "broomgeo_0": (broom_skel, broom, 6501, dict(nflower=110, R=0.55, H=1.6, nmain=6, nstem=150, nspray=44)),
    "fennelgeo_0": (fennel_skel, fennel, 6601, dict(H=1.5, nstem=5, nray=15, nbasal=7)),
    "chicorygeo_0": (chicory_skel, chicory, 6701, dict(H=0.85, nstem=3, nbasal=7)),
    "kermesgeo_0": (shrub_skel, shrub(lambda t: KM_SHOOT[t["var"]], KM_SHOOT[0], KM_MASS, 0.57, 14), 6801,
                    dict(R=0.5, H=0.82, nmain=7, nshoot=130, flower=0.0, nfl=0, dead=0.0, L=(0.14, 0.21), erect=0.6)),
    "asphodelgeo_0": (asphodel_skel, asphodel, 6901, dict(H=0.95, nleaf=22, nbranch=5)),
    "limestonegeo_0": (outcrop_skel, outcrop, 7001, dict(D=0.7, hk=0.95)),
    "limestonegeo_1": (rubble_skel, rubble, 7012, dict(sizes=[0.2, 0.17, 0.15, 0.12, 0.1, 0.08, 0.06], R=0.3)),
    "clodgeo_0": (clod_skel, clods, 7101, dict(R=0.52, H=0.03, n=40)),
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


ATLASES = {ATLAS: build_medgeo_textures}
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
    # What they are for: the poppy scarlet; rosemary dark green and kermes oak darker, but neither black; cistus
    # leaves grey, its petals magenta; thyme grey-green; the broom's flowers yellow, and fennel's; chicory sky blue;
    # the asphodel white; limestone pale, a little warm; the clay grey-beige.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    cm = lambda r: wg.cell_mean(r, alb, mask)

    def dark(r):  # (the share of a cell's opaque texels that are near black)
        a, m = alb[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4], mask[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4]
        return float((a[m].sum(-1) < 90).mean())
    pp, rs, rm, ks, km, cs, cp = cm(PO_PETAL), cells_mean(RM_SHOOT, alb, mask), cm(RM_MASS), cells_mean(KM_SHOOT, alb, mask), cm(KM_MASS), cells_mean(CI_SHOOT, alb, mask), cm(CI_PETAL)
    tc, bp_, fu, cb, at, l0, lr, cc, ct = cm(TH_CUSHION), cm(SB_PETAL), cm(FN_UMBELLET[0]), cm(CH_PETAL), cm(AS_TEPAL), cm(LS_TOP[0]), cm(LS_ROCK), cm(CL_CLOD), cm(CL_TOP)
    for what, m, good in (("poppy petal", pp, pp[0] > 195 and pp[1] < 80 and pp[2] < 70), ("rosemary shoot", rs, rs[1] > rs[0] and rs[1] > rs[2] and 230 < rs.sum() < 400),
                          ("rosemary's inside", rm, rm[1] > rm[0] and rm.sum() > 150 and dark(RM_MASS) < 0.02), ("kermes oak twig", ks, ks[1] > ks[0] * 1.2 and ks[1] > ks[2] * 1.3 and 190 < ks.sum() < 330),
                          ("kermes oak's inside", km, km[1] > km[0] and km.sum() > 140 and dark(KM_MASS) < 0.02), ("cistus shoot", cs, cs.max() - cs.min() < 40 and cs[1] >= cs[0] and cs.sum() > 400),
                          ("cistus petal", cp, cp[0] > 195 and cp[1] < 120 and cp[2] > 130), ("thyme cushion", tc, tc[1] > tc[2] and 300 < tc.sum() < 430 and tc.max() - tc.min() < 50),
                          ("broom petal", bp_, bp_[0] > 235 and bp_[1] > 190 and bp_[2] < 80), ("fennel umbellet", fu, fu[0] > 200 and fu[1] > 175 and fu[2] < 110),
                          ("chicory ray", cb, cb[2] > 220 and cb[2] > cb[1] > cb[0] and cb[0] < 170), ("asphodel tepal", at, at.min() > 195 and at[0] >= at[2]),
                          ("limestone", l0, l0.min() > 165 and l0[0] >= l0[2] and l0[0] - l0[2] < 40), ("outcrop's stone", lr, lr.min() > 150 and lr[0] >= lr[2]),
                          ("clay clod", cc, cc[0] > cc[1] > cc[2] and 150 < cc[1] < 200 and cc[0] - cc[2] < 50), ("clay crumbs", ct, ct[0] > ct[1] > ct[2] and 130 < ct[1] < 190)):
        print("%-18s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"poppygeo": (-58, 12), "rosemarygeo": (-58, 14), "thymegeo": (-58, 24), "cistusgeo": (-58, 16), "broomgeo": (-58, 10), "fennelgeo": (-58, 10), "chicorygeo": (-58, 12),
        "kermesgeo": (-58, 14), "asphodelgeo": (-58, 12), "limestonegeo": (-58, 22), "clodgeo": (-58, 30)}
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("poppygeo_0", "poppygeo_1"), 12, 0.2), (("rosemarygeo_0", "cistusgeo_0"), 14, 0.2), (("kermesgeo_0", "limestonegeo_0"), 14, 0.2), (("broomgeo_0", "fennelgeo_0"), 10, 0.3),
    (("chicorygeo_0", "asphodelgeo_0"), 12, 0.3), (("thymegeo_0", "limestonegeo_1"), 22, 0.12), (("clodgeo_0",), 28, 0.15),
]


def mediterranean(sc):
    """Dry pale earth under them."""
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.3, 0.24, 0.15, 1)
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
        path = "/tmp/medgeo_row_%s.png" % kinds[0]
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
        build_medgeo_textures()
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
        bu.PLANTS, wg.woodland = PLANTS, mediterranean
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
