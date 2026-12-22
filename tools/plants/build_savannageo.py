# build_savannageo.py - the small things of a Kenyan bushed grassland's ground (Maasai Mara, Laikipia: red-brown
# soil, red oat grass to the knee, umbrella thorns over it) as real geometry, for where the rider is close enough
# (1 to 10 m, at a cyclist's eye height) to see a picture on a card for what it is. After photographs of each
# (iNaturalist, Kenya and East Africa):
#   thornlittergeo_0/1  what lies under an umbrella thorn: a patch about 1.2 m across of its shed leaflets (a fine
#                       khaki-brown scatter on the red soil), its coiled pale-brown pods (a spiral, 8 - 12 cm
#                       drawn out), fallen twigs with their paired white thorns (_1 with more twigs). Nowhere 3 cm
#                       thick. It lies flat: the game tilts it to the slope.
#   dunggeo_0           elephant dung: a pile of six boluses (12 - 18 cm), fibrous, olive-brown to straw, one
#                       broken open in two, crumbs about them.
#   dunggeo_1           zebra dung: a scatter of kidney-shaped lumps, 5 - 7 cm, olive-brown (mid-toned, not black).
#   aloegeo_0           Aloe secundiflora: a stemless rosette, 0.75 m across, of thick toothed grey-green leaves
#                       tinged red-brown to their ends; one branched stalk, 1 m, its flowers coral red, close-set
#                       along the upper side of each branch.
#   sansevieriageo_0    Sansevieria (Dracaena): a colony of fans of stiff, thick, banded grey-green sword leaves,
#                       0.6 - 1 m.
#   sodomgeo_0          Sodom apple (Solanum incanum): a grey-green felted shrub, 1.1 m, of lobed leaves; mauve
#                       star flowers; round yellow fruits, 3 cm.
#   scadoxusgeo_0       fireball lily (Scadoxus multiflorus): one spotted stalk, 45 cm, under a red ball of
#                       flowers 16 cm across; three broad leaves beside it.
#   gloriosageo_0       flame lily (Gloriosa superba) up a dry stick, 0.95 m: lance leaves ending in tendrils;
#                       four nodding flowers, their six red and yellow tepals swept back.
#   barleriageo_0       Barleria: a low spiny shrublet, 0.5 m, of small grey-green leaves in pairs; blue-violet
#                       flowers.
#   indigoferageo_0     Indigofera: an upright herb, 0.55 m, of pinnate grey-green leaves; spikes of small
#                       salmon-pink pea flowers.
#   tribulusgeo_0       Tribulus terrestris: a mat 0.8 m across of stems flat on bare soil, pinnate leaves in pairs
#                       along them, small yellow flowers. It lies flat.
#   commelinageo_0      Commelina benghalensis: a sprawling patch 40 cm across, fresh green; sky-blue flowers.
#   aervageo_0          Aerva: a woolly grey-white herb, 0.55 m: white-felted leaves, woolly white spikes.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump:
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles; 3000 at most)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "savannageo". Skins the geometry is wrapped in (stems, thorns, a pod, the dung, a fruit, a flower's
# tube, a woolly spike), and cut-out cells where the detail is finer than triangles can afford: every leaf's
# outline (the aloe's teeth, the Sodom apple's lobes, a pinnate leaf whole), a flower looked into, the litter
# looked down on (and its edge, thinning to single leaflets and then nothing); and, for the lower levels, a flame
# lily and a spike of pea flowers whole.
# The sun is overhead and hard here: no albedo is near black (the dung is mid-toned, the dry stick grey). What lies
# on the ground is cut out, not a mat: the red soil shows through it, most at its rim, which is the soil's colour.
# Nothing that lies stands up as a shard at the far level (thorns and pods are left out or laid flat there).
# The grass is knee high: what flowers stands through it (aloe, Sodom apple, flame lily, fireball, Indigofera,
# Aerva, Barleria, all at their real, generous size) or grows where it is bare (Tribulus, Commelina).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_savannageo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_savannageo.py textures     # only the atlas
#     python3 -I tools/plants/build_savannageo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_savannageo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_savannageo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_savannageo.py lineup       # only the line-up
#     python3 -I tools/plants/build_savannageo.py models previews aloegeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{thornlittergeo_0/1,dunggeo_0/1,aloegeo_0,sansevieriageo_0,sodomgeo_0,scadoxusgeo_0,
#                         gloriosageo_0,barleriageo_0,indigoferageo_0,tribulusgeo_0,commelinageo_0,aervageo_0}{,_mid,_far}.glb
#     game/assets/plants/textures/savannageo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, savannageo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_rforestgeo.py (whose leaves, stalks and litter this one's follow) and build_sakurageo.py:
# Y up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material
# "plant:savannageo", no images embedded, baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX
# normal maps, UVs inside [0,1] and kept inside their cells. Smooth normals. The litter and the Tribulus touch
# y = 0 all round their footprints. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
import build_meadowgeo as md  # noqa: E402  (orb(), pea(), side_on())
from build_plants import Canvas, MeshBuilder, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import PAD, _d, blade, blit, cell_canvas, cubic, cuv, dirh, disc, fill, gauss, gtube, leaf_frame, mid_of, perp, piece, ramp, spindle, strip, surf  # noqa: E402
from build_woodfloor2 import mx, px, streaks  # noqa: E402
from build_alpinegeo import ball, dot, flat, leaf1, leaf4, nz  # noqa: E402
from build_moorgeo import arch, stem_skin  # noqa: E402
from build_meadowgeo import every, orb  # noqa: E402
from build_canyongeo import Crust, knobs  # noqa: E402
from build_medgeo import along, mat  # noqa: E402
from build_sakurageo import cut, uvgrid  # noqa: E402
from build_rforestgeo import lamina, ovate, paint_leaf, ringed, sheet_spec, stalk, stalk_pts  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "savannageo"
LINEUP_COPY = "/mnt/project-files/savannageo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LODS = ("", "_mid", "_far")
NEAR = {"thornlittergeo": (1000, 3000), "dunggeo": (500, 3000), "aloegeo": (1000, 3000), "sansevieriageo": (800, 3000), "sodomgeo": (1000, 3000), "scadoxusgeo": (500, 3000),
        "gloriosageo": (600, 3000), "barleriageo": (1000, 3000), "indigoferageo": (800, 3000), "tribulusgeo": (800, 3000), "commelinageo": (600, 3000), "aervageo": (1000, 3000)}
FLAT = ("thornlittergeo", "tribulusgeo")  # (these lie on the ground: their lowest points are at y = 0 all across them)
THIN = {"thornlittergeo": 0.03, "tribulusgeo": 0.04}  # (and these no thicker than this)
MOUND = ()  # (none a mound under its middle)
SOIL = rgb(152, 86, 56)  # (the savanna's red earth: what the litter's dust and rim are)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Stalks and skins (opaque; a cell's bottom is the part's base): a fallen twig; a thorn (white, its point brown);
# the stems of the Sodom apple, the dry stick, the flame lily, Barleria, Indigofera, Tribulus, Commelina, Aerva; the
# fireball's spotted stalk; the aloe's; Aerva's woolly spike; an aloe flower's tube; a branch of them from far off.
TW_SKIN = (0, 0, 32, 160)
TL_THORN = (32, 0, 64, 160)
SO_STEM = (64, 0, 96, 160)
GL_STICK = (96, 0, 128, 160)
GL_VINE = (128, 0, 160, 160)
BA_STEM = (160, 0, 192, 160)
IN_STEM = (192, 0, 224, 160)
TR_STEM = (224, 0, 256, 160)
CO_STEM = (256, 0, 288, 160)
AE_STEM = (288, 0, 320, 160)
SC_STEM = (320, 0, 352, 160)
AL_STALK = (352, 0, 384, 160)
AE_SPIKE = (384, 0, 416, 160)
AL_FLOWER = (416, 0, 448, 160)
AL_RACEME = (448, 0, 512, 160)
# Elephant dung (a bolus's skin, opaque; and what is inside a broken one); zebra dung. The Sodom apple's fruit
# (its stalk's end at the top). Flowers looked into (cut out): the Sodom apple's, Barleria's, Tribulus's.
DG_ELE = (512, 0, 704, 160)
DG_ZEB = (704, 0, 832, 160)
DG_IN = (832, 0, 928, 96)
SO_FRUIT = (928, 0, 1024, 96)
SO_FLOWER = (832, 96, 896, 160)
BA_FLOWER = (896, 96, 960, 160)
TR_FLOWER = (960, 96, 1024, 160)
# Leaves (cut out; the foot at the bottom): the aloe's, toothed; the Sansevieria's, two; the Sodom apple's, two;
# Barleria's and Aerva's, two each; the fireball's; the flame lily's, its end a tendril; a flame lily's tepal. The
# flame lily whole from the side (the lower levels'); a fireball's floret from the side; the ball's skin (opaque);
# a spike of Indigofera from the side.
AL_LEAF = (0, 160, 112, 416)
SN_LEAF = [(112, 160, 192, 416), (192, 160, 272, 416)]
SO_LEAF = [(272, 160, 400, 352), (400, 160, 528, 352)]
BA_LEAF = [(272, 352, 336, 416), (336, 352, 400, 416)]
AE_LEAF = [(400, 352, 464, 416), (464, 352, 528, 416)]
SC_LEAF = (528, 160, 656, 416)
GL_LEAF = (656, 160, 736, 416)
GL_TEPAL = (736, 160, 800, 416)
GL_FLOWER = (800, 160, 928, 288)
SC_FLORET = (928, 160, 1024, 288)
SC_HEAD = (800, 288, 928, 416)
IN_SPIKE = (928, 288, 1024, 416)
# Pinnate leaves whole (cut out): Indigofera's, Tribulus's; Commelina's leaf. A pea flower's standard (opaque);
# Commelina's petal and spathe; a flame lily's stamen. A pod's skin (opaque); a coiled pod looked down on; a bit of
# a shed thorn leaf (its pinnae and their leaflets). Crumbs of dung on the ground.
IN_LEAF = [(0, 416, 96, 576), (96, 416, 192, 576)]
TR_LEAF = [(192, 416, 272, 576), (272, 416, 352, 576)]
CO_LEAF = [(352, 416, 432, 576), (432, 416, 512, 576)]
IN_PETAL = (512, 416, 576, 496)
CO_PETAL = (576, 416, 640, 496)
CO_SPATHE = (640, 416, 704, 496)
GL_STAMEN = (704, 416, 768, 496)
TL_POD = (512, 496, 576, 576)
TL_PODTOP = (576, 496, 640, 576)
TL_PINNA = [(640, 496, 704, 576), (704, 496, 768, 576)]
DG_CRUMB = (768, 416, 896, 576)
# The thorn litter looked down on (cut out, mirrored: it tiles), and its edge (the patch at the bottom, single
# leaflets and then nothing at the top).
TL_TOP = [(0, 576, 224, 800), (224, 576, 448, 800)]
TL_FRINGE = [(448, 576, 672, 800), (672, 576, 896, 800)]


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def al_prof(t):
    """An aloe leaf's width up it (of its foot's): broadest at its foot, drawn evenly to a point."""
    return np.clip(1 - t, 0, 1) ** 0.62


def sn_prof(t):
    """A Sansevieria leaf's: a sword, a little narrower at its foot, its sides nearly parallel, then a point."""
    return np.minimum(np.minimum(1.0, 0.72 + 0.7 * t), (np.clip(1 - t, 0, 1) / 0.28) ** 0.65)


def tapered(prof, W=0.47, teeth=0, tooth=0.0):
    """A thick leaf's outline in its cell, its width by `prof`; `teeth` of them up each margin, `tooth` deep."""
    def fn(u, v):
        t = np.clip(v, 0, 1)
        wd = W * (1 - tooth) * prof(t)
        if teeth:
            wd = wd + W * tooth * np.clip(1 - np.abs((t * teeth) % 1.0 - 0.5) * 4, 0, 1) * (t < 0.92) * (wd > 0.03)
        return (np.abs(u - 0.5) < wd).astype(np.float32), wd
    return fn


def lobed(base, n=3.2, depth=0.22, ph=0.0):
    """An outline cut into `n` lobes a side (or, shallow and many, a wavy margin)."""
    def fn(u, v):
        _, wd = base(u, v)
        wd = wd * (1 - depth * (0.5 + 0.5 * np.cos(2 * math.pi * (v * n + ph))) * (v > 0.06))
        return (np.abs(u - 0.5) < wd).astype(np.float32), wd
    return fn


def face(cv, rng, rect, n, shape, lo, hi, eye, eye_r=0.1, stripe=None, R=0.47):
    """A flower looked into: `n` lobes (shape: how far in the gaps between them come, how pointed they are), paler
    or deeper to their ends; a line down each (`stripe`); its eye."""
    n1 = nz(rng, rect, 2.0, 2.0)

    def fn(u, v):
        rho, th = np.hypot(u - 0.5, v - 0.5), np.arctan2(v - 0.5, u - 0.5)
        k = np.abs(np.cos(0.5 * n * th))
        c = mx(lo, hi, 0.3 + 0.2 * n1 + 0.5 * rho / R)
        if stripe is not None:
            c = mx(c, stripe, 0.6 * smoothstep(0.9, 1.0, k) * smoothstep(eye_r, eye_r * 2.5, rho))
        c = mx(c, eye, smoothstep(eye_r * 1.3, eye_r * 0.8, rho))
        return c, 0.6 * k - 2 * rho, 0.5, (rho < R * (shape[0] + (1 - shape[0]) * k ** shape[1])).astype(np.float32)
    fill(cv, rect, fn)


def pinnate(sub, rng, p, ang, ln, npair, L, W, col, stem, lean=1.0, end=True, sw=0.9):
    """A pinnate leaf painted whole: `npair` pairs of leaflets up its rachis, one at its end."""
    p, d = np.asarray(p, float), _d(ang)
    for k in range(npair):
        f = 0.14 + (0.84 if not end else 0.7) * k / max(npair - 1, 1)
        for sg in (-1, 1):
            sub.leaf(p + d * ln * f, ang + sg * lean * rng.uniform(0.9, 1.1), L * rng.uniform(0.85, 1.05) * (1 - 0.3 * abs(f - 0.5)), W, col(rng), hamp=1.2, rough=0.6, shade=0.15, rib=0.15)
    if end:
        sub.leaf(p + d * ln * 0.86, ang + rng.normal(0, 0.08), L, W, col(rng), hamp=1.2, rough=0.6, shade=0.15, rib=0.15)
    sub.capsule(p, p + d * ln * (0.88 if end else 0.98), sw, sw * 0.6, stem, stem, hamp=1.2, rough=0.6, shade=0.0)


def fibres(sub, rng, n, cols, L=(5, 14), r=(0.6, 1.0), dense=None, hamp=1.3):
    """Chewed grass: short straws every way."""
    w, h = sub.w / sub.sx, sub.h / sub.sy
    for _ in range(n):
        p = np.array([rng.uniform(0, w), rng.uniform(0, h)])
        if dense is not None and rng.random() > dense(p[0] / w, 1 - p[1] / h):
            continue
        c, rr = cols[int(rng.integers(len(cols)))] * rng.uniform(0.92, 1.08), rng.uniform(*r)
        sub.capsule(p, p + _d(rng.uniform(0, 6.28)) * rng.uniform(*L), rr, rr * 0.8, c, c * 1.05, hamp=hamp, rough=0.85, shade=0.1)


def tl_col(rng, old=0.0):
    """A shed leaflet's colour: khaki-brown, now and then olive still or bleached to straw; the older, the soil's."""
    k = rng.random()
    c = rgb(134, 132, 76) if k < 0.12 else rgb(192, 170, 118) if k < 0.22 else _mix(rgb(164, 140, 88), rgb(132, 104, 66), rng.random())
    return _mix(c * rng.uniform(0.92, 1.08), SOIL * 1.05, old)


def tl_pinna(sub, rng, p, ang, ln, c):
    """A pinna painted small: its stalk, a tiny leaflet each side every millimetre or two."""
    p, d = np.asarray(p, float), _d(ang)
    for k in range(int(ln / 1.5)):
        b = p + d * (0.8 + 1.5 * k)
        for sg in (-1, 1):
            sub.capsule(b, b + _d(ang + sg * 1.15) * 1.9, 0.55, 0.4, c, c * 1.06, hamp=1.0, rough=0.8, shade=0.0)
    sub.capsule(p, p + d * ln, 0.35, 0.3, c * 0.85, c * 0.9, hamp=1.0, rough=0.8, shade=0.0)


POD = (rgb(196, 166, 116), rgb(168, 134, 90))  # a dry pod: pale brown; its shaded turns


def tl_pod(sub, rng, p, ang, L, A, r, turns=2.5):
    """A coiled pod looked down on: a flat band wound like a spring, drawn out a little, the far half of each
    turn under the near one."""
    p, d, s = np.asarray(p, float), _d(ang), _d(ang + math.pi / 2)
    n = int(turns * 14)
    pts = [p + d * L * i / n + s * A * math.sin(2 * math.pi * turns * i / n) for i in range(n + 1)]
    for under in (True, False):
        for i in range(n):
            up = math.cos(2 * math.pi * turns * (i + 0.5) / n) > 0
            if up == under:
                continue
            c = _mix(POD[1], POD[0], 0.25 if under else 1.0) * rng.uniform(0.95, 1.05)
            k = math.sin(math.pi * (i + 0.5) / n) ** 0.4
            sub.capsule(pts[i], pts[i + 1], r * k, r * k, c, c, hamp=1.6 if not under else 0.8, rough=0.7, shade=0.15)


def paint_thornlitter(cv, rng):
    stem_skin(cv, rng, TW_SKIN, [(0.0, rgb(120, 102, 86)), (0.5, rgb(146, 128, 108)), (1.0, rgb(134, 114, 94))], k=8, amp=0.14, rough=0.85)
    stem_skin(cv, rng, TL_THORN, [(0.0, rgb(186, 174, 154)), (0.25, rgb(226, 220, 204)), (0.8, rgb(236, 232, 218)), (1.0, rgb(158, 116, 88))], k=10, amp=0.05, rough=0.5)
    hf, n1 = knobs(rng, *(int(x) for x in px(TL_POD)), 9 * SS), streaks(rng, *px(TL_POD), 8)
    fill(cv, TL_POD, lambda u, v: (mx(POD[1], POD[0], 0.3 + 0.5 * hf + 0.2 * n1) * (1 - 0.1 * gauss(np.abs(u - 0.5) - 0.42, 0.05))[..., None], 1.5 * hf + 0.4 * n1, 0.7))  # the seeds' bosses under its skin
    sub = cell_canvas(TL_PODTOP)
    tl_pod(sub, rng, (32.0, 74.0), 0.0, 68.0, 17.0, 5.6)
    blit(cv, sub, TL_PODTOP)
    for i, rect in enumerate(TL_PINNA):  # a bit of a twice-pinnate leaf: its rachis, pairs of pinnae, their leaflets
        sub = cell_canvas(rect)
        c = (rgb(160, 138, 88), rgb(138, 122, 74))[i]
        p, ln = np.array([32.0 + (2 if i else -2), 76.0]), 66.0
        for k in range(4 + i):
            b = p + _d(0.0) * ln * (0.16 + 0.76 * k / (3 + i))
            for sg in (-1, 1):
                tl_pinna(sub, rng, b, sg * rng.uniform(0.95, 1.25), rng.uniform(15, 21) * (1 - 0.1 * k), c * rng.uniform(0.92, 1.08))
        sub.capsule(p, p + _d(0.0) * ln, 0.8, 0.5, c * 0.8, c * 0.9, hamp=1.3, rough=0.8, shade=0.0)
        blit(cv, sub, rect)
    for i, (top, edge) in enumerate(zip(TL_TOP, TL_FRINGE)):  # dust of the soil's colour, with holes; on it leaflets by the thousand, pinnae, a pod or two
        for kind, rect in enumerate((top, edge)):
            sub = cell_canvas(rect)
            w = rect[2] - rect[0]
            hole, n2 = nz(rng, rect, 2.0, 3.0), nz(rng, rect, 1.0, 12.0)
            flat(sub, SOIL * 0.98, 0.9, n2, 0.08)
            u, v = uvgrid(sub)
            a = smoothstep(-1.0, -0.55, hole + 0.35 * n2)
            if kind == 1:  # (the edge: less and less of it up the cell)
                a = a * smoothstep(-0.12, 0.12, 0.3 * hole + 0.25 * n2 - (v - 0.22) / 0.2)
            cut(sub, a)
            thin = (lambda q: 1.0) if kind == 0 else (lambda q: max(0.0, 1 - (1 - q[1] / w) / 0.86) ** 1.4)
            for k in range(5600):
                p = rng.uniform(1, w - 1, 2)
                if rng.random() > thin(p):
                    continue
                c = tl_col(rng, 0.5 * (1 - p[1] / w) if kind == 1 else 0.0)
                sub.capsule(p, p + _d(rng.uniform(0, 6.28)) * rng.uniform(0.9, 2.2), 0.62, 0.5, c, c * 1.05, hamp=1.0, rough=0.8, shade=0.0)
            for k in range(120 + 30 * i):
                p = rng.uniform(8, w - 8, 2)
                if rng.random() < thin(p):
                    tl_pinna(sub, rng, p, rng.uniform(0, 6.28), rng.uniform(6, 15), tl_col(rng))
            for k in range(4 if kind == 0 else 2):
                p = rng.uniform(34, w - 34, 2) if kind == 0 else np.array([rng.uniform(34, w - 34), rng.uniform(0.62, 0.84) * w])
                tl_pod(sub, rng, p, rng.uniform(0, 6.28), rng.uniform(20, 27), 5.4, 1.9)
            blit(cv, sub, rect)


STRAW = (rgb(190, 168, 112), rgb(166, 148, 96), rgb(140, 126, 80), rgb(206, 188, 134), rgb(122, 110, 72))


def paint_dung(cv, rng):
    for rect, base, cols, n in ((DG_ELE, rgb(132, 118, 76), STRAW, 2600), (DG_IN, rgb(166, 148, 98), STRAW[:4], 1100)):  # chewed grass and bark, pressed into a ball
        sub = cell_canvas(rect)
        flat(sub, base, 0.9, nz(rng, rect, 1.6, 3.0), 0.12)
        fibres(sub, rng, n, cols)
        blit(cv, sub, rect)
    sub = cell_canvas(DG_ZEB)  # finer and smoother, olive-brown; a little chaff in it; cracking as it dries
    n1, n2 = nz(rng, DG_ZEB, 2.0, 2.0), nz(rng, DG_ZEB, 1.0, 9.0)
    flat(sub, rgb(118, 104, 70), 0.75, n1, 0.1)
    fibres(sub, rng, 500, (rgb(150, 134, 90), rgb(104, 94, 64), rgb(134, 118, 78)), L=(3, 7), r=(0.5, 0.8), hamp=0.8)
    sub.rgb *= (1 - 0.14 * smoothstep(0.1, 0.0, np.abs(n2 + 0.4 * n1)))[..., None]
    blit(cv, sub, DG_ZEB)
    sub = cell_canvas(DG_CRUMB)  # crumbs and straws fallen about: thick in the cell's middle, none at its edge
    fibres(sub, rng, 520, STRAW, L=(4, 12), r=(0.7, 1.2), dense=lambda fx, fy: max(0.0, 1 - ((fx - 0.5) ** 2 + (fy - 0.5) ** 2) / 0.2) ** 1.2)
    for _ in range(60):
        p = np.array([64 + rng.normal(0, 22), 80 + rng.normal(0, 28)])
        if 10 < p[0] < 118 and 10 < p[1] < 150:
            dot(sub, p, rng.uniform(1.5, 4.0), _mix(rgb(128, 114, 74), rgb(160, 142, 94), rng.random()), hamp=1.6, rough=0.9)
    blit(cv, sub, DG_CRUMB)


def paint_aloe(cv, rng):
    def tinge(c, u, v, xr, ph, n1, n3):  # red-brown to its end and where the sun has been on it; a few pale flecks; fine lines along it
        c = mx(c, rgb(176, 116, 92), 0.7 * smoothstep(0.3, 1.0, v + 0.25 * n1))
        c = mx(c, rgb(196, 204, 176), 0.5 * smoothstep(1.7, 2.1, n3))
        return c * (1 + 0.04 * np.sin(u * 2 * math.pi * 16))[..., None]
    paint_leaf(cv, rng, AL_LEAF, tapered(al_prof, teeth=17, tooth=0.13), rgb(120, 144, 112), rgb(156, 172, 134), rgb(150, 166, 130), nside=1, slope=0.0, rough=0.45, pattern=tinge, pf=9.0, strength=0.0,
               edge=(rgb(150, 86, 62), 0.85))
    stem_skin(cv, rng, AL_STALK, [(0.0, rgb(122, 124, 90)), (0.5, rgb(146, 108, 84)), (1.0, rgb(170, 96, 76))], k=12, amp=0.08, rough=0.5)
    n1 = streaks(rng, *px(AL_FLOWER), 10)
    fill(cv, AL_FLOWER, lambda u, v: (ramp(v + 0.05 * n1, [(0.0, rgb(214, 70, 56)), (0.55, rgb(236, 96, 70)), (0.85, rgb(242, 138, 96)), (1.0, rgb(226, 196, 132))]), 0.5 * n1, 0.4))  # a tube: coral, its mouth paler
    hf = knobs(rng, *(int(x) for x in px(AL_RACEME)), 7 * SS)
    fill(cv, AL_RACEME, lambda u, v: (ramp(hf + 0.25 * (v - 0.5), [(0.0, rgb(176, 62, 52)), (0.5, rgb(226, 86, 64)), (1.0, rgb(246, 140, 100))]), 1.5 * hf, 0.45))


def paint_sansevieria(cv, rng):
    for i, rect in enumerate(SN_LEAF):  # bands across it, darker and paler, uneven; its margin red-brown, then a pale line
        def bands(c, u, v, xr, ph, n1, n3, i=i):
            b = np.sin(v * 2 * math.pi * (12 + 3 * i) + 1.6 * n1 + 3 * (u - 0.5) * (1 if i else -1))
            c = mx(c, rgb(90, 118, 90), 0.6 * smoothstep(0.1, 0.7, b))
            c = mx(c, rgb(178, 190, 158), 0.4 * smoothstep(-0.3, -0.9, b))
            return mx(c, rgb(206, 204, 176), 0.7 * smoothstep(0.66, 0.78, xr) * smoothstep(0.9, 0.78, xr))
        paint_leaf(cv, rng, rect, tapered(sn_prof, W=0.46), rgb(112, 138, 104), rgb(142, 162, 122), rgb(140, 160, 122), nside=1, slope=0.0, rough=0.4, pattern=bands, pf=3.0, strength=0.0, edge=(rgb(150, 92, 66), 0.9))


def paint_sodom(cv, rng):
    stem_skin(cv, rng, SO_STEM, [(0.0, rgb(132, 114, 90)), (0.4, rgb(134, 140, 106)), (1.0, rgb(154, 164, 126))], k=10, amp=0.1, rough=0.8)
    for i, rect in enumerate(SO_LEAF):  # felted, grey-green, the veins pale; its margin in shallow lobes
        paint_leaf(cv, rng, rect, lobed(ovate(a=0.8, b=0.62, tip=0.06, W=0.47), n=3.3 + 0.5 * i, depth=0.26, ph=0.1 + 0.2 * i), rgb(104, 130, 94) * (1 + 0.06 * i), rgb(140, 160, 118) * (1 + 0.06 * i), rgb(188, 196, 160),
                   nside=6, slope=0.9, rough=0.85, strength=0.7)
    face(cv, rng, SO_FLOWER, 5, (0.46, 2.4), rgb(140, 110, 196), rgb(182, 158, 222), rgb(242, 200, 52), eye_r=0.085, stripe=rgb(200, 184, 230))
    n1 = nz(rng, SO_FRUIT, 2.0, 2.0)

    def fruit(u, v):  # yellow, faintly marbled; at its top the green calyx's five points
        c = mx(rgb(226, 188, 54), rgb(246, 218, 92), 0.5 + 0.35 * n1)
        k = np.abs(np.cos(2.5 * u * 2 * math.pi))
        return mx(c, rgb(118, 138, 90), smoothstep(0.8, 0.86, v + 0.09 * k)), 0.3 * n1, 0.35
    fill(cv, SO_FRUIT, fruit)


def paint_scadoxus(cv, rng):
    n1, hf = streaks(rng, *px(SC_STEM), 10), knobs(rng, *(int(x) for x in px(SC_STEM)), 5 * SS, r=(0.3, 0.5))

    def stem(u, v):  # pale green, spotted red-brown towards its foot
        c = ramp(v, [(0.0, rgb(176, 160, 116)), (0.3, rgb(152, 178, 108)), (1.0, rgb(170, 192, 120))]) * (1 + 0.06 * n1)[..., None]
        return mx(c, rgb(148, 76, 66), 0.85 * smoothstep(0.35, 0.6, hf) * smoothstep(0.75, 0.3, v)), 0.5 * n1, 0.45
    fill(cv, SC_STEM, stem)
    paint_leaf(cv, rng, SC_LEAF, lobed(ovate(a=0.95, b=0.55, tip=0.06, W=0.47), n=9.0, depth=0.07), rgb(76, 138, 62), rgb(114, 172, 78), rgb(164, 200, 120), nside=10, slope=1.8, rough=0.4, strength=0.5)
    red = lambda: _mix(rgb(226, 48, 38), rgb(244, 84, 56), rng.random())
    sub = cell_canvas(SC_FLORET)  # a floret from the side: its stalk, six narrow tepals in a star, the stamens standing past them, their anthers yellow
    p = np.array([48.0, 124.0])
    q = p + np.array([0.0, -52.0])
    for k in range(6):
        ang = (k - 2.5) * 0.42 + rng.normal(0, 0.05)
        sub.leaf(q, ang, rng.uniform(34, 40), 5.0, red(), hamp=1.2, rough=0.45, shade=0.15, rib=0.1)
    for k in range(6):
        ang = (k - 2.5) * 0.3 + rng.normal(0, 0.05)
        e = q + _d(ang) * rng.uniform(52, 62)
        sub.capsule(q, e, 0.8, 0.7, rgb(236, 70, 50), rgb(240, 96, 64), hamp=1.0, rough=0.45, shade=0.0)
        dot(sub, e, 2.3, rgb(246, 206, 84), hamp=1.5, rough=0.5)
    sub.capsule(p, q, 1.5, 1.3, rgb(196, 96, 70), rgb(224, 62, 46), hamp=1.4, rough=0.45)
    dot(sub, q, 3.0, rgb(214, 60, 44), hamp=1.5, rough=0.45)
    blit(cv, sub, SC_FLORET)
    sub = cell_canvas(SC_HEAD)  # the ball's inside seen between its florets: red on red, yellow anthers
    flat(sub, rgb(212, 50, 40), 0.5, nz(rng, SC_HEAD, 1.6, 3.0), 0.1)
    for _ in range(500):
        p = rng.uniform(0, 128, 2)
        sub.leaf(p, rng.uniform(0, 6.28), rng.uniform(8, 15), 3.0, red(), hamp=1.2, rough=0.45, shade=0.15, rib=0.1)
    for _ in range(90):
        dot(sub, rng.uniform(2, 126, 2), 1.6, rgb(246, 208, 90), hamp=1.5, rough=0.5)
    blit(cv, sub, SC_HEAD)


def paint_gloriosa(cv, rng):
    stem_skin(cv, rng, GL_STICK, [(0.0, rgb(128, 112, 96)), (0.5, rgb(154, 142, 126)), (1.0, rgb(168, 158, 142))], k=10, amp=0.14, rough=0.9)  # dead wood, weathered grey
    stem_skin(cv, rng, GL_VINE, [(0.0, rgb(112, 138, 78)), (1.0, rgb(124, 170, 84))], k=12, amp=0.07, rough=0.45)
    paint_leaf(cv, rng, GL_LEAF, ovate(a=0.6, b=0.75, tip=0.24, W=0.44), rgb(78, 142, 62), rgb(116, 176, 80), rgb(160, 202, 118), nside=2, slope=6.0, rough=0.35, strength=0.4,
               pattern=lambda c, u, v, xr, ph, n1, n3: c * (1 + 0.05 * np.sin(xr * 2 * math.pi * 3))[..., None])

    def flame(c, u, v, xr, ph, n1, n3):  # yellow at its foot and along its crisped edge, red from there
        return mx(c, rgb(248, 214, 60), np.maximum(smoothstep(0.34, 0.14, v + 0.05 * n1), 0.9 * smoothstep(0.62, 0.95, xr + 0.1 * n3) * smoothstep(0.9, 0.4, v)))
    paint_leaf(cv, rng, GL_TEPAL, lobed(ovate(a=0.85, b=0.6, tip=0.05, W=0.46), n=8.0, depth=0.28), rgb(214, 36, 34), rgb(238, 66, 46), rgb(196, 30, 34), nside=1, slope=0.0, rough=0.35, pattern=flame, strength=0.4)
    sub = cell_canvas(GL_STAMEN)  # a stamen: a pale green thread, its anther across its end, orange-yellow
    sub.capsule((32.0, 76.0), (32.0, 22.0), 1.8, 1.4, rgb(176, 204, 112), rgb(214, 220, 120), hamp=1.3, rough=0.45)
    sub.capsule((16.0, 20.0), (48.0, 16.0), 4.2, 4.2, rgb(240, 176, 50), rgb(246, 198, 70), hamp=1.6, rough=0.5)
    blit(cv, sub, GL_STAMEN)
    sub = cell_canvas(GL_FLOWER)  # the flower from the side: hanging from its stalk, its tepals swept up like flames, its stamens spread below
    p = np.array([64.0, 92.0])
    for k in range(6):
        ang = (k - 2.5) * 0.36 + rng.normal(0, 0.05)
        b = p + _d(ang) * 3.0
        sub.leaf(b, ang, rng.uniform(70, 80), 15.0, _mix(rgb(216, 38, 34), rgb(238, 66, 46), rng.random()), hamp=1.4, rough=0.35, shade=0.2, rib=0.1)
        sub.leaf(b, ang, 24.0, 10.0, rgb(248, 214, 60), hamp=1.4, rough=0.35, shade=0.1, rib=0.0)
    for k in range(6):
        ang = (1 if k % 2 else -1) * (1.55 + 0.33 * (k // 2)) + rng.normal(0, 0.05)
        e = p + _d(ang) * rng.uniform(28, 34)
        sub.capsule(p, e, 1.2, 1.0, rgb(180, 206, 114), rgb(212, 218, 118), hamp=1.0, rough=0.45, shade=0.0)
        dot(sub, e, 3.4, rgb(242, 184, 56), hamp=1.5, rough=0.5)
    dot(sub, p, 4.5, rgb(126, 168, 84), hamp=1.5, rough=0.45)
    blit(cv, sub, GL_FLOWER)


def paint_barleria(cv, rng):
    stem_skin(cv, rng, BA_STEM, [(0.0, rgb(134, 116, 94)), (0.5, rgb(152, 138, 112)), (1.0, rgb(140, 152, 112))], k=10, amp=0.12, rough=0.8)
    for i, rect in enumerate(BA_LEAF):  # small, grey-green, a little felted, its midrib ending in a point
        paint_leaf(cv, rng, rect, ovate(a=0.95, b=0.62, tip=0.1, W=0.42), rgb(104, 130, 92) * (1 + 0.07 * i), rgb(140, 160, 116) * (1 + 0.07 * i), rgb(184, 194, 156), nside=5, slope=1.0, rough=0.7, strength=0.6)
    face(cv, rng, BA_FLOWER, 5, (0.66, 0.5), rgb(104, 98, 206), rgb(142, 132, 230), rgb(222, 216, 244), eye_r=0.1, stripe=rgb(92, 82, 190))


def gg(rng):
    return _mix(rgb(108, 138, 98), rgb(148, 170, 124), rng.random())


def paint_indigofera(cv, rng):
    stem_skin(cv, rng, IN_STEM, [(0.0, rgb(150, 112, 88)), (0.4, rgb(140, 142, 100)), (1.0, rgb(138, 158, 108))], k=12, amp=0.08, rough=0.6)
    for i, rect in enumerate(IN_LEAF):
        sub = cell_canvas(rect)
        pinnate(sub, rng, (48.0 + (3 if i else -3), 156.0), (0.03, -0.04)[i], 116.0, 3 + i, 34.0 - 4 * i, 15.0 - i, gg, rgb(138, 146, 100), lean=0.95)
        blit(cv, sub, rect)
    n1 = nz(rng, IN_PETAL, 2.0, 2.0)

    def petal(u, v):  # the standard: salmon pink, deeper and veined red at its foot, a pale eye there
        c = mx(rgb(236, 124, 104), rgb(246, 164, 140), 0.5 + 0.3 * n1 + 0.3 * (v - 0.5))
        c = mx(c, rgb(216, 66, 80), 0.7 * smoothstep(0.55, 0.15, v) * (0.6 + 0.4 * np.cos((u - 0.5) * 60)))
        return mx(c, rgb(250, 226, 190), 0.8 * smoothstep(0.16, 0.06, np.hypot(u - 0.5, v - 0.1))), 0.3 * n1 - 2 * np.abs(u - 0.5), 0.5
    fill(cv, IN_PETAL, petal)
    sub = cell_canvas(IN_SPIKE)  # a spike from the side: flowers open below, red buds close-set at its top
    p = np.array([48.0, 124.0])
    for k in range(22):
        f = (k + 0.5) / 22
        b = p + np.array([0.0, -112.0 * f])
        sg = 1 if k % 2 else -1
        c = _mix(_mix(rgb(238, 128, 108), rgb(246, 166, 142), rng.random()), rgb(206, 72, 76), smoothstep(0.55, 0.95, f))
        sub.leaf(b, sg * rng.uniform(0.9, 1.3) * (1 - 0.5 * f), 24.0 * (1 - 0.65 * f), 12.0 * (1 - 0.5 * f), c, hamp=1.4, rough=0.5, shade=0.2, rib=0.0)
    sub.capsule(p, p + np.array([0.0, -114.0]), 1.5, 1.0, rgb(142, 146, 100), rgb(176, 96, 86), hamp=1.3, rough=0.6)
    blit(cv, sub, IN_SPIKE)


def paint_tribulus(cv, rng):
    stem_skin(cv, rng, TR_STEM, [(0.0, rgb(160, 132, 96)), (0.4, rgb(150, 154, 104)), (1.0, rgb(140, 164, 104))], k=12, amp=0.08, rough=0.7)
    green = lambda r: _mix(rgb(96, 138, 78), rgb(132, 168, 98), r.random())
    for i, rect in enumerate(TR_LEAF):
        sub = cell_canvas(rect)
        pinnate(sub, rng, (40.0, 156.0), (0.02, -0.03)[i], 146.0, 6 + i, 19.0 - i, 8.0, green, rgb(150, 160, 106), lean=1.25, end=False, sw=0.8)
        blit(cv, sub, rect)
    face(cv, rng, TR_FLOWER, 5, (0.3, 0.45), rgb(240, 200, 40), rgb(250, 226, 78), rgb(206, 200, 70), eye_r=0.07)


def paint_commelina(cv, rng):
    ringed(cv, rng, CO_STEM, rgb(98, 148, 72), rgb(128, 172, 88), rgb(170, 178, 118), 5, rough=0.5, dark=rgb(140, 110, 100))
    for i, rect in enumerate(CO_LEAF):  # fresh green, its veins running its length beside the midrib
        paint_leaf(cv, rng, rect, lobed(ovate(a=0.85, b=0.58, tip=0.08, W=0.46), n=6.0, depth=0.06), rgb(70, 140, 58) * (1 + 0.08 * i), rgb(110, 178, 78) * (1 + 0.08 * i), rgb(160, 206, 120), nside=2, slope=5.0, rough=0.4, strength=0.5,
                   pattern=lambda c, u, v, xr, ph, n1, n3: c * (1 + 0.06 * np.sin(xr * 2 * math.pi * 3.5))[..., None])
    paint_leaf(cv, rng, CO_PETAL, ovate(a=1.9, b=0.42, tip=0.03, W=0.47), rgb(92, 146, 232), rgb(132, 184, 246), rgb(84, 130, 224), nside=4, slope=2.0, rough=0.4, strength=0.3)
    paint_leaf(cv, rng, CO_SPATHE, ovate(a=0.8, b=0.55, tip=0.1, W=0.47), rgb(96, 156, 80), rgb(128, 182, 98), rgb(164, 204, 128), nside=3, slope=4.0, rough=0.6, strength=0.4)


def paint_aerva(cv, rng):
    stem_skin(cv, rng, AE_STEM, [(0.0, rgb(176, 166, 140)), (0.4, rgb(196, 202, 180)), (1.0, rgb(214, 218, 200))], k=10, amp=0.06, rough=0.9)
    for i, rect in enumerate(AE_LEAF):  # white-felted: the green only just showing through
        paint_leaf(cv, rng, rect, ovate(a=1.15, b=0.6, tip=0.05, W=0.43), rgb(146, 166, 134) * (1 + 0.06 * i), rgb(186, 198, 170) * (1 + 0.06 * i), rgb(214, 220, 200), nside=5, slope=1.0, rough=0.92, strength=0.5)
    hf = knobs(rng, *(int(x) for x in px(AE_SPIKE)), 4 * SS)
    fill(cv, AE_SPIKE, lambda u, v: (ramp(hf + 0.2 * v, [(0.0, rgb(198, 194, 176)), (0.5, rgb(234, 232, 218)), (1.2, rgb(250, 250, 244))]), 1.4 * hf, 0.92))


def build_savannageo_textures():
    rng = np.random.default_rng(6131)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_thornlitter(cv, rng)
    paint_dung(cv, rng)
    paint_aloe(cv, rng)
    paint_sansevieria(cv, rng)
    paint_sodom(cv, rng)
    paint_scadoxus(cv, rng)
    paint_gloriosa(cv, rng)
    paint_barleria(cv, rng)
    paint_indigofera(cv, rng)
    paint_tribulus(cv, rng)
    paint_commelina(cv, rng)
    paint_aerva(cv, rng)
    finish_cards(cv, ATLAS, 1.0)



# ----------------------------------------------------------------------------------------------
# geometry: small parts
# ----------------------------------------------------------------------------------------------
def thick(mb, lf, lod, cell, prof, rows=6, cols=5, mid=(4, 3), chan=0.3, depth=0.75, far_k=1.1):
    """A succulent's leaf: its upper face a channel (the cell, cut out); under it its back, rounded, meeting the
    upper face at its edges (`prof`: the leaf's width up it, as its cell's is cut). Far off the upper face alone."""
    lamina(mb, lf, lod, cell, far_k=far_k, rows=rows, cols=cols, mid=mid, mid_k=1.0, fold=0.0, droop=-chan)
    if lod == "_far":
        return
    n, nc = (rows - 1, 5) if lod == "" else (3, 3)
    pts, tan = cubic(lf["ctl"], np.linspace(0, 1, n))
    sub, W = mid_of(cell, 0.4, 0.3), lf["w"]
    P, UV, H = [], [], []
    for i in range(n):
        s, nr = leaf_frame(tan[i], lf["out"])
        qe = 0.94 * float(prof(i / (n - 1)))
        row, uv, hint = [], [], []
        for j in range(nc):
            q = -1 + 2 * j / (nc - 1)
            row.append(pts[i] + s * q * W * qe * 0.5 + nr * 0.5 * W * qe * (depth * q * q - depth + chan * qe))
            uv.append(cuv(sub, (q + 1) / 2, i / (n - 1)))
            hint.append(s * q * 0.8 - nr)
        P.append(row)
        UV.append(uv)
        H.append(hint)
    surf(mb, P, UV, hint=H)


def bush_skel(seed, R, H, nstem, nside, nodes, L, wk=0.4, lean=(5, 32), side_len=(0.3, 0.45), pair=False, el=(45, 80), f0=0.3, r0=0.008, bow=0.12, pvar=0.4):
    """Stems from the root, leaning out the more the later, each with side shoots; leaves at their joints (in
    opposite pairs, each pair across the last, or one to a joint round the stem). Every shoot's end is kept (what
    flowers there), and every leaf's joint."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems, leaves, tips = [], [], []

    def shoot(o, out, ln, h, r, n, f0, main):
        pts = stalk_pts(o, out, ln, h, bow=bow, n=5, side=rng.normal(0, 0.03))
        stems.append(dict(pts=pts, r=(r, r * 0.45), out=out, main=main))
        z0 = rng.uniform(0, 6.28)
        for k in range(n):
            f = f0 + (1 - f0) * (k + 0.6) / n
            for s in ((0, 1) if pair else (0,)):
                lz, ll = z0 + k * (1.5708 if pair else GA) + s * math.pi + rng.normal(0, 0.2), rng.uniform(*L) * (0.75 + 0.25 * f)
                el0, node = math.radians(rng.uniform(*el)), along(pts, f)
                leaves.append(dict(ctl=arch(rng, node.copy(), dirh(lz), el0, el0 + math.radians(rng.uniform(10, 35)), ll), out=dirh(lz), w=ll * wk, var=int(rng.random() < pvar),
                                   roll=rng.normal(0, 0.25), f=f, node=node, main=main))
        tips.append(dict(c=pts[-1], ax=unit(pts[-1] - pts[-2]), out=out, main=main))
        return pts
    for i in range(nstem):
        q, az = (i + 0.5) / nstem, a0 + i * GA + rng.normal(0, 0.15)
        h = H * (1 - 0.3 * q) * rng.uniform(0.92, 1.0)
        pts = shoot(dirh(az) * R * 0.2 * q, dirh(az), math.radians(lean[0] + (lean[1] - lean[0]) * q + rng.normal(0, 3)), h, r0, nodes, f0, True)
        for k in range(nside):
            baz = az + (1 if k % 2 else -1) * rng.uniform(0.6, 1.5)
            shoot(along(pts, rng.uniform(0.35, 0.7)), dirh(baz), math.radians(rng.uniform(30, 55)), h * rng.uniform(*side_len), r0 * 0.55, max(2, nodes * 2 // 3), 0.3, False)
    return dict(stems=stems, leaves=leaves, tips=tips, rng=rng)


def stems(mb, sk, lod, cell, sides=(5, 3), wk=1.8):
    for st in sk["stems"]:
        stalk(mb, st["pts"], st["r"], lod, cell, st["out"], sides=sides[0] if st["main"] else sides[1], tube=st["main"], far=st["main"], wk=wk)


def foliage(mb, sk, lod, cells, near=(3, 3), mid=(3, 2), mid_skip=2, far_n=22, far_k=2.5, mid_k=1.35, fold=0.2, droop=0.0):
    """A bush's leaves: all of them; lower down every `mid_skip`th, bigger; far off about `far_n`, bigger still."""
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if (lod == "_mid" and i % mid_skip) or (lod == "_far" and i % every(nl, far_n)):
            continue
        lamina(mb, lf, lod, cells[lf["var"]], far_k=far_k, rows=near[0], cols=near[1], mid=mid, mid_k=mid_k, fold=fold, droop=droop)


def bloom(mb, c, n, r, cell, lod, dome=0.0):
    """A flower looked into, its cell on a shallow ten-sided cone; lower down on a square."""
    if lod == "":
        disc(mb, c, n, r, cell, 10, dome=dome)
    else:
        e1, e2 = perp(n, UP)
        md.quad(mb, c, e1, e2, r * (1.1 if lod == "_mid" else 1.6), cell, n)


# ----------------------------------------------------------------------------------------------
# thorn litter
# ----------------------------------------------------------------------------------------------
def thornlitter_skel(seed, R, H, nbit, npod, ntwig, var):
    """A sheet a centimetre thick (the litter is its skin, cut out); on it bits of shed leaves, each a surface of
    its own, lying flat, the outermost past its rim; coiled pods; twigs lying across it, a pair of thorns at
    every joint, flat or nearly."""
    rng = np.random.default_rng(seed)
    m = Crust(rng, R, H, 1)
    m.soft = True
    bits, pods, twigs = [], [], []
    for i in range(nbit):
        p = m.pt(1.04 * rng.random() ** 0.6, rng.uniform(0, 6.28))
        p[1] += 0.004 + rng.uniform(0.0, 0.006)
        d = dirh(rng.uniform(0, 6.28))
        nr = UP + dirh(rng.uniform(0, 6.28)) * rng.uniform(0.0, 0.12)
        L = rng.uniform(0.04, 0.065)
        bits.append(dict(p=p, d=d, nr=unit(nr - d * np.dot(nr, d)), L=L, W=L * 0.8, var=int(rng.integers(2))))
    for i in range(npod):
        c = m.pt(0.9 * math.sqrt((i + 0.5) / npod), i * GA + rng.normal(0, 0.4))
        pods.append(dict(c=c, d=dirh(rng.uniform(0, 6.28)), L=rng.uniform(0.05, 0.075), R=rng.uniform(0.012, 0.016), hv=rng.uniform(0.006, 0.008), turns=rng.uniform(2.0, 3.0), ph=rng.uniform(0, 6.28)))
    for i in range(ntwig):
        az, L = rng.uniform(0, 6.28), rng.uniform(0.26, 0.5)
        c, d, sd = m.pt(rng.uniform(0.1, 0.65), rng.uniform(0, 6.28)), dirh(az), dirh(az + 1.57)
        r = rng.uniform(0.003, 0.0045)
        pts = [c + d * L * (f - 0.5) + sd * L * b + UP * (0.006 + r) for f, b in ((0.0, 0.0), (0.35, rng.normal(0, 0.04)), (0.7, rng.normal(0, 0.04)), (1.0, rng.normal(0, 0.05)))]
        thorns = []
        for k in range(int(L / 0.036)):
            f = (k + 0.6) / (int(L / 0.036) + 0.2)
            b = along(pts, f)
            for sg in (-1, 1):
                dd = unit(d * rng.uniform(0.0, 0.5) + sd * sg * rng.uniform(0.7, 1.0) + UP * rng.uniform(0.0, 0.3))
                thorns.append((b, b + dd * rng.uniform(0.02, 0.055) * (1 - 0.4 * f)))
        twigs.append(dict(pts=pts, r=r, thorns=thorns))
    return dict(m=m, bits=bits, pods=pods, twigs=twigs, var=var)


def pod(mb, pd, lod):
    """A coiled pod: a flat band wound as a spring lying on its side, pressed down. Lower down its picture, flat."""
    c, d, L, R, hv = pd["c"], pd["d"], pd["L"], pd["R"], pd["hv"]
    sd = np.array([-d[2], 0.0, d[0]])
    if lod != "":  # (flat on the ground: nothing of it stands up)
        k = 1.15 if lod == "_mid" else 1.6
        piece(mb, c - d * L * 0.55 * k + UP * (hv + 0.004), d, UP, L * 1.1 * k, R * 2.5 * k, TL_PODTOP, droop=0.0, rows=2)
        return
    n = int(pd["turns"] * 6) + 1
    P, UV, Hh = [], [], []
    for i in range(n):
        t = i / (n - 1)
        a = 2 * math.pi * pd["turns"] * t + pd["ph"]
        mdl = c + d * L * (t - 0.5) + sd * R * math.cos(a) + UP * (hv * (1 + math.sin(a)) + 0.004)
        w = 0.0058 * math.sin(math.pi * (0.08 + 0.84 * t)) ** 0.4
        P.append([mdl - d * w, mdl + d * w])
        UV.append([cuv(TL_POD, 0.0, t), cuv(TL_POD, 1.0, t)])
        Hh.append([sd * math.cos(a) + UP * math.sin(a)] * 2)
    surf(mb, P, UV, hint=Hh)


def thornlitter(sk, lod):
    mb = MeshBuilder()
    m, var, nb = sk["m"], sk["var"], len(sk["bits"])
    mat(mb, m, TL_TOP[var], TL_FRINGE[var], lod, sheet_spec(lod))
    k = {"": 1.0, "_mid": 1.4, "_far": 2.2}[lod]
    for i, bt in enumerate(sk["bits"]):
        if (lod == "_mid" and i % 2) or (lod == "_far" and i % every(nb, 5)):
            continue
        piece(mb, bt["p"] - bt["d"] * bt["L"] * k * 0.5, bt["d"], bt["nr"], bt["L"] * k, bt["W"] * k, TL_PINNA[bt["var"]], droop=0.0, rows=2, flip=i % 2 == 1)
    for i, pd in enumerate(sk["pods"]):
        if lod != "_far" or i < 2:
            pod(mb, pd, lod)
    for i, tw in enumerate(sk["twigs"]):
        if lod == "":
            gtube(mb, tw["pts"], [tw["r"], tw["r"] * 0.85, tw["r"] * 0.7, tw["r"] * 0.5], 4, TW_SKIN, 0.0, 1.0)
            for a, b in tw["thorns"]:
                gtube(mb, [a, b], [0.0016, 0.0], 3, TL_THORN, 0.0, 1.0, close=True)
        elif lod == "_mid":
            for a, b in ((0, 2), (2, 3)):
                strip(mb, tw["pts"][a], tw["pts"][b], tw["r"] * 2.6, UP, mid_of(TW_SKIN, 0.5, 0.5))
            for a, b in tw["thorns"][::4]:  # (laid flat: a white line, not a spike)
                strip(mb, a, np.array([b[0], a[1], b[2]]), 0.005, UP, TL_THORN, fx=(0.2, 0.8))
        elif i < 3:
            strip(mb, tw["pts"][0], tw["pts"][3], tw["r"] * 2.8, UP, mid_of(TW_SKIN, 0.5, 0.5))
    top = THIN["thornlittergeo"] - 0.002
    mb.verts = [(x, min(y, top), z) for x, y, z in mb.verts]  # (nowhere 3 cm thick)
    return mb


# ----------------------------------------------------------------------------------------------
# dung
# ----------------------------------------------------------------------------------------------
def dung_skel(seed, kind, n):
    """Elephant: boluses in a heap, five on the ground against each other and one on them; one more broken in two,
    its halves fallen apart; crumbs about. Zebra: kidney-shaped lumps dropped in a loose scatter, some on others."""
    rng = np.random.default_rng(seed)
    balls, lumps, crumbs = [], [], []
    lobes = lambda: [(unit(rng.normal(0, 1, 3)), rng.uniform(-0.1, 0.13)) for _ in range(5)]
    if kind == 0:
        a0 = rng.uniform(0, 6.28)
        for i in range(n - 1):
            r = rng.uniform(0.062, 0.088)
            c = dirh(a0 + i * 2 * math.pi / (n - 1) + rng.normal(0, 0.1)) * rng.uniform(0.1, 0.125)
            balls.append(dict(c=c + UP * r * 0.8, r=r, up=unit(UP + rng.normal(0, 0.3, 3)), squash=rng.uniform(0.82, 0.92), half=False, lobes=lobes()))
        balls.append(dict(c=np.array([0.01, 0.135, -0.01]), r=0.072, up=unit(UP + rng.normal(0, 0.3, 3)), squash=0.88, half=False, lobes=lobes()))
        o, d = dirh(a0 + 0.9) * 0.3, dirh(a0 + 2.2)
        for sg in (-1, 1):
            balls.append(dict(c=o + d * sg * 0.035 + UP * 0.05, r=0.076, up=unit(d * sg + UP * 0.35 * (1 if sg > 0 else 0.1)), squash=1.0, half=True, lobes=lobes()))
        for i in range(9):
            az, L = rng.uniform(0, 6.28), rng.uniform(0.12, 0.2)
            p = (o * (0.9 if i < 4 else 0.0)) + dirh(rng.uniform(0, 6.28)) * rng.uniform(0.05, 0.14) * (1 if i < 4 else 2.0)
            crumbs.append(dict(p=np.array([p[0], 0.004, p[2]]), d=dirh(az), L=L, W=L * 0.8))
    else:
        for i in range(n):
            c = dirh(i * GA + rng.normal(0, 0.3)) * 0.2 * math.sqrt((i + 0.3) / n) * rng.uniform(0.8, 1.1)
            r, L, az = rng.uniform(0.016, 0.02), rng.uniform(0.05, 0.07), rng.uniform(0, 6.28)
            d, sd, bend = dirh(az), dirh(az + 1.57), rng.uniform(0.12, 0.3)
            y = r * 0.85 + (0.028 if i % 5 == 1 else 0.0)
            lumps.append(dict(pts=[c + d * L * (f - 0.5) + sd * bend * L * (4 * f * (1 - f) - 0.5) + UP * y for f in np.linspace(0, 1, 5)], r=r))
    return dict(kind=kind, balls=balls, lumps=lumps, crumbs=crumbs)


def bolus(mb, b, lod):
    """A ball of dung: lumpy, a little flattened; or half of one, its broken face what is inside it."""
    sides, rings = {"": (12, 8), "_mid": (6, 4), "_far": (4, 2)}[lod]
    c, r, up = b["c"], b["r"], b["up"]
    e1, e2 = perp(up, np.array([1.0, 0.0, 0.3]))
    cell = DG_ELE if lod == "" else mid_of(DG_ELE, 0.9)
    P, UV = [], []
    for i in range((rings // 2 if b["half"] else rings) + 1):
        ph, row = math.pi * i / rings, []
        for j in range(sides):
            a = 2 * math.pi * j / sides
            d = up * math.cos(ph) + (e1 * math.cos(a) + e2 * math.sin(a)) * math.sin(ph)
            p = d * r * (1 + sum(am * math.exp(-(1 - float(np.dot(d, nn))) * 4) for nn, am in b["lobes"]))
            row.append(c + p * np.array([1.0, b["squash"], 1.0]))
        P.append(row)
        UV.append([cuv(cell, j / sides, 1 - i / rings) for j in range(sides + 1)])
    surf(mb, P, UV, hint=[[p - c for p in row] for row in P], wrap=True)
    if b["half"]:
        disc(mb, c, -up, r * 1.02, DG_IN if lod == "" else mid_of(DG_IN, 0.8), sides, dome=0.012 if lod == "" else 0.0)


def dung(sk, lod):
    mb = MeshBuilder()
    for b in sk["balls"]:
        bolus(mb, b, lod)
    for i, cr in enumerate(sk["crumbs"]):
        if lod == "" or (lod == "_mid" and i % 2 == 0) or (lod == "_far" and i % 4 == 0):
            piece(mb, cr["p"] - cr["d"] * cr["L"] * 0.5, cr["d"], UP, cr["L"], cr["W"], DG_CRUMB, droop=0.0, rows=2)
    for i, lp in enumerate(sk["lumps"]):
        pts, r = lp["pts"], lp["r"]
        if lod == "":
            gtube(mb, [pts[0] + (pts[0] - pts[1]) * 0.25] + pts + [pts[4] + (pts[4] - pts[3]) * 0.25], [0.0, r * 0.72, r, r * 1.04, r, r * 0.72, 0.0], 7, DG_ZEB, 0.0, 1.0, close=True)
        elif lod == "_mid":
            gtube(mb, [pts[0] + (pts[0] - pts[1]) * 0.25, pts[1], pts[3], pts[4] + (pts[4] - pts[3]) * 0.25], [0.0, r * 1.05, r * 1.05, 0.0], 4, mid_of(DG_ZEB, 0.9), 0.0, 1.0, close=True)
        elif i % 4 != 3:
            spindle(mb, pts[0] + (pts[0] - pts[1]) * 0.25, pts[4] + (pts[4] - pts[3]) * 0.25, r * 1.25, 3, mid_of(DG_ZEB, 0.9), fat=0.5)
    return mb


# ----------------------------------------------------------------------------------------------
# Aloe secundiflora
# ----------------------------------------------------------------------------------------------
def aloe_skel(seed, R, H, nleaf, nbranch, nflower):
    """A rosette on the ground: the first leaves the youngest, standing; the later ones longer, lying out and
    curving up at their ends. From beside its middle one stalk, branching in its upper part; each branch goes out
    and levels, its flowers standing close along its upper side, the youngest (shortest) at its end."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    leaves, stalks, racemes = [], [], []
    for i in range(nleaf):
        q, az = (i + 0.5) / nleaf, a0 + i * GA
        out = dirh(az)
        L = R * (0.6 + 0.5 * q ** 0.7) * rng.uniform(0.94, 1.04)
        el0 = math.radians(14 + 62 * q + rng.normal(0, 4))
        leaves.append(dict(ctl=arch(rng, out * 0.03 * (0.2 + q) + UP * 0.07 * (1 - q), out, el0, el0 - math.radians(rng.uniform(4, 22)) * q, L), out=out, w=R * 0.36 * (0.8 + 0.2 * q), roll=0.0))
    az = a0 + 0.8
    sc = stalk_pts(dirh(az) * 0.02 + UP * 0.05, dirh(az), math.radians(5), H * 0.6, bow=0.04, n=4)
    stalks.append(dict(pts=sc, r=(0.011, 0.008), out=dirh(az)))
    for k in range(nbranch):
        last = k == nbranch - 1
        baz = az + k * GA + rng.normal(0, 0.2)
        pts = stalk_pts(along(sc, 0.5 + 0.5 * k / (nbranch - 1)), dirh(baz), math.radians(16 if last else rng.uniform(42, 55)), H * (0.37 if last else rng.uniform(0.3, 0.38)), bow=0.08 if last else 0.3, n=5)
        stalks.append(dict(pts=pts, r=(0.006, 0.004), out=dirh(baz)))
        fl = []
        for j in range(nflower):
            y = (j + 0.5) / nflower
            fr = 0.42 + 0.58 * y
            p, ax = along(pts, fr), unit(along(pts, min(fr + 0.05, 1.0)) - along(pts, fr - 0.05))
            sd = unit(np.cross(ax, UP))
            d = unit(UP * 0.8 + sd * rng.uniform(-0.8, 0.8) - ax * rng.uniform(0.1, 0.5))
            fl.append((p, d, 0.032 * (1 - 0.5 * y * y) * rng.uniform(0.9, 1.1)))
        racemes.append(dict(a=along(pts, 0.42) + UP * 0.012, b=pts[-1] + UP * 0.012, fl=fl))
    return dict(leaves=leaves, stalks=stalks, racemes=racemes)


def aloe(sk, lod):
    mb = MeshBuilder()
    for lf in sk["leaves"]:
        thick(mb, lf, lod, AL_LEAF, al_prof, rows=6, mid=(4, 3), chan=0.3, depth=0.8)
    for i, st in enumerate(sk["stalks"]):
        stalk(mb, st["pts"], st["r"], lod, AL_STALK, st["out"], sides=5 if i == 0 else 4, tube=i == 0, far=i == 0, wk=2.0)
    for rc in sk["racemes"]:
        if lod == "":
            for p, d, L in rc["fl"]:
                gtube(mb, [p, p + d * L * 0.5, p + d * L], [0.0036, 0.0056, 0.0], 3, AL_FLOWER, 0.0, 1.0, close=True)
        else:
            spindle(mb, rc["a"], rc["b"], 0.022 if lod == "_mid" else 0.03, 5 if lod == "_mid" else 3, mid_of(AL_RACEME, 0.9), fat=0.5)
    return mb


# ----------------------------------------------------------------------------------------------
# Sansevieria
# ----------------------------------------------------------------------------------------------
def sansevieria_skel(seed, R, H, nfan):
    """A colony: fans a hand apart, each of five or six leaves in one plane, the middle ones upright and the
    longest, the outer ones leaning out; each leaf's channel towards the fan's middle."""
    rng = np.random.default_rng(seed)
    leaves = []
    for k in range(nfan):
        c = dirh(k * GA + rng.normal(0, 0.3)) * R * math.sqrt((k + 0.2) / nfan)
        az, n = rng.uniform(0, 3.14), int(rng.integers(5, 7))
        hk = (1.0 if k == 0 else rng.uniform(0.62, 0.95))
        for j in range(n):
            x = (j + 0.5) / n * 2 - 1  # (-1 one end of the fan, 1 the other)
            out = dirh(az) * (1 if x > 0 else -1)
            L = H * hk * (1 - 0.35 * abs(x) ** 1.5) * rng.uniform(0.92, 1.0)
            el0 = math.radians(abs(x) * rng.uniform(24, 36) + rng.uniform(0, 4))
            leaves.append(dict(ctl=arch(rng, c + out * 0.02 * abs(x) * n, out, el0, el0 + math.radians(rng.uniform(-6, 9)), L), out=out, w=rng.uniform(0.065, 0.08) * (0.8 + 0.2 * hk), roll=0.0, var=int(rng.integers(2))))
    return dict(leaves=leaves)


def sansevieria(sk, lod):
    mb = MeshBuilder()
    for lf in sk["leaves"]:
        thick(mb, lf, lod, SN_LEAF[lf["var"]], sn_prof, rows=5, mid=(3, 3), chan=0.45, depth=1.0, far_k=1.15)
    return mb


# ----------------------------------------------------------------------------------------------
# Sodom apple
# ----------------------------------------------------------------------------------------------
def sodom_skel(seed, nflower, nfruit, **kw):
    """A bush; at some of its upper joints a flower on a short stalk, looking out; at lower ones a fruit hanging."""
    sk = bush_skel(seed, **kw)
    rng = sk["rng"]
    upper = [lf for lf in sk["leaves"] if lf["f"] > 0.66]
    lower = [lf for lf in sk["leaves"] if 0.4 < lf["f"] <= 0.66]
    sk["flowers"], sk["fruits"] = [], []
    for i in rng.permutation(len(upper))[:nflower]:
        b, o = upper[i]["node"], dirh(math.atan2(upper[i]["out"][2], upper[i]["out"][0]) + rng.uniform(1.2, 2.4))
        sk["flowers"].append(dict(pts=[b, b + o * 0.02 + UP * 0.012, b + o * 0.04 + UP * 0.012], n=unit(o + UP * rng.uniform(-0.1, 0.4)), r=rng.uniform(0.016, 0.019)))
    for i in rng.permutation(len(lower))[:nfruit]:
        b, o = lower[i]["node"], dirh(math.atan2(lower[i]["out"][2], lower[i]["out"][0]) + rng.uniform(1.2, 2.4))
        r = rng.uniform(0.014, 0.017)
        sk["fruits"].append(dict(pts=[b, b + o * 0.02 - UP * 0.004, b + o * 0.032 - UP * 0.026], r=r))
    return sk


def sodom(sk, lod):
    mb = MeshBuilder()
    stems(mb, sk, lod, SO_STEM, sides=(5, 3))
    foliage(mb, sk, lod, SO_LEAF, near=(3, 3), mid=(3, 2), far_n=20, far_k=2.0, fold=0.2, droop=0.1)
    for i, fl in enumerate(sk["flowers"]):
        if lod == "_far" and i % 2:
            continue
        c = fl["pts"][-1]
        if lod == "":
            gtube(mb, fl["pts"], [0.0016] * 3, 3, SO_STEM, 0.0, 1.0)
            spindle(mb, c, c + fl["n"] * 0.011, 0.0032, 3, mid_of(SO_FRUIT, 0.4, 0.4))  # the anthers: a yellow cone
        bloom(mb, c, fl["n"], fl["r"], SO_FLOWER, lod, dome=0.004)
    for i, fr in enumerate(sk["fruits"]):
        c, r = fr["pts"][-1] - UP * fr["r"] * 0.9, fr["r"]
        if lod == "":
            gtube(mb, fr["pts"], [0.0018] * 3, 3, SO_STEM, 0.0, 1.0)
            orb(mb, c, r, SO_FRUIT, sides=7, rings=(0.62, 0.0, -0.62))
        elif lod == "_mid":
            orb(mb, c, r * 1.1, SO_FRUIT, sides=4)
        elif i % 3 == 0:
            ball(mb, c, r * 1.5, mid_of(SO_FRUIT, 0.5, 0.4), sides=3)
    return mb


# ----------------------------------------------------------------------------------------------
# fireball lily
# ----------------------------------------------------------------------------------------------
def scadoxus_skel(seed, H, R, nfloret):
    """One stalk; on it a ball of florets, each on its own thin stalk from the one point, standing out every way.
    Beside it a short false stem of sheaths and three broad leaves arching from it."""
    rng = np.random.default_rng(seed)
    az = rng.uniform(0, 6.28)
    pts = stalk_pts((0.0, 0.0, 0.0), dirh(az), math.radians(4), H, bow=0.04, n=4)
    ax = unit(pts[-1] - pts[-2])
    c = pts[-1] + ax * R * 0.8
    florets = []
    for i in range(nfloret):
        y = 1 - 1.9 * (i + 0.5) / nfloret  # (all round, but for straight down the stalk)
        d = unit(dirh(i * GA) * math.sqrt(1 - y * y) + ax * y)
        florets.append(dict(d=d, nr=perp(d, unit(rng.normal(0, 1, 3)))[0], L=R * rng.uniform(0.86, 1.0)))
    o = dirh(az + 2.5) * 0.045
    sheath = [o, o + UP * 0.06 + dirh(az + 2.5) * 0.006, o + UP * 0.1 + dirh(az + 2.5) * 0.01]
    leaves = []
    for k in range(3):
        out = dirh(az + 2.5 + (k - 1) * 1.9 + rng.normal(0, 0.2))
        L, el0 = rng.uniform(0.27, 0.34), math.radians(rng.uniform(22, 40))
        leaves.append(dict(ctl=arch(rng, sheath[-1] - UP * 0.02, out, el0, el0 + math.radians(rng.uniform(35, 60)), L), out=out, w=L * 0.4, roll=rng.normal(0, 0.15)))
    return dict(pts=pts, ax=ax, c=c, R=R, florets=florets, sheath=sheath, leaves=leaves, az=az)


def scadoxus(sk, lod):
    mb = MeshBuilder()
    c, R, ax, nf = sk["c"], sk["R"], sk["ax"], len(sk["florets"])
    stalk(mb, sk["pts"], (0.0105, 0.008), lod, SC_STEM, dirh(sk["az"]), sides=6, wk=1.6)
    if lod == "":
        gtube(mb, sk["sheath"], [0.014, 0.012, 0.009], 6, mid_of(SC_STEM, 0.9, 0.3), 0.0, 1.0)
    else:
        strip(mb, sk["sheath"][0], sk["sheath"][2], 0.03, dirh(sk["az"] + 2.5) + UP * 0.3, mid_of(SC_STEM, 0.5, 0.3))
    for lf in sk["leaves"]:
        lamina(mb, lf, lod, SC_LEAF, far_k=1.15, rows=6, cols=5, mid=(3, 3), mid_k=1.05, fold=0.25, droop=0.1)
    if lod == "":
        orb(mb, c, R * 0.5, SC_HEAD, up=ax, sides=8, rings=(0.72, 0.25, -0.3, -0.78))
    else:
        orb(mb, c, R * (0.74 if lod == "_mid" else 0.9), SC_HEAD if lod == "_mid" else mid_of(SC_HEAD, 0.9), up=ax, sides=7 if lod == "_mid" else 6, rings=(0.5, -0.45) if lod == "_mid" else (0.62, 0.0, -0.62))
    for i, fl in enumerate(sk["florets"]):
        if (lod == "_mid" and i % 3) or (lod == "_far" and i % every(nf, 6)):
            continue
        piece(mb, c + fl["d"] * R * 0.08, fl["d"], fl["nr"], fl["L"] * 0.92, R * 0.62, SC_FLORET, droop=0.0, rows=2)
    return mb


# ----------------------------------------------------------------------------------------------
# flame lily up a dry stick
# ----------------------------------------------------------------------------------------------
def gloriosa_skel(seed, H, nleaf, nflower):
    """A dead stem, grey, with the stubs of its branches; a thin green stem winding up it and over its top; a
    leaf at every joint, to one side and the other, its end a tendril; from the upper joints flowers, each on a
    stalk that goes out, up and over, so that it hangs: its six tepals swept back up, its stamens spread below."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    hs = H * 0.9
    stick = [np.array([0.022 * math.sin(2.4 * f + a0) * f, hs * f, 0.02 * math.sin(3.1 * f + 1.0) * f]) for f in np.linspace(0, 1, 6)]
    rs = list(np.linspace(0.0125, 0.005, 6))
    stubs = []
    for f, ln in ((0.42, 0.24), (0.63, 0.17), (0.8, 0.12)):
        b, d = along(stick, f), unit(dirh(rng.uniform(0, 6.28)) * 0.75 + UP * rng.uniform(0.5, 0.8))
        stubs.append([b, b + d * ln * 0.5 + UP * 0.01, b + d * ln])
    th = lambda f: a0 + 2 * math.pi * 1.75 * f
    vine, outs = [], []
    for k in range(15):
        f = k / 14
        p = along(stick, f * 0.98) + dirh(th(f)) * (0.0125 - 0.0075 * f + 0.006)
        vine.append(p if k else np.array([p[0] + 0.02, 0.0, p[2]]))
        outs.append(dirh(th(f)))
    e = dirh(th(1.0) + 0.6)
    vine += [vine[-1] + e * 0.045 + UP * 0.045, vine[-1] + e * 0.1 + UP * 0.05]
    outs += [UP, UP]
    leaves, flowers = [], []
    for k in range(nleaf):
        f = 0.1 + 0.9 * (k + 0.5) / nleaf
        b, out = along(vine, f), dirh(th(f) + (1.0 if k % 2 else -1.0) + rng.normal(0, 0.25))
        L, el0 = rng.uniform(0.1, 0.14), math.radians(rng.uniform(50, 78))
        leaves.append(dict(ctl=arch(rng, b.copy(), out, el0, el0 + math.radians(rng.uniform(25, 55)), L), out=out, w=L * 0.24, roll=rng.normal(0, 0.2)))
    for k in range(nflower):
        f = 0.5 + 0.5 * (k + 0.5) / nflower
        b = along(vine, f)
        o = dirh(th(f) + rng.normal(0, 0.5) + (2.2 if k % 2 else 0.0))
        ped = [b, b + o * 0.035 + UP * 0.045, b + o * 0.08 + UP * 0.058, b + o * 0.105 + UP * 0.038]
        flowers.append(dict(ped=ped, c=ped[-1], o=o, ax=unit(o * 0.22 - UP), spin=rng.uniform(0, 1.0), k=rng.uniform(0.92, 1.08)))
    return dict(stick=stick, rs=rs, stubs=stubs, vine=vine, outs=outs, leaves=leaves, flowers=flowers)


def gloriosa(sk, lod):
    mb = MeshBuilder()
    stick, rs, vine, outs = sk["stick"], sk["rs"], sk["vine"], sk["outs"]
    if lod == "":
        gtube(mb, stick, rs, 6, GL_STICK, 0.0, 1.0)
        disc(mb, stick[-1], UP, rs[-1], mid_of(GL_STICK, 0.5, 0.8), 6, dome=0.004)
        gtube(mb, vine, [0.0028] * (len(vine) - 1) + [0.0016], 3, GL_VINE, 0.0, 1.0)
    elif lod == "_mid":
        gtube(mb, [stick[0], stick[2], stick[4], stick[5]], [rs[0], rs[2], rs[4], rs[5]], 4, mid_of(GL_STICK, 0.6, 0.5), 0.0, 1.0)
        for a in range(0, len(vine) - 1, 2):
            strip(mb, vine[a], vine[min(a + 2, len(vine) - 1)], 0.008, outs[a + 1] + UP * 0.2, mid_of(GL_VINE, 0.5, 0.5))
    else:
        gtube(mb, [stick[0], stick[5]], [rs[0] * 1.3, rs[5] * 1.6], 3, mid_of(GL_STICK, 0.6, 0.5), 0.0, 1.0)
        strip(mb, vine[9], vine[-1], 0.012, outs[12], mid_of(GL_VINE, 0.5, 0.5))
    for i, sb in enumerate(sk["stubs"]):
        if lod == "":
            gtube(mb, sb, [0.006, 0.0045, 0.003], 4, GL_STICK, 0.0, 1.0)
        elif lod == "_mid" or i == 0:
            strip(mb, sb[0], sb[2], 0.011 if lod == "_mid" else 0.016, np.array([0.3, 0.2, 1.0]), mid_of(GL_STICK, 0.5, 0.5))
    for lf in sk["leaves"]:
        lamina(mb, lf, lod, GL_LEAF, far_k=1.5, rows=5, cols=3, mid=(3, 3), mid_k=1.1, fold=0.3, droop=0.0)
    for fl in sk["flowers"]:
        c, ax, o, k = fl["c"], fl["ax"], fl["o"], fl["k"]
        up = -ax
        e1, e2 = perp(ax, o)
        if lod == "_far":
            md.side_on(mb, c + UP * 0.027 * k, 0.062 * k, GL_FLOWER, math.atan2(o[2], o[0]) + 0.8, crossed=True)
            continue
        strip(mb, fl["ped"][0], fl["ped"][2], 0.005, e2, mid_of(GL_VINE, 0.5, 0.5))
        strip(mb, fl["ped"][2], fl["ped"][3], 0.005, e2, mid_of(GL_VINE, 0.5, 0.5))
        for j in range(6):
            a = fl["spin"] + j * math.pi / 3
            e = e1 * math.cos(a) + e2 * math.sin(a)
            if lod == "":
                pts, tan = cubic([c, c + (e * 0.014 + ax * 0.006) * k, c + (e * 0.03 + up * 0.022) * k, c + (e * 0.022 + up * 0.07) * k], np.linspace(0, 1, 5))
                blade(mb, pts, tan, e, [0.021 * k] * 5, GL_TEPAL, cols=3, fold=0.35, wave=[0.003 * math.sin(3.1 * i + j) for i in range(5)])
                e = e1 * math.cos(a + 0.52) + e2 * math.sin(a + 0.52)
                strip(mb, c + ax * 0.004, c + ax * 0.004 + unit(e + ax * 0.3) * 0.042 * k, 0.013, unit(up + e * 0.3), GL_STAMEN, fx=(0.0, 1.0))
            else:
                piece(mb, c, unit(up * 0.9 + e * 0.42), unit(e - up * 0.3), 0.076 * k, 0.022 * k, GL_TEPAL, droop=-0.12, rows=3)
        if lod == "":
            spindle(mb, c, c + ax * 0.016, 0.0045, 3, mid_of(GL_VINE, 0.5, 0.5))
    return mb


# ----------------------------------------------------------------------------------------------
# Barleria, Indigofera, Aerva
# ----------------------------------------------------------------------------------------------
def barleria_skel(seed, nflower, **kw):
    """A twiggy shrublet; a spine in the axil of every other leaf; flowers at shoots' ends, looking up and out."""
    sk = bush_skel(seed, **kw)
    rng = sk["rng"]
    sk["spines"] = []
    for lf in sk["leaves"][::2]:
        d = unit(lf["out"] * 0.8 + UP * 0.5 + rng.normal(0, 0.2, 3))
        sk["spines"].append((lf["node"], lf["node"] + d * rng.uniform(0.012, 0.02)))
    order = [t for t in sk["tips"] if t["main"]] + [t for t in sk["tips"] if not t["main"]]
    sk["flowers"] = [dict(b=t["c"], n=unit(t["ax"] + t["out"] * 0.6 + rng.normal(0, 0.15, 3)), r=rng.uniform(0.016, 0.02), main=t["main"]) for t in order[:nflower]]
    return sk


def barleria(sk, lod):
    mb = MeshBuilder()
    stems(mb, sk, lod, BA_STEM, sides=(4, 3))
    foliage(mb, sk, lod, BA_LEAF, near=(3, 2), mid=(2, 2), far_n=20, far_k=3.0, mid_k=1.5)
    if lod == "":
        for a, b in sk["spines"]:
            gtube(mb, [a, b], [0.0011, 0.0], 3, TL_THORN, 0.0, 1.0, close=True)
    for i, fl in enumerate(sk["flowers"]):
        if lod == "_far" and not fl["main"]:
            continue
        c = fl["b"] + fl["n"] * 0.024
        if lod == "":
            gtube(mb, [fl["b"], c], [0.003, 0.0055], 3, mid_of(BA_FLOWER, 0.3, 0.5), 0.0, 1.0)  # its tube
        bloom(mb, c, fl["n"], fl["r"], BA_FLOWER, lod, dome=-0.004)
    return mb


def indigofera_skel(seed, **kw):
    """An upright herb; every shoot ends in a spike: pea flowers round it, opening from the bottom, buds above."""
    sk = bush_skel(seed, **kw)
    rng = sk["rng"]
    sk["spikes"] = []
    for t in sk["tips"]:
        ax = unit(t["ax"] + UP * 0.6)
        L = rng.uniform(0.1, 0.13) if t["main"] else rng.uniform(0.055, 0.075)
        e1, e2 = perp(ax, t["out"])
        fl, n = [], int(L / 0.0068)
        for j in range(n):
            f, a = 0.06 + 0.74 * j / n, j * GA
            rad = e1 * math.cos(a) + e2 * math.sin(a)
            fl.append(dict(c=t["c"] + ax * L * f + rad * 0.003, n=unit(rad + ax * 0.3), r=0.0115 * (1 - 0.35 * f), roll=0.0))
        sk["spikes"].append(dict(a=t["c"], ax=ax, L=L, fl=fl, main=t["main"], e1=e1, e2=e2))
    return sk


def indigofera(sk, lod):
    mb = MeshBuilder()
    stems(mb, sk, lod, IN_STEM, sides=(4, 3))
    foliage(mb, sk, lod, IN_LEAF, near=(3, 3), mid=(3, 2), far_n=20, far_k=2.2, mid_k=1.3, fold=0.15)
    for sp in sk["spikes"]:
        a, ax, L = sp["a"], sp["ax"], sp["L"]
        if lod == "":
            strip(mb, a, a + ax * L * 0.8, 0.003, sp["e1"], mid_of(IN_STEM, 0.5, 0.5))
            for fl in sp["fl"]:
                md.pea(mb, fl, IN_PETAL)
            spindle(mb, a + ax * L * 0.74, a + ax * L, 0.0042, 3, mid_of(IN_PETAL, 0.3, 0.3))  # the buds, red
        elif lod == "_mid":
            for e in (sp["e1"], sp["e2"]):
                piece(mb, a, ax, e, L * 1.05, L * 0.42, IN_SPIKE, droop=0.0, rows=2)
        elif sp["main"]:
            piece(mb, a, ax, sp["e1"], L * 1.3, L * 0.6, IN_SPIKE, droop=0.0, rows=2)
    return mb


def aerva_skel(seed, **kw):
    """A woolly herb: every shoot ends in a white spike, and short ones sit in the upper leaves' axils."""
    sk = bush_skel(seed, **kw)
    rng = sk["rng"]
    sk["spikes"] = [dict(a=t["c"], d=unit(t["ax"] + UP * 0.4), L=rng.uniform(0.05, 0.08) if t["main"] else rng.uniform(0.03, 0.05), r=0.0055, end=True, main=t["main"]) for t in sk["tips"]]
    for lf in sk["leaves"]:
        if lf["f"] > 0.5 and rng.random() < 0.6:
            sk["spikes"].append(dict(a=lf["node"], d=unit(lf["out"] * 0.6 + UP * 0.8 + rng.normal(0, 0.15, 3)), L=rng.uniform(0.016, 0.03), r=0.0046, end=False, main=False))
    return sk


def aerva(sk, lod):
    mb = MeshBuilder()
    stems(mb, sk, lod, AE_STEM, sides=(4, 3))
    foliage(mb, sk, lod, AE_LEAF, near=(3, 3), mid=(2, 2), far_n=13, far_k=2.6, mid_k=1.4, fold=0.2)
    for i, sp in enumerate(sk["spikes"]):
        a, d, L, r = sp["a"], sp["d"], sp["L"], sp["r"]
        if lod == "":
            if sp["end"]:
                gtube(mb, [a, a + d * L * 0.3, a + d * L * 0.75, a + d * L], [r * 0.7, r, r * 0.85, 0.0], 5, AE_SPIKE, 0.0, 1.0, close=True)
            else:
                gtube(mb, [a, a + d * L * 0.5, a + d * L], [r * 0.8, r, 0.0], 4, AE_SPIKE, 0.0, 1.0, close=True)
        elif lod == "_mid" and (sp["end"] or i % 3 == 0):
            spindle(mb, a, a + d * L * 1.1, r * 1.5, 3, mid_of(AE_SPIKE, 0.8))
        elif lod == "_far" and sp["main"]:
            spindle(mb, a, a + d * L * 1.3, r * 2.4, 3, mid_of(AE_SPIKE, 0.8))
    return mb


# ----------------------------------------------------------------------------------------------
# Tribulus, Commelina
# ----------------------------------------------------------------------------------------------
def tribulus_skel(seed, R, nstem, nflower):
    """Stems out from one root every way, flat on the soil, each forking once; pinnate leaves in pairs along them,
    lying out to either side; here and there a small flower held just off the ground."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    runs, leaves, spots = [], [], []

    def run(o, az, L, r, main):
        pts, p, a = [], np.array(o, float), az
        for k in range(6):
            pts.append(np.array([p[0], 0.003 + 0.002 * math.sin(k * 1.7 + az), p[2]]))
            a += rng.normal(0, 0.16)
            p = p + dirh(a) * L / 5
        runs.append(dict(pts=pts, r=r, main=main))
        n = int(L / 0.026)
        for k in range(n):
            f = (k + 0.7) / (n + 0.2)
            b, t = along(pts, f), unit(along(pts, min(f + 0.1, 1.0)) - along(pts, max(f - 0.1, 0.0)))
            sd = np.array([-t[2], 0.0, t[0]])
            for sg in (-1, 1):
                el = rng.uniform(0.03, 0.2)
                d = unit(sd * sg + t * rng.uniform(0.15, 0.6))
                d = d * math.cos(el) + UP * math.sin(el)
                ll = rng.uniform(0.04, 0.055) * (1 - 0.3 * f)
                nr = UP + dirh(rng.uniform(0, 6.28)) * 0.1
                leaves.append(dict(p=b + UP * 0.002, d=d, nr=unit(nr - d * np.dot(nr, d)), L=ll, W=ll * 0.52, var=int(rng.integers(2))))
            spots.append((b + sd * rng.normal(0, 0.006), rng.random()))
        return pts
    for i in range(nstem):
        az, L = a0 + i * 2 * math.pi / nstem + rng.normal(0, 0.12), R * rng.uniform(0.8, 1.0)
        pts = run((0.0, 0.0, 0.0), az, L, 0.002, True)
        run(along(pts, rng.uniform(0.3, 0.5)), az + (1 if i % 2 else -1) * rng.uniform(0.5, 0.9), L * rng.uniform(0.4, 0.55), 0.0015, False)
    spots.sort(key=lambda s: s[1])
    flowers = [dict(b=b, c=b + UP * rng.uniform(0.014, 0.022), n=unit(UP + rng.normal(0, 0.2, 3)), r=rng.uniform(0.0075, 0.009)) for b, _ in spots[:nflower]]
    return dict(runs=runs, leaves=leaves, flowers=flowers)


def tribulus(sk, lod):
    mb = MeshBuilder()
    for rn in sk["runs"]:
        pts, r = rn["pts"], rn["r"]
        if lod == "":
            gtube(mb, pts, [r] * 5 + [r * 0.5], 3, TR_STEM, 0.0, 1.0)
        elif lod == "_mid":
            for a, b in ((0, 3), (3, 5)) if rn["main"] else ((0, 5),):
                strip(mb, pts[a], pts[b], r * 2.0, UP, mid_of(TR_STEM, 0.5, 0.5))  # (far off none: the rows of leaves are the stems)
    nl = len(sk["leaves"])
    k = {"": 1.0, "_mid": 1.5, "_far": 2.6}[lod]
    for i, lf in enumerate(sk["leaves"]):
        if (lod == "_mid" and i % 3) or (lod == "_far" and i % every(nl, 31)):
            continue
        lift = UP * (0.0 if lod == "" else 0.0009 * ((i * 7) % 11))  # (the lower levels' bigger leaves overlap: none in another's plane)
        piece(mb, lf["p"] + lift, lf["d"], lf["nr"], lf["L"] * k, lf["W"] * k, TR_LEAF[lf["var"]], droop=0.1, rows=3 if lod == "" else 2, flip=i % 2 == 1)
    for i, fl in enumerate(sk["flowers"]):
        if lod == "_far" and i % 3:
            continue
        if lod == "":
            strip(mb, fl["b"], fl["c"], 0.002, np.array([0.3, 0.0, 1.0]), mid_of(TR_STEM, 0.5, 0.7))
        bloom(mb, fl["c"], fl["n"], fl["r"], TR_FLOWER, lod, dome=-0.002)
    top = THIN["tribulusgeo"] - 0.002
    mb.verts = [(x, min(y, top), z) for x, y, z in mb.verts]
    return mb


def commelina_skel(seed, R, nstem, nflower):
    """Soft stems trailing out from the root and turning up at their ends; a leaf at every joint, to one side and
    the other; at some ends a flower: a folded green spathe, two blue petals standing out of it like ears."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    runs, leaves, flowers = [], [], []
    for i in range(nstem):
        az, L, rise = a0 + i * 2 * math.pi / nstem + rng.normal(0, 0.2), R * rng.uniform(0.75, 1.0), rng.uniform(0.05, 0.12)
        pts, p, a = [], np.zeros(3), az
        for k in range(6):
            f = k / 5
            pts.append(np.array([p[0], 0.005 + rise * float(smoothstep(0.45, 1.0, f)), p[2]]))
            a += rng.normal(0, 0.2)
            p = p + dirh(a) * L / 5 * (1 - 0.4 * float(smoothstep(0.5, 1.0, f)))
        runs.append(dict(pts=pts, out=dirh(az)))
        for k in range(7):
            f = (k + 1) / 7
            out = dirh(a + (1 if k % 2 else -1) * rng.uniform(0.7, 1.3))
            ll, el0 = rng.uniform(0.042, 0.062) * (0.8 + 0.2 * f), math.radians(rng.uniform(55, 85))
            leaves.append(dict(ctl=arch(rng, along(pts, f).copy(), out, el0, el0 + math.radians(rng.uniform(5, 25)), ll), out=out, w=ll * 0.5, var=int(rng.integers(2)), roll=rng.normal(0, 0.25)))
        if i < nflower:
            o = dirh(a)
            flowers.append(dict(b=pts[-1], c=pts[-1] + UP * 0.014 + o * 0.006, o=o, n=unit(o * 0.7 + UP * 0.7)))
    return dict(runs=runs, leaves=leaves, flowers=flowers)


def commelina(sk, lod):
    mb = MeshBuilder()
    for rn in sk["runs"]:
        pts = rn["pts"]
        if lod == "":
            gtube(mb, pts, [0.0028] * 5 + [0.002], 4, CO_STEM, 0.0, 1.0)
        else:
            for a, b in ((0, 3), (3, 5)) if lod == "_mid" else ((0, 5),):
                strip(mb, pts[a], pts[b], 0.008 if lod == "_mid" else 0.012, UP + rn["out"] * 0.5, mid_of(CO_STEM, 0.5, 0.5))
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far" and i % every(nl, 24):
            continue
        lamina(mb, lf, lod, CO_LEAF[lf["var"]], far_k=1.9, rows=4, cols=3, mid=(3, 2), mid_k=1.1, fold=0.25, droop=0.05)
    for i, fl in enumerate(sk["flowers"]):
        c, n, o = fl["c"], fl["n"], fl["o"]
        u, s = perp(n, UP)
        if lod == "_far":
            if i % 2 == 0:
                md.quad(mb, c + u * 0.006, s, u, 0.014, CO_PETAL, n)
            continue
        leaf = leaf4 if lod == "" else leaf1
        leaf(mb, fl["b"], unit(o * 0.7 + UP * 0.7), unit(UP * 0.7 - o * 0.7), 0.022, 0.016, CO_SPATHE)
        for sg in (-1, 1):
            leaf(mb, c, unit(u * 0.75 + s * sg * 0.66), n, 0.0135, 0.014, CO_PETAL)
        if lod == "":
            disc(mb, c + n * 0.003, n, 0.0035, mid_of(SO_FRUIT, 0.3, 0.4), 5, dome=0.003)  # the stamens, yellow
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "thornlittergeo_0": (thornlitter_skel, thornlitter, 6101, dict(R=0.56, H=0.01, nbit=130, npod=13, ntwig=2, var=0)),
    "thornlittergeo_1": (thornlitter_skel, thornlitter, 6112, dict(R=0.58, H=0.01, nbit=110, npod=8, ntwig=7, var=1)),
    "dunggeo_0": (dung_skel, dung, 6201, dict(kind=0, n=6)),
    "dunggeo_1": (dung_skel, dung, 6212, dict(kind=1, n=16)),
    "aloegeo_0": (aloe_skel, aloe, 6301, dict(R=0.36, H=1.0, nleaf=18, nbranch=5, nflower=30)),
    "sansevieriageo_0": (sansevieria_skel, sansevieria, 6401, dict(R=0.24, H=0.95, nfan=5)),
    "sodomgeo_0": (sodom_skel, sodom, 6501, dict(nflower=9, nfruit=8, R=0.35, H=1.05, nstem=5, nside=3, nodes=8, L=(0.11, 0.17), wk=0.667, r0=0.011, f0=0.22)),
    "scadoxusgeo_0": (scadoxus_skel, scadoxus, 6601, dict(H=0.42, R=0.08, nfloret=240)),
    "gloriosageo_0": (gloriosa_skel, gloriosa, 6701, dict(H=0.95, nleaf=13, nflower=4)),
    "barleriageo_0": (barleria_skel, barleria, 6801, dict(nflower=12, R=0.25, H=0.5, nstem=7, nside=3, nodes=6, L=(0.032, 0.05), wk=0.5, pair=True, lean=(6, 42), r0=0.006)),
    "indigoferageo_0": (indigofera_skel, indigofera, 6901, dict(R=0.14, H=0.46, nstem=5, nside=2, nodes=9, L=(0.055, 0.08), wk=0.6, lean=(3, 22), r0=0.005, f0=0.2)),
    "tribulusgeo_0": (tribulus_skel, tribulus, 7001, dict(R=0.4, nstem=9, nflower=14)),
    "commelinageo_0": (commelina_skel, commelina, 7101, dict(R=0.2, nstem=8, nflower=6)),
    "aervageo_0": (aerva_skel, aerva, 7201, dict(R=0.2, H=0.5, nstem=6, nside=3, nodes=7, L=(0.04, 0.062), wk=0.5, lean=(4, 28), r0=0.006)),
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


ATLASES = {ATLAS: build_savannageo_textures}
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
    # What they are for: the litter khaki on red, none of it black, the soil showing through it and more at its
    # edge, the edge's outer half the soil's own colour; the dung fibrous straw and olive-brown, the zebra's darker
    # but mid-toned; the aloe and the Sansevieria grey-green, not dark; the aloe's flowers coral; the Sodom apple's
    # leaf grey-green, its flower mauve, its fruit yellow; the fireball red; the flame lily's tepal red (and
    # yellow), its stick grey, not black; Barleria's flower blue-violet; Indigofera's salmon; Tribulus's yellow;
    # Commelina's leaf the freshest green and its petal sky blue; Aerva's leaf the palest, its spike white.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    cm = lambda r: wg.cell_mean(r, alb, mask)

    def dark(r):  # (the share of a cell's opaque texels that are near black)
        a, m = alb[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4], mask[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4]
        return float((a[m].sum(-1) < 150).mean())

    def cover(r):  # (the share of a cell that is opaque)
        return float(mask[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4].mean())
    soil = np.asarray(SOIL, np.float64) * 255
    green = lambda m, r: m[1] > m[0] * 1.2 and m[1] > m[2] * 1.4 and 250 < m.sum() < 520 and m[1] > 105 and dark(r) < 0.03
    grey = lambda m, r: m[1] > m[0] and m[1] > m[2] * 1.1 and m[1] < m[0] * 1.35 and m.sum() > 320 and dark(r) < 0.03  # (grey-green)
    lt, lf = cm(TL_TOP[0]), cm(TL_FRINGE[0])
    rim = cm((TL_FRINGE[0][0], TL_FRINGE[0][1], TL_FRINGE[0][2], (TL_FRINGE[0][1] + TL_FRINGE[0][3]) // 2 + 8))  # (the edge's outer half)
    de, dz, al, sn, so, sc, gl, ba, ind, tr, co, ae = (cm(DG_ELE), cm(DG_ZEB), cm(AL_LEAF), cells_mean(SN_LEAF, alb, mask), cm(SO_LEAF[0]), cm(SC_LEAF), cm(GL_LEAF), cm(BA_LEAF[0]),
                                                      cm(IN_LEAF[0]), cm(TR_LEAF[0]), cm(CO_LEAF[0]), cm(AE_LEAF[0]))
    af, sf, sfr, sh, gt, gs, bf, ip, tf, cp, asp, pd, th = (cm(AL_FLOWER), cm(SO_FLOWER), cm(SO_FRUIT), cm(SC_HEAD), cm(GL_TEPAL), cm(GL_STICK), cm(BA_FLOWER), cm(IN_PETAL), cm(TR_FLOWER),
                                                            cm(CO_PETAL), cm(AE_SPIKE), cm(TL_POD), cm(TL_THORN))
    for what, m, good in (("thorn litter", lt, lt[0] > lt[1] > lt[2] and lt[0] - lt[2] > 45 and lt.sum() > 300 and dark(TL_TOP[0]) < 0.02 and 0.6 < cover(TL_TOP[0]) < 0.97),
                          ("litter's edge", lf, lf[0] > lf[1] > lf[2] and cover(TL_FRINGE[0]) < 0.7 * cover(TL_TOP[0]) and dark(TL_FRINGE[0]) < 0.02),
                          ("litter's rim", rim, np.abs(rim - soil).sum() < 75 and cover((TL_FRINGE[0][0], TL_FRINGE[0][1], TL_FRINGE[0][2], TL_FRINGE[0][1] + 60)) < 0.2),
                          ("pod", pd, pd[0] > pd[1] > pd[2] and pd.sum() > 380), ("thorn", th, th.min() > 150),
                          ("elephant dung", de, de[0] > de[1] > de[2] and de.sum() > 340 and dark(DG_ELE) < 0.02), ("zebra dung", dz, dz[0] > dz[1] > dz[2] and 250 < dz.sum() < de.sum() - 40 and dark(DG_ZEB) < 0.02),
                          ("aloe leaf", al, al[1] > al[2] and al.sum() > 340 and abs(al[0] - al[1]) < 40 and dark(AL_LEAF) < 0.02), ("aloe flower", af, af[0] > 205 and af[0] > af[1] * 1.6 and af[1] > af[2]),
                          ("sansevieria leaf", sn, grey(sn, SN_LEAF[0])), ("sodom apple leaf", so, grey(so, SO_LEAF[0])), ("sodom flower", sf, sf[2] > sf[0] > sf[1] and sf[2] > 170),
                          ("sodom fruit", sfr, sfr[0] > 190 and sfr[1] > 160 and sfr[2] < 110), ("fireball leaf", sc, green(sc, SC_LEAF)), ("fireball", sh, sh[0] > 195 and sh[1] < 100 and sh[2] < 90),
                          ("flame lily leaf", gl, green(gl, GL_LEAF)), ("flame lily tepal", gt, gt[0] > 200 and gt[0] > gt[2] * 2.5 and gt[1] < 150), ("dry stick", gs, gs.sum() > 330 and dark(GL_STICK) < 0.02),
                          ("barleria leaf", ba, grey(ba, BA_LEAF[0])), ("barleria flower", bf, bf[2] > 190 and bf[2] > bf[0] * 1.3 and bf[2] > bf[1] * 1.3),
                          ("indigofera leaf", ind, grey(ind, IN_LEAF[0])), ("indigofera flower", ip, ip[0] > 215 and ip[0] > ip[1] * 1.4 and ip[1] > 100 and ip[2] > 90),
                          ("tribulus leaf", tr, green(tr, TR_LEAF[0])), ("tribulus flower", tf, tf[0] > 220 and tf[1] > 185 and tf[2] < 110),
                          ("commelina leaf", co, green(co, CO_LEAF[0]) and co[1] > so[1]), ("commelina petal", cp, cp[2] > 215 and cp[2] > cp[0] * 1.6 and cp[1] > cp[0]),
                          ("aerva leaf", ae, ae.sum() > 460 and ae[1] >= ae[0] and ae[1] > ae[2] and ae.sum() > so.sum() + 80), ("aerva spike", asp, asp.min() > 195)):
        print("%-18s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"thornlittergeo": (-58, 38), "dunggeo": (-58, 26), "aloegeo": (-58, 16), "sansevieriageo": (-58, 14), "sodomgeo": (-58, 14), "scadoxusgeo": (-58, 14), "gloriosageo": (-58, 12),
        "barleriageo": (-58, 18), "indigoferageo": (-58, 14), "tribulusgeo": (-58, 40), "commelinageo": (-58, 30), "aervageo": (-58, 16)}
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("thornlittergeo_0", "thornlittergeo_1"), 38, 0.15), (("dunggeo_0", "dunggeo_1"), 26, 0.1), (("aloegeo_0", "sansevieriageo_0"), 14, 0.25), (("sodomgeo_0", "gloriosageo_0"), 14, 0.4),
    (("scadoxusgeo_0", "indigoferageo_0"), 14, 0.15), (("barleriageo_0", "aervageo_0"), 16, 0.15), (("tribulusgeo_0", "commelinageo_0"), 36, 0.25),
]


def red_earth(sc):
    """The savanna's red-brown soil under them."""
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.31, 0.095, 0.04, 1)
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
        path = "/tmp/savannageo_row_%s.png" % kinds[0]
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
        build_savannageo_textures()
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
        bu.PLANTS, wg.woodland = PLANTS, red_earth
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
