# build_rotoruageo.py - the small things of Rotorua's ground (New Zealand: the Whakarewarewa Forest's groves of coast
# redwoods over a soft rust-brown litter, radiata pine plantation, native bush with tree ferns in its gullies; and
# small geothermal fields of steaming ground, white-grey silica sinter and sulphur) as real geometry, for where the
# rider is close enough (1 to 10 m, at a cyclist's eye height) to see a picture on a card for what it is. After
# photographs of each (iNaturalist, Rotorua):
#   redwoodlittergeo_0/1  what lies under a coast redwood: a patch about 1.2 m across of shed flat sprays of its
#                         foliage (rust-brown, a few green still), small egg-shaped cones (2 - 3 cm), shreds of its
#                         fibrous red bark (_1 with a long fallen strip of it). Nowhere 3 cm thick. It lies flat.
#   radiatalittergeo_0    under radiata pine: a mat of long fallen needles in threes (straw to grey-brown), three
#                         big lopsided woody cones (10 - 14 cm) lying on it, a twig. 1.2 m; flat but for the cones.
#   kidneyferngeo_0       a colony of kidney fern (Hymenophyllum nephrophyllum) on a mossy mound, 0.5 m: translucent
#                         bright green kidney-shaped fronds, 5 - 10 cm, each on a wiry stalk, crowded.
#   henchickensgeo_0      hen and chickens fern (Asplenium bulbiferum): soft arching finely cut bright green fronds,
#                         0.6 - 0.9 m, little plantlets (the chickens) on their upper sides.
#   pricklyshieldgeo_0    prickly shield fern (Polystichum vestitum): a stiff shuttlecock of narrow dark green
#                         fronds, 0.6 - 0.9 m, their stipes thick with brown scales.
#   umbrellamossgeo_0     umbrella moss (Hypnodendron): a mossy mound 0.5 m across, on it tiny bright green "palm
#                         trees", 5 - 8 cm: a wiry stalk, a whorl of branches at its top.
#   lycopodiellageo_0     nodding clubmoss (Lycopodiella cernua, which grows on warm geothermal ground): a patch
#                         0.6 m across of upright branched "little pine trees", 20 - 40 cm, yellow-green, every
#                         branch's tip nodding; runners over the ground between them.
#   sintergeo_0/1         silica sinter: a flat crust 1.2 m across on the geothermal ground, a little terraced and
#                         cracked, grey-white, stained sulphur yellow and orange ochre, a few small vents in it (_1
#                         with a little bubbling pool in its middle, inside a raised rim; nothing of it under y = 0).
#   sulphurgeo_0          a sulphur-crusted vent: a low mound 0.5 m across, yellow crystals round the hole in its
#                         top, grey clay about it.
#   pumicegeo_0           a few stones, 5 - 25 cm, partly sunk, in a group 0.8 m across: pale grey-cream pumice
#                         and darker flow-banded rhyolite.
#   orchidgeo_0           sun orchids (Thelymitra): three slender stems, 30 - 45 cm, each with one long grass-like
#                         leaf and a few star flowers, blue-violet or white, buds above them.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump:
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles; 3000 at most)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "rotoruageo". What lies flat is a skin whose rim is the colour of the game's ground there (under the
# redwoods and pines a rusty brown litter, sRGB about 120 80 55; on the geothermal field pale sinter, about 205 200
# 188) and is cut out in a broken edge, so that it goes over into the ground with no line. Nothing is near black
# (deep shade darkens the scene already: a dark thing would be a hole in the picture); the greens are mid-toned.
# Nothing that lies stands up as a shard: a flat skin's parts are laid flat at every level.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_rotoruageo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_rotoruageo.py textures     # only the atlas
#     python3 -I tools/plants/build_rotoruageo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_rotoruageo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_rotoruageo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_rotoruageo.py lineup       # only the line-up
#     python3 -I tools/plants/build_rotoruageo.py models previews orchidgeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{redwoodlittergeo_0/1,radiatalittergeo_0,kidneyferngeo_0,henchickensgeo_0,pricklyshieldgeo_0,
#                         umbrellamossgeo_0,lycopodiellageo_0,sintergeo_0/1,sulphurgeo_0,pumicegeo_0,orchidgeo_0}{,_mid,_far}.glb
#     game/assets/plants/textures/rotoruageo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, rotoruageo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_wintergeo.py and build_savannageo.py: Y up, metres, origin at the base (the ground), one
# mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:rotoruageo", no images embedded,
# baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside [0,1] and kept
# inside their cells. Smooth normals. Every flat skin's rim is at y = 0 all round; nothing is under y = 0. Fixed
# seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
import build_alpinegeo as ag  # noqa: E402  (the stones, the mounds)
from build_plants import Canvas, MeshBuilder, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import _d, blit, cell_canvas, cubic, cuv, dirh, disc, fill, gtube, leaf_frame, blade, mid_of, perp, piece, ramp, strip, surf  # noqa: E402
from build_woodfloor2 import mx, px, streaks  # noqa: E402
from build_alpinegeo import Mound, dot, flat, leaf1, leaf4, nz  # noqa: E402
from build_moorgeo import arch, cross2, stem_skin  # noqa: E402
from build_meadowgeo import every, orb, side_on  # noqa: E402
from build_canyongeo import Crust, knobs  # noqa: E402
from build_medgeo import along, mat  # noqa: E402
from build_sakurageo import cut, funnel, moss_canvas, ms_feather, uvgrid  # noqa: E402
from build_rforestgeo import lamina, paint_leaf, sheet_spec, stalk, stalk_pts  # noqa: E402
from build_wintergeo import lay, lobs, needles, rim  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "rotoruageo"
LINEUP_COPY = "/mnt/project-files/rotoruageo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
PAD = wg.PAD
LODS = ("", "_mid", "_far")
NEAR = {"redwoodlittergeo": (1000, 3000), "radiatalittergeo": (1000, 3000), "kidneyferngeo": (1000, 3000), "henchickensgeo": (1000, 3000), "pricklyshieldgeo": (1000, 3000),
        "umbrellamossgeo": (1000, 3000), "lycopodiellageo": (1000, 3000), "sintergeo": (800, 3000), "sulphurgeo": (600, 3000), "pumicegeo": (600, 3000), "orchidgeo": (400, 3000)}
FLAT = ("redwoodlittergeo", "radiatalittergeo")  # (these lie on the ground: their lowest points are at y = 0 all across them)
THIN = {"redwoodlittergeo": 0.03, "sintergeo": 0.07}  # (and these no thicker than this)
GROUND_RW = rgb(120, 80, 55)  # (the game's ground under the redwoods and the pines: what a litter skin's rim is)
GROUND_SI = rgb(205, 200, 188)  # (and on the geothermal field: pale sinter)
CLAY = rgb(180, 176, 166)  # (the grey clay about a vent)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Skins (opaque; a cell's bottom is the part's base): the redwood's fibrous bark; a radiata cone's scales; a redwood
# cone's; a pine twig; the ferns' stipes; the kidney fern's and the moss's wiry stalks; the orchid's stem; the
# clubmoss's; a bud. Cut out: a vent in the sinter; the orchid's tepals (blue-violet, white), its leaf, its flower
# looked into; a hen and chickens' plantlet; fallen pine needles in threes, two; shreds of redwood bark; a strip of it.
RW_BARK = (0, 0, 64, 160)
RD_CONE = (64, 0, 192, 160)
RW_CONE = (192, 0, 256, 80)
SI_VENT = (192, 80, 256, 160)
RD_TWIG = (256, 0, 288, 160)
HC_STIPE = (288, 0, 320, 160)
PS_STIPE = (320, 0, 352, 160)
KF_STALK = (352, 0, 384, 160)
OR_STEM = (384, 0, 416, 160)
LY_STEM = (416, 0, 448, 160)
OR_TEPAL = [(448, 0, 512, 80), (448, 80, 512, 160)]
OR_LEAF = (512, 0, 544, 160)
OR_FACE = [(544, 0, 624, 80), (544, 80, 624, 160)]
HC_BULBIL = (624, 0, 688, 80)
OR_BUD = (624, 80, 688, 160)
RD_FASC = [(688, 0, 752, 160), (752, 0, 816, 160)]
RW_BIT = [(816, 0, 880, 80), (816, 80, 880, 160)]
RW_STRIP = (880, 0, 1024, 160)
# Fronds and sprays (cut out; the foot at the bottom): a pinna of each fern; a whole blade of each (the lower
# levels'); a clubmoss whole, and two of its branches; a shed redwood spray, two; a kidney fern's frond, two (its
# stalk joins it in its notch).
HC_PINNA = (0, 160, 64, 416)
PS_PINNA = (64, 160, 128, 416)
HC_FROND = (128, 160, 272, 416)
PS_FROND = (272, 160, 352, 416)
LY_SPRAY = (352, 160, 448, 416)
LY_BRANCH = [(448, 160, 544, 288), (448, 288, 544, 416)]
RW_SPRAY = [(544, 160, 640, 416), (640, 160, 736, 416)]
UM_ROSETTE = (736, 160, 864, 288)  # an umbrella moss's whorl looked down on
SU_CRYSTAL = (736, 288, 864, 416)  # sulphur crystals (opaque)
KF_FROND = [(864, 160, 1024, 288), (864, 288, 1024, 416)]
# Looked down on (opaque; mirrored, they tile), and their edges (the skin at the bottom, broken up and then nothing
# at the top): redwood litter; pine needle litter. Moss.
RW_TOP = (0, 416, 224, 640)
RW_FRINGE = (224, 416, 448, 640)
RD_TOP = (448, 416, 672, 640)
RD_FRINGE = (672, 416, 896, 640)
MOSS = (896, 416, 1024, 544)
RW_CONETOP = (896, 544, 960, 640)
# The sinter looked down on, its edge; the pool (its water, its rim's inside); the sulphur vent's mound looked down
# on (the hole at the cell's middle).
SI_TOP = (0, 640, 224, 864)
SI_FRINGE = (224, 640, 448, 864)
SI_POOL = (448, 640, 672, 864)
SU_TOP = (672, 640, 896, 864)
# Stones' skins: pumice, rhyolite. The moss's edge, two. A radiata cone looked down on. The clay's edge.
PU_ROCK = [(0, 864, 160, 1024), (160, 864, 320, 1024)]
MS_FRINGE = [(320, 864, 448, 1024), (448, 864, 576, 1024)]
RD_CONETOP = (576, 864, 736, 1024)
SU_FRINGE = (800, 864, 1024, 1024)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def fringe_cut(sub, rng, rect, ground, at=0.5, wid=0.3):
    """Cut a cell into an edge: whole at its bottom, broken up about `at` of the way up, nothing at its top; and
    what is left towards the top nothing but the ground's own colour."""
    u, v = uvgrid(sub)
    hole, n2 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.0, 10.0)
    k = smoothstep(at - 0.3, at + 0.05, v)[..., None]
    sub.rgb[:] = sub.rgb * (1 - k) + ground * (1 + 0.04 * n2[..., None]) * k
    sub.hgt *= 1 - k[..., 0]
    a = smoothstep(-0.1, 0.1, 0.35 * np.clip(hole, -1.5, 1.5) + 0.2 * n2 - (v - at) / wid)
    cut(sub, np.where(v < 0.08, 1.0, a * (v < 0.94)).astype(np.float32))


def rw_brown(rng):
    """A shed redwood needle: rust-brown, some paler tan; a few green still."""
    k = rng.random()
    c = _mix(rgb(96, 126, 62), rgb(128, 150, 76), rng.random()) if k < 0.07 else _mix(rgb(176, 128, 84), rgb(196, 150, 100), rng.random()) if k < 0.2 else _mix(rgb(124, 72, 46), rgb(176, 106, 64), rng.random())
    return c * rng.uniform(0.94, 1.06)


def rw_green(rng):
    """One not long down: green, going bronze."""
    return (_mix(rgb(150, 110, 62), rgb(170, 124, 70), rng.random()) if rng.random() < 0.3 else _mix(rgb(88, 122, 58), rgb(124, 150, 74), rng.random())) * rng.uniform(0.94, 1.06)


def rw_spray(sub, rng, p, ang, ln, col, nl=10.0, r=1.0, nside=4):
    """A shed redwood spray: a twig, flat, its needles in two ranks along it; side sprays off it, the same."""
    p = np.asarray(p, float)
    e = p + _d(ang) * ln
    for k in range(nside):
        f = 0.2 + 0.55 * (k + rng.uniform(-0.2, 0.2)) / max(nside - 1, 1)
        sg = 1 if k % 2 else -1
        b = p + _d(ang) * ln * f
        q = b + _d(ang + sg * rng.uniform(0.6, 0.9)) * ln * rng.uniform(0.3, 0.42) * (1 - 0.45 * f)
        needles(sub, rng, b, q, max(3, int(np.linalg.norm(q - b) / (2.4 * r))), nl * 0.85, col, r=r, lean=1.0)
        c = col(rng)
        sub.capsule(b, q, r * 0.9, r * 0.6, c * 0.85, c * 0.9, hamp=1.3, rough=0.8, shade=0.1)
    needles(sub, rng, p + _d(ang) * ln * 0.06, e, max(4, int(ln / (2.4 * r))), nl, col, r=r, lean=1.0)
    c = col(rng)
    sub.capsule(p, e, r * 1.2, r * 0.6, c * 0.82, c * 0.9, hamp=1.5, rough=0.8, shade=0.15)


def bark_col(n):
    """The redwood's bark: red-brown fibres, greyer where it has weathered."""
    return mx(rgb(128, 70, 50), rgb(176, 104, 72), 0.5 + 0.45 * n)


def paint_redwood(cv, rng):
    n1, n2 = streaks(rng, *px(RW_BARK), 16), streaks(rng, *px(RW_BARK), 5)
    fill(cv, RW_BARK, lambda u, v: (mx(bark_col(n1), rgb(150, 124, 108), 0.35 * smoothstep(0.3, 1.2, n2)), 1.4 * n1 + 0.5 * n2, 0.9))
    hf = knobs(rng, *(int(x) for x in px(RW_CONE)), 8 * SS)
    fill(cv, RW_CONE, lambda u, v: (mx(rgb(116, 84, 58), rgb(168, 128, 88), 0.15 + 0.8 * hf), 1.8 * hf, 0.7))  # a cone's scales: wrinkled shields, each one's middle a slit
    hf2 = knobs(rng, *(int(x) for x in px(RW_CONETOP)), 7 * SS)

    def conetop(u, v):  # a cone looked down on: an egg of shields
        rho = np.hypot((u - 0.5) / 0.36, (v - 0.5) / 0.44)
        return mx(rgb(112, 80, 56), rgb(166, 126, 86), 0.15 + 0.8 * hf2) * (1 - 0.15 * rho * rho)[..., None], 1.8 * hf2 + 2 * (1 - rho * rho), 0.7, (rho < 1.0).astype(np.float32)
    fill(cv, RW_CONETOP, conetop)
    for i, rect in enumerate(RW_BIT):  # a shred of bark: fibres, frayed at both ends
        m1, m2 = streaks(rng, *px(rect), 12), nz(rng, rect, 1.4, 5.0)

        def bit(u, v, i=i, m1=m1, m2=m2):
            wd = (0.3 - 0.08 * i) * (1 + 0.25 * m2)
            a = (np.abs(u - 0.5 - 0.05 * np.sin(v * 5 + i)) < wd) & (v > 0.1 + 0.1 * np.clip(m1, -1, 1)) & (v < 0.9 - 0.1 * np.clip(m1, -1, 1))
            return bark_col(m1), 1.4 * m1, 0.9, a.astype(np.float32)
        fill(cv, rect, bit)
    s1, s2, s3 = streaks(rng, *px(RW_STRIP), 18), streaks(rng, *px(RW_STRIP), 6), nz(rng, RW_STRIP, 1.6, 4.0)

    def strip_(u, v):  # a long strip fallen from the trunk: thick, furrowed along it, its ends torn into fibres
        wd = 0.4 * (1 + 0.1 * s2) * np.clip(np.minimum(v / 0.12, (1 - v) / 0.12), 0.25, 1) ** 0.5
        a = (np.abs(u - 0.5) < wd) & (v > 0.05 + 0.07 * np.clip(s1, -1, 1)) & (v < 0.95 - 0.07 * np.clip(s1, -1, 1))
        c = mx(bark_col(s1), rgb(152, 128, 112), 0.4 * smoothstep(0.2, 1.2, s2 + 0.4 * s3))
        return c, 1.6 * s1 + 0.8 * s2, 0.9, a.astype(np.float32)
    fill(cv, RW_STRIP, strip_)
    for i, rect in enumerate(RW_SPRAY):  # a shed spray: rust-brown (the other green still, going bronze)
        sub = cell_canvas(rect)
        rw_spray(sub, rng, (48.0 + (4 if i else -3), 252.0), (0.03, -0.04)[i], 238.0, rw_green if i else rw_brown, nl=15.0, r=1.5, nside=5)
        blit(cv, sub, rect)
    for kind, rect in enumerate((RW_TOP, RW_FRINGE)):  # the litter looked down on: old sprays and loose needles on the soft brown of what they become
        sub = cell_canvas(rect)
        w = rect[2] - rect[0]
        m1, m2 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.2, 10.0)
        flat(sub, GROUND_RW * 0.97, 0.9, m2, 0.1)
        sub.rgb[:] = sub.rgb * (1 + 0.08 * np.clip(m1, -1.5, 1.5))[..., None]
        thin = (lambda q: 1.0) if kind == 0 else (lambda q: max(0.0, 1 - (1 - q[1] / w) / 0.7) ** 1.5)
        for k in range(2600):
            p = rng.uniform(1, w - 1, 2)
            if rng.random() < thin(p):
                c = rw_brown(rng)
                sub.capsule(p, p + _d(rng.uniform(0, 6.28)) * rng.uniform(4.0, 7.0), 0.62, 0.45, c, c * 1.05, hamp=0.8, rough=0.7, shade=0.0)
        for k in range(230):
            p = rng.uniform(4, w - 4, 2)
            if rng.random() < thin(p):
                rw_spray(sub, rng, p, rng.uniform(0, 6.28), rng.uniform(26, 50), rw_brown, nl=5.2, r=0.62, nside=int(rng.integers(0, 4)))
        for k in range(40):  # crumbs and fibres of bark
            p = rng.uniform(6, w - 6, 2)
            if rng.random() < thin(p):
                c = bark_col(rng.normal(0, 0.5))
                sub.capsule(p, p + _d(rng.uniform(0, 6.28)) * rng.uniform(5, 16), 1.0, 0.6, c, c * 1.05, hamp=1.3, rough=0.9, shade=0.1)
        if kind == 1:
            fringe_cut(sub, rng, rect, GROUND_RW, at=0.52, wid=0.28)
        blit(cv, sub, rect)


RD_STRAW = (rgb(198, 170, 112), rgb(178, 146, 98), rgb(152, 130, 102), rgb(170, 152, 126), rgb(206, 182, 130), rgb(144, 118, 92), rgb(186, 138, 86))


def rd_needles(sub, rng, p, ang, L, r=0.6, n=3, spread=0.1):
    """A fallen fascicle: three long needles out of one short sheath, a little apart, each bent once."""
    c = RD_STRAW[int(rng.integers(len(RD_STRAW)))] * rng.uniform(0.94, 1.06)
    p = np.asarray(p, float)
    for k in range(n):
        a = ang + (k - (n - 1) / 2) * spread + rng.normal(0, 0.03)
        f = rng.uniform(0.4, 0.7)
        m = p + _d(a) * L * f
        e = m + _d(a + rng.normal(0, 0.12)) * L * (1 - f)
        sub.capsule(p, m, r, r, c * 0.95, c, hamp=1.0, rough=0.6, shade=0.15)
        sub.capsule(m, e, r, r * 0.6, c, c * 1.05, hamp=1.0, rough=0.6, shade=0.15)
    sub.capsule(p, p + _d(ang) * L * 0.07, r * 1.7, r * 1.4, rgb(128, 100, 78), rgb(140, 110, 84), hamp=1.3, rough=0.8, shade=0.1)


def paint_radiata(cv, rng):
    hf, n1 = knobs(rng, *(int(x) for x in px(RD_CONE)), 14 * SS, r=(0.62, 0.9)), nz(rng, RD_CONE, 1.6, 4.0)

    def scales(u, v):  # a cone's scales: woody, swollen, grey-brown, each one's boss paler; glossier on its sunny side
        c = mx(rgb(112, 86, 62), rgb(178, 142, 100), 0.1 + 0.85 * hf)
        return mx(c, rgb(150, 136, 118), 0.3 * smoothstep(0.2, 1.2, n1)), 2.4 * hf, 0.6
    fill(cv, RD_CONE, scales)
    hf2 = knobs(rng, *(int(x) for x in px(RD_CONETOP)), 13 * SS, r=(0.62, 0.9))

    def conetop(u, v):  # a cone lying, looked down on: a lopsided egg, its stalk's end at the bottom
        t = np.clip((v - 0.04) / 0.92, 0, 1)
        wd = 0.36 * np.clip(np.sin(np.pi * t ** 0.62), 0, 1) ** 0.75
        x = u - 0.5 - 0.05 * np.sin(np.pi * t)
        rho = np.abs(x) / np.maximum(wd, 1e-3)
        c = mx(rgb(112, 86, 62), rgb(178, 142, 100), 0.1 + 0.85 * hf2) * (1 - 0.18 * rho * rho)[..., None]
        return c, 2.4 * hf2 + 3 * np.sqrt(np.clip(1 - rho * rho, 0, 1)), 0.6, ((rho < 1.0) & (v > 0.04) & (v < 0.96)).astype(np.float32)
    fill(cv, RD_CONETOP, conetop)
    stem_skin(cv, rng, RD_TWIG, [(0.0, rgb(118, 98, 80)), (0.5, rgb(140, 114, 88)), (1.0, rgb(130, 108, 82))], k=8, amp=0.14, rough=0.85)
    for i, rect in enumerate(RD_FASC):
        sub = cell_canvas(rect)
        for k in range(1 + i):
            rd_needles(sub, rng, (26.0 + 12.0 * k + 6 * (1 - i), 156.0), rng.normal(0, 0.03) + (0.05 if k else -0.02), rng.uniform(140, 150), r=1.7, spread=0.11)
        blit(cv, sub, rect)
    for kind, rect in enumerate((RD_TOP, RD_FRINGE)):  # the mat looked down on: needles every way, layer on layer, the upper the paler
        sub = cell_canvas(rect)
        w = rect[2] - rect[0]
        m2 = nz(rng, rect, 1.2, 8.0)
        flat(sub, _mix(GROUND_RW, rgb(140, 112, 84), 0.5), 0.9, m2, 0.1)
        thin = (lambda q: 1.0) if kind == 0 else (lambda q: max(0.0, 1 - (1 - q[1] / w) / 0.7) ** 1.5)
        for k in range(1500):
            p = rng.uniform(1, w - 1, 2)
            if rng.random() < thin(p):
                rd_needles(sub, rng, p, rng.uniform(0, 6.28), rng.uniform(34, 52), r=0.6 + 0.12 * k / 1500, spread=rng.uniform(0.04, 0.2))
        if kind == 1:
            fringe_cut(sub, rng, rect, GROUND_RW, at=0.52, wid=0.28)
        blit(cv, sub, rect)


def hc_green(rng):
    """Hen and chickens fern: a bright soft green."""
    return _mix(rgb(88, 146, 54), rgb(134, 186, 74), rng.random()) * rng.uniform(0.95, 1.05)


def ps_green(rng):
    """Prickly shield fern: dark green, but a green and not a black."""
    return _mix(rgb(58, 100, 50), rgb(88, 128, 62), rng.random()) * rng.uniform(0.95, 1.05)


def pinna(sub, rng, p, ang, ln, wd, col, costa, fine, tone=1.0):
    """A pinna: pinnules either side of its costa, shorter to its end. `fine`: each cut again into narrow lobes
    (the hen and chickens'); or whole, oblong, pointed, close (the shield fern's)."""
    p, n = np.asarray(p, float), max(4, int(ln / (6.5 if fine else 4.4)))
    for i in range(n):
        f = (i + 0.5) / n
        b, L = p + _d(ang) * ln * f, wd * (1 - 0.78 * f ** 1.4)
        for s in (-1, 1):
            a, c = ang + s * rng.uniform(0.95, 1.2), col(rng) * tone
            if fine and L > 7:
                m = max(2, int(L / 4.5))
                for j in range(m):
                    g = (j + 0.5) / m
                    for s2 in (-1, 1):
                        sub.leaf(b + _d(a) * L * g, a + s2 * 0.7, L * 0.34 * (1 - 0.5 * g) + 2.0, 2.4, c, hamp=1.1, rough=0.5, rib=0.0)
                sub.leaf(b + _d(a) * L * 0.8, a, L * 0.25 + 1.5, 2.2, c, hamp=1.1, rough=0.5, rib=0.0)
                sub.capsule(b, b + _d(a) * L * 0.85, 0.75, 0.45, c * 0.88, c * 0.95, hamp=1.2, rough=0.5)
            else:
                sub.leaf(b, a, L, max(3.2, ln / n * (1.0 if fine else 1.25)), c, hamp=1.2, rough=0.5 if fine else 0.4, rib=0.0 if fine else 0.25)
    sub.capsule(p, p + _d(ang) * ln, max(0.9, wd * 0.05), 0.5, costa[0] * tone, costa[1] * tone, hamp=1.5, rough=0.5)


def hc_env(sb):
    """How long a hen and chickens' pinnae are up its blade (0 = the lowest pair, 1 = the tip), as a share of the longest: broad low down."""
    return np.interp(sb, [0.0, 0.15, 0.4, 0.75, 1.0], [0.78, 1.0, 0.9, 0.55, 0.07])


def ps_env(sb):
    """A prickly shield fern's: narrow, widest above its middle, drawn in to both ends."""
    return np.interp(sb, [0.0, 0.15, 0.5, 0.8, 1.0], [0.4, 0.7, 1.0, 0.7, 0.06])


FERN_HC = dict(col=hc_green, costa=(rgb(108, 132, 62), rgb(126, 160, 76)), fine=True, env=hc_env, pinna_c=HC_PINNA, frond_c=HC_FROND, stipe_c=HC_STIPE, s0=0.3, npaint=13, wk=0.27, rows=3, r0=0.0026)
FERN_PS = dict(col=ps_green, costa=(rgb(132, 100, 66), rgb(112, 120, 70)), fine=False, env=ps_env, pinna_c=PS_PINNA, frond_c=PS_FROND, stipe_c=PS_STIPE, s0=0.14, npaint=22, wk=0.25, rows=2, r0=0.0042)


def paint_fern(cv, rng, kd):
    rect = kd["pinna_c"]
    sub = cell_canvas(rect)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    pinna(sub, rng, (w / 2, h - PAD), 0.0, h - 2 * PAD - 4, 27.0, kd["col"], kd["costa"], kd["fine"])
    blit(cv, sub, rect)
    rect = kd["frond_c"]  # a whole blade (the lower levels'): pinnae in pairs up the rachis, their lengths by its envelope
    sub = cell_canvas(rect)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    p, ln, n = np.array([w / 2, h - PAD]), h - 2 * PAD - 6, kd["npaint"]
    for j in range(n):
        sb = (j + 0.5) / n * 0.95
        L = (w / 2 - PAD - 1) * float(kd["env"](sb))
        for s in (-1, 1):
            pinna(sub, rng, p - np.array([0.0, ln * sb]), s * (1.36 - 0.45 * sb), L * rng.uniform(0.92, 1.0), max(4.0, min(L * 0.27, ln / n * 0.75)), kd["col"], kd["costa"], kd["fine"])
    pinna(sub, rng, p - np.array([0.0, ln * 0.93]), 0.0, ln * 0.07, 4.0, kd["col"], kd["costa"], False)
    sub.capsule(p, p - np.array([0.0, ln * 0.95]), 1.6, 0.7, kd["costa"][0], kd["costa"][1], hamp=1.6, rough=0.5)
    blit(cv, sub, rect)


def paint_ferns(cv, rng):
    stem_skin(cv, rng, HC_STIPE, [(0.0, rgb(104, 86, 62)), (0.3, rgb(106, 122, 62)), (1.0, rgb(122, 156, 74))], k=12, amp=0.08, rough=0.5, ridges=1)  # green, grooved; brown at its foot
    hf, n1 = knobs(rng, *(int(x) for x in px(PS_STIPE)), 5 * SS, r=(0.5, 0.9)), streaks(rng, *px(PS_STIPE), 5)
    fill(cv, PS_STIPE, lambda u, v: (mx(rgb(112, 80, 54), rgb(168, 124, 80), 0.15 + 0.7 * hf + 0.1 * n1), 2.0 * hf, 0.85))  # thick with papery brown scales, each one's middle darker
    paint_fern(cv, rng, FERN_HC)
    paint_fern(cv, rng, FERN_PS)
    sub = cell_canvas(HC_BULBIL)  # a chicken: a plantlet on the frond, two or three tiny fronds out of a brown bulbil
    for a, L in ((-0.6, 44.0), (0.05, 60.0), (0.65, 40.0)):
        pinna(sub, rng, (32.0, 70.0), a, L, 9.0, hc_green, FERN_HC["costa"], False, tone=1.06)
    dot(sub, (32.0, 71.0), 4.5, rgb(130, 98, 62), hamp=2.0, rough=0.7)
    blit(cv, sub, HC_BULBIL)


def kidney_alpha(u, v, n=None):
    """A kidney fern's frond in its cell: round, broader than long, a deep notch where its stalk joins it (at 0.3
    of the cell's height). Returns its coverage, how far out from the stalk's end (0 to 1 at its margin), the bearing."""
    x, y = (u - 0.5) / 0.47, (v - 0.3) / np.where(v > 0.3, 0.66, 0.4)
    th = np.arctan2(x, y)  # (0 up the cell)
    R = (0.76 + 0.24 * np.sin(th) ** 2) * (1 - 0.92 * np.exp(-((np.pi - np.abs(th)) / 0.3) ** 2)) * (1 + 0.025 * np.sin(th * 13 + 1.0))
    rho = np.hypot(x, y) / np.maximum(R, 1e-3)
    return (rho < 1.0).astype(np.float32), rho, th


def paint_kidney(cv, rng):
    stem_skin(cv, rng, KF_STALK, [(0.0, rgb(128, 100, 72)), (0.6, rgb(138, 114, 74)), (1.0, rgb(116, 140, 72))], k=12, amp=0.08, rough=0.45)  # wiry, brown (not so dark that it is a black line); green where it meets the frond
    for i, rect in enumerate(KF_FROND):
        n1, n2 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.2, 8.0)

        def frond(u, v, i=i, n1=n1, n2=n2):  # a film one cell thick: clear bright green, glossy; veins fanning out of the stalk's end, forking; its margin a darker line (where its spores are)
            a, rho, th = kidney_alpha(u, v)
            c = mx(rgb(70, 142, 58), rgb(126, 192, 82), 0.5 + 0.3 * n1 + 0.15 * n2 + 0.15 * rho)
            vn = np.maximum(gaussv(np.sin(th * 9 + 0.6 * i)), gaussv(np.sin(th * 18 + 1.1)) * (rho > 0.45)) * smoothstep(0.08, 0.2, rho)
            c = mx(c, rgb(58, 116, 54), 0.45 * vn)
            c = mx(c, rgb(96, 120, 56), 0.7 * smoothstep(0.9, 1.0, rho + 0.03 * n2))
            c = mx(c, rgb(110, 118, 60), 0.8 * smoothstep(0.16, 0.05, rho))
            return c, 0.6 * (1 - rho) - 0.7 * vn + 0.3 * n2, 0.22, a
        fill(cv, rect, frond)


def gaussv(s):
    """A thin line where s crosses nought."""
    return np.exp(-0.5 * (s / 0.16) ** 2)


def paint_moss(cv, rng):
    blit(cv, moss_canvas(rng, MOSS, 520, (8, 15), reach=1.45), MOSS)
    for rect in MS_FRINGE:  # its edge: feathers thick at the cell's bottom, thinning to nothing at its top
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for _ in range(620):
            f = rng.random() ** 2.4
            if f > 0.3 and abs(rng.random() - 0.5) * 2 > 1.0 - 0.5 * (f - 0.3) / 0.7 and rng.random() < 0.6:
                continue
            ms_feather(sub, rng, (rng.uniform(2, w - 2), h - 1 - f * (h - 14)), rng.normal(0, 0.9), rng.uniform(8, 15), 0.85 + 0.2 * rng.random())
        blit(cv, sub, rect)
    sub = cell_canvas(UM_ROSETTE)  # an umbrella moss's top looked down on: branches out of the stalk's end like a palm's fronds, each a feather
    c0 = np.array([64.0, 64.0])
    for k in range(7):
        ms_feather(sub, rng, c0, k * 6.283 / 7 + 0.45 + rng.normal(0, 0.1), rng.uniform(34, 44), 0.86, w=1.5)
    for k in range(9):
        ms_feather(sub, rng, c0, k * 6.283 / 9 + rng.normal(0, 0.1), rng.uniform(50, 58), 1.0, w=1.6)
    dot(sub, c0, 4.0, rgb(150, 170, 66), hamp=2.0, rough=0.8)
    blit(cv, sub, UM_ROSETTE)


def ly_green(rng):
    """Nodding clubmoss: yellow-green, paler at the growing ends."""
    return _mix(rgb(138, 162, 56), rgb(190, 200, 94), rng.random()) * rng.uniform(0.95, 1.05)


def ly_branch(sub, rng, p, ang, ln, depth, r=1.5, sg=1):
    """A clubmoss branch from the side: a cord furred with tiny incurved leaves; it forks, each fork shorter; its
    end nods over (`sg`: to which side) and, on some, carries a small pale cone hanging."""
    p = np.asarray(p, float)
    n = max(3, int(ln / 7))
    a, q, nod = ang, p, sg * rng.uniform(0.4, 0.95)
    for i in range(n):
        f = (i + 1) / n
        a2 = ang + nod * f ** 2.5
        q2 = q + _d(a2) * ln / n
        needles(sub, rng, q, q2, 6, 3.6 * r + 1.5, ly_green, r=0.95, lean=0.6)
        c = ly_green(rng)
        sub.capsule(q, q2, r * (1 - 0.4 * f), r * (1 - 0.4 * f), c * 0.9, c, hamp=1.4, rough=0.6, shade=0.15)
        if depth > 0 and 0.15 < f < 0.9:
            s2 = 1 if i % 2 else -1
            ly_branch(sub, rng, q2, a2 + s2 * rng.uniform(0.5, 0.8), ln * rng.uniform(0.36, 0.52) * (1 - 0.4 * f), depth - 1, r * 0.85, s2)
        a, q = a2, q2
    if rng.random() < 0.6:
        sub.capsule(q, q + _d(a + nod * 0.3) * 6.5, 1.9, 1.5, rgb(196, 182, 112), rgb(214, 202, 136), hamp=1.8, rough=0.7, shade=0.1)


def paint_lycopodiella(cv, rng):
    stem_skin(cv, rng, LY_STEM, [(0.0, rgb(150, 150, 76)), (0.5, rgb(150, 168, 66)), (1.0, rgb(176, 190, 84))], k=10, amp=0.1, rough=0.6)
    for i, rect in enumerate(LY_BRANCH):
        sub = cell_canvas(rect)
        ly_branch(sub, rng, (48.0 + (8 if i else -8), 124.0), (-0.12, 0.12)[i], 100.0, 2, r=2.6, sg=(1, -1)[i])
        blit(cv, sub, rect)
    sub = cell_canvas(LY_SPRAY)  # one whole (the lower levels'): a little pine tree, its branches up its stem all round, shorter to its top
    p, ln = np.array([48.0, 252.0]), 232.0
    for k in range(15):
        f = 0.16 + 0.78 * k / 14
        sg = 1 if k % 2 else -1
        ly_branch(sub, rng, p - np.array([0.0, ln * f]), sg * (1.05 - 0.35 * f), 48.0 * (1 - 0.6 * f) + 9, 1, r=1.7, sg=sg)
    ly_branch(sub, rng, p, 0.0, ln, 0, r=2.3, sg=1)
    blit(cv, sub, LY_SPRAY)


def sinter_paint(sub, rng, rect, stain=1.0, vents=True):
    """Sinter looked down on: grey-white, lumpy, in plates with dark hairline cracks between them; stained sulphur
    yellow in patches and orange ochre in others (where the warm water ran)."""
    n1, n2, n3, n4 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.0, 10.0), nz(rng, rect, 2.0, 3.0), nz(rng, rect, 2.0, 3.0)
    ca, cb = nz(rng, rect, 2.2, 2.0), nz(rng, rect, 2.2, 3.0)
    c = mx(rgb(200, 196, 187), rgb(232, 229, 221), 0.5 + 0.3 * n1 + 0.2 * n2)
    c = mx(c, rgb(226, 204, 96), 0.7 * stain * smoothstep(0.9, 1.7, n3 + 0.3 * n2))
    c = mx(c, rgb(206, 146, 78), 0.65 * stain * smoothstep(1.0, 1.8, n4 + 0.3 * n2))
    crack = np.maximum(gaussv(ca * 1.5), gaussv(cb * 1.9) * (ca > 0))  # (lines where two slow fields cross nought: plates, some split again)
    c = mx(c, rgb(140, 134, 124), 0.9 * crack)
    sub.rgb[:], sub.a[:], sub.rough[:] = c, 1.0, 0.75
    sub.hgt[:] = 0.5 * n1 + 0.3 * n2 + 0.5 * np.clip(ca, -1, 1) - 1.6 * crack


def paint_sinter(cv, rng):
    sub = cell_canvas(SI_TOP)
    sinter_paint(sub, rng, SI_TOP)
    blit(cv, sub, SI_TOP)
    sub = cell_canvas(SI_FRINGE)
    sinter_paint(sub, rng, SI_FRINGE, stain=0.7)
    fringe_cut(sub, rng, SI_FRINGE, GROUND_SI, at=0.5, wid=0.3)
    blit(cv, sub, SI_FRINGE)
    n1, n2 = nz(rng, SI_VENT, 2.0, 2.0), nz(rng, SI_VENT, 1.2, 6.0)

    def vent(u, v):  # a small vent: a hole (grey-brown: wet clay in it), a ring of yellow about it, fading out
        rho = np.hypot(u - 0.5, v - 0.5) / 0.48 * (1 + 0.12 * n1)
        c = mx(rgb(118, 108, 94), rgb(232, 208, 84), smoothstep(0.2, 0.34, rho))
        c = mx(c, rgb(214, 190, 122), smoothstep(0.5, 0.95, rho))
        return c, 1.5 * smoothstep(0.15, 0.4, rho) + 0.3 * n2, 0.7, smoothstep(1.0, 0.62, rho + 0.1 * n2)
    fill(cv, SI_VENT, vent)
    n1, n2, hf = nz(rng, SI_POOL, 2.0, 2.0), nz(rng, SI_POOL, 1.0, 8.0), knobs(rng, *(int(x) for x in px(SI_POOL)), 9 * SS, r=(0.25, 0.5))

    def pool(u, v):  # the pool: hot milky blue-green water, paler in its shallows; rings where it bubbles; an orange rim where it laps
        rho = np.hypot(u - 0.5, v - 0.5) / 0.5 * (1 + 0.04 * n1)
        c = mx(rgb(122, 176, 176), rgb(190, 214, 202), smoothstep(0.2, 0.85, rho + 0.1 * n1))
        ring_ = smoothstep(0.55, 0.75, hf) * smoothstep(1.0, 0.8, hf) * (rho < 0.7)
        c = mx(c, rgb(226, 236, 230), 0.7 * ring_)
        c = mx(c, rgb(210, 152, 84), 0.8 * smoothstep(0.8, 0.9, rho + 0.012 * n2))
        c = mx(c, rgb(214, 210, 198), smoothstep(0.92, 0.98, rho + 0.012 * n2))
        return c, 0.8 * ring_ + 1.5 * smoothstep(0.85, 1.0, rho), 0.12 + 0.6 * smoothstep(0.82, 0.92, rho), (rho < 1.0).astype(np.float32)
    fill(cv, SI_POOL, pool)


def paint_sulphur(cv, rng):
    hf, n1 = knobs(rng, *(int(x) for x in px(SU_CRYSTAL)), 6 * SS, r=(0.5, 0.9)), nz(rng, SU_CRYSTAL, 1.6, 4.0)
    fill(cv, SU_CRYSTAL, lambda u, v: (mx(mx(rgb(206, 176, 50), rgb(248, 234, 112), hf), rgb(226, 170, 62), 0.3 * smoothstep(0.5, 1.5, n1)), 2.2 * hf, 0.5))  # crystals: clear yellow, paler on their points
    n1, n2, n3 = nz(rng, SU_TOP, 2.0, 2.0), nz(rng, SU_TOP, 1.0, 10.0), nz(rng, SU_TOP, 2.0, 4.0)
    hf2 = knobs(rng, *(int(x) for x in px(SU_TOP)), 5 * SS, r=(0.5, 0.9))

    def top(u, v):  # the mound looked down on (a third of the cell out from its middle is all of it that shows): the hole, the crust of crystals about it thinning outwards, then grey clay
        rho = np.hypot(u - 0.5, v - 0.5) / 0.33 * (1 + 0.1 * n1)
        clay = CLAY * (1 + 0.05 * n1 + 0.04 * n2)[..., None]
        y = mx(rgb(208, 178, 52), rgb(246, 230, 104), 0.2 + 0.8 * hf2)
        c = mx(y, clay, smoothstep(0.42, 0.85, rho + 0.14 * n3 + 0.2 * (1 - hf2)))
        c = mx(c, rgb(222, 162, 66), 0.5 * smoothstep(0.6, 1.4, n3) * smoothstep(0.9, 0.3, rho))
        c = mx(c, rgb(116, 104, 88), smoothstep(0.17, 0.1, rho))
        return c, 1.8 * hf2 * smoothstep(0.9, 0.4, rho) + 0.4 * n2, 0.6 + 0.25 * smoothstep(0.5, 0.9, rho)
    fill(cv, SU_TOP, top)
    sub = cell_canvas(SU_FRINGE)
    m1, m2 = nz(rng, SU_FRINGE, 2.0, 2.0), nz(rng, SU_FRINGE, 1.0, 10.0)
    flat(sub, CLAY, 0.85)
    sub.rgb[:] = CLAY * (1 + 0.05 * m1 + 0.04 * m2)[..., None]
    sub.hgt[:] = 0.4 * m2
    fringe_cut(sub, rng, SU_FRINGE, GROUND_SI, at=0.5, wid=0.3)
    blit(cv, sub, SU_FRINGE)


def paint_pumice(cv, rng):
    for i, rect in enumerate(PU_ROCK):
        n1, n2, n3 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.0, 12.0), streaks(rng, *px(rect), 7)
        k1 = knobs(rng, *(int(x) for x in px(rect)), 4 * SS, r=(0.2, 0.42))

        def rock(u, v, i=i, n1=n1, n2=n2, n3=n3, k1=k1):
            if i == 0:  # pumice: a pale grey-cream froth of glass, full of small holes, drawn out a little one way
                c = mx(rgb(188, 182, 166), rgb(226, 220, 202), 0.5 + 0.3 * n1 + 0.2 * n3)
                pit = smoothstep(0.45, 0.8, k1)
                return mx(c, rgb(146, 138, 122), 0.75 * pit), 0.6 * n2 + 0.4 * n3 - 1.6 * pit, 0.92
            c = mx(rgb(112, 104, 102), rgb(150, 138, 132), 0.5 + 0.45 * n3)  # rhyolite: grey-mauve, flow-banded, a few pale crystals in it
            c = mx(c, rgb(170, 150, 136), 0.4 * smoothstep(0.6, 1.4, n1))
            return mx(c, rgb(204, 196, 184), 0.8 * smoothstep(0.72, 0.9, k1) * (n2 > 0.3)), 0.7 * n3 + 0.4 * n2, 0.8
        fill(cv, rect, rock)


def grasslike(W=0.42):
    """A sun orchid's leaf in its cell: long, channelled, widest low down, drawn evenly to a point."""
    def fn(u, v):
        t = np.clip(v, 0, 1)
        wd = W * np.minimum(np.clip(t / 0.08, 0.3, 1), np.clip((1 - t) / 0.7, 0, 1) ** 0.7)
        return (np.abs(u - 0.5) < wd).astype(np.float32), wd
    return fn


OR_COL = ((rgb(96, 104, 208), rgb(150, 150, 232)), (rgb(226, 226, 220), rgb(244, 242, 236)))  # the tepals: blue-violet; white


def paint_orchid(cv, rng):
    stem_skin(cv, rng, OR_STEM, [(0.0, rgb(108, 132, 74)), (0.6, rgb(118, 146, 82)), (1.0, rgb(138, 132, 110))], k=10, amp=0.08, rough=0.45)
    paint_leaf(cv, rng, OR_LEAF, grasslike(), rgb(84, 128, 62), rgb(120, 158, 82), rgb(142, 170, 102), nside=1, slope=0.0, rough=0.4, strength=0.4)
    for i, (rect, (lo, hi)) in enumerate(zip(OR_TEPAL, OR_COL)):  # a tepal: oval, pointed; darker lines along it
        sub = cell_canvas(rect)
        sub.leaf((32.0, 77.0), 0.0, 73.0, 44.0, hi, hamp=1.4, rough=0.45, shade=0.1, rib=0.0)
        sub.leaf((32.0, 74.0), 0.0, 62.0, 30.0, _mix(lo, hi, 0.25), hamp=1.4, rough=0.45, shade=0.1, rib=0.0)
        for k in (-1, 0, 1):
            sub.capsule((32.0 + 4.0 * k, 68.0), (32.0 + 6.5 * k, 24.0), 0.8, 0.5, lo * (0.92 if i == 0 else 0.95), lo, hamp=0.6, rough=0.45, shade=0.0)
        blit(cv, sub, rect)
    for i, (rect, (lo, hi)) in enumerate(zip(OR_FACE, OR_COL)):  # the flower looked into: six tepals in a star; its hooded column, a yellow tuft on it
        sub = cell_canvas(rect)
        for k in range(6):
            a = k * math.pi / 3 + 0.1
            sub.leaf((40.0, 40.0) + _d(a) * 3.0, a, 34.0, 21.0, _mix(lo, hi, 0.3 + 0.4 * (k % 2)), hamp=1.4, rough=0.45, shade=0.12, rib=0.1)
        dot(sub, (40.0, 39.0), 5.6, _mix(lo, hi, 0.9) if i == 0 else rgb(222, 214, 226), hamp=2.2, rough=0.5)
        dot(sub, (40.0, 36.0), 2.8, rgb(238, 206, 70), hamp=2.4, rough=0.6)
        blit(cv, sub, rect)
    n1 = streaks(rng, *px(OR_BUD), 6)
    fill(cv, OR_BUD, lambda u, v: (ramp(v, [(0.0, rgb(112, 142, 80)), (0.45, rgb(126, 148, 96)), (1.0, rgb(148, 142, 190))]) * (1 + 0.06 * n1)[..., None], 0.8 * n1, 0.45))  # a bud: green, the tepals' colour showing at its tip


def build_rotoruageo_textures():
    rng = np.random.default_rng(8443)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_redwood(cv, rng)
    paint_radiata(cv, rng)
    paint_ferns(cv, rng)
    paint_kidney(cv, rng)
    paint_moss(cv, rng)
    paint_lycopodiella(cv, rng)
    paint_sinter(cv, rng)
    paint_sulphur(cv, rng)
    paint_pumice(cv, rng)
    paint_orchid(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: a skin over the ground
# ----------------------------------------------------------------------------------------------
# A skin's rings: (points round it; the rings, of its radius; the first of its edge's).
SKIN = {"": (40, [0.0, 0.08, 0.16, 0.24, 0.32, 0.4, 0.48, 0.56, 0.64, 0.72, 0.79, 0.85, 0.9, 0.95, 1.0], 10), "_mid": (20, [0.0, 0.25, 0.45, 0.62, 0.76, 0.88, 1.0], 4), "_far": (8, [0.0, 0.45, 0.75, 1.0], 2)}


def skin(mb, lod, R, lob, hf, top, fringe, spec=None, M=8, taper=0.75):
    """A crust as a skin over the ground: rings of points from its middle out, at the height hf(x, z, q), coming
    down to nothing from `taper` of its radius out; its rim on y = 0. Inside, the cell `top` laid on from above;
    the rings from the edge's first out carry the edge's cell round it (mirrored tile by tile: `M` of them), the
    crust at the cell's bottom and nothing at its top. Its normals are the height's own, so that the two parts
    meet with no crease. Returns the height it stands at (x, z)."""
    N, qs, i0 = spec or SKIN[lod]
    Rm = R * (1 + sum(abs(a) for _, a, _ in lob))

    def g(x, z):
        q = math.hypot(x, z) / (R * rim(lob, math.atan2(z, x)))
        return max(float(hf(x, z, q)) * (1 - float(smoothstep(taper, 1.0, min(q, 1.0)))), 0.003)
    P, Nn, e = [], [], 0.012
    for q in qs:
        row, nrow = [], []
        for j in range(N):
            th = 2 * math.pi * j / N
            r = R * q * rim(lob, th)
            x, z = r * math.cos(th), r * math.sin(th)
            row.append(np.array([x, 0.0 if q >= 1 else g(x, z), z]))
            nrow.append(UP if q >= 1 else unit(np.array([-(g(x + e, z) - g(x - e, z)) / (2 * e), 1.0, -(g(x, z + e) - g(x, z - e)) / (2 * e)])))
        P.append(row)
        Nn.append(nrow)
    k = max(1, N // M)
    tri = lambda j: (lambda m: m if m <= 1 else 2 - m)((j / k) % 2)
    pl = lambda p: cuv(top, 0.5 + 0.47 * p[0] / Rm, 0.5 + 0.47 * p[2] / Rm)
    surf(mb, P[:i0 + 1], [[pl(row[j % N]) for j in range(N + 1)] for row in P[:i0 + 1]], wrap=True, N=Nn[:i0 + 1])
    surf(mb, P[i0:], [[cuv(fringe, tri(j), (q - qs[i0]) / (1 - qs[i0])) for j in range(N + 1)] for q in qs[i0:]], wrap=True, N=Nn[i0:])
    return g


# ----------------------------------------------------------------------------------------------
# under a redwood; under a pine
# ----------------------------------------------------------------------------------------------
def flatbit(rng, m, q, L, wk, nvar=2, lift=(0.004, 0.01)):
    """Something lying on a mat: where, which way, how big (lay() draws it)."""
    p = m.pt(q, rng.uniform(0, 6.28))
    p[1] += rng.uniform(*lift)
    d = dirh(rng.uniform(0, 6.28))
    nr = UP + dirh(rng.uniform(0, 6.28)) * rng.uniform(0.0, 0.08)
    return dict(p=p, d=d, nr=unit(nr - d * np.dot(nr, d)), L=L, W=L * wk, var=int(rng.integers(nvar)))


def redwood_skel(seed, R, H, nspray, nbit, ncone, strip_L, var):
    """A sheet a centimetre thick (the litter is its skin, its edge cut out); on it shed sprays, shreds of bark and
    (one of them) a long strip of it, each a surface of its own lying flat; small cones half sunk."""
    rng = np.random.default_rng(seed)
    m = Crust(rng, R, H, 1)
    m.soft = True
    sprays = [flatbit(rng, m, 0.97 * rng.random() ** 0.6, rng.uniform(0.12, 0.21), 0.375) for _ in range(nspray)]
    for i, sp in enumerate(sprays):
        sp["var"] = int(i % 6 == 2)  # (a few green still)
    bits = [flatbit(rng, m, 0.9 * rng.random() ** 0.6, rng.uniform(0.05, 0.11), 0.42) for _ in range(nbit)]
    strips = [flatbit(rng, m, 0.12 + 0.3 * i, L, 0.3, lift=(0.012, 0.014)) for i, L in enumerate(strip_L)]
    cones = []
    for i in range(ncone):
        c, r = m.pt(0.85 * math.sqrt((i + 0.5) / ncone), i * GA + rng.normal(0, 0.4)), rng.uniform(0.0105, 0.0135)
        cones.append(dict(c=np.array([c[0], 0.0, c[2]]), d=dirh(rng.uniform(0, 6.28)), r=r))
    return dict(m=m, sprays=sprays, bits=bits, strips=strips, cones=cones, var=var)


def redwood(sk, lod):
    mb = MeshBuilder()
    m, ns = sk["m"], len(sk["sprays"])
    mat(mb, m, RW_TOP, RW_FRINGE, lod, sheet_spec(lod))
    k = {"": 1.0, "_mid": 1.35, "_far": 2.0}[lod]
    for i, it in enumerate(sk["sprays"]):
        if lod == "" or (lod == "_mid" and i % 2 == 0) or (lod == "_far" and i % every(ns, 5) == 0):
            lay(mb, it, RW_SPRAY[it["var"]], k, rows=3 if lod == "" else 2, flip=i % 2 == 1)
    for i, it in enumerate(sk["bits"]):
        if lod == "" or (lod == "_mid" and i % 2 == 0):
            lay(mb, it, RW_BIT[it["var"]], k)
    for it in sk["strips"]:
        lay(mb, it, RW_STRIP, 1.0, rows=4 if lod == "" else 2)
    for i, cn in enumerate(sk["cones"]):
        c, d, r = cn["c"], cn["d"], cn["r"]
        if lod == "":  # (half sunk: its underside is in the litter)
            orb(mb, c + UP * r * 0.55, r, RW_CONE, up=unit(d + UP * 0.15), sides=6, tall=1.25, spin=i)
        elif lod == "_mid":  # (flat on the litter: nothing of it stands up)
            piece(mb, c - d * r * 2.0 + UP * 0.012, d, UP, r * 4.0, r * 3.2, RW_CONETOP, droop=0.0, rows=2)
    top = THIN["redwoodlittergeo"] - 0.002
    mb.verts = [(x, min(y, top), z) for x, y, z in mb.verts]  # (nowhere 3 cm thick)
    return mb


def radiata_skel(seed, R, H, nfasc, ncone, ntwig):
    """The sheet again (the needle mat its skin); on it fallen fascicles, each a surface of its own lying flat; the
    cones lying on their sides, sunk a little into it; twigs across it."""
    rng = np.random.default_rng(seed)
    m = Crust(rng, R, H, 1)
    m.soft = True
    fasc = [flatbit(rng, m, 0.97 * rng.random() ** 0.6, rng.uniform(0.11, 0.16), 0.4) for _ in range(nfasc)]
    cones, twigs = [], []
    for i in range(ncone):
        c, L = m.pt(0.2 + 0.5 * math.sqrt((i + 0.3) / ncone), 1.0 + i * GA + rng.normal(0, 0.3)), (0.14, 0.12, 0.105, 0.11)[i % 4]
        az = rng.uniform(0, 6.28)
        cones.append(dict(c=np.array([c[0], 0.0, c[2]]), d=dirh(az), sd=dirh(az + 1.57) * rng.choice([-1, 1]), L=L, r=L * rng.uniform(0.29, 0.33)))
    for i in range(ntwig):
        az, L = rng.uniform(0, 6.28), rng.uniform(0.3, 0.48)
        c, d, sd = m.pt(rng.uniform(0.1, 0.55), rng.uniform(0, 6.28)), dirh(az), dirh(az + 1.57)
        r = rng.uniform(0.004, 0.006)
        twigs.append(dict(pts=[c + d * L * (f - 0.5) + sd * L * b + UP * (0.004 + r) for f, b in ((0.0, 0.0), (0.35, rng.normal(0, 0.04)), (0.7, rng.normal(0, 0.04)), (1.0, rng.normal(0, 0.05)))], r=r))
    return dict(m=m, fasc=fasc, cones=cones, twigs=twigs)


# A lying cone's outline from its stalk's end to its tip: (how far along it, its radius there).
RD_PROF = {"": ((0.0, 0.3), (0.1, 0.74), (0.26, 1.0), (0.45, 0.98), (0.64, 0.82), (0.82, 0.52), (1.0, 0.0)), "_mid": ((0.0, 0.4), (0.25, 1.0), (0.6, 0.86), (1.0, 0.0)), "_far": ((0.0, 0.55), (0.4, 1.0), (1.0, 0.0))}


def radiata(sk, lod):
    mb = MeshBuilder()
    m, nf = sk["m"], len(sk["fasc"])
    mat(mb, m, RD_TOP, RD_FRINGE, lod, sheet_spec(lod))
    k = {"": 1.0, "_mid": 1.35, "_far": 2.0}[lod]
    for i, it in enumerate(sk["fasc"]):
        if lod == "" or (lod == "_mid" and i % 3 == 0) or (lod == "_far" and i % every(nf, 3) == 0):
            lay(mb, it, RD_FASC[it["var"]], k, flip=i % 2 == 1)
    for i, cn in enumerate(sk["cones"]):
        c, d, sd, L, r = cn["c"], cn["d"], cn["sd"], cn["L"], cn["r"]
        if lod == "_far" and i > 0:  # (flat on the mat: nothing of it stands up)
            piece(mb, c - d * L * 0.55 + UP * 0.012, d, UP, L * 1.1, L * 1.1, RD_CONETOP, droop=0.0, rows=2)
            continue
        a = c - d * L * 0.5 + UP * r * 0.82  # (lopsided: its axis bent, its outer side the more swollen)
        prof = RD_PROF[lod]
        gtube(mb, [a + d * L * f + sd * L * 0.09 * math.sin(math.pi * f) for f, _ in prof], [r * w for _, w in prof], {"": 10, "_mid": 5, "_far": 4}[lod],
              RD_CONE if lod == "" else mid_of(RD_CONE, 0.6), 0.0, 1.0, close=True)
    for i, tw in enumerate(sk["twigs"]):
        if lod == "":
            gtube(mb, tw["pts"], [tw["r"], tw["r"] * 0.85, tw["r"] * 0.7, tw["r"] * 0.5], 4, RD_TWIG, 0.0, 1.0)
        elif lod == "_mid":
            for a, b in ((0, 2), (2, 3)):
                strip(mb, tw["pts"][a], tw["pts"][b], tw["r"] * 2.6, UP, mid_of(RD_TWIG, 0.5, 0.5))
    return mb


# ----------------------------------------------------------------------------------------------
# kidney fern; umbrella moss: a mossy mound and what stands on it
# ----------------------------------------------------------------------------------------------
SHELL = {"": (28, [0.0, 0.14, 0.28, 0.42, 0.55, 0.67, 0.78, 0.87, 0.95]), "_mid": (14, [0.0, 0.3, 0.58, 0.8, 0.95]), "_far": (7, [0.0, 0.5, 0.95])}


def mound(mb, m, lod, nfringe=16):
    N, qs = SHELL[lod]
    m.shell(mb, MOSS if lod == "" else mid_of(MOSS, 0.7 if lod == "_mid" else 0.4), N, qs, tile=(0.2, 0.24))
    m.fringe(mb, MS_FRINGE, nfringe, lod, q0=0.82, reach=(1.04, 1.14))


def out_of(rng, p, spread):
    """A level direction away from the mound's middle, give or take."""
    return dirh(math.atan2(p[2], p[0]) + rng.normal(0, spread)) if math.hypot(p[0], p[2]) > 1e-3 else dirh(rng.uniform(0, 6.28))


def kidney_skel(seed, R, H, nfrond):
    """A mossy mound; all over it fronds, each on a wiry stalk standing out of the moss and leaning out, its blade
    held out from the stalk's end, dished a little, facing up and outwards; the biggest towards the middle."""
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, H, nbump=4, lob=0.14, power=0.6, low=0.5)
    fronds = []
    for i in range(nfrond):
        q = 0.92 * math.sqrt((i + 0.5) / nfrond)
        p0 = m.pt(q, i * GA + rng.normal(0, 0.3), lift=-0.003)
        out = out_of(rng, p0, 0.8)
        h, L = rng.uniform(0.03, 0.075) * (1 - 0.3 * q), rng.uniform(0.06, 0.105) * (1 - 0.25 * q)
        end = p0 + unit(m.normal(p0) * 0.5 + UP * 0.8 + out * rng.uniform(0.1, 0.6)) * h
        e = math.radians(rng.uniform(5, 55) + 25 * q)
        fronds.append(dict(p0=p0, end=end, out=out, d=out * math.cos(e) + UP * math.sin(e), nr=UP * math.cos(e) - out * math.sin(e), L=L, var=int(rng.integers(2)), droop=rng.uniform(0.0, 0.3)))
    return dict(m=m, fronds=fronds)


def kidney(sk, lod):
    mb = MeshBuilder()
    mound(mb, sk["m"], lod)
    fr = sk["fronds"]
    keep = range(len(fr)) if lod == "" else range(0, len(fr), 3) if lod == "_mid" else sorted(set(list(range(0, len(fr), every(len(fr), 7))) + [int(np.argmax([f["end"][1] + f["L"] * f["d"][1] for f in fr]))]))
    k = {"": 1.0, "_mid": 1.5, "_far": 2.3}[lod]
    for i in keep:
        f = fr[i]
        L = f["L"] * k
        piece(mb, f["end"] - f["d"] * L * 0.28, f["d"], f["nr"], L, L * 1.25, KF_FROND[f["var"]], droop=f["droop"], rows=3 if lod == "" else 2, flip=i % 2 == 1)
        if lod == "":
            gtube(mb, [f["p0"], (f["p0"] + f["end"]) * 0.5 + f["out"] * 0.003, f["end"]], [0.0011, 0.0009, 0.0008], 3, KF_STALK, 0.0, 1.0)
        elif lod == "_mid":
            strip(mb, f["p0"], f["end"], 0.004, f["out"], mid_of(KF_STALK, 0.5, 0.5))
    return mb


def umbrella_skel(seed, R, H, nshoot):
    """A mossy mound; on it the shoots, each a wiry stalk standing nearly upright with a whorl of branches at its
    top, spread and drooping a little at their ends: a small palm tree."""
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, H, nbump=5, lob=0.16, power=0.6, low=0.5)
    shoots = []
    for i in range(nshoot):
        q = 0.9 * math.sqrt((i + 0.5) / nshoot)
        p0 = m.pt(q, i * GA + rng.normal(0, 0.3), lift=-0.003)
        up = unit(m.normal(p0) * 0.35 + UP + out_of(rng, p0, 1.0) * rng.uniform(0.0, 0.3))
        shoots.append(dict(p0=p0, up=up, h=rng.uniform(0.05, 0.08) * (1 - 0.2 * q), r=rng.uniform(0.02, 0.03), spin=rng.uniform(0, 6.28), rise=rng.uniform(-0.3, 0.05)))
    return dict(m=m, shoots=shoots)


def umbrella(sk, lod):
    mb = MeshBuilder()
    mound(mb, sk["m"], lod)
    sh = sk["shoots"]
    keep = range(len(sh)) if lod == "" else range(0, len(sh), 3) if lod == "_mid" else sorted(set(list(range(0, len(sh), every(len(sh), 6))) + [int(np.argmax([s["p0"][1] + s["h"] * s["up"][1] for s in sh]))]))
    k, N = {"": (1.0, 7), "_mid": (1.55, 4), "_far": (2.6, 3)}[lod]
    for i in keep:
        s = sh[i]
        end = s["p0"] + s["up"] * s["h"]
        e1, e2 = perp(s["up"], dirh(s["spin"]))
        funnel(mb, end - s["up"] * s["r"] * k * min(s["rise"], 0.0), s["up"], e1, e2, s["r"] * k, s["rise"], UM_ROSETTE, N, a0=s["spin"])
        if lod == "":
            gtube(mb, [s["p0"], end], [0.0013, 0.001], 3, KF_STALK, 0.0, 0.7)
        elif lod == "_mid":
            strip(mb, s["p0"], end, 0.004, e1, mid_of(KF_STALK, 0.5, 0.4))
    return mb


# ----------------------------------------------------------------------------------------------
# hen and chickens fern; prickly shield fern
# ----------------------------------------------------------------------------------------------
FERN_HC.update(droop=1.0)
FERN_PS.update(droop=0.35)


def fern_skel(seed, H, nfrond, npair, el, bend, hwk, kind, nbulb=0, crown=0.0):
    """Fronds from one crown, the first the most upright, the later lower: each a stipe and a blade of pinnae in
    pairs. `el`: how far from upright they leave the crown (first, last); `bend`: how much further over they go.
    The hen and chickens' carry plantlets on their upper sides; the shield fern's crown is a scaly knob."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    fronds = []
    for i in range(nfrond):
        az, q = a0 + i * GA + rng.normal(0, 0.15), (i + 0.5) / nfrond
        out, L, el0 = dirh(az), H * rng.uniform(0.95, 1.2) * (1 - 0.2 * q), math.radians(el[0] + (el[1] - el[0]) * q + rng.normal(0, 3))
        ctl = arch(rng, out * (0.015 + crown * 0.5) + UP * (0.004 + crown * 0.5), out, el0, el0 + math.radians(rng.uniform(*bend)), L)
        fronds.append(dict(ctl=ctl, out=out, az=az, L=L, hw=L * hwk * rng.uniform(0.92, 1.08), roll=rng.normal(0, 0.2), jit=rng.uniform(0.9, 1.05, (npair, 2)), dr=rng.uniform(0.05, 0.25, (npair, 2)),
                           bulbs=[(rng.uniform(0.2, 0.8), int(rng.integers(2)), rng.uniform(0.2, 0.7), rng.uniform(0, 6.28)) for _ in range(nbulb)]))
    return dict(fronds=fronds, crown=crown, **kind)


def fern(sk, lod):
    mb = MeshBuilder()
    s0, env = sk["s0"], sk["env"]
    sat = lambda sb: s0 + (1 - s0) * sb  # where along the frond a share of its blade is
    if sk["crown"] and lod != "_far":
        orb(mb, UP * sk["crown"] * 0.55, sk["crown"], sk["stipe_c"] if lod == "" else mid_of(sk["stipe_c"], 0.6), sides=7 if lod == "" else 4, tall=0.9)
    for fi, fr in enumerate(sk["fronds"]):
        L, hw, ctl = fr["L"], fr["hw"], fr["ctl"]
        if lod != "_far":
            for bi, (sb, side, fa, spin) in enumerate(fr["bulbs"]):  # the chickens: on the frond's upper side, standing
                if lod == "_mid" and (bi + fi) % 2:
                    continue
                (p,), (t,) = cubic(ctl, [sat(sb)])
                s, nr = leaf_frame(t, fr["out"])
                at = p + s * (1 if side else -1) * hw * float(env(sb)) * fa + nr * 0.004
                if lod == "":
                    cross2(mb, at, unit(nr + t * 0.3), 0.045, 0.036, HC_BULBIL, HC_BULBIL, spin, rows=(2, 2))
                else:
                    piece(mb, at, unit(nr + t * 0.3), s, 0.055, 0.044, HC_BULBIL, droop=0.0, rows=2)
        if lod == "":
            ts = np.linspace(0, 1, 8)
            pts, _ = cubic(ctl, ts)
            gtube(mb, pts, [sk["r0"] * (1 - 0.8 * t) + 0.0004 for t in ts], 3, sk["stipe_c"], 0.0, 1.0, close=True)
            n = fr["jit"].shape[0]
            sp = (1 - s0) * L / n
            for j in range(n):  # each pinna a bent cut-out of its own, leaning towards the tip, drooping
                sb = (j + 0.5) / n * 0.93
                (p,), (t,) = cubic(ctl, [sat(sb)])
                s, nr = leaf_frame(t, fr["out"])
                fwd = math.radians(8 + 26 * sb)
                for si, sg in enumerate((-1, 1)):
                    d = unit(s * sg * math.cos(fwd) + t * math.sin(fwd))
                    ln = hw * float(env(sb)) * fr["jit"][j, si]
                    piece(mb, p, d, unit(nr - d * np.dot(nr, d)), ln, max(ln * sk["wk"], sp * 0.9), sk["pinna_c"], droop=fr["dr"][j, si] * sk["droop"], rows=sk["rows"], flip=si == 0)
            (p,), (t,) = cubic(ctl, [sat(0.93)])
            s, nr = leaf_frame(t, fr["out"])
            piece(mb, p, t, nr, (1 - sat(0.93)) * L * 1.05, sp * 1.6, sk["pinna_c"], droop=0.1, rows=2)
            continue
        # the mid and far levels: the blade as one surface cut out by a whole frond's picture, a shallow V along its rachis
        rows = [0.0, 0.15, 0.35, 0.55, 0.75, 0.9, 1.0] if lod == "_mid" else [0.0, 0.5, 1.0]
        pts, tan = cubic(ctl, [sat(sb) for sb in rows])
        blade(mb, pts, tan, fr["out"], [hw * 2.08] * len(rows), sk["frond_c"], cols=3 if lod == "_mid" else 2, fold=0.25 if lod == "_mid" else 0.0, roll=[fr["roll"] * f for f in rows], fy=rows)
        if lod == "_mid":
            sp, _ = cubic(ctl, [0.0, s0 * 0.6, s0 * 1.05])
            strip(mb, sp[0], sp[2], sk["r0"] * 2.6, dirh(fr["az"] + 1.57), mid_of(sk["stipe_c"], 0.5, 0.4))
    return mb


# ----------------------------------------------------------------------------------------------
# nodding clubmoss
# ----------------------------------------------------------------------------------------------
def lycopodiella_skel(seed, R, H, nplant, nrun):
    """Upright stems, the tallest towards the middle; up each, all round it, branches that go out and up and nod
    over at their ends, shorter to its top, which nods too. Runners lying over the ground between them."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    plants, runs = [], []
    for i in range(nplant):
        f = math.sqrt((i + 0.3) / nplant) if i else 0.0
        az = a0 + i * GA + rng.normal(0, 0.2)
        o, out = dirh(az) * R * 0.86 * f, dirh(az + rng.normal(0, 0.6))
        h = H * (1 - 0.5 * f) * (rng.uniform(0.85, 1.0) if i else 1.0)
        pts = stalk_pts(o, out, math.radians(3 + 14 * f + rng.normal(0, 3)), h, bow=rng.uniform(0.03, 0.12), n=4, side=rng.normal(0, 0.03))
        br, z0 = [], rng.uniform(0, 6.28)
        nb = int(round(6 + 7 * h / H))
        for k in range(nb):
            g = 0.22 + 0.7 * k / (nb - 1)
            el = math.radians(rng.uniform(32, 55))
            d = dirh(z0 + k * GA) * math.cos(el) + UP * math.sin(el)
            br.append(dict(p=along(pts, g), d=d, L=h * 0.42 * (1 - 0.62 * g) + 0.035, var=int(rng.integers(2)), spin=rng.uniform(0, 6.28), droop=rng.uniform(0.15, 0.4)))
        br.append(dict(p=pts[-1], d=unit(pts[-1] - pts[-2]), L=h * 0.16 + 0.03, var=int(rng.integers(2)), spin=rng.uniform(0, 6.28), droop=rng.uniform(0.2, 0.4)))
        plants.append(dict(pts=pts, out=out, br=br, spin=rng.uniform(0, 6.28)))
    for i in range(nrun):
        a, b = plants[int(rng.integers(nplant))]["pts"][0], plants[int(rng.integers(nplant))]["pts"][0]
        if np.linalg.norm(a - b) < 0.08:
            b = a + dirh(rng.uniform(0, 6.28)) * R * 0.6
        sd = unit(np.cross(b - a, UP))
        runs.append([a + (b - a) * f + sd * w * np.linalg.norm(b - a) + UP * 0.005 for f, w in ((-0.15, 0.0), (0.3, rng.normal(0, 0.12)), (0.7, rng.normal(0, 0.12)), (1.2, rng.normal(0, 0.05)))])
    return dict(plants=plants, runs=runs)


def lycopodiella(sk, lod):
    mb = MeshBuilder()
    for i, pl in enumerate(sk["plants"]):
        pts = pl["pts"]
        if lod == "":
            gtube(mb, pts, [0.0034, 0.003, 0.0024, 0.0016], 4, LY_STEM, 0.0, 1.0)
            for j, b in enumerate(pl["br"]):
                cross2(mb, b["p"], b["d"], b["L"], b["L"] * 0.75, LY_BRANCH[b["var"]], LY_BRANCH[1 - b["var"]], b["spin"], droop=b["droop"], rows=(3, 2), flip=j % 2 == 1)
            continue
        d = unit(pts[-1] - pts[0])
        L = (float(np.linalg.norm(pts[-1] - pts[0])) + pl["br"][-1]["L"] * 0.8) * (1.0 if lod == "_mid" else 1.08)
        if lod == "_mid":  # the whole of it: its picture on two surfaces crossed along its stem
            gtube(mb, [pts[0], pts[1]], [0.0038, 0.0032], 3, mid_of(LY_STEM, 0.5, 0.3), 0.0, 1.0)
            e1, e2 = perp(d, dirh(pl["spin"]))
            piece(mb, pts[0], d, e1, L, L * 0.375 * 1.15, LY_SPRAY, droop=0.04, rows=3, flip=i % 2 == 1)
            piece(mb, pts[0], d, e2, L, L * 0.375 * 1.15, LY_SPRAY, droop=0.0, rows=3, flip=i % 2 == 0)
        else:
            e1, _ = perp(d, dirh(pl["spin"]))
            piece(mb, pts[0], d, e1, L, L * 0.375 * 1.6, LY_SPRAY, droop=0.04, rows=3, flip=i % 2 == 1)
    for i, pts in enumerate(sk["runs"]):
        if lod == "":
            gtube(mb, pts, [0.003, 0.003, 0.0028, 0.002], 4, LY_STEM, 0.0, 1.0)
        elif lod == "_mid":
            strip(mb, pts[0], pts[3], 0.008, UP, mid_of(LY_STEM, 0.5, 0.5))
    return mb


# ----------------------------------------------------------------------------------------------
# sinter; a sulphur vent
# ----------------------------------------------------------------------------------------------
POOL_Q = 0.268  # the pool's rim, of the crust's radius
POOL_Y = 0.034  # its water's level (its rim stands at 5 cm, its floor is the crust's)
SI_SPEC = {"": (40, [0.0, 0.1, 0.19, 0.235, 0.27, 0.3, 0.335, 0.38, 0.46, 0.54, 0.62, 0.7, 0.78, 0.85, 0.9, 0.95, 1.0], 12), "_mid": (20, [0.0, 0.2, 0.27, 0.34, 0.5, 0.66, 0.8, 0.9, 1.0], 6),
           "_far": (8, [0.0, 0.27, 0.4, 0.7, 1.0], 3)}


def sinter_skel(seed, R, nvent, pool):
    """A crust over the ground: a few low swells, cut into terraces a centimetre high (each one's lip a little
    proud: rimstone); small vents in it, each a pit inside a raised ring. One has a pool in its middle: a basin
    inside a raised rim, water in it."""
    rng = np.random.default_rng(seed)
    lob = lobs(rng, 0.14, (2, 3, 5))
    hills = [(R * 0.5 * math.cos(a), R * 0.5 * math.sin(a), R * rng.uniform(0.25, 0.45), rng.uniform(0.008, 0.02)) for a in (rng.uniform(0, 6.28) + k * 2.1 for k in range(3))]
    vents = []
    for i in range(nvent):
        q, a = rng.uniform(0.42, 0.62) if pool else 0.15 + 0.47 * math.sqrt((i + 0.3) / nvent), 0.7 + i * GA + rng.normal(0, 0.3)
        vents.append((R * q * math.cos(a), R * q * math.sin(a), rng.uniform(0.03, 0.05)))
    return dict(R=R, lob=lob, hills=hills, vents=vents, pool=pool)


def sinter(sk, lod):
    mb = MeshBuilder()
    R, lob, step = sk["R"], sk["lob"], 0.011

    def hf(x, z, q):
        y = 0.013 + 0.02 * max(0.0, 1 - q * q) + sum(h * math.exp(-((x - bx) ** 2 + (z - bz) ** 2) / (2 * r * r)) for bx, bz, r, h in sk["hills"])
        if lod != "_far":
            t = y / step
            y = _mix(y, step * (math.floor(t) + float(smoothstep(0.5, 0.95, t - math.floor(t)))), 0.9 if lod == "" else 0.5)
            for vx, vz, vr in sk["vents"]:
                d = math.hypot(x - vx, z - vz)
                y += 0.011 * math.exp(-((d - vr * 0.55) / (vr * 0.35)) ** 2) - 0.007 * math.exp(-(d / (vr * 0.3)) ** 2)
        if sk["pool"]:
            w = float(smoothstep(0.4, 0.31, q))
            y = y * (1 - w) + (0.012 + 0.04 * float(smoothstep(0.19, 0.275, q))) * w
        return y
    g = skin(mb, lod, R, lob, hf, SI_TOP, SI_FRINGE, spec=SI_SPEC[lod] if sk["pool"] else None)
    if sk["pool"]:  # the water: level, out to the rim's inside
        N, qs = {"": (20, [0.0, 0.5, 1.0]), "_mid": (10, [0.0, 1.0]), "_far": (6, [0.0, 1.0])}[lod]
        P = [[np.array([R * POOL_Q * f * rim(lob, th) * math.cos(th), POOL_Y, R * POOL_Q * f * rim(lob, th) * math.sin(th)]) for th in (2 * math.pi * j / N for j in range(N))] for f in qs]
        surf(mb, P, [[cuv(SI_POOL, 0.5 + 0.485 * f * math.cos(2 * math.pi * j / N), 0.5 + 0.485 * f * math.sin(2 * math.pi * j / N)) for j in range(N + 1)] for f in qs], hint=UP, wrap=True)
    if lod != "_far":
        for i, (vx, vz, vr) in enumerate(sk["vents"]):
            disc(mb, np.array([vx, g(vx, vz) + 0.006, vz]), UP, vr * 1.25, SI_VENT, sides=8 if lod == "" else 5, dome=-0.004, a0=i, uvr=0.49)
    mb.verts = [(x, min(y, THIN["sintergeo"] - 0.003), z) for x, y, z in mb.verts]
    return mb


SU_SPEC = {"": (32, [0.0, 0.05, 0.1, 0.15, 0.2, 0.27, 0.35, 0.44, 0.53, 0.62, 0.71, 0.79, 0.86, 0.93, 1.0], 11), "_mid": (20, [0.0, 0.1, 0.18, 0.3, 0.5, 0.7, 0.85, 1.0], 5), "_far": (8, [0.0, 0.18, 0.5, 1.0], 2)}


def sulphur_skel(seed, R, ncrystal):
    """A low cone of clay with a hole in its top; about the hole and down the cone's shoulders lumps of crystals,
    the biggest at the hole's lip."""
    rng = np.random.default_rng(seed)
    lob = lobs(rng, 0.1, (2, 3, 4))
    cr = []
    for i in range(ncrystal):
        q, a = 0.11 + 0.33 * (i / ncrystal) ** 0.8, i * GA + rng.normal(0, 0.3)
        cr.append((R * q * math.cos(a), R * q * math.sin(a), rng.uniform(0.012, 0.024) * (1 - 0.9 * q), rng.uniform(0.6, 1.0)))
    return dict(R=R, lob=lob, cr=cr)


def sulphur(sk, lod):
    mb = MeshBuilder()
    hf = lambda x, z, q: 0.006 + 0.088 * math.exp(-(q / 0.42) ** 2) - 0.078 * math.exp(-(q / 0.1) ** 2)
    g = skin(mb, lod, sk["R"], sk["lob"], hf, SU_TOP, SU_FRINGE, spec=SU_SPEC[lod])
    for i, (x, z, r, tall) in enumerate(sk["cr"]):
        if lod == "":
            orb(mb, np.array([x, g(x, z) + r * 0.25, z]), r, SU_CRYSTAL, sides=5, tall=tall, spin=i)
        elif lod == "_mid" and i % 3 == 0:
            orb(mb, np.array([x, g(x, z) + r * 0.3, z]), r * 1.3, mid_of(SU_CRYSTAL, 0.6), sides=3, tall=tall, spin=i)
    return mb


# ----------------------------------------------------------------------------------------------
# pumice and rhyolite
# ----------------------------------------------------------------------------------------------
def pumice_skel(seed, sizes, R):
    """Stones in a group, the biggest in its middle, none on another; each partly sunk. Pumice is worn round;
    rhyolite breaks in flats."""
    rng = np.random.default_rng(seed)
    stones = []
    for k, s in enumerate(sizes):
        for _ in range(300):
            p = dirh(rng.uniform(0, 6.28)) * (R - 0.4 * s) * rng.random() ** 0.6 if stones else np.zeros(3)
            if all(np.linalg.norm(p - o["pos"]) > (s + o["size"]) * 0.5 for o in stones):
                kind = int(k % 3 == 1)
                st = ag.stone_new(rng, s, flatness=(0.55, 0.85), ncut=(5, 8) if kind else (2, 4), kind=kind)
                st["pos"] = p
                stones.append(st)
                break
    return dict(stones=stones)


def pumice(sk, lod):
    mb = MeshBuilder()
    for i, st in enumerate(sk["stones"]):
        cell, s = PU_ROCK[st["kind"]], st["size"]
        level = {"": 3 if s > 0.13 else 2, "_mid": 2 if i < 3 else -1, "_far": 1 if i < 1 else -1}[lod]
        if lod == "_far" and i >= 7:  # (the smallest are lost in the ground's own stones by then)
            continue
        if level < 0:  # (a low four-sided point)
            V, T = ag.stone_mesh(st, 0, cut=False, lie=False)
            V[:, 1] *= 1.45 * (1 - 0.5 * st["sink"])
            ag.solid(mb, V, T, mid_of(cell, 0.3 if lod == "_far" else 0.5), st["uvo"])
            continue
        V, T = ag.stone_mesh(st, level)
        ag.solid(mb, V, T, cell if lod == "" else mid_of(cell, 0.5), st["uvo"], span=0.24 if lod == "" else 0.5, crease=0.8 if st["kind"] else 0.4)
    return mb


# ----------------------------------------------------------------------------------------------
# sun orchid
# ----------------------------------------------------------------------------------------------
def orchid_skel(seed, hs, cols, nfl):
    """Slender stems a hand apart, nearly upright; from each one's foot one long narrow channelled leaf, arching
    out; up its upper third its flowers, open stars facing up and out, each on a short stalk; buds above them."""
    rng = np.random.default_rng(seed)
    stems = []
    for i, (h, col, n) in enumerate(zip(hs, cols, nfl)):
        o = dirh(1.0 + i * 2.2) * (0.07 if i else 0.0)
        out = dirh(rng.uniform(0, 6.28))
        pts = stalk_pts(o, out, math.radians(rng.uniform(2, 8)), h, bow=0.04, n=5, side=rng.normal(0, 0.02))
        lo = dirh(1.0 + i * 2.2 + rng.normal(0, 0.5))
        el0 = math.radians(rng.uniform(8, 18))
        leaf = dict(ctl=arch(rng, o + lo * 0.004 + UP * 0.004, lo, el0, el0 + math.radians(rng.uniform(30, 65)), h * rng.uniform(0.75, 0.95)), out=lo, w=0.017, roll=rng.normal(0, 0.3))
        fl, buds, z0 = [], [], rng.uniform(0, 6.28)
        for k in range(n):
            b, az = along(pts, 0.6 + 0.28 * k / max(n - 1, 1)), z0 + k * GA
            nrm = unit(dirh(az) * 0.8 + UP * 0.6)
            fl.append(dict(b=b, c=b + nrm * 0.02, n=nrm, r=rng.uniform(0.015, 0.019), spin=rng.uniform(0, 6.28), az=az))
        for k in range(2):
            az = z0 + (n + k) * GA
            buds.append(dict(c=along(pts, 0.93 + 0.07 * k) + dirh(az) * 0.004 * (1 - k) + UP * 0.007, up=unit(UP + dirh(az) * 0.35 * (1 - k))))
        stems.append(dict(pts=pts, out=out, leaf=leaf, fl=fl, buds=buds, col=col))
    return dict(stems=stems)


def orchid(sk, lod):
    mb = MeshBuilder()
    for i, st in enumerate(sk["stems"]):
        pts, col = st["pts"], st["col"]
        if lod == "":
            gtube(mb, pts, list(np.linspace(0.0026, 0.0014, len(pts))), 5, OR_STEM, 0.0, 1.0)
        elif lod == "_mid":
            gtube(mb, [pts[0], pts[1], pts[2], pts[4]], [0.003, 0.0027, 0.0023, 0.0017], 3, mid_of(OR_STEM, 0.5, 0.5), 0.0, 1.0)
        else:
            strip(mb, pts[0], pts[-1], 0.009, st["out"], mid_of(OR_STEM, 0.5, 0.5))
        lamina(mb, st["leaf"], lod, OR_LEAF, far_k=1.5, rows=6, cols=3, mid=(4, 3), mid_k=1.25, fold=0.5)
        for j, f in enumerate(st["fl"]):
            c, n, r = f["c"], f["n"], f["r"]
            if lod == "_far":
                side_on(mb, c, r * 1.5, OR_FACE[col], f["az"] + 1.57)
                continue
            e1, e2 = perp(n, dirh(f["spin"]) + UP * 0.01)
            for k in range(6):
                a = k * math.pi / 3
                e = e1 * math.cos(a) + e2 * math.sin(a)
                d, nr = unit(e + n * (0.12 + 0.18 * (k % 2))), unit(n - e * (0.12 + 0.18 * (k % 2)))
                if lod == "":
                    leaf4(mb, c, d, nr, r, r * 0.6, OR_TEPAL[col], bend=-0.12, cup=0.25)
                else:
                    leaf1(mb, c, d, nr, r * 1.15, r * 0.75, OR_TEPAL[col])
            if lod == "":
                disc(mb, c + n * 0.001, n, r * 0.24, mid_of(OR_FACE[col], 0.26), sides=5, dome=r * 0.2)
                strip(mb, f["b"], c, 0.003, dirh(f["az"] + 1.57), mid_of(OR_STEM, 0.5, 0.8))
        for b in st["buds"]:
            if lod == "":
                orb(mb, b["c"], 0.0038, OR_BUD, up=b["up"], sides=5, tall=2.3)
            elif lod == "_mid":
                orb(mb, b["c"], 0.0046, mid_of(OR_BUD, 0.7), up=b["up"], sides=3, tall=2.3)
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "redwoodlittergeo_0": (redwood_skel, redwood, 9101, dict(R=0.58, H=0.01, nspray=44, nbit=16, ncone=9, strip_L=(), var=0)),
    "redwoodlittergeo_1": (redwood_skel, redwood, 9112, dict(R=0.6, H=0.01, nspray=36, nbit=10, ncone=6, strip_L=(0.52, 0.3), var=1)),
    "radiatalittergeo_0": (radiata_skel, radiata, 9201, dict(R=0.6, H=0.012, nfasc=60, ncone=3, ntwig=1)),
    "kidneyferngeo_0": (kidney_skel, kidney, 9301, dict(R=0.24, H=0.11, nfrond=90)),
    "henchickensgeo_0": (fern_skel, fern, 9401, dict(H=0.72, nfrond=12, npair=14, el=(22, 62), bend=(50, 80), hwk=0.2, kind=FERN_HC, nbulb=3)),
    "pricklyshieldgeo_0": (fern_skel, fern, 9501, dict(H=0.74, nfrond=14, npair=20, el=(12, 36), bend=(18, 38), hwk=0.105, kind=FERN_PS, crown=0.04)),
    "umbrellamossgeo_0": (umbrella_skel, umbrella, 9601, dict(R=0.25, H=0.07, nshoot=110)),
    "lycopodiellageo_0": (lycopodiella_skel, lycopodiella, 9701, dict(R=0.3, H=0.38, nplant=18, nrun=5)),
    "sintergeo_0": (sinter_skel, sinter, 9801, dict(R=0.58, nvent=4, pool=False)),
    "sintergeo_1": (sinter_skel, sinter, 9812, dict(R=0.6, nvent=2, pool=True)),
    "sulphurgeo_0": (sulphur_skel, sulphur, 9901, dict(R=0.27, ncrystal=34)),
    "pumicegeo_0": (pumice_skel, pumice, 9951, dict(sizes=(0.25, 0.19, 0.15, 0.12, 0.1, 0.08, 0.07, 0.06, 0.05, 0.05), R=0.4)),
    "orchidgeo_0": (orchid_skel, orchid, 9971, dict(hs=(0.44, 0.36, 0.31), cols=(0, 1, 0), nfl=(4, 3, 3))),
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


ATLASES = {ATLAS: build_rotoruageo_textures}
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
            if box[lod][1] != 0.0:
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
    # What they are for: the redwood litter rust-brown, close to the ground's, and its edge broken up, what is left
    # of it at its rim the ground's own colour; the pine litter straw; the sinter grey-white, never pure white, its
    # rim the pale ground's; the pool's water blue-green; the sulphur yellow; the ferns and mosses green, the shield
    # fern the darkest of them but no part of it black; the clubmoss yellow-green; the pumice pale, the rhyolite
    # mid-grey; the orchid's tepals blue-violet and white. Nothing near black anywhere.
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
    cells = [RW_BARK, RD_CONE, RW_CONE, SI_VENT, RD_TWIG, HC_STIPE, PS_STIPE, KF_STALK, OR_STEM, LY_STEM, OR_LEAF, HC_BULBIL, OR_BUD, RW_STRIP, HC_PINNA, PS_PINNA, HC_FROND, PS_FROND, LY_SPRAY, UM_ROSETTE,
             SU_CRYSTAL, RW_TOP, RW_FRINGE, RD_TOP, RD_FRINGE, MOSS, RW_CONETOP, SI_TOP, SI_FRINGE, SI_POOL, SU_TOP, RD_CONETOP, SU_FRINGE] + OR_TEPAL + OR_FACE + RD_FASC + RW_BIT + LY_BRANCH + RW_SPRAY + KF_FROND + PU_ROCK + MS_FRINGE
    worst = max(cells, key=dark)
    rt, re_, rs, rg, rb, pt, pc, pf = cm(RW_TOP), cm(upper(RW_FRINGE)), cm(RW_SPRAY[0]), cm(RW_SPRAY[1]), cm(RW_BARK), cm(RD_TOP), cm(RD_CONE), cm(RD_FASC[0])
    kf, hc, ps, pst, mo, um, ly = cm(KF_FROND[0]), cm(HC_PINNA), cm(PS_PINNA), cm(PS_STIPE), cm(MOSS), cm(UM_ROSETTE), cm(LY_SPRAY)
    si, se, po, sc, su, pu, rh, ob, ow, ol = cm(SI_TOP), cm(upper(SI_FRINGE)), cm(mid_of(SI_POOL, 0.5)), cm(SU_CRYSTAL), cm(SU_TOP), cm(PU_ROCK[0]), cm(PU_ROCK[1]), cm(OR_TEPAL[0]), cm(OR_TEPAL[1]), cm(OR_LEAF)
    for what, m, good in (("nothing near black", cm(worst), dark(worst) < 0.03),
                          ("redwood litter", rt, brown(rt) and rt[0] > rt[2] * 1.5 and 215 < rt.sum() < 330 and np.abs(rt - np.asarray(GROUND_RW) * 255).sum() < 60),
                          ("litter's rim", re_, edge(RW_FRINGE, GROUND_RW, 24)),
                          ("redwood spray", rs, brown(rs) and rs[0] > rs[2] * 1.6 and rs.sum() > 250), ("green spray", rg, rg[1] > rg[2] * 1.4 and rg[1] > rg[0] * 0.92 and rg.sum() > 250),
                          ("redwood bark", rb, brown(rb) and rb[0] > rb[1] * 1.3 and 250 < rb.sum() < 430),
                          ("pine litter", pt, brown(pt) and pt.sum() > 340 and pt[2] < 0.75 * pt[0]), ("pine litter's rim", cm(upper(RD_FRINGE)), edge(RD_FRINGE, GROUND_RW, 40)),
                          ("pine needles", pf, brown(pf) and pf.sum() > 380), ("radiata cone", pc, brown(pc) and 300 < pc.sum() < 440),
                          ("kidney fern", kf, green(kf, 1.3) and kf.sum() > 270), ("hen and chickens", hc, green(hc, 1.2) and hc.sum() > 260),
                          ("prickly shield", ps, green(ps) and 200 < ps.sum() < 300 and ps.sum() < hc.sum() - 40), ("shield fern's scales", pst, brown(pst) and pst.sum() > 280),
                          ("moss", mo, green(mo, 1.0) and mo.sum() > 280), ("umbrella moss", um, green(um, 1.0) and um.sum() > 280),
                          ("clubmoss", ly, ly[1] > ly[0] and ly[0] > ly[2] * 1.5 and ly.sum() > 340),
                          ("sinter", si, si.min() > 176 and si.max() < 234 and 0 < si[0] - si[2] < 40 and white(SI_TOP) < 0.01),
                          ("sinter's rim", se, edge(SI_FRINGE, GROUND_SI, 16) and white(SI_FRINGE) < 0.01),
                          ("pool", po, po[1] > po[0] + 12 and po[2] > po[0] + 6 and po.sum() > 450),
                          ("sulphur crystals", sc, sc[0] > 205 and sc[1] > 185 and sc[2] < 120), ("sulphur mound", su, su[0] >= su[1] > su[2] + 15 and su.sum() > 450),
                          ("clay's rim", cm(upper(SU_FRINGE)), edge(SU_FRINGE, GROUND_SI, 16)),
                          ("pumice", pu, pu.min() > 165 and 0 < pu[0] - pu[2] < 40), ("rhyolite", rh, abs(rh[0] - rh[2]) < 30 and 320 < rh.sum() < 450),
                          ("orchid, blue", ob, ob[2] > 190 and ob[2] > ob[0] * 1.4 and ob[2] > ob[1] * 1.3), ("orchid, white", ow, ow.min() > 205 and white(OR_TEPAL[1]) < 0.01),
                          ("orchid's leaf", ol, green(ol) and ol.sum() > 250)):
        print("%-22s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"redwoodlittergeo": (-58, 38), "radiatalittergeo": (-58, 34), "kidneyferngeo": (-58, 26), "henchickensgeo": (-58, 20), "pricklyshieldgeo": (-58, 18), "umbrellamossgeo": (-58, 24),
        "lycopodiellageo": (-58, 14), "sintergeo": (-58, 38), "sulphurgeo": (-58, 30), "pumicegeo": (-58, 26), "orchidgeo": (-58, 12)}
OPEN = ("lycopodiellageo", "sintergeo", "sulphurgeo", "pumicegeo", "orchidgeo")  # (these stand on the geothermal field's pale ground; the rest on the forest's litter)
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("redwoodlittergeo_0", "redwoodlittergeo_1"), 38, 0.15), (("radiatalittergeo_0", "kidneyferngeo_0", "umbrellamossgeo_0"), 32, 0.15), (("henchickensgeo_0", "pricklyshieldgeo_0"), 18, 0.15),
    (("sintergeo_0", "sintergeo_1"), 38, 0.15), (("sulphurgeo_0", "pumicegeo_0"), 28, 0.15), (("lycopodiellageo_0", "orchidgeo_0"), 14, 0.15),
]
_FLOOR = [False]  # (which ground the next preview has: the open field's, or the forest's)


def floor(sc):
    """Under them the game's ground there: the redwoods' rust-brown litter, or the field's pale sinter."""
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.61, 0.58, 0.5, 1) if _FLOOR[0] else (0.19, 0.08, 0.038, 1)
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
        path = "/tmp/rotoruageo_row_%s.png" % kinds[0]
        _FLOOR[0] = kinds[0].startswith(OPEN)
        xs = wg.render_row(names, path, W, el, gap)
        im = Image.open(path).convert("RGB")
        dr = ImageDraw.Draw(im)
        for name, x in zip(names, xs):
            j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
            tris = j["accessors"][j["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            label = "%s  %d tris" % (name, tris) if len(names) <= 6 else "%s %d" % (name.replace("geo_0", ""), tris)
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
        build_rotoruageo_textures()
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
                        _FLOOR[0] = name.startswith(OPEN)
                        wg.render_one(name, az=az, el=el)
            if not names or "lineup" in args:
                render_lineup(os.path.join(PREV, ATLAS + "_lineup.png"))
        finally:
            bu.PLANTS, wg.woodland = saved


if __name__ == "__main__":
    main()
