# build_churches.py - the landmarks the road rides pass, textured (the first game's flat-coloured ones, game/blender/
# routes.py; the game sets them down by name, so each keeps its name, origin, facing, footprint and height):
#
#     church_0       a village church of Savoie or Tyrol: old lime render over rubble, stone quoins, slate roofs, a west
#                    tower (at -X) with louvred bell openings and a clock under a broached slate spire, a five-sided apse
#     church_1       a Romanesque parish church (a Tuscan pieve, or Provence): honey limestone, Lombard bands, canal tiles,
#                    a square campanile (at -X) with paired bell openings one sees through, a round apse at +X
#     church_2       a parish church of Devon or Cornwall in church_1's place: a granite tower in three stages with
#                    buttresses, battlements and pinnacles, traceried windows, rubble under slate, a south porch (+Z)
#     chapel         an Alpine chapel: limewash, slate, a bellcote with its bell on the gable over the door (+Z)
#     chapel_1       a Tuscan country chapel in its place: a travertine front with pilasters and a pediment, rubble, tiles
#     chapel_2       a white weatherboard chapel in its place, for Norway and New Zealand alike: a louvred belfry, a steep cap
#     stavechurch    a stave church after Borgund: three tiers of tarred shingles, an arcaded gallery round the foot,
#                    dragons on the gables, a turret astride the ridge; the porch to +Z
#     abbey          a Tuscan abbey after Sant'Antimo: travertine, a nave with one aisle (+Z), a high apse and an ambulatory
#                    with three chapels (+X), a campanile at the north side (-Z)
#     chateau        a Provencal chateau: limestone, two round towers at the front corners (+Z), rows of shuttered windows
#     town_gate      a medieval Tuscan town gate ASTRIDE the road, which runs through it along X: the arch is 7.84 m wide
#                    and 6.27 m high, and stands 2.35 m up at its springing (the old one's: 7.8, 5.2 and 2.0)
#                    (its foot, and its own two metres of the town's wall each side, made to meet town_wall_*)
#     town_wall_0,1  six metres of that town's wall along X, its outer face to +Z: the game lays them round the town from
#                    gate to gate, each leant to the ground's slope, with town_tower at the corners and along it
#     refuge         an Alpine club's hut: rubble, a steel roof, red and white shutters, table, benches and firewood (+Z)
#
# One atlas, "churches", every surface painted here (nothing from a photograph: reference photographs were looked at for
# how such places are built and weather, no more). Its walls and roofs are regions that close on themselves across and up,
# so a wall of any size is clad at true scale by cutting it where the region comes round again (B.lay); each storey of it
# is shifted along, the joint lying in a bed joint, and the foot of a wall takes the region's damp twin ("_ft").
# Every model is built by one function at three levels of detail: in full (8000 triangles), "_mid" (1500: the small windows
# flush, no blocks' edges) and "_far" (120: the outline, each face one squeezed piece). The conventions are build_farmprops.py's:
# Y up, metres, origin at the base centre on the ground; one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0,
# material "plant:churches", no images embedded; DirectX normal maps; baseColorFactor = the atlas's mean linear colour.
# The walls run on 0.7 m below y = 0: they stand on slopes, and no wall may end in the air.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_churches.py              # textures + models + check
#     python3 -I tools/buildings/build_churches.py textures     # only the atlas
#     python3 -I tools/buildings/build_churches.py models       # only the .glb files
#     python3 -I tools/buildings/build_churches.py check        # verify the written files
#     python3 -I tools/buildings/build_churches.py lineup [out.jpg]   # daylight views at eye height, labelled
#     python3 -I tools/buildings/build_churches.py abbey ...    # any step, only for those models (or those views)
#
# Output (relative to the repo root):
#     game/assets/models/{church_0,church_1,church_2,chapel,chapel_1,chapel_2,stavechurch,abbey,chateau,town_gate,town_tower,refuge}
#         {,_mid,_far}.glb, town_wall_{0,1}{,_far}.glb
#     game/assets/plants/textures/churches_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#
# Everything is procedural with fixed seeds, so the build is deterministic.
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
import build_buildings as bb  # noqa: E402
import build_med as md  # noqa: E402
from build_buildings import Atlas, Layer, Mesh, V, clip_convex, mix  # noqa: E402
from build_farmprops import cells, crusts, drystone  # noqa: E402
from build_med import EXPO, ROW, TC, TH, arch_pts  # noqa: E402
from build_plants import blur, rgb, smoothstep, unit  # noqa: E402
from build_trailprops import ONE, UP, cap, font, loft, read_glb, ref_post, ring  # noqa: E402

TEX, MODEL_DIR, S = bp.TEX, bp.MODEL_DIR, bb.S
ATLAS = "churches"
FOOT = 0.7  # how far the walls run on below y = 0
HF = 0.9  # how high the damp at a wall's foot is painted

LIME = [rgb(200, 182, 146), rgb(190, 172, 135), rgb(207, 190, 155), rgb(180, 163, 128), rgb(195, 175, 138), rgb(186, 173, 144)]
TRAV = [rgb(208, 192, 160), rgb(196, 178, 144), rgb(216, 203, 174), rgb(186, 166, 130), rgb(204, 184, 148), rgb(190, 178, 154)]
WARM = [rgb(172, 152, 114), rgb(156, 134, 98), rgb(188, 168, 130), rgb(140, 122, 92), rgb(166, 138, 98), rgb(150, 142, 122), rgb(180, 156, 112), rgb(146, 120, 92)]
GRAN = [rgb(154, 149, 136), rgb(166, 159, 143), rgb(138, 135, 126), rgb(162, 149, 127), rgb(146, 142, 134), rgb(174, 168, 154)]
ALP = [rgb(144, 138, 126), rgb(160, 151, 134), rgb(124, 120, 113), rgb(168, 154, 130), rgb(134, 124, 109), rgb(150, 145, 136), rgb(140, 129, 116)]
SLATE = [rgb(84, 87, 91), rgb(96, 98, 100), rgb(74, 77, 81), rgb(106, 105, 103), rgb(90, 91, 92), rgb(100, 96, 90)]
TERRA = [rgb(178, 116, 78), rgb(192, 134, 94), rgb(160, 100, 68), rgb(202, 150, 110), rgb(150, 98, 72), rgb(184, 124, 90), rgb(170, 128, 98)]
TAR_D, TAR_L = rgb(38, 27, 20), rgb(98, 68, 45)
WHITE, IRON = rgb(226, 224, 216), rgb(40, 39, 38)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
K = 1.08  # every region's texels per metre are this much more than the figure given where it is made: what the atlas holds


def Lay(wm, hm, ppm, seed):
    return Layer(wm, hm, ppm * K, seed)


def copy_part(L, y1, seed):
    """The layer's rows from its foot up to y1, as a layer of its own."""
    r = int(round((L.hm - y1) * L.ppm))
    C = Layer(L.wm, (L.h - r) / L.ppm, L.ppm, seed)
    C.col, C.hgt, C.rough, C.ao = (a[r:].copy() for a in (L.col, L.hgt, L.rough, L.ao))
    return C


def damp(L, soil, green, k=0.6):
    """The foot of a wall: earth splashed up it, algae where the wet stays; gone by the region's top."""
    top = smoothstep(L.hm, L.hm * 0.55, L.Y)
    n = 0.5 * L.noise(0.6, 0.8, 2.0) + 0.25 * L.noise(0.1, beta=1.6)
    L.tint(smoothstep(0.62 * (1 + 0.6 * n), 0.05, L.Y) * top, soil, k)
    L.tint(smoothstep(0.42 * (1 + 0.7 * n), 0.0, L.Y) * smoothstep(-0.4, 1.0, L.noise(0.5, beta=2.0)), green, 0.5)
    L.shade(smoothstep(0.12, 0.0, L.Y), 0.3, 0.35)


def rain(L, k=0.3, c=rgb(72, 68, 60)):
    s = L.noise(0.10, 1.6, 1.8) + 0.4 * L.noise(0.03, 0.7, 1.4)
    L.tint(smoothstep(0.7, 2.2, s), c, k)


def paint_stone(L, kind):
    if kind == "lime":  # squared limestone laid fine, the pieve's and the chateau's
        st = drystone(L, 0.27, 0.52, LIME, rgb(170, 154, 122), joint=0.006, r=0.012, bulge=0.004, jh=0.28, jw=0.45, wob=0.003, tone=0.075, deep=0.007)
        L.tint(smoothstep(-0.2, 1.6, L.noise(0.9, beta=2.2)), rgb(150, 142, 122), 0.34)
        L.tint(smoothstep(0.8, 1.9, L.noise(0.25, beta=1.8)), rgb(122, 112, 94), 0.32)
        crusts(L, 0.05)
        rain(L, 0.18)
    elif kind == "trav":  # travertine: long blocks, banded, pitted, honey and cream
        st = drystone(L, 0.30, 0.68, TRAV, rgb(176, 160, 130), joint=0.005, r=0.008, bulge=0.003, jh=0.22, jw=0.45, wob=0.002, tone=0.08, deep=0.006)
        bandy = L.noise(0.9, 0.03, 1.5)
        L.col = L.col * (1 + 0.05 * bandy)[..., None]
        pits = smoothstep(1.3, 1.9, L.noise(0.07, 0.014, 0.9) + 0.35 * bandy)
        L.shade(pits, 0.34, 0.3)
        L.hgt = L.hgt - 0.004 * pits
        L.tint(smoothstep(0.2, 1.8, L.noise(0.8, beta=2.2)), rgb(160, 148, 124), 0.36)
        rain(L, 0.22)
    elif kind == "warm":  # Tuscan rubble, roughly coursed, much mended
        st = drystone(L, 0.165, 0.30, WARM, rgb(164, 146, 112), joint=0.013, r=0.045, bulge=0.018, jh=0.45, jw=0.6, wob=0.013, tone=0.15, deep=0.012)
        br = smoothstep(0.9, 1.1, L.noise(0.9, 0.5, 2.6))
        L.tint(br * st, rgb(158, 112, 84), 0.25)
        L.tint(smoothstep(0.0, 1.5, L.noise(0.9, beta=2.2)), rgb(120, 110, 90), 0.36)
        crusts(L, 0.16)
        rain(L, 0.2)
    elif kind == "gran":  # moorstone: big squared granite, coarse, crusted with lichen
        st = drystone(L, 0.36, 0.72, GRAN, rgb(150, 144, 130), joint=0.010, r=0.03, bulge=0.012, jh=0.25, jw=0.5, wob=0.006, tone=0.11, deep=0.010)
        sp = L.noise(0.012, beta=0.4)
        L.tint(smoothstep(0.9, 1.8, sp) * st, rgb(196, 192, 184), 0.4)
        L.shade(smoothstep(0.9, 1.8, -sp) * st, 0.3)
        crusts(L, 0.55)
        L.tint(smoothstep(0.2, 1.7, L.noise(0.7, beta=2.2)), rgb(108, 106, 92), 0.34)
        rain(L, 0.2)
    else:  # "alp": schist and gneiss, flat and uneven, in lime mortar
        st = drystone(L, 0.135, 0.36, ALP, rgb(158, 151, 137), joint=0.013, r=0.03, bulge=0.018, jh=0.55, jw=0.65, wob=0.012, tone=0.17, deep=0.012)
        L.tint(smoothstep(0.7, 1.8, L.noise(0.12, 0.3, 1.5)) * st, rgb(140, 104, 72), 0.3)  # iron in it
        L.tint(smoothstep(0.2, 1.7, L.noise(0.8, beta=2.2)), rgb(98, 96, 88), 0.32)
        crusts(L, 0.22)
        rain(L, 0.18)
    L.ao = np.minimum(L.ao + 0.28 + 0.2 * st, 1.0)


def paint_coat(L, white):
    """Lime render over rubble: `white`: limewashed every few years; else grey and old, gone in places."""
    if white:
        c, h, r = bb.plaster(L, rgb(226, 222, 210), rgb(208, 202, 187), 0.9, 0.0022, 0.005)
        L.mat(ONE(L), (c, h, r))
        L.hgt = L.hgt + 0.0016 * L.noise(0.24, 0.13, 2.6)  # the stones telling through
        L.col = L.col * (1 + 0.025 * L.noise(0.22, 0.14, 2.0))[..., None]
        L.tint(smoothstep(0.4, 2.0, L.noise(0.7, beta=2.2)), rgb(192, 184, 164), 0.38)
        rain(L, 0.17, rgb(120, 114, 98))
        L.shade(bb.cracks(L, 4, 0.7, 0.003, 0.8), 0.25, 0.2)
        return
    drystone(L, 0.15, 0.33, ALP, rgb(166, 158, 142), joint=0.013, r=0.035, bulge=0.018, jh=0.5, jw=0.6, wob=0.012, tone=0.17, deep=0.010)
    L.ao = np.minimum(L.ao + 0.35, 1.0)
    k = 1.02 + 0.5 * L.noise(2.0, 1.4, 3.6) + 0.05 * L.noise(0.10, beta=1.8)
    on = smoothstep(-0.05, 0.05, k)
    c, h, r = bb.plaster(L, rgb(198, 188, 166), rgb(178, 168, 146), 0.8, 0.003, 0.006)
    thin = smoothstep(0.0, 0.5, k)
    c = c * (0.93 + 0.07 * thin)[..., None]
    wh = L.hgt.copy()
    L.put(on * (0.78 + 0.22 * thin), c, None, r)
    L.hgt = wh * (1 - on * (0.4 + 0.6 * thin)) + on * (0.012 + h)
    L.shade(np.clip(np.roll(on, 2, axis=0) - on, 0, 1), 0.3, 0.3)
    L.tint(smoothstep(0.3, 1.9, L.noise(0.8, beta=2.2)), rgb(142, 134, 116), 0.38)
    rain(L, 0.26, rgb(88, 84, 74))
    L.shade(bb.cracks(L, 5, 0.8, 0.003, 0.8) * on, 0.35, 0.25)


def paint_blocks(L, cols, n, m):
    """n x m dressed stones, one to a cell, each its own: what quoins and voussoirs are cut from."""
    cw, ch = L.wm / n, L.hm / m
    i, j = np.floor(L.X / cw), np.floor(L.Y / ch)
    rnd = md.hsh(i, j, 3.0)
    c = bb.palette(cols, rnd) * (0.96 + 0.16 * md.hsh(i, j, 5.0) + 0.05 * L.noise(0.12, beta=1.8) + 0.05 * L.noise(0.02, beta=0.9))[..., None]
    d = np.minimum(np.minimum(L.X - i * cw, (i + 1) * cw - L.X), np.minimum(L.Y - j * ch, (j + 1) * ch - L.Y))
    d = d + 0.003 * L.noise(0.05, beta=1.4)
    L.put(ONE(L), c, 0.010 * smoothstep(0.0, 0.02, d) + 0.001 * L.noise(0.02, beta=0.9), 0.84)
    L.shade(smoothstep(0.014, 0.003, d), 0.42, 0.4)
    L.tint(smoothstep(0.4, 1.8, L.noise(0.25, beta=2.0)), rgb(120, 114, 100), 0.35)
    crusts(L, 0.12)


def paint_dressed(L, cols):
    """Long worked stone: strings, sills, cornices, steps, kerbs."""
    drystone(L, L.hm / 2, 0.8, cols, cols[3] * 0.8, joint=0.005, r=0.008, bulge=0.002, jh=0.0, jw=0.3, wob=0.002, tone=0.06, deep=0.005)
    L.tint(smoothstep(0.0, 1.7, L.noise(0.4, 0.2, 2.0)), rgb(112, 106, 92), 0.42)
    rain(L, 0.3)
    crusts(L, 0.08)


def paint_slates(L, rh, tw, cols, shingle=False):
    """Slates (or tarred shingles, their tails cut to a point) in lapped courses, wrapping all ways."""
    cid, dl, dr, db, dt = cells(L, rh, tw, 0.0, 0.10 if shingle else 0.28)
    rnd = bb.per_cell(L, cid, 4)
    big, fine = L.noise(0.5, beta=2.0), L.noise(0.02, beta=1.0)
    fy = np.clip(db / (db + dt) + 0.0, 0, 1)
    side = smoothstep(0.009, 0.002, np.minimum(dl, dr))
    col = bb.palette(cols, rnd[..., 0]) * (1 + 0.24 * (rnd[..., 1] - 0.5) + 0.06 * big + 0.05 * fine)[..., None]
    hgt = 0.012 * (1 - fy) + 0.004 * (rnd[..., 2] - 0.5) + 0.0008 * fine
    if shingle:
        fx = np.abs(dl / (dl + dr) - 0.5) * 2
        tail = fx * 0.42 * rh  # how high the cut runs
        lack = smoothstep(-0.004, 0.004, tail - db)
        g = L.noise(0.007, 0.4, 1.4)
        col = col * (1 + 0.14 * g)[..., None]
        col = col * (1 - 0.72 * lack * smoothstep(0.045, 0.0, tail - db))[..., None] * (1 - 0.25 * lack)[..., None]
        hgt = hgt - 0.010 * lack
        side = side * (1 - lack)
    lip = smoothstep(0.86, 1.0, fy) * (0 if shingle else 1)
    col = col * (1 - 0.42 * lip)[..., None] * (1 - 0.6 * side)[..., None] * (1 + 0.12 * smoothstep(0.10, 0.0, fy))[..., None]
    L.put(ONE(L), col, hgt - 0.006 * side, 0.6 if not shingle else 0.72)
    L.ao = L.ao * (1 - 0.3 * lip) * (1 - 0.35 * side)
    if shingle:
        L.tint(smoothstep(0.3, 1.8, L.noise(0.5, beta=2.0)), rgb(104, 92, 78), 0.35)  # the sun greying the tar
        L.tint(smoothstep(1.0, 1.9, L.noise(0.2, beta=1.6)), rgb(74, 78, 48), 0.35)
    else:
        L.tint(smoothstep(0.2, 1.7, L.noise(0.5, beta=2.0)), rgb(112, 112, 104), 0.35)
        L.tint(smoothstep(0.8, 1.9, L.noise(0.10, 0.6, 1.6)), rgb(56, 58, 56), 0.35)
        crusts(L, 0.10)


def paint_planks(L, dark, light, bw=0.19, bleach=0.3, ribs=True):
    """Upright tarred planks, the tar brown where the sun gets at it, black in the joints and low down."""
    mt, gap = bb.boards(L, False, bw, dark, light, 0.010, tone=0.18, depth=0.014, cup=0.004)
    L.mat(ONE(L), mt)
    L.col = L.col * (1 + 0.10 * L.noise(0.008, 0.6, 1.4))[..., None]
    L.tint(smoothstep(-0.2, 1.4, L.noise(0.12, 0.9, 1.8)), light * 1.3, bleach)
    L.shade(smoothstep(0.4, 1.7, L.noise(0.2, 1.0, 1.9)), 0.4, 0.1)
    if ribs:
        k = np.floor(L.X / bw)
        f = np.abs(L.X / bw - k - 0.5) * bw
        L.hgt = L.hgt + 0.012 * smoothstep(0.03, 0.0, bw / 2 - f)
    L.rough = L.rough * 0.85


def paint_weatherboard(L):
    """Lapped boards painted white, the shadow under each, the paint tired."""
    e = L.hm / round(L.hm / 0.17)
    k = np.floor(L.Y / e)
    f = L.Y / e - k
    tn = md.hsh(k, 4.0)
    g = L.noise(0.9, 0.010, 1.4)
    c = mix(WHITE * 0.97, WHITE * 1.03, tn) * (1 + 0.022 * g + 0.02 * L.noise(0.5, beta=2.0))[..., None]
    L.put(ONE(L), c, 0.018 * (1 - f), 0.55)
    L.shade(smoothstep(0.82, 0.97, f), 0.44, 0.45)  # in the lap of the board above
    L.col = L.col * (1 + 0.03 * smoothstep(0.1, 0.0, f))[..., None]
    joints = np.zeros_like(L.hgt)
    for i in range(int(L.hm / e)):
        x = L.rng.uniform(0.1, L.wm - 0.1)
        joints = np.maximum(joints, L.rect(x - 0.002, i * e, x + 0.002, (i + 1) * e, 0.6))
    L.shade(joints, 0.45)
    L.tint(smoothstep(0.9, 2.0, L.noise(0.4, 0.03, 1.6)), rgb(150, 142, 128), 0.45)
    L.tint(smoothstep(0.3, 1.9, L.noise(0.12, 0.8, 1.8)), rgb(176, 174, 160), 0.35)


def paint_seams(L):
    """Standing-seam steel, faded: a seam every 0.5 m, the sheets not quite flat, old snow's scuffs."""
    k = np.floor(L.X / 0.5)
    ax = np.abs((L.X / 0.5 - k - 0.5) * 0.5)
    n = L.noise(0.7, beta=2.0)
    c = mix(rgb(108, 116, 120), rgb(138, 144, 146), np.clip(0.5 + 0.25 * n + 0.3 * (md.hsh(k, 2.0) - 0.5), 0, 1))
    L.put(ONE(L), c, 0.003 * L.noise(0.4, 0.9, 2.6), 0.42)
    seam = smoothstep(0.235, 0.243, ax)
    L.hgt = L.hgt + 0.022 * seam
    L.shade(smoothstep(0.20, 0.235, ax) * (1 - seam), 0.35, 0.3)
    L.col = L.col * (1 + 0.16 * seam)[..., None]
    L.tint(smoothstep(0.5, 1.8, L.noise(0.05, 0.9, 1.6)), rgb(92, 84, 72), 0.4)
    L.tint(smoothstep(1.2, 2.0, L.noise(0.12, 0.4, 1.5)), rgb(130, 78, 48), 0.5)


def paint_leaded(L, bars=0.42, q=0.13):
    """Old church glass from outside: near black, small panes each catching the sky its own way, lead and saddle bars."""
    a, b = (L.X + L.Y * 0.62) / q, (L.X - L.Y * 0.62) / q
    ka, kb = np.floor(a), np.floor(b)
    r = md.hsh(ka, kb, 1.0)
    fy = L.Y / L.hm
    c = mix(rgb(22, 26, 29), rgb(74, 90, 98), 0.12 + 0.5 * r ** 2 + 0.25 * fy)
    c = mix(c, rgb(70, 84, 62), 0.25 * md.hsh(ka, kb, 2.0)[..., None])
    L.put(ONE(L), c, 0.004 * (r - 0.5), 0.16, 0.9)
    d = np.minimum(np.minimum(a - ka, 1 - a + ka), np.minimum(b - kb, 1 - b + kb)) * q * 0.8
    L.put(smoothstep(0.011, 0.004, d), rgb(48, 50, 52), 0.004, 0.6)
    yb = np.abs((L.Y / bars) % 1.0 - 0.5) * bars
    L.put(smoothstep(0.018, 0.010, bars / 2 - yb), rgb(38, 36, 35), 0.010, 0.6)
    e = np.minimum(np.minimum(L.X, L.wm - L.X), L.hm - L.Y)
    L.shade(smoothstep(0.14, 0.0, e), 0.5, 0.5)


def pointed(L, x0, x1, y0, ys, rise):
    """The mask of a light with a pointed head: its foot y0, springing ys, its point `rise` above."""
    w, xm = x1 - x0, (x0 + x1) / 2
    hw = w / 2
    r = (hw * hw + rise * rise) / (2 * hw)
    xa = np.abs(L.X - xm)
    head = np.sqrt(np.clip(r * r - (xa + r - hw) ** 2, 0, None))
    return np.clip((np.minimum(hw - xa, np.where(L.Y > ys, (ys + head - L.Y) * 0.75, 9.0))) * L.ppm + 0.5, 0, 1) * (L.Y > y0)


def paint_tracery(L):
    """A Perpendicular window: three cusped lights under a row of little panel lights, in granite, leaded glass set back."""
    paint_leaded(L, 0.45, 0.12)
    W, H = L.wm, L.hm
    ys = H - 0.86 * W * 0.5 * 1.1
    lt = np.zeros_like(L.hgt)
    b, mu = 0.09, 0.085
    lw = (W - 2 * b - 2 * mu) / 3
    for i in range(3):
        x0 = b + i * (lw + mu)
        top = ys - 0.22 + (0.22 if i == 1 else 0.0)
        p = pointed(L, x0, x0 + lw, 0.06, top, lw * 0.62)
        cusp = L.discs([(x0 + 0.02, top + 0.02, 0.055), (x0 + lw - 0.02, top + 0.02, 0.055), (x0 + lw * 0.2, top + lw * 0.42, 0.045), (x0 + lw * 0.8, top + lw * 0.42, 0.045)])
        lt = np.maximum(lt, p * (1 - cusp))
        for k in range(2):
            xa = x0 + k * (lw + mu * 0.6) / 2
            wd = (lw - mu * 0.6) / 2
            yb = top + lw * 0.62 + 0.02
            ht = 0.5 if i == 1 else 0.24
            lt = np.maximum(lt, pointed(L, xa, xa + wd, yb + 0.10, yb + 0.10 + ht * 0.6, wd * 0.8) if i == 1 or k == (1 if i == 0 else 0) else 0)
    st = 1 - lt
    c = rgb(150, 146, 134) * (1 + 0.09 * L.noise(0.3) + 0.07 * L.noise(0.02, beta=0.7))[..., None]
    L.shade(np.clip(blur(st, 2.2) - st, 0, 1) * 1.6, 0.55, 0.6)
    dd = blur(st, 1.2)
    L.put(st, c * (0.68 + 0.36 * smoothstep(0.4, 1.0, dd))[..., None], 0.06 * smoothstep(0.4, 1.0, dd), 0.85, 1.0)
    L.tint(st * smoothstep(0.2, 1.6, L.noise(0.2, beta=1.8)), rgb(98, 96, 84), 0.4)


def paint_louvres(L, c=rgb(86, 78, 68)):
    """Belfry louvres: broad sloping boards, black between."""
    p = L.hm / round(L.hm / 0.17)
    f = (L.Y / p) % 1.0
    k = np.floor(L.Y / p)
    col = c * (0.9 + 0.3 * md.hsh(k, 3.0) + 0.10 * L.noise(0.6, 0.01, 1.4))[..., None]
    L.put(ONE(L), col, 0.03 * (1 - f), 0.85)
    L.shade(smoothstep(0.62, 0.72, f), 0.85, 0.8)
    L.shade(smoothstep(0.45, 0.72, f), 0.25)
    L.tint(smoothstep(0.4, 1.6, L.noise(0.2, beta=1.8)), rgb(140, 138, 128), 0.35)


def paint_clock(L):
    """A plain enamelled dial, black strokes for the hours, the hands at ten past ten."""
    cx = cy = L.wm / 2
    R_ = L.wm / 2 * 0.97
    d = np.hypot(L.X - cx, L.Y - cy)
    L.put(ONE(L), rgb(52, 52, 52), 0.0, 0.6)
    L.put(smoothstep(R_ - 0.045, R_ - 0.06, d), rgb(222, 218, 204) * (1 + 0.03 * L.noise(0.3))[..., None], 0.01, 0.4)
    L.put(smoothstep(0.012, 0.004, np.abs(d - R_ * 0.66)), IRON, 0.011, 0.4)
    seg = []
    for h in range(12):
        a = math.pi * h / 6
        for o in ((-0.028, 0.028) if h % 3 else (-0.045, 0.0, 0.045)):
            p = lambda r: (cx + r * math.sin(a) + o * math.cos(a), cy + r * math.cos(a) - o * math.sin(a))  # noqa: B023,E731
            seg.append((p(R_ * 0.70), p(R_ * 0.87)))
    L.put(L.lines(seg, 0.022, 0.5), IRON, 0.011, 0.4)
    for a, r, w in ((math.radians(305), 0.5, 0.055), (math.radians(60), 0.8, 0.04)):
        L.put(L.lines([((cx - 0.12 * math.sin(a), cy - 0.12 * math.cos(a)), (cx + R_ * r * math.sin(a), cy + R_ * r * math.cos(a)))], w, 0.5), rgb(24, 24, 24), 0.02, 0.4)
    L.put(L.discs([(cx, cy, 0.05)]), rgb(150, 122, 60), 0.022, 0.4)
    L.tint(smoothstep(0.5, 1.8, L.noise(0.12, 0.7, 1.7)), rgb(120, 92, 62), 0.3)


def paint_door(L, dark, light, hinges=True, studs=False, bw=0.15):
    """A boarded door filling its region; iron strap hinges, a ring handle."""
    bb.plank_door(L, 0, 0, L.wm, L.hm, dark, light, bw, False, seed=int(L.wm * 100))
    L.col = L.col * (1 + 0.10 * L.noise(0.01, 0.7, 1.4))[..., None]
    if hinges:
        for y in (0.2, 0.52, 0.8) if L.hm > 2.3 else (0.2, 0.8):
            y = y * L.hm
            m = L.rect(0.02, y - 0.028, L.wm * 0.8, y + 0.028, 0.7)
            L.shade(np.clip(blur(m, 1.5) - m, 0, 1), 0.4)
            L.put(m, rgb(46, 42, 39), 0.010, 0.6)
    if studs:
        L.put(L.discs([(x, y, 0.017) for x in np.arange(bw / 2, L.wm, bw) for y in np.arange(0.15, L.hm, 0.3)]), rgb(44, 40, 38), 0.012, 0.5)
    L.put(L.discs([(L.wm - 0.13, 1.08, 0.055)]) * (1 - L.discs([(L.wm - 0.13, 1.07, 0.032)])), rgb(38, 35, 33), 0.012, 0.5)
    L.tint(smoothstep(0.55, 0.0, L.Y) * smoothstep(-0.3, 1.2, L.noise(0.1, 0.4, 1.6)), rgb(136, 126, 108), 0.5)
    L.shade(smoothstep(0.14, 0.0, L.hm - L.Y), 0.4, 0.4)
    L.shade(smoothstep(0.05, 0.0, np.minimum(L.X, L.wm - L.X)), 0.4, 0.4)


def paint_casement(L, frame, nx, ny, curtain=None):
    bb.window(L, 0, 0, L.wm, L.hm, frame, 0.065, nx, ny, 0.028, curtain=curtain)
    g = smoothstep(0.35, 0.2, L.rough)
    L.col = mix(L.col, L.col.mean(-1, keepdims=True) * np.array([0.9, 1.0, 1.08], np.float32) * 0.8, 0.7 * g)  # (an overcast sort of sky in the panes)
    L.shade(smoothstep(0.12, 0.0, L.hm - L.Y), 0.45, 0.4)


def paint_bell(L):
    n = L.noise(0.2, beta=1.8)
    L.put(ONE(L), mix(rgb(70, 74, 58), rgb(118, 104, 66), np.clip(0.5 + 0.3 * n, 0, 1)), 0.0, 0.45)
    for y in (0.08, 0.12, 0.62, 0.66):
        L.shade(smoothstep(0.012, 0.003, np.abs(L.Y / L.hm - y)), 0.35)
    L.tint(smoothstep(0.3, 1.5, L.noise(0.06, 0.3, 1.5)), rgb(104, 140, 122), 0.4)


def walls_and_foots(atl, key, L, soil, green, k=0.6):
    atl.add(key, L)
    F = copy_part(L, HF, 900 + len(key))
    damp(F, soil, green, k)
    atl.add(key + "_ft", F)


def paint(what=None):
    atl = Atlas(ATLAS)
    for key, kind, wm, hm, ppm, seed, soil, green, k in (
            ("lime", "lime", 4.2, 2.97, 62, 101, rgb(128, 112, 84), rgb(104, 104, 72), 0.5),
            ("trav", "trav", 4.4, 2.70, 58, 102, rgb(138, 120, 90), rgb(112, 110, 78), 0.5),
            ("warm", "warm", 4.2, 3.00, 76, 103, rgb(112, 96, 70), rgb(92, 96, 58), 0.5),
            ("gran", "gran", 4.3, 2.88, 58, 104, rgb(88, 82, 66), rgb(82, 92, 56), 0.5),
            ("alp", "alp", 4.0, 2.84, 60, 105, rgb(96, 88, 72), rgb(84, 92, 58), 0.45)):
        L = Lay(wm, hm, ppm, seed)
        paint_stone(L, kind)
        walls_and_foots(atl, key, L, soil, green, k)
    L = Lay(4.0, 3.0, 50, 106)
    paint_coat(L, True)
    walls_and_foots(atl, "white", L, rgb(138, 126, 102), rgb(118, 126, 88), 0.62)
    L = Lay(4.2, 3.0, 58, 107)
    paint_coat(L, False)
    walls_and_foots(atl, "coat", L, rgb(116, 106, 86), rgb(98, 106, 72), 0.55)
    L = Lay(3.2, 2.38, 60, 108)
    paint_weatherboard(L)
    walls_and_foots(atl, "board", L, rgb(150, 142, 122), rgb(128, 138, 100), 0.5)
    L = Lay(2.47, 2.4, 60, 109)
    paint_planks(L, TAR_D, TAR_L)
    atl.add("plank", L)
    # roofs
    L = Lay(3.6, 2.86, 62, 110)
    paint_slates(L, 0.22, 0.24, SLATE)
    atl.add("slate", L)
    L = Lay(3.0, 2.4, 70, 111)
    paint_slates(L, 0.24, 0.16, [rgb(66, 54, 44), rgb(80, 66, 53), rgb(56, 47, 40), rgb(92, 76, 60), rgb(72, 62, 54)], True)
    atl.add("shingle", L)
    L = Lay(ROW * 16, EXPO * 8, 64, 112)
    md.canal_tiles(L, TERRA, 0.9, 0.35)
    atl.add("tile", L)
    L = Lay(3.0, 2.4, 42, 113)
    paint_seams(L)
    atl.add("metal", L)
    L = Lay(1.6, 0.28, 64, 114)
    md.ridge_tiles(L, [TERRA[0], TERRA[1]], rgb(170, 156, 130), 4, 0.40)
    atl.add("ridge", L)
    L = Lay(0.2, 0.10, 90, 115)
    md.tile_end(L, TERRA[1])
    atl.add("tend", L)
    L = Lay(ROW * 8, 0.09, 64, 116)
    md.eave_edge(L, TERRA[1], 8)
    atl.add("tedge", L)
    # trims
    for key, cols, s in (("lime", LIME, 120), ("trav", TRAV, 122), ("gran", GRAN, 124), ("warm", [mix(c, rgb(178, 160, 124), 0.55) for c in WARM], 128), ("alp", [rgb(158, 152, 138), rgb(146, 140, 126), rgb(168, 160, 144), rgb(136, 131, 120)], 126)):
        L = Lay(2.0, 0.66, 56, s)
        paint_blocks(L, cols, 4, 2)
        atl.add(key + "_q", L)
        if key == "warm":
            continue
        L = Lay(2.4, 0.5, 52, s + 1)
        paint_dressed(L, cols)
        atl.add(key + "_d", L)
    for key, d, l_, s in (("wood", rgb(74, 58, 42), rgb(128, 106, 80), 130), ("tar", TAR_D, TAR_L, 131)):
        L = Lay(2.4, 0.3, 62, s)
        mt, _ = bb.boards(L, True, 0.3, d, l_, 0.001, 0.2, l_ * 1.1)
        L.mat(ONE(L), mt)
        L.shade(smoothstep(0.7, 1.8, L.noise(0.5, 0.02, 1.4)), 0.35)
        atl.add(key, L)
    L = Lay(1.6, 0.2, 50, 132)
    L.put(ONE(L), WHITE * 0.96 * (1 + 0.03 * L.noise(0.5, 0.02, 1.4))[..., None], 0.0, 0.55)
    L.tint(smoothstep(0.7, 1.9, L.noise(0.3, 0.04, 1.6)), rgb(150, 142, 128), 0.4)
    atl.add("wtrim", L)
    L = Lay(0.9, 0.9, 40, 133)
    n = L.noise(0.3, beta=1.8)
    L.put(ONE(L), mix(rgb(86, 90, 94), rgb(122, 126, 128), np.clip(0.5 + 0.3 * n, 0, 1)), 0.001 * n, 0.55)
    atl.add("lead", L)
    for key, c, r, s in (("iron", rgb(44, 42, 40), 0.55, 134), ("dark", rgb(20, 18, 16), 0.95, 135), ("gold", rgb(168, 128, 52), 0.35, 136)):
        L = Lay(0.4, 0.4, 24, s)
        L.put(ONE(L), c * (1 + 0.1 * L.noise(0.1, beta=1.5))[..., None], 0.0, r)
        atl.add(key, L)
    # windows, doors and the rest
    L = Lay(0.9, 2.52, 72, 140)
    paint_leaded(L)
    atl.add("glass", L)
    L = Lay(1.9, 2.7, 70, 141)
    paint_tracery(L)
    atl.add("tracery", L)
    L = Lay(1.05, 1.02, 60, 142)
    paint_louvres(L)
    atl.add("louvre", L)
    L = Lay(1.3, 1.3, 76, 143)
    paint_clock(L)
    atl.add("clock", L)
    L = Lay(1.5, 2.7, 58, 144)
    paint_door(L, rgb(58, 42, 30), rgb(104, 78, 54), True, True)
    atl.add("door", L)
    L = Lay(1.05, 2.2, 62, 145)
    paint_door(L, rgb(92, 70, 48), rgb(142, 114, 82))
    atl.add("door2", L)
    L = Lay(1.4, 2.7, 56, 146)
    from build_north import panel_door
    panel_door(L, 0, 0, 1.4, 2.7, rgb(98, 112, 116), 5)
    atl.add("door3", L)
    L = Lay(1.0, 1.75, 60, 147)
    paint_casement(L, rgb(214, 208, 192), 2, 4, rgb(214, 206, 190))
    atl.add("sash", L)
    L = Lay(0.8, 1.0, 64, 148)
    paint_casement(L, rgb(206, 198, 180), 2, 2, rgb(206, 190, 160))
    atl.add("pane", L)
    L = Lay(0.5, 1.75, 60, 149)
    L.put(ONE(L), rgb(126, 142, 148), 0.0, 0.6)
    md.shutter_louvre(L, 0, 0, 0.5, 1.75, rgb(142, 153, 154), 3)
    atl.add("shut", L)
    L = Lay(0.42, 1.0, 78, 150)
    # a mountain hut's shutter: red boards with a white hourglass, so that it is seen in a snowstorm
    f = (L.X / 0.105) % 1.0
    L.put(ONE(L), rgb(150, 40, 32) * (1 + 0.07 * L.noise(0.02, 0.5, 1.4))[..., None], 0.0, 0.6)
    xh = np.abs(L.X - 0.21) / 0.21
    yh = np.abs(L.Y - 0.5) / 0.5
    L.put(np.clip((yh - xh) * 26, 0, 1), rgb(218, 212, 198), 0.0, 0.6)
    L.shade(smoothstep(0.10, 0.02, np.minimum(f, 1 - f)), 0.35, 0.3)
    L.tint(smoothstep(0.7, 1.6, L.noise(0.12, 0.3, 1.5)), rgb(138, 122, 104), 0.5)
    atl.add("hut", L)
    L = Lay(1.5, 0.9, 58, 151)
    bb.log_ends(L, 0.065, rgb(128, 98, 64), rgb(206, 172, 124), rgb(74, 58, 44), split=0.5)
    atl.add("logs", L)
    L = Lay(0.7, 0.6, 40, 152)
    paint_bell(L)
    atl.add("bell", L)
    return atl


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
class Fr:
    """A flat face's frame: the point (u, v, w) is o + u eu + v ev + w n; n its outward normal."""

    def __init__(self, o, eu, n, ev=UP):
        self.o, self.eu, self.ev, self.n = np.asarray(o, float), unit(np.asarray(eu, float)), unit(np.asarray(ev, float)), unit(np.asarray(n, float))

    def P(self, u, v, w=0.0):
        return self.o + self.eu * u + self.ev * v + self.n * w


def side(x0, x1, z0, z1, s):
    """The frame of a box's side (S: +Z, N: -Z, E: +X, W: -X), u from left to right as one looks at it, and its width."""
    if s == "S":
        return Fr((x0, 0, z1), (1, 0, 0), (0, 0, 1)), x1 - x0
    if s == "N":
        return Fr((x1, 0, z0), (-1, 0, 0), (0, 0, -1)), x1 - x0
    if s == "E":
        return Fr((x1, 0, z1), (0, 0, -1), (1, 0, 0)), z1 - z0
    return Fr((x0, 0, z0), (0, 0, 1), (-1, 0, 0)), z1 - z0


def loop_of(op, n):
    """An opening's outline, anticlockwise from its lower left corner. op: (kind, u0, v0, u1, v1, ...): kind "rect",
    "round" (a half-round head), "point" (pointed), "seg" (a low segment), "disc"."""
    kind, u0, v0, u1, v1 = op[:5]
    hw = (u1 - u0) / 2
    if kind == "rect" or n < 2:
        return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    if kind == "disc":
        k = 2 * n
        return [((u0 + u1) / 2 + hw * math.cos(2 * math.pi * (i + 0.5) / k - math.pi / 2), (v0 + v1) / 2 + hw * math.sin(2 * math.pi * (i + 0.5) / k - math.pi / 2)) for i in range(k)]
    if kind == "point":
        rise = hw * 1.45
        r = (hw * hw + rise * rise) / (2 * hw)
        am = math.asin(min(1.0, rise / r))
        k = max(1, n // 2)
        rt = [(u1 - r + r * math.cos(am * i / k), v1 - rise + r * math.sin(am * i / k)) for i in range(k)]
        lf = [(u0 + r - r * math.cos(am * i / k), v1 - rise + r * math.sin(am * i / k)) for i in range(k)]
        return [(u0, v0), (u1, v0)] + rt + [((u0 + u1) / 2, v1)] + lf[::-1]
    return [(u0, v0), (u1, v0)] + arch_pts(u0, u1, v1, hw if kind == "round" else hw * 0.35, n)


def op_(kind, uc, v0, w, h, back, depth=0.25, rev=None, ring_=None, ring_w=0.2, sill=None, proud=0.025, jamb=True):
    """An opening w wide and h high, its middle at uc and foot at v0. back: the region set `depth` in, fitted to it;
    rev: its reveals' region; ring_: the stones round it (a "_q" region), ring_w wide; sill: a "_d" region."""
    return (kind, uc - w / 2, v0, uc + w / 2, v0 + h, back, depth, rev, ring_, ring_w, sill, proud, jamb)


class B:
    """A builder: a mesh, the atlas's regions, a level of detail (0 full, 1 mid, 2 far)."""

    def __init__(self, R, lod, seed):
        self.m, self.R, self.lod, self.seed = Mesh(seed), R, lod, seed
        self.rng = np.random.default_rng(seed + 7)
        self.small = 1.5
        self.slack = None
        self.tent = False
        self.coarse = 1.0  # how much longer than usual its quoins and jamb stones are
        self.n = 6  # an arch's pieces, in full
        self.nf = None  # a function giving each point's normal, where a wall is round

    # --- surfaces
    def lay(self, key, F, poly, uo=0.0, vo=0.0, w=0.0, nf=None, shift=True, whole=False):
        """Clad a flat convex polygon [(u, v), ...] with a region that wraps, cut where it comes round again. Its
        foot (v from 0 to HF) takes the region's damp twin, if it has one; every storey of it is shifted along, the
        joint lying in a bed joint. Far off, one piece squeezed on."""
        R, m = self.R, self.m
        reg = R[key]
        W, H = reg.wm, reg.hm
        area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1]))
        if abs(area) < 2e-7:
            return
        if area < 0:
            poly = poly[::-1]
        us, vs = [p[0] for p in poly], [p[1] for p in poly]

        def put(rg, c, tf):
            pts = [F.P(p[0], p[1], w) for p in c]
            m.poly(pts, [rg.uv(*tf(p)) for p in c], F.n, None if nf is None else [nf(p) for p in pts])
        if self.lod == 2 or whole:
            a, b = min(us), min(vs)
            su, sv = min(1.0, W / max(max(us) - a, 1e-6)), min(1.0, H / max(max(vs) - b, 1e-6))
            if key != "tile":
                su = sv = min(su, sv)
            nc = max(1, int(math.ceil((max(us) - a) / (2 * W)))) if key == "tile" and F.n[2] > 0.1 else 1  # (canal tiles would show it)
            cw = (max(us) - a) / nc
            for i in range(nc):
                x = a + cw * i
                c = poly if nc == 1 else clip_convex(poly, [(x, b - 1), (x + cw, b - 1), (x + cw, max(vs) + 1), (x, max(vs) + 1)])
                put(reg, c, lambda p: ((p[0] - x) * su * nc if nc > 1 and su < 1 else (p[0] - a) * su, (p[1] - b) * sv))  # noqa: B023
            return
        ft = R.get(key + "_ft")
        nf = nf or self.nf
        for j in range(int(math.floor((min(vs) + vo) / H + 1e-6)), int(math.ceil((max(vs) + vo) / H - 1e-6))):
            sh = (float(md.hsh(j * 1.0, self.seed % 97, 2.0)) * (self.slack if self.slack is not None else W) - (uo if self.slack is not None else 0.0)) if (shift and j) else 0.0
            v0, v1 = j * H - vo, (j + 1) * H - vo
            bands = [(v0, v1, reg, 0.0)]
            if j == 0 and ft is not None:
                bands = [(v0, v0 + HF, ft, 0.0), (v0 + HF, v1, reg, 0.0)]
            for i in range(int(math.floor((min(us) + uo + sh) / W + 1e-6)), int(math.ceil((max(us) + uo + sh) / W - 1e-6))):
                u0 = i * W - uo - sh
                for a, b, rg, _ in bands:
                    if b - a < 1e-6:
                        continue
                    c = clip_convex(poly, [(u0, a), (u0 + W, a), (u0 + W, b), (u0, b)])
                    if len(c) >= 3:
                        put(rg, c, lambda p: (p[0] - u0, p[1] - v0))  # noqa: B023

    def fit(self, key, pts, out, fr=(0.0, 0.0, 1.0, 1.0)):
        """A quad (from its lower left, anticlockwise) filled with a region, or the part `fr` of it."""
        g = self.R[key]
        uv = [g.uv(a * g.wm, b * g.hm) for a, b in ((fr[0], fr[1]), (fr[2], fr[1]), (fr[2], fr[3]), (fr[0], fr[3]))]
        self.m.poly(pts, uv, out)

    def stone(self, key, pts, out):
        k = int(self.rng.integers(0, 8))
        i, j = k % 4, k // 4
        self.fit(key, pts, out, ((i + 0.02) / 4, (j + 0.02) / 2, (i + 0.98) / 4, (j + 0.98) / 2))

    def box(self, key, lo, hi, skip="", grain=0, end=None):
        """An axis-aligned box, its faces clad at true scale; the region's u along the axis `grain`."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        for a in range(3):
            for sg, t in ((-1, "-"), (1, "+")):
                if t + "xyz"[a] in skip:
                    continue
                r = [i for i in range(3) if i != a]
                ua = grain if grain in r else (0 if a != 0 else 2)
                va = r[0] if r[1] == ua else r[1]
                eu, ev, n = np.zeros(3), np.zeros(3), np.zeros(3)
                eu[ua], ev[va], n[a] = 1, 1, sg
                o = lo.copy()
                o[a] = hi[a] if sg > 0 else lo[a]
                du, dv = hi[ua] - lo[ua], hi[va] - lo[va]
                k = end if end and a == grain else key
                g = self.R[k]
                if self.lod == 2 or dv > g.hm or du * dv < 0.02:
                    self.lay(k, Fr(o, eu, n, ev), [(0, 0), (du, 0), (du, dv), (0, dv)], whole=True)
                else:
                    self.lay(k, Fr(o, eu, n, ev), [(0, 0), (du, 0), (du, dv), (0, dv)], uo=self.rng.uniform(0, g.wm), vo=0.0 if g.hm - dv < 0.01 else self.rng.uniform(0, g.hm - dv), shift=False)

    # --- walls
    def wall(self, key, F, poly, opens=(), uo=None, vo=0.0):
        """A wall less its openings, and what is in them."""
        ww = max(p[0] for p in poly)
        if uo is None:  # (a wall no wider than the region stays within it, so it need not be cut)
            self.slack = self.R[key].wm - ww if self.R[key].wm > ww and min(p[0] for p in poly) > -1e-6 else None
            uo = self.rng.uniform(0, self.R[key].wm if self.slack is None else self.slack)
        try:
            self._wall(key, F, poly, opens, uo, vo)
        finally:
            self.slack = None

    def _wall(self, key, F, poly, opens, uo, vo):
        if self.lod == 2:
            self.lay(key, F, poly)
            for o in opens:
                if (o[3] - o[1]) * (o[4] - o[2]) < 0.62:
                    continue
                k = 2 if o[0] in ("round", "point") else 1
                lp = loop_of(o, k)
                if o[0] in ("round", "point") and (o[3] - o[1]) * (o[4] - o[2]) < 1.6:
                    lp = loop_of(o, 1)
                elif o[0] == "round" and k == 2:
                    lp = [(o[1], o[2]), (o[3], o[2]), (o[3], o[4] - (o[3] - o[1]) * 0.4), ((o[1] + o[3]) / 2, o[4]), (o[1], o[4] - (o[3] - o[1]) * 0.4)]
                self.pane(o, F, lp, 0.05)
            return
        if self.lod == 1:  # (small ones, further off: no more than their picture)
            for o in opens:
                if (o[3] - o[1]) * (o[4] - o[2]) < self.small:
                    self.pane(o, F, loop_of(o, 3), 0.02)
                    if o[8] and (o[3] - o[1]) > 0.7:
                        self.ring(o[8], F, o, loop_of(o, 3 if o[0] != "point" else 4), o[9], 0.035, False)
            opens = [o for o in opens if (o[3] - o[1]) * (o[4] - o[2]) >= self.small]
        n = {"round": self.n, "point": self.n, "seg": 3, "disc": self.n}
        loops = [loop_of(o, (24, 8)[self.lod] if o[3] - o[1] > 4 else (n.get(o[0], 1) if self.lod == 0 else {"disc": 3, "point": 4}.get(o[0], 3)) if o[0] != "rect" else 1) for o in opens]
        ulo, uhi = min(p[0] for p in poly), max(p[0] for p in poly)
        vlo, vhi = min(p[1] for p in poly) - 1, max(p[1] for p in poly) + 1
        boxes = [(min(p[0] for p in lp), min(p[1] for p in lp), max(p[0] for p in lp), max(p[1] for p in lp)) for lp in loops]
        us = sorted({round(x, 6) for x in [ulo, uhi] + [b[i] for b in boxes for i in (0, 2) if ulo < b[i] < uhi]})
        area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1]))
        poly = poly if area > 0 else poly[::-1]
        for a, b in zip(us, us[1:]):
            v = vlo
            for c, d in sorted((x[1], x[3]) for x in boxes if x[0] < b - 1e-6 and x[2] > a + 1e-6) + [(vhi, vhi)]:
                if c > v + 1e-6:
                    q = clip_convex(poly, [(a, v), (b, v), (b, c), (a, c)])
                    if len(q) >= 3:
                        self.lay(key, F, q, uo, vo)
                v = max(v, d)
        for lp, bx in zip(loops, boxes):  # between an arch and its box
            for p, q in zip(lp, lp[1:] + lp[:1]):
                if abs(p[0] - q[0]) < 1e-6 or (abs(p[1] - q[1]) < 1e-6 and min(abs(p[1] - bx[1]), abs(p[1] - bx[3])) < 1e-6):
                    continue
                e = bx[3] if q[0] < p[0] else bx[1]
                self.lay(key, F, [p, q, (q[0], e), (p[0], e)], uo, vo)
        for o, lp in zip(opens, loops):
            self.opening(o, F, lp, key)

    def pane(self, o, F, lp, w):
        """What closes an opening: its region fitted to the opening's box and cut to its outline."""
        if o[5] is None:
            return
        g = self.R[o[5]]
        u0, v0, u1, v1 = o[1:5]
        if o[0] == "disc" or o[5] == "glass":  # (glass keeps its scale)
            sc = min(1.0, g.wm / (u1 - u0), g.hm / (v1 - v0))
            tf = lambda p: ((p[0] - (u0 + u1) / 2) * sc + g.wm / 2, (p[1] - v1) * sc + g.hm)  # noqa: E731
        else:
            tf = lambda p: ((p[0] - u0) / (u1 - u0) * g.wm, (p[1] - v0) / (v1 - v0) * g.hm)  # noqa: E731
        self.m.poly([F.P(p[0], p[1], w) for p in lp], [g.uv(*tf(p)) for p in lp], F.n)

    def opening(self, o, F, lp, key):
        kind, u0, v0, u1, v1, back, depth, rev, ringk, rw, sill, proud, jamb = o
        m = self.m
        c = F.P((u0 + u1) / 2, (v0 + v1) / 2)
        rv = self.R[rev or key]
        s, ur = 0.0, self.rng.uniform(0, max(0.0, rv.wm - depth - 0.1))  # (its courses go round the opening, its stones' length into the wall)
        for p, q in zip(lp, lp[1:] + lp[:1]):
            pr = proud if ringk and self.lod == 0 and (jamb or abs(p[0] - q[0]) > 1e-6) else 0.0  # (out to the face of the stones round it)
            a, b = F.P(p[0], p[1], pr), F.P(q[0], q[1], pr)
            ln = min(rv.hm, float(np.linalg.norm(b - a)))
            s = 0.0 if s + ln > rv.hm + 1e-6 else s
            ud = min(depth + pr, rv.wm)
            m.poly([a, b, b - F.n * (depth + pr), a - F.n * (depth + pr)], [rv.uv(ur, s), rv.uv(ur, s + ln), rv.uv(ur + ud, s + ln), rv.uv(ur + ud, s)], c - (a + b) / 2)
            s += ln
        self.pane(o, F, lp, -depth)
        if ringk:
            self.ring(ringk, F, o, lp, rw, proud, jamb)
        if sill:
            self.sill(sill, F, u0, u1, v0)

    def sill(self, key, F, u0, u1, v0, h=0.12, out=0.07, over=0.1):
        a = [F.P(u0 - over, v0 - h, 0), F.P(u1 + over, v0 - h, 0), F.P(u1 + over, v0 - h, out), F.P(u0 - over, v0 - h, out)]
        b = [F.P(u0 - over, v0 + 0.015, 0), F.P(u1 + over, v0 + 0.015, 0), F.P(u1 + over, v0 - 0.02, out), F.P(u0 - over, v0 - 0.02, out)]
        g = self.R[key]
        m = self.m
        m.quad(g, a[3], a[2], b[2], b[3], F.n)
        m.quad(g, b[3], b[2], b[1], b[0], UP)
        if self.lod == 0:
            m.quad(g, a[0], a[1], a[2], a[3], -UP)
            m.quad(g, a[0], a[3], b[3], b[0], -F.eu)
            m.quad(g, a[2], a[1], b[1], b[2], F.eu)

    def ring(self, key, F, o, lp, rw, proud, jamb):
        """Dressed stones round an opening, standing a little proud: jambs in courses, voussoirs over the head."""
        kind, u0, v0, u1, v1 = o[:5]
        cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
        w = proud
        head = lp[1:] + ([] if kind != "disc" else lp[:2]) if kind != "rect" else []

        def st(a, b, c_, d, edge):  # a, b inner; c_, d outer
            self.stone(key, [F.P(*a, w), F.P(*b, w), F.P(*c_, w), F.P(*d, w)], F.n)
            if self.lod == 0:
                p, q = F.P(*d, 0), F.P(*c_, 0)
                g = self.R[key]
                self.m.poly([p, q, q + F.n * w, p + F.n * w], [g.uv(0.05, 0.05), g.uv(0.3, 0.05), g.uv(0.3, 0.05 + w), g.uv(0.05, 0.05 + w)], edge)
        if kind == "disc":
            arc = lp + lp[:1]
            o_ = [(cu + (p[0] - cu) * (1 + rw / (u1 - cu)), cv + (p[1] - cv) * (1 + rw / (u1 - cu))) for p in arc]
            for i in range(len(lp)):
                e = F.eu * (arc[i][0] + arc[i + 1][0] - 2 * cu) + F.ev * (arc[i][1] + arc[i + 1][1] - 2 * cv)
                st(arc[i], arc[i + 1], o_[i + 1], o_[i], e)
            return
        if kind == "rect":
            top = v1
            st((u0, v1), (u1, v1), (u1 + rw, v1 + rw * 1.1), (u0 - rw, v1 + rw * 1.1), F.ev)
        else:
            arc = lp[2:]
            if kind == "point":
                arc = [p for p in arc]
            else:
                arc = arc
            top = arc[0][1]
            o_ = []
            for i, p in enumerate(arc):
                a = arc[max(i - 1, 0)]
                b = arc[min(i + 1, len(arc) - 1)]
                n = np.array([b[1] - a[1], -(b[0] - a[0])], float)
                if i in (0, len(arc) - 1) and kind != "seg":
                    n = np.array([1.0 if i == 0 else -1.0, 0.0])
                n = n / np.linalg.norm(n)
                k = 1.25 if (kind == "point" and abs(p[0] - cu) < 1e-6) else 1.0
                o_.append((p[0] + n[0] * rw * k, p[1] + n[1] * rw * k))
            for i in range(len(arc) - 1):
                e = F.eu * (arc[i][0] + arc[i + 1][0] - 2 * cu) + F.ev * (arc[i][1] + arc[i + 1][1] - 2 * top)
                st(arc[i], arc[i + 1], o_[i + 1], o_[i], e + F.ev * 0.01)
        if not jamb or self.lod:
            return
        base = max(v0, -FOOT)
        nn = max(1, int(round((top - base) / (0.42 * self.coarse if self.lod == 0 else 1.2))))
        for sg, uj in ((-1, u0), (1, u1)):
            for i in range(nn):
                va, vb = base + (top - base) * i / nn, base + (top - base) * (i + 1) / nn
                x = rw * (1.0 if self.lod else (0.8 if (i + (sg > 0)) % 2 else 1.35))
                st((uj, va), (uj, vb), (uj + sg * x, vb), (uj + sg * x, va), F.eu * sg)

    def quoins(self, key, x, z, sx, sz, y0, y1, a=0.55, b=0.3, h=0.42, w=0.018):
        """Corner stones, long and short: the corner (x, z), whose faces look to sx along X and sz along Z."""
        if self.lod == 2:
            return
        h = h * self.coarse if self.lod == 0 else h * 3.2
        n = max(1, int(round((y1 - y0) / h)))
        for i in range(n):
            ya, yb = y0 + (y1 - y0) * i / n, y0 + (y1 - y0) * (i + 1) / n
            lx, lz = (a, b) if i % 2 else (b, a)
            lx, lz = lx * self.rng.uniform(0.85, 1.15), lz * self.rng.uniform(0.85, 1.15)
            X, Z = x + sx * w, z + sz * w
            self.stone(key, [V(x - sx * lx, ya, Z), V(X, ya, Z), V(X, yb, Z), V(x - sx * lx, yb, Z)], V(0, 0, sz))
            self.stone(key, [V(X, ya, Z), V(X, ya, z - sz * lz), V(X, yb, z - sz * lz), V(X, yb, Z)], V(sx, 0, 0))
            if self.lod == 0:
                g = self.R[key]
                e = [g.uv(0.05, 0.05), g.uv(0.05 + w, 0.05), g.uv(0.05 + w, 0.3), g.uv(0.05, 0.3)]
                self.m.poly([V(x - sx * lx, ya, z), V(x - sx * lx, ya, Z), V(x - sx * lx, yb, Z), V(x - sx * lx, yb, z)], e, V(-sx, 0, 0))
                self.m.poly([V(x, ya, z - sz * lz), V(X, ya, z - sz * lz), V(X, yb, z - sz * lz), V(x, yb, z - sz * lz)], e, V(0, 0, -sz))

    def shell(self, key, x0, x1, z0, z1, y1, opens=None, gable=None, skip="", y0=-FOOT, quoin=None, qh=None, qskip=(), vo=0.0):
        """Four walls. opens: {side: [openings]}, u from the side's left; gable: (the sides with one, the ridge's height)."""
        opens = opens or {}
        for s in "SENW":
            if s in skip:
                continue
            F, W = side(x0, x1, z0, z1, s)
            p = [(0, y0), (W, y0), (W, y1), (0, y1)]
            if gable and s in gable[0]:
                p = [(0, y0), (W, y0), (W, y1), (W / 2, gable[1]), (0, y1)]
            self.wall(key, F, p, () if self.lod == 2 and s == "N" else opens.get(s, ()), None, vo)
        if quoin:
            for sx, x in ((-1, x0), (1, x1)):
                for sz, z in ((-1, z0), (1, z1)):
                    if (sx, sz) in qskip:
                        continue
                    self.quoins(quoin, x, z, sx, sz, y0, qh or y1)

    def string(self, key, x0, x1, z0, z1, y, h=0.16, out=0.09, skip="", chamfer=True):
        """A string course (or a cornice, or a plinth's weathering) round a box."""
        if self.lod == 2:
            return
        g = self.R[key]
        for s in "SENW":
            if s in skip:
                continue
            F, W = side(x0, x1, z0, z1, s)
            nu = max(1, int(math.ceil((W + 2 * out) / g.wm))) if self.lod == 0 else 1
            for i in range(nu):
                a = lambda t, e: -e + (W + 2 * e) * t  # noqa: B023,E731
                t0, t1 = i / nu, (i + 1) / nu
                b = h * 0.45 if chamfer else 0.0
                self.m.quad(g, F.P(a(t0, out), y + b, out), F.P(a(t1, out), y + b, out), F.P(a(t1, out), y + h, out), F.P(a(t0, out), y + h, out), F.n)
                self.m.quad(g, F.P(a(t0, out), y + h, out), F.P(a(t1, out), y + h, out), F.P(a(t1, 0), y + h + 0.02, 0), F.P(a(t0, 0), y + h + 0.02, 0), UP + F.n)
                self.m.quad(g, F.P(a(t0, 0), y, 0), F.P(a(t1, 0), y, 0), F.P(a(t1, out), y + b, out), F.P(a(t0, out), y + b, out), F.n - UP)

    # --- roofs
    def covers(self, F, poly, uo=0.0, cap_=True, lift=0.0):
        """The cover tiles of a canal-tiled slope, each row standing up off the bed (F: u along the eave, v up the slope)."""
        if self.lod:
            return
        rf, te = self.R["tile"], self.R["tend"]
        us = [p[0] for p in poly]
        offs, hs = (-TC, -TC * 0.5, TC * 0.5, TC), (0.0, TH, TH, 0.0)
        ang = [math.radians(a) for a in (-65, -22, 22, 65)]
        if self.tent:  # (a tile of two faces)
            offs, hs, ang = (-TC, 0.0, TC), (0.0, TH, 0.0), [math.radians(a) for a in (-60, 0, 60)]
        J = len(offs)
        nr = [unit(F.n * math.cos(a) + F.eu * math.sin(a)) for a in ang]

        def span(u):
            vs = []
            for p, q in zip(poly, poly[1:] + poly[:1]):
                if abs(p[0] - q[0]) > 1e-9 and min(p[0], q[0]) - 1e-9 <= u <= max(p[0], q[0]) + 1e-9:
                    vs.append(p[1] + (q[1] - p[1]) * (u - p[0]) / (q[0] - p[0]))
            return (min(vs), max(vs)) if len(vs) > 1 else (0, 0)
        for k in range(int(math.floor((min(us) + uo) / ROW)), int(math.ceil((max(us) + uo) / ROW))):
            uc = (k + 0.5) * ROW - uo
            if uc - TC < min(us) or uc + TC > max(us):
                continue
            sp = [span(uc + d) for d in offs]
            if min(b - a for a, b in sp) < 0.15:
                continue
            j = self.rng.uniform(-1, 1, 3)
            lf = 0.006 * (1 + j[0]) + lift
            st = [a - (0.03 + 0.025 * j[1] if cap_ and a < 1e-6 else 0.0) for a, _ in sp]
            tc = (k % 16 + 0.5) * ROW
            for i in range(J - 1):
                v0, v1 = sp[i][1], sp[i + 1][1]
                q = [F.P(uc + offs[i], st[i], hs[i] + lf), F.P(uc + offs[i + 1], st[i + 1], hs[i + 1] + lf), F.P(uc + offs[i + 1], v1, hs[i + 1] + lf), F.P(uc + offs[i], v0, hs[i] + lf)]
                if max(v0, v1) <= rf.hm * 1.55:
                    t = [rf.uv(tc + offs[i], 0), rf.uv(tc + offs[i + 1], 0), rf.uv(tc + offs[i + 1], min(v1, rf.hm)), rf.uv(tc + offs[i], min(v0, rf.hm))]
                    self.m.poly(q, t, nr[i] + nr[i + 1], [nr[i], nr[i + 1], nr[i + 1], nr[i]])
                else:
                    n = int(math.ceil(max(v0, v1) / rf.hm))
                    for a in range(n):
                        f0, f1 = a / n, (a + 1) / n
                        qq = [q[0] + (q[3] - q[0]) * f0, q[1] + (q[2] - q[1]) * f0, q[1] + (q[2] - q[1]) * f1, q[0] + (q[3] - q[0]) * f1]
                        t = [rf.uv(tc + offs[i], 0), rf.uv(tc + offs[i + 1], 0), rf.uv(tc + offs[i + 1], v1 / n), rf.uv(tc + offs[i], v0 / n)]
                        self.m.poly(qq, t, nr[i] + nr[i + 1], [nr[i], nr[i + 1], nr[i + 1], nr[i]])
            if cap_:
                self.m.poly([F.P(uc + offs[i], st[i], hs[i] + lf) for i in range(J)], [te.uv(te.wm * (offs[i] / TC + 1) / 2, te.hm * (hs[i] > 0)) for i in range(J)], -F.ev)

    def slope(self, key, pts, th=0.07, under=None, edges=(), eave=True, uo=None, plain=False):
        """A roof slope: the 3D polygon pts, its first edge the eave (left to right as seen from outside). Its thickness
        shows along the eave and along the edges numbered in `edges`; `under`: the region its underside takes."""
        pts = [np.asarray(p, float) for p in pts]
        eu = unit(pts[1] - pts[0])
        n = np.zeros(3)
        for a, b in zip(pts, pts[1:] + pts[:1]):
            n = n + np.cross(a, b)
        n = unit(n)
        n = n if n[1] > 0 else -n
        ev = np.cross(n, eu)
        F = Fr(pts[0], eu, n, ev)
        q = [(float(np.dot(p - pts[0], eu)), float(np.dot(p - pts[0], ev))) for p in pts]
        W = q[1][0]
        uo = (round(self.rng.uniform(0, 16)) * ROW if key == "tile" else self.rng.uniform(0, self.R[key].wm)) if uo is None else uo
        self.lay(key, F, q, uo, shift=key not in ("tile", "metal"))
        ek = {"tile": "tedge", "slate": "lead", "metal": "lead", "shingle": "tar"}[key]
        dn = -n * th
        for i in ((0,) if eave else ()) + tuple(edges):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            out = np.cross(b - a, n)
            if self.lod == 2:
                continue
            kk = ek if i == 0 else {"tile": "lime_d", "slate": "lead", "metal": "lead", "shingle": "tar"}[key]
            g = self.R[kk]
            nn = max(1, int(math.ceil(np.linalg.norm(b - a) / g.wm - 1e-6))) if self.lod == 0 else 1
            for t in range(nn):
                p0, p1 = a + (b - a) * t / nn, a + (b - a) * (t + 1) / nn
                self.m.poly([p0 + dn, p1 + dn, p1, p0], [g.uv(0, 0), g.uv(min(g.wm, np.linalg.norm(p1 - p0)), 0), g.uv(min(g.wm, np.linalg.norm(p1 - p0)), min(g.hm, th)), g.uv(0, min(g.hm, th))], out)
        if under and self.lod < 2:
            Fu = Fr(pts[0] + dn, eu, -n, ev)
            self.lay(under, Fu, q, whole=True)
        if key == "tile" and not plain:
            self.covers(F, q, uo, eave)
        return F, W

    def ridge(self, key, a, b, r=0.13, h=0.10, ends=True):
        """What covers a ridge or a hip: tiles, lead or stone, a low three-sided run."""
        if self.lod == 2:
            return
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = unit(b - a)
        up = unit(UP - t * t[1])
        s = np.cross(t, up)
        ln = np.linalg.norm(b - a)
        g = self.R[key]
        n = max(1, int(round(ln / (1.6 if key == "ridge" else g.wm)))) if self.lod == 0 else 1
        prof = [(-r, -0.05), (-r * 0.45, h), (r * 0.45, h), (r, -0.05)]
        nr = [unit(up * math.cos(math.radians(c)) + s * math.sin(math.radians(c))) for c in (-55, -20, 20, 55)]
        for k in range(n):
            p, q = a + t * ln * k / n, a + t * ln * (k + 1) / n
            for i in range(3):
                c = [p + s * prof[i][0] + up * prof[i][1], q + s * prof[i][0] + up * prof[i][1], q + s * prof[i + 1][0] + up * prof[i + 1][1], p + s * prof[i + 1][0] + up * prof[i + 1][1]]
                v0, v1 = g.hm * i / 3, g.hm * (i + 1) / 3
                self.m.poly(c, [g.uv(0, v0), g.uv(g.wm, v0), g.uv(g.wm, v1), g.uv(0, v1)], nr[i] + nr[i + 1], [nr[i], nr[i], nr[i + 1], nr[i + 1]])
        if ends and self.lod == 0:
            for p, o in ((a, -t), (b, t)):
                self.m.poly([p + s * c[0] + up * c[1] for c in prof], [g.uv(0.02, 0.02), g.uv(0.08, 0.1), g.uv(0.14, 0.1), g.uv(0.2, 0.02)], o)

    def gabled(self, key, axis, l0, l1, c, half, y, pitch, over, verge=(0.1, 0.1), th=0.07, under="wood", rk=None, plain=False):
        """A pitched roof, its ridge along `axis` over the line c, on walls `half` either side topping out at y. verge: how
        far it runs past the walls' ends. Returns the ridge's height (the bed's top)."""
        t = math.tan(pitch)
        lift = th / math.cos(pitch)
        yr, ye = y + half * t + lift, y - over * t + lift
        e = half + over
        a, b = l0 - verge[0], l1 + verge[1]
        P = (lambda l, y_, s: V(l, y_, c + s)) if axis == "x" else (lambda l, y_, s: V(c + s, y_, l))
        ed = (1, 3)
        if axis == "x":
            q1, q2 = [P(a, ye, e), P(b, ye, e), P(b, yr, 0), P(a, yr, 0)], [P(b, ye, -e), P(a, ye, -e), P(a, yr, 0), P(b, yr, 0)]
        else:
            q1, q2 = [P(b, ye, e), P(a, ye, e), P(a, yr, 0), P(b, yr, 0)], [P(a, ye, -e), P(b, ye, -e), P(b, yr, 0), P(a, yr, 0)]
        self.slope(key, q1, th, under, ed)
        self.slope(key, q2, th, under, ed, plain=plain)
        if rk:
            self.ridge(rk, P(a, yr, 0), P(b, yr, 0))
        return yr

    def cone(self, key, prof, n, at, phase=0.0, a0=0.0, a1=2 * math.pi, smooth=True, foot=False, uo=0.0, fits=False):
        """A round (or many-sided) wall or roof: the profile [(r, y), ...] about the upright through `at`, from the bearing
        a0 to a1 (from +Z towards +X), each facet clad at true scale."""
        A = [phase + a0 + (a1 - a0) * j / n for j in range(n + 1)]
        up = 0.0
        for (r0, y0), (r1, y1) in zip(prof, prof[1:]):
            sl = math.hypot(r1 - r0, y1 - y0)
            nu, nv = (y1 - y0) / sl, (r0 - r1) / sl
            u = uo
            for j in range(n):
                P = lambda r, y, a: V(at[0] + r * math.sin(a), y, at[1] + r * math.cos(a))  # noqa: E731
                p = [P(r0, y0, A[j]), P(r0, y0, A[j + 1]), P(r1, y1, A[j + 1]), P(r1, y1, A[j])]
                if r0 < 1e-6:
                    p = [p[0], p[2], p[3]]
                w = max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[-2] - p[-1]) if r1 > 1e-6 else 0)
                am = (A[j] + A[j + 1]) / 2
                eu = V(math.cos(am), 0, -math.sin(am))
                nn = np.cross(p[1] - p[0], p[-1] - p[0])
                nn = unit(nn if np.dot(nn, V(math.sin(am) * nu, nv, math.cos(am) * nu)) > 0 else -nn)
                ev = np.cross(nn, eu)
                o = (p[0] + p[1]) / 2 if r0 > 1e-6 else p[0]
                F = Fr(o - eu * w / 2, eu, nn, ev)
                q = [(float(np.dot(x - F.o, eu)), float(np.dot(x - F.o, ev))) for x in p]
                if r1 < 1e-6:
                    q = q[:3]
                nf = (lambda x: unit(V((x[0] - at[0]) * nu / max(1e-6, math.hypot(x[0] - at[0], x[2] - at[1])), nv, (x[2] - at[1]) * nu / max(1e-6, math.hypot(x[0] - at[0], x[2] - at[1])))) if math.hypot(x[0] - at[0], x[2] - at[1]) > 1e-3 else nn) if smooth else None  # noqa: B023,E731
                if foot:  # its v is the height, so its foot takes the damp
                    F = Fr(V(F.o[0], 0, F.o[2]), eu, nn)
                    q = [(a_, b_ + y0) for a_, b_ in q]
                self.lay(key, F, q, u if foot else u, 0.0 if foot else up, nf=nf)
                u += w
            up += sl

    def cross(self, x, y, z, h=1.2, face="z", ball=True):
        """A wrought iron cross on a gilt ball."""
        if self.lod == 2:
            return
        m, g = self.m, self.R["iron"]
        t = 0.03 if self.lod == 0 else 0.045
        ax = V(1, 0, 0) if face == "z" else V(0, 0, 1)
        m.beam(g, V(x, y - 0.1, z), V(x, y + h, z), t, t, up=ax, caps=(False, True))
        m.beam(g, V(x, y + h * 0.66, z) - ax * h * 0.27, V(x, y + h * 0.66, z) + ax * h * 0.27, t * 1.3, t * 1.3)
        if ball and self.lod == 0:
            self.m.merge(_ball(self.R["gold"], V(x, y + 0.1, z), 0.11))

    def bell(self, x, y, z, r=0.3):
        """A bell under its yoke, its lip at y."""
        g = self.R["bell"]
        n = 10 if self.lod == 0 else 5
        pr = [(r, 0), (r * 0.80, r * 0.35), (r * 0.62, r * 0.9), (r * 0.50, r * 1.35), (r * 0.2, r * 1.6)]
        loft(self.m, g, [ring(a, y + b, n, 0, (x, z)) for a, b in (pr if self.lod == 0 else [pr[0], pr[2], pr[3]])], True, rep=1, fit=True)
        self.m.box(self.R["wood"], (x - r * 1.2, y + r * 1.5, z - 0.07), (x + r * 1.2, y + r * 1.5 + 0.16, z + 0.07))


def _ball(g, c, r):
    m = Mesh(3)
    loft(m, g, [ring(r * math.sin(a), c[1] - r * math.cos(a), 8, 0, (c[0], c[2])) for a in (0.25, 0.9, 1.57, 2.2, 2.9)], True, fit=True)
    return m


def _sides(b, key, pts, w0, w1, F, back=False):
    """A flat shape (its corners pts, anticlockwise) standing from w0 to w1 off a frame: its face and its edges."""
    m, g = b.m, b.R[key]
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    if key in ("tar", "wood", "wtrim") and max(vs) - min(vs) > max(us) - min(us):  # (the grain runs up an upright)
        b.lay(key, Fr(F.o, F.ev, F.n, -F.eu), [(p[1], -p[0]) for p in pts], vo=max(us), w=w1, uo=b.rng.uniform(0, 1), shift=False)
    else:
        b.lay(key, F, pts, w=w1)
    for p, q in zip(pts, pts[1:] + pts[:1]) if b.lod == 0 else ():
        m.quad(g, F.P(*p, w0), F.P(*q, w0), F.P(*q, w1), F.P(*p, w1), F.eu * (q[1] - p[1]) - F.ev * (q[0] - p[0]))
    if back:
        b.lay(key, Fr(F.P(0, 0, 0), -F.eu, -F.n, F.ev), [(-p[0], p[1]) for p in pts], w=-w0)


def facet(b, key, pts, uo=0.0):
    """A flat piece of a roof: its courses level."""
    pts = [np.asarray(p, float) for p in pts]
    n = unit(np.cross(pts[1] - pts[0], pts[2] - pts[0]))
    n = n if n[1] > 0 else -n
    eu = unit(np.cross(UP, n))
    ev = np.cross(n, eu)
    o = min(pts, key=lambda p: p[1])
    F = Fr(o, eu, n, ev)
    b.lay(key, F, [(float(np.dot(p - o, eu)), float(np.dot(p - o, ev))) for p in pts], uo)


# --- things churches have
def lombard(b, key, F, u0, u1, top, n, out=0.10, h=0.52, slim=0.09, plain=False):
    """A Lombard band: n little arches on corbels under a cornice, between u0 and u1, its top at `top`."""
    if b.lod == 2:
        return
    m, g = b.m, b.R[key]
    if b.lod == 1 or plain:
        b.lay(key, F, [(u0, top - h * 0.45), (u1, top - h * 0.45), (u1, top), (u0, top)], w=out)
        m.quad(b.R["dark"], F.P(u0, top - h * 0.6, 0), F.P(u1, top - h * 0.6, 0), F.P(u1, top - h * 0.45, out), F.P(u0, top - h * 0.45, out), F.n - UP)
        return
    p = (u1 - u0) / n
    r = (p - slim) / 2
    ys = top - h + 0.14
    b_ = b.rng.uniform(0, g.wm - 1)
    for i in range(n):
        c = u0 + p * (i + 0.5)
        arc = arch_pts(c - r, c + r, ys + min(r, top - ys - 0.05), min(r, top - ys - 0.05), 4)
        b.lay(key, F, [(c + r, ys), (c + p / 2, ys), (c + p / 2, top), (c + r, top)], b_, w=out)
        b.lay(key, F, [(c - p / 2, ys), (c - r, ys), (c - r, top), (c - p / 2, top)], b_, w=out)
        for a, q in zip(arc, arc[1:]):
            b.lay(key, F, [a, q, (q[0], top), (a[0], top)], b_, w=out)
            m.quad(g, F.P(*a, 0), F.P(*q, 0), F.P(*q, out), F.P(*a, out), F.eu * (c - (a[0] + q[0]) / 2) + UP * (ys - (a[1] + q[1]) / 2 - 1e-3))
        for x in (c - p / 2,) + ((c + p / 2,) if i == n - 1 else ()):  # the corbels
            q = [F.P(x - slim / 2, ys - 0.13, 0.01), F.P(x + slim / 2, ys - 0.13, 0.01), F.P(x + slim / 2, ys, out + 0.015), F.P(x - slim / 2, ys, out + 0.015)]
            m.quad(g, *q, F.n - UP)


def lesene(b, key, F, u0, u1, y0, y1, out=0.10):
    """A flat pilaster."""
    if b.lod == 2:
        return
    b.lay(key, F, [(u0, y0), (u1, y0), (u1, y1), (u0, y1)], w=out)
    g = b.R[key]
    n = max(1, int(math.ceil((y1 - y0) / g.hm))) if b.lod == 0 else 0
    for i in range(n):
        ya, yb = y0 + (y1 - y0) * i / n, y0 + (y1 - y0) * (i + 1) / n
        b.m.quad(g, F.P(u0, ya, 0), F.P(u0, ya, out), F.P(u0, yb, out), F.P(u0, yb, 0), -F.eu)
        b.m.quad(g, F.P(u1, ya, out), F.P(u1, ya, 0), F.P(u1, yb, 0), F.P(u1, yb, out), F.eu)
    b.m.quad(g, F.P(u0, y1, out), F.P(u1, y1, out), F.P(u1, y1 + 0.05, 0), F.P(u0, y1 + 0.05, 0), UP + F.n)


def round_wall(b, key, at, r, y1, n, a0, a1, opens=None, y0=-FOOT, uo=0.0):
    """A round wall in n flats (shaded round), their openings by number, the bearing going from a0 to a1. Returns the flats' frames."""
    out = []
    for j in range(n):
        p, q = a0 + (a1 - a0) * j / n, a0 + (a1 - a0) * (j + 1) / n
        A, C = V(at[0] + r * math.sin(p), 0, at[1] + r * math.cos(p)), V(at[0] + r * math.sin(q), 0, at[1] + r * math.cos(q))
        eu = unit(C - A)
        F = Fr(A, eu, np.cross(eu, UP))
        w = float(np.linalg.norm(C - A))
        if b.lod < 2:
            b.nf = lambda x: unit(V(x[0] - at[0], 0, x[2] - at[1]))
        b.wall(key, F, [(0, y0), (w, y0), (w, y1), (0, y1)], (opens or {}).get(j, ()), uo=uo + w * j)
        b.nf = None
        out.append((F, w))
    return out


def fan(b, key, at, r, y0, y1, n, a0, a1, over=0.25, th=0.07, under="wood", r1=0.0, plain=False):
    """A round roof in n flats over a round wall: from the eave (r + over) up to y1 at r1 from the middle."""
    k = (y1 - y0) / (r - r1)
    e, ye = r + over, y0 - over * k
    P = lambda rr, y, a: V(at[0] + rr * math.sin(a), y, at[1] + rr * math.cos(a))  # noqa: E731
    for j in range(n):
        p, q = a0 + (a1 - a0) * j / n, a0 + (a1 - a0) * (j + 1) / n
        pts = [P(e, ye + th, p), P(e, ye + th, q)] + ([P(r1, y1 + th, q), P(r1, y1 + th, p)] if r1 > 1e-6 else [V(at[0], y1 + th, at[1])])
        b.slope(key, pts, th, under, plain=plain)


def pyramid(b, key, x0, x1, z0, z1, y, apex, over=0.25, th=0.07, under="wood", hip=None, plain=False):
    """A four-sided roof to a point."""
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    k = (apex - y) / ((x1 - x0) / 2)
    ye = y - over * k + th
    c = [V(x0 - over, ye, z1 + over), V(x1 + over, ye, z1 + over), V(x1 + over, ye, z0 - over), V(x0 - over, ye, z0 - over)]
    A = V(cx, apex + th, cz)
    for i in range(4):
        b.slope(key, [c[i], c[(i + 1) % 4], A], th, under, plain=plain)
        if hip:
            b.ridge(hip, c[i] + (A - c[i]) * 0.01, A, r=0.11, h=0.09)


def belfry(b, key, x0, x1, z0, z1, y0, y1, ops, t=0.45, bell=0.42, inner=None):
    """A bell chamber one can see through: walls with the same openings `ops` (their depth t, nothing behind) on all four
    sides, inside and out, a floor and a bell. Further off the openings are merely dark."""
    if b.lod:
        ops = [o[:5] + ("dark", 0.3) + o[7:] for o in ops]
        for s in "SENW":
            F, W = side(x0, x1, z0, z1, s)
            b.wall(key, F, [(0, y0), (W, y0), (W, y1), (0, y1)], ops)
        return
    ops = [o[:5] + (None, t) + o[7:] for o in ops]
    for s in "SENW":
        F, W = side(x0, x1, z0, z1, s)
        b.wall(key, F, [(0, y0), (W, y0), (W, y1), (0, y1)], ops)
        fi = Fr(F.P(W - t, 0, -t), -F.eu, -F.n)
        io = [(o[0], W - t - o[3], o[2], W - t - o[1], o[4], None, 0.0, None, None, 0, None, 0, False) for o in ops]
        op = b.opening
        b.opening = lambda *a: None
        b.wall(inner or key, fi, [(0, y0), (W - 2 * t, y0), (W - 2 * t, y1), (0, y1)], io)
        b.opening = op
    b.lay("wood", Fr((x0 + t, y0 + 0.02, z1 - t), (1, 0, 0), UP, (0, 0, -1)), [(0, 0), (x1 - x0 - 2 * t, 0), (x1 - x0 - 2 * t, z1 - z0 - 2 * t), (0, z1 - z0 - 2 * t)])
    if bell:
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        v0 = min(o[2] for o in ops)
        b.bell(cx, v0 + 0.25, cz, bell)
        b.m.box(b.R["wood"], (x0 + t - 0.1, v0 + 0.25 + bell * 1.5 + 0.12, cz - 0.09), (x1 - t + 0.1, v0 + 0.25 + bell * 1.5 + 0.30, cz + 0.09))


def steps(b, key, xc, z, w, n=2, rise=0.15, tread=0.32):
    """A few stone steps up to a door in a wall facing +Z at z; the ground level is at the bottom one's foot."""
    if b.lod == 2:
        return
    for i in range(n if b.lod == 0 else 1):
        d = tread * (n - i)
        b.box(key, (xc - w / 2 - 0.1 * (n - i), -FOOT if i == 0 else rise * i, z - 0.005), (xc + w / 2 + 0.1 * (n - i), rise * (i + 1), z + d), "-y-z")


def box_foot(b, key, x0, x1, z0, z1, y, out=0.07, skip="", gaps=None, dress=None):
    """A plinth standing `out` proud of a box's walls up to y, but for the gaps {side: [(u0, u1)]} its doors want."""
    if b.lod == 2:
        return
    m, d = b.m, b.R[dress or key + "_d"]
    for s in "SENW":
        if s in skip:
            continue
        F, W = side(x0, x1, z0, z1, s)
        u, runs = -out, []
        for a, c in (gaps or {}).get(s, ()):
            runs.append((u, a))
            u = c
        runs.append((u, W + out))
        for a, c in runs:
            b.lay(key, F, [(a, -FOOT), (c, -FOOT), (c, y), (a, y)], w=out)
            if b.lod:
                continue
            m.quad(d, F.P(a, y, out), F.P(c, y, out), F.P(c, y + out, 0), F.P(a, y + out, 0), UP + F.n)
            for e, sg in ((a, -1), (c, 1)):
                if abs(e + out) > 1e-6 and abs(e - W - out) > 1e-6:
                    m.quad(b.R[key], F.P(e, -FOOT, 0), F.P(e, -FOOT, out), F.P(e, y, out), F.P(e, y, 0), F.eu * sg)


def skirt(b, key, o, y0, i, y1, th=0.07, under="tar", hip="tar"):
    """A lean-to roof all round: from the eave (x half, z half) o at y0 up to i at y1."""
    c = lambda h, y, k: V((-1, 1, 1, -1)[k] * h[0], y, (1, 1, -1, -1)[k] * h[1])  # noqa: E731
    for k in range(4):
        n = (k + 1) % 4
        b.slope(key, [c(o, y0, k), c(o, y0, n), c(i, y1, n), c(i, y1, k)], th, under)
        if hip:
            b.ridge(hip, c(o, y0, k), c(i, y1, k), r=0.09, h=0.06)


def cote(b, key, F, uc, w, y0, y1, t, op, roof="gable", dress=None, ring_=None):
    """A bellcote: a slab of wall w wide and t thick on the frame F (its face), one arched opening through it, a bell in it."""
    a, c = uc - w / 2, uc + w / 2
    top = [(c, y1), (uc, y1 + w * 0.32), (a, y1)] if roof == "gable" else [(c, y1), (a, y1)]
    poly = [(a, y0), (c, y0)] + top
    k = "dark" if b.lod else None
    kind, ow, ov, oh = op
    o = op_(kind, uc, ov, ow, oh, k, 0.2 if b.lod else t, None, ring_, 0.12, None, 0.02, False)
    s, b.small = b.small, 0.0
    b.wall(key, F, poly, [o])
    back = Fr(F.P(0, 0, -t), -F.eu, -F.n)
    io = (o[0], -o[3], o[2], -o[1], o[4], k, 0.2 if b.lod else 0.0, None, None, 0, None, 0, False)
    f = b.opening
    if not b.lod:
        b.opening = lambda *x: None
    b.wall(key, back, [(-p[0], p[1]) for p in poly[::-1]], [io])
    b.opening = f
    b.small = s
    for u, sg in ((a, -1), (c, 1)):
        b.lay(key, Fr(F.P(u, 0, 0) - (F.n * t if sg < 0 else 0), F.n * -sg, F.eu * sg), [(0, y0), (t, y0), (t, y1), (0, y1)])
    if b.lod == 0:
        p = F.P(uc, ov + 0.22, -t / 2)
        r = ow * 0.36
        g = b.R["bell"]
        loft(b.m, g, [ring(q, p[1] + v, 9, 0, (p[0], p[2])) for q, v in ((r, 0), (r * 0.8, r * 0.35), (r * 0.62, r * 0.9), (r * 0.5, r * 1.35), (r * 0.15, r * 1.6))], True, fit=True)
        b.m.beam(b.R["iron"], F.P(uc - ow / 2, ov + 0.22 + r * 1.65, -t / 2), F.P(uc + ow / 2, ov + 0.22 + r * 1.65, -t / 2), 0.05, 0.07, caps=(False, False))


def coping(b, key, axis, l, c, half, y, yr, w=0.3, h=0.12, kneel=True):
    """A gable's stone coping: two raking lengths over the edge of the roof, at l along the axis."""
    if b.lod == 2:
        return
    P = (lambda s, y_: V(l + sg * 0.004, y_, c + s)) if axis == "x" else (lambda s, y_: V(c + s, y_, l + sg * 0.004))
    for sg in (-1, 1):
        a, e = P(sg * half, y), P(0, yr)
        b.m.beam(b.R[key], a, e + (e - a) * 0.0, w, h, up=UP, caps=(True, True))


def battlement(b, key, x0, x1, z0, z1, y, hp=0.45, hm=0.55, t=0.38, mw=0.62, gap=0.5, dress=None, skip="", inside=True, lost=0.0):
    """A battlemented parapet round the top of a box (its roof level y): a low wall and its merlons, coped."""
    dress = dress or key + "_d"
    hm_ = hm
    inside = inside and b.lod < 2
    for s in "SENW":
        if s in skip:
            continue
        F, W = side(x0, x1, z0, z1, s)
        a, c = (0.0, W) if s in "SN" else (t, W - t)
        L = c - a

        def blk(u0, u1, y0, y1, ends, cap_):
            b.lay(key, F, [(u0, y0), (u1, y0), (u1, y1), (u0, y1)], uo=1.3)
            if inside:
                b.lay(key, Fr(F.P(0, 0, -t), -F.eu, -F.n), [(-u1, y0), (-u0, y0), (-u0, y1), (-u1, y1)], uo=2.0)
            g = b.R[key]
            for u, sg in ends:
                b.m.quad(g, F.P(u, y0, 0), F.P(u, y0, -t), F.P(u, y1, -t), F.P(u, y1, 0), F.eu * sg)  # noqa: B023
            if cap_ == 1 and b.lod == 0:
                b.m.quad(b.R[dress], F.P(u0, y1, 0), F.P(u1, y1, 0), F.P(u1, y1, -t), F.P(u0, y1, -t), UP)  # noqa: B023
        n = max(1, int(round((W + gap) / (mw + gap))))
        k = W / (n * mw + (n - 1) * gap)
        if b.lod == 2:
            n, k = 2, 1.0
            mw_, gp = W * 0.36, W * 0.28
        else:
            mw_, gp = mw * k, gap * k
        ends = [(0.0, -1), (W, 1)] if s in "SN" else []
        blk(a, c, y, y + hp, ends if b.lod < 2 else [], 1)
        for i in range(n):
            hm = hm_ * (b.rng.uniform(0.25, 0.5) if b.lod == 0 and b.rng.random() < lost else 1.0)  # (some have lost their heads)
            u0, u1 = max(i * (mw_ + gp), a), min(i * (mw_ + gp) + mw_, c)
            e = [(u0, -1)] if u0 > a + 1e-6 or s in "SN" else []
            e += [(u1, 1)] if u1 < c - 1e-6 or s in "SN" else []
            blk(u0, u1, y + hp, y + hp + hm, e if b.lod < 2 else [], 0)
            if b.lod == 0:
                q = 0.035
                for (w0, w1, v0, v1, out_) in ((q, q, y + hp + hm, y + hp + hm + 0.07, F.n), (-t - q, -t - q, y + hp + hm, y + hp + hm + 0.07, -F.n)):
                    b.m.quad(b.R[dress], F.P(u0 - q, v0, w0), F.P(u1 + q, v0, w0), F.P(u1 + q, v1, w1), F.P(u0 - q, v1, w1), out_)
                for u, sg in ((u0 - q, -1), (u1 + q, 1)):
                    b.m.quad(b.R[dress], F.P(u, y + hp + hm, q), F.P(u, y + hp + hm, -t - q), F.P(u, y + hp + hm + 0.07, -t - q), F.P(u, y + hp + hm + 0.07, q), F.eu * sg)
                top = y + hp + hm + 0.07
                b.m.quad(b.R[dress], F.P(u0 - q, top, q), F.P(u1 + q, top, q), F.P(u1 + q, top + 0.05, -t / 2), F.P(u0 - q, top + 0.05, -t / 2), UP + F.n * 0.2)
                b.m.quad(b.R[dress], F.P(u0 - q, top + 0.05, -t / 2), F.P(u1 + q, top + 0.05, -t / 2), F.P(u1 + q, top, -t - q), F.P(u0 - q, top, -t - q), UP - F.n * 0.2)
    i = 0.0
    b.lay(dress, Fr((x0, y + 0.02, z1), (1, 0, 0), UP, (0, 0, -1)), [(i, i), (x1 - x0 - i, i), (x1 - x0 - i, z1 - z0 - i), (i, z1 - z0 - i)], whole=True)


def putlogs(b, F, u0, u1, v0, v1, du=1.45, dv=1.5):
    """The square holes the masons' scaffold left, in rows."""
    if b.lod:
        return
    g = b.R["dark"]
    n = max(1, int(round((u1 - u0) / du)))
    for i in range(int((v1 - v0) / dv) + 1):
        for k in range(n + 1):
            if b.rng.random() < 0.25:
                continue
            u, v = u0 + (u1 - u0) * k / n + b.rng.uniform(-0.06, 0.06), v0 + i * dv + b.rng.uniform(-0.04, 0.04)
            b.m.quad(g, F.P(u - 0.055, v - 0.065, 0.008), F.P(u + 0.055, v - 0.065, 0.008), F.P(u + 0.055, v + 0.065, 0.008), F.P(u - 0.055, v + 0.065, 0.008), F.n)


def dragon(b, x, y, z, sx, s=1.0):
    """A carved dragon's head springing from the end of a ridge, its neck arched up and out towards sx."""
    if b.lod == 2:
        return
    path = [(-0.25, -0.10, 0.20), (0.10, 0.02, 0.21), (0.42, 0.24, 0.19), (0.62, 0.60, 0.16), (0.70, 1.00, 0.14), (0.84, 1.28, 0.16), (1.05, 1.36, 0.15), (1.34, 1.24, 0.05)]
    if b.lod == 1:
        path = [path[i] for i in (0, 2, 4, 5, 7)]
    c = [V(x + sx * p[0] * s, y + p[1] * s, z) for p in path]
    secs = []
    for i, p in enumerate(path):
        t = unit(c[min(i + 1, len(c) - 1)] - c[max(i - 1, 0)])
        nn = np.cross(V(0, 0, 1), t)
        h, w = p[2] * s / 2, (0.055 if i < len(path) - 1 else 0.03) * s
        secs.append([c[i] + nn * h + V(0, 0, w), c[i] + nn * h - V(0, 0, w), c[i] - nn * h - V(0, 0, w), c[i] - nn * h + V(0, 0, w)])
    loft(b.m, b.R["tar"], secs, True, crease="all", rep=1, swap=True)
    cap(b.m, b.R["tar"], secs[-1], c[-1] - c[-2])
    if b.lod == 0:  # its lower jaw, its ear, the crest down its neck
        g = b.R["tar"]
        P = lambda u, v, w=0.0: V(x + sx * u * s, y + v * s, z + w * s)  # noqa: E731
        for tri in (((0.92, 1.24), (1.02, 1.18), (1.22, 1.06)), ((0.80, 1.34), (0.92, 1.42), (0.74, 1.60)), ((0.58, 0.75), (0.62, 0.95), (0.44, 0.98)), ((0.44, 0.42), (0.52, 0.62), (0.32, 0.62)), ((0.66, 1.05), (0.72, 1.22), (0.52, 1.28))):
            for w, o in ((0.025, 1), (-0.025, -1)):
                b.m.poly([P(*p, w) for p in tri], [g.uv(0.1, 0.05), g.uv(0.3, 0.05), g.uv(0.2, 0.2)], V(0, 0, o))


# ----------------------------------------------------------------------------------------------
# the churches
# ----------------------------------------------------------------------------------------------
def church_1(R, lod):
    """A Romanesque parish church, Tuscan or Provencal: honey limestone, pantiles, a square campanile, a round apse."""
    b = B(R, lod, 7100)
    pit = math.radians(27)
    win = lambda u, y=2.55, h=1.7: op_("round", u, y, 0.62, h, "glass", 0.34, None, "lime_q", 0.17, "lime_d")  # noqa: E731
    por = op_("round", 5.1, 0.32, 1.6, 2.75, "door", 0.42, None, "lime_q", 0.32)
    yw = 5.3
    ridge_y = yw + 3.3 * math.tan(pit)
    b.shell("lime", -6, 6, -3.3, 3.3, yw, {"S": [win(2.0), por, win(8.0), win(10.6)], "N": [win(1.4), win(4.0), win(6.7), win(9.4)],
                                          "E": [op_("disc", 3.3, 5.75, 0.6, 0.6, "glass", 0.25, None, "lime_q", 0.13)]}, (("E", "W"), ridge_y), quoin="lime_q", qskip=((-1, -1),))
    steps(b, "lime_d", -0.9, 3.3, 2.1)
    box_foot(b, "lime", -6, 6, -3.3, 3.3, 0.34, gaps={"S": [(3.98, 6.22)]})
    for s in "SN":
        F, W = side(-6, 6, -3.3, 3.3, s)
        if s == "S":
            lombard(b, "lime", F, 0.3, W - 0.3, yw - 0.05, 18)
        elif lod == 0:
            lombard(b, "lime", F, 2.5, W - 0.3, yw - 0.05, 13, plain=True)
    b.gabled("tile", "x", -6, 6, 0, 3.3, yw, pit, 0.33, (-0.02, 0.16), rk="ridge", under="wood")
    # the apse
    n = {0: 10, 1: 6, 2: 3}[lod]
    slit = op_("round", 2.4 * math.pi / n / 2, 1.75, 0.34, 1.25, "glass", 0.3, None, None if lod else "lime_q", 0.12)
    slit = slit[:8] + ("lime_q", 0.10) + slit[10:]
    fr = round_wall(b, "lime", (6, 0), 2.4, 4.0, n, 0, math.pi, {0: {2: [slit], 5: [slit], 7: [slit]}, 1: {1: [slit], 3: [slit]}, 2: {1: [slit]}}[lod])
    for j, (F, w) in enumerate(fr):
        if lod == 0:
            lombard(b, "lime", F, -0.0145, w + 0.0145, 3.98, 2, 0.09, 0.46)
            if j % 2 == 1 and 0 < j < n - 1:
                lesene(b, "lime", F, w - 0.13, w + 0.0143, -FOOT, 3.56, 0.09)
                lesene(b, "lime", fr[j + 1][0], -0.0143, 0.13, -FOOT, 3.56, 0.09)
        else:
            lombard(b, "lime", F, -0.0145, w + 0.0145, 3.98, 2, 0.09, 0.46)
    fan(b, "tile", (6, 0), 2.4, 4.0, 5.15, n, 0, math.pi, 0.24)
    # the campanile
    x0, x1, z = -9.4, -5.6, 1.9
    b.shell("lime", x0, x1, -z, z, 7.55, {"S": [op_("round", 1.9, 0.02, 1.15, 2.35, "door2", 0.4, None, "lime_q", 0.26), op_("rect", 1.9, 4.6, 0.2, 0.85, "dark", 0.3)],
                                         "W": [op_("rect", 1.9, 4.6, 0.2, 0.85, "dark", 0.3), op_("round", 1.9, 1.9, 0.4, 1.3, "glass", 0.35, None, "lime_q", 0.14)],
                                         "N": [op_("rect", 1.9, 4.6, 0.2, 0.85, "dark", 0.3)]}, quoin="lime_q", qh=10.8)
    bi = [op_("round", 1.9 + s * 0.52, 8.15, 0.82, 1.78, None, 0.45, None, "lime_q", 0.105, None, 0.02, False) for s in (-1, 1)]
    belfry(b, "lime", x0, x1, -z, z, 7.55, 10.8, bi, bell=0.42)
    for s in "SW":
        F, W = side(x0, x1, -z, z, s)
        putlogs(b, F, 0.75, W - 0.75, 3.3, 7.0, 1.2, 1.35)
    for y in (4.05, 7.6):
        b.string("lime_d", x0, x1, -z, z, y, 0.15, 0.08)
    if lod == 0:  # a colonnette in front of each pier
        for s in "SENW":
            F, W = side(x0, x1, -z, z, s)
            c = F.P(1.9, 0, -0.10)
            loft(b.m, R["lime_d"], [ring(r, y, 8, 0, (c[0], c[2])) for r, y in ((0.13, 8.15), (0.13, 8.25), (0.085, 8.32), (0.075, 9.3), (0.13, 9.46), (0.13, 9.55))], True, fit=True)
        for s in "SENW":
            F, W = side(x0, x1, -z, z, s)
            lombard(b, "lime", F, 0.2, W - 0.2, 7.58, 7, plain=s in "NW")
    b.string("lime_d", x0, x1, -z, z, 10.64, 0.16, 0.12)
    pyramid(b, "tile", x0, x1, -z, z, 10.8, 12.75, 0.32, hip="ridge")
    b.cross(-7.5, 12.8, 0, 1.4)
    return b.m


def church_0(R, lod):
    """A village church of Savoie or Tyrol: old lime render over rubble, stone quoins, slate, a tall broached spire."""
    b = B(R, lod, 7000)
    b.small, b.n = 3.0, 8
    pit = math.radians(51.5)
    yw, x0, x1, tz = 5.3, -9.4, -5.6, 1.9
    win = lambda u: op_("round", u, 1.75, 0.95, 2.4, "glass", 0.3, None, "alp_q", 0.18, "alp_d")  # noqa: E731
    b.shell("coat", -6, 6, -3.3, 3.3, yw, {"S": [win(u) for u in (1.6, 4.4, 7.4, 10.4)], "N": [win(u) for u in (1.6, 4.6, 7.4)],
                                          "E": [op_("disc", 3.3, 7.35, 0.8, 0.8, "glass", 0.25, None, "alp_q", 0.15)]}, (("E", "W"), yw + 3.3 * math.tan(pit)), quoin="alp_q", qskip=((-1, -1),))
    box_foot(b, "alp", -6, 6, -3.3, 3.3, 0.5)
    b.string("alp_d", -6, 6, -3.3, 3.3, yw - 0.2, 0.18, 0.12, skip="EW")
    b.gabled("slate", "x", -6, 6, 0, 3.3, yw, pit, 0.35, (-0.02, 0.22), rk="lead", under="wood")
    # the apse, five-sided
    n = 5 if lod < 2 else 3
    a = [math.pi * j / n for j in range(n + 1)]
    lw = op_("round", 2.5 * 2 * math.sin(math.pi / n / 2) / 2, 1.75, 0.7, 1.7, "glass", 0.3, None, "alp_q", 0.15, "alp_d")
    for j in range(n):
        A, C = V(6 + 2.5 * math.sin(a[j]), 0, 2.5 * math.cos(a[j])), V(6 + 2.5 * math.sin(a[j + 1]), 0, 2.5 * math.cos(a[j + 1]))
        F = Fr(A, C - A, np.cross(C - A, UP))
        w = float(np.linalg.norm(C - A))
        b.wall("coat", F, [(0, -FOOT), (w, -FOOT), (w, 4.0), (0, 4.0)], [lw] if j in ((1, 3) if n == 5 else (1,)) else [])
        if lod == 0:
            b.lay("alp", F, [(-0.02, -FOOT), (w + 0.02, -FOOT), (w + 0.02, 0.5), (-0.02, 0.5)], w=0.07)
            b.m.quad(R["alp_d"], F.P(-0.02, 0.5, 0.07), F.P(w + 0.02, 0.5, 0.07), F.P(w, 0.57, 0), F.P(0, 0.57, 0), UP + F.n)
    fan(b, "slate", (6, 0), 2.5, 4.0, 6.7, n, 0, math.pi, 0.18)
    # the tower
    slit = op_("rect", 1.9, 4.6, 0.24, 0.9, "dark", 0.3, None, "alp_q", 0.14)
    b.shell("coat", x0, x1, -tz, tz, 8.82, {"S": [op_("round", 1.9, 0.02, 1.35, 2.75, "door", 0.4, None, "alp_q", 0.3), slit],
                                            "W": [slit, op_("round", 1.9, 1.9, 0.6, 1.5, "glass", 0.3, None, "alp_q", 0.16)], "N": [slit]}, quoin="alp_q", qh=12.2)
    box_foot(b, "alp", x0, x1, -tz, tz, 0.5, skip="E", gaps={"S": [(0.9, 2.9)]})
    lv = [op_("round", 1.9 + s * 0.68, 9.35, 0.86, 1.95, "louvre", 0.22, None, "alp_q", 0.15, "alp_d") for s in (-1, 1)]
    b.shell("coat", x0, x1, -tz, tz, 12.2, {s: lv for s in "SENW"}, y0=8.82)
    b.string("alp_d", x0, x1, -tz, tz, 8.75, 0.18, 0.10)
    b.string("alp_d", x0, x1, -tz, tz, 12.06, 0.2, 0.2)
    for s in "SW":  # the clock
        F, W = side(x0, x1, -tz, tz, s)
        c, r, g = 1.9, 0.72, R["clock"]
        k = 16 if lod == 0 else 8
        q = [(c + r * math.cos(6.2832 * (i + 0.5) / k), 7.55 + r * math.sin(6.2832 * (i + 0.5) / k)) for i in range(k if lod < 2 else 4)]
        if lod == 2:
            q = [(c - 0.6, 6.95), (c + 0.6, 6.95), (c + 0.6, 8.15), (c - 0.6, 8.15)]
        b.m.poly([F.P(*p, 0.06) for p in q], [g.uv(g.wm / 2 + (p[0] - c) / r * g.wm / 2, g.hm / 2 + (p[1] - 7.55) / r * g.hm / 2) for p in q], F.n)
        if lod == 0:
            for p, t in zip(q, q[1:] + q[:1]):
                b.m.quad(R["iron"], F.P(*p, 0), F.P(*t, 0), F.P(*t, 0.06), F.P(*p, 0.06), F.eu * (p[0] - c) + UP * (p[1] - 7.55))
    # the spire: square at the eave, an eight-sided needle above, the corners broached
    cx = (x0 + x1) / 2
    h, ye, a1, y1 = 2.16, 12.18, 1.46, 13.75
    t8 = math.tan(math.pi / 8)
    for k in range(4):
        rot = lambda p, k=k: V(cx + (p[0] if k == 0 else p[2] if k == 1 else -p[0] if k == 2 else -p[2]), p[1], p[2] if k == 0 else -p[0] if k == 1 else -p[2] if k == 2 else p[0])  # noqa: E731
        facet(b, "slate", [rot(p) for p in (V(-h, ye, h), V(h, ye, h), V(a1 * t8, y1, a1), V(-a1 * t8, y1, a1))], 0.7 * k)
        facet(b, "slate", [rot(p) for p in (V(h, ye, h), V(a1, y1, a1 * t8), V(a1 * t8, y1, a1))], 0.4 * k)
        if lod < 2:
            b.m.quad(R["lead"], rot(V(-h, ye - 0.09, h)), rot(V(h, ye - 0.09, h)), rot(V(h, ye, h)), rot(V(-h, ye, h)), rot(V(0, 0, 1)) - V(cx, 0, 0))
            b.m.quad(R["wood"], rot(V(-h, ye - 0.09, h)), rot(V(h, ye - 0.09, h)), rot(V(1.8, ye - 0.06, 1.8)), rot(V(-1.8, ye - 0.06, 1.8)), -UP)
    rr = a1 / math.cos(math.pi / 8)
    prof = [(rr, y1), (rr * 0.50, 17.6), (0.05, 21.4)] if lod < 2 else [(rr, y1), (0.0, 21.4)]
    b.cone("slate", prof, 8, (cx, 0), phase=math.pi / 8, smooth=False)
    if lod == 0:
        loft(b.m, R["lead"], [ring(r, y, 8, 0, (cx, 0)) for r, y in ((0.17, 20.75), (0.11, 21.1), (0.05, 21.5))], True, fit=True)
    b.cross(cx, 21.35, 0, 1.25)
    return b.m


def chapel(R, lod):
    """A small Alpine chapel: limewash on rubble, slate, a bellcote on the gable over the door."""
    b = B(R, lod, 7200)
    b.n = 10
    t = 1.035
    b.shell("white", -2.1, 2.1, -3, 3, 3.15, {"S": [op_("round", 2.1, 0.30, 1.05, 2.15, "door2", 0.3, None, "alp_q", 0.17), op_("disc", 2.1, 3.12, 0.72, 0.72, "glass", 0.25, None, "alp_q", 0.12)],
                                              "E": [op_("round", u, 1.35, 0.52, 1.25, "glass", 0.3, None, None, 0, "alp_d") for u in (1.75, 4.25)],
                                              "W": [op_("round", u, 1.35, 0.52, 1.25, "glass", 0.3, None, None, 0, "alp_d") for u in (1.75, 4.25)]}, (("S", "N"), 3.15 + 2.1 * t))
    box_foot(b, "alp", -2.1, 2.1, -3, 3, 0.32, 0.06, gaps={"S": [(1.3, 2.9)]})
    steps(b, "alp_d", 0, 3.0, 1.5, 2, 0.145, 0.28)
    b.gabled("slate", "z", -3, 3, 0, 2.1, 3.15, math.atan(t), 0.32, (0.28, 0.24), th=0.08, rk="lead")
    if lod == 0:  # rafters' feet along the eaves, purlins at the gable
        for sx in (-1, 1):
            for i in range(11):
                z = -2.9 + 5.8 * i / 10
                p = V(sx * 2.05, 3.15 + 0.05 * t - 0.03, z)
                b.m.beam(R["wood"], p, p + V(sx * 0.33, -0.33 * t, 0), 0.08, 0.09, caps=(False, True))
        for sx, y in ((-1.95, 3.15 + 0.15 * t - 0.13), (1.95, 3.15 + 0.15 * t - 0.13), (-1.05, 3.15 + 1.05 * t - 0.13), (1.05, 3.15 + 1.05 * t - 0.13)):
            b.m.beam(R["wood"], V(sx, y, 2.9), V(sx, y, 3.2), 0.13, 0.15)
    F, _ = side(-2.1, 2.1, -3.0, 3.06, "S")
    cote(b, "white", F, 2.1, 1.3, 4.45, 6.55, 0.5, ("round", 0.62, 5.52, 0.98))
    if lod < 2:
        b.box("alp_d", (-0.74, 4.42, 2.5), (0.74, 4.54, 3.13), "")
        b.box("alp_d", (-0.70, 5.32, 2.52), (0.70, 5.42, 3.10), "")
    b.gabled("slate", "z", 2.56, 3.06, 0, 0.65, 6.55, math.atan(0.64), 0.17, (0.1, 0.1), th=0.05, rk="lead" if lod == 0 else None)
    b.cross(0, 7.05, 2.81, 1.1, ball=False)
    return b.m


def chapel_1(R, lod):
    """A Tuscan country chapel as in the Val d'Orcia: a travertine front with pilasters and a pediment, rubble behind, pantiles."""
    b = B(R, lod, 7300)
    b.n = 10
    t = math.tan(math.radians(25))
    yw = 3.45
    b.shell("warm", -2.05, 2.05, -3, 2.75, yw, {"E": [op_("round", u, 1.75, 0.5, 1.15, "glass", 0.3, None, "trav_q", 0.13, "trav_d") for u in (1.6, 4.0)],
                                               "W": [op_("round", u, 1.75, 0.5, 1.15, "glass", 0.3, None, "trav_q", 0.13, "trav_d") for u in (1.6, 4.0)]}, (("N",), yw + 2.05 * t), skip="S", quoin="trav_q", qskip=((1, 1), (-1, 1)))
    b.gabled("tile", "z", -3, 2.78, 0, 2.05, yw, math.atan(t), 0.26, (0.14, 0.0), rk="ridge")
    # the front: a slab a little wider and higher than what is behind it
    F, W = side(-2.25, 2.25, 2.7, 3.12, "S")
    ap = yw + 0.35 + 2.25 * 0.52
    poly = [(0, -FOOT), (W, -FOOT), (W, yw + 0.35), (W / 2, ap), (0, yw + 0.35)]
    b.wall("trav", F, poly, [op_("rect", 2.25, 0.18, 1.1, 2.15, "door", 0.32, None, "trav_q", 0.2), op_("disc", 2.25, 2.78, 0.66, 0.66, "glass", 0.28, None, "trav_q", 0.13)], 0.0)
    for s in "EW":
        G, w = side(-2.25, 2.25, 2.7, 3.12, s)
        b.lay("trav", G, [(0, -FOOT), (w, -FOOT), (w, yw + 0.35), (0, yw + 0.35)])
    G, w = side(-2.25, 2.25, 2.7, 3.12, "N")
    b.lay("trav", G, [(0, yw - 0.4), (w, yw - 0.4), (w, yw + 0.35), (w / 2, ap), (0, yw + 0.35)], whole=lod > 0)
    if lod < 2:
        for a in (0.0, W - 0.42):
            lesene(b, "trav", F, a, a + 0.42, -FOOT, yw + 0.0, 0.09)
            _sides(b, "trav_d", [(a - 0.05, 0.3), (a + 0.47, 0.3), (a + 0.47, 0.42), (a - 0.05, 0.42)], 0.0, 0.13, F)
            _sides(b, "trav_d", [(a - 0.06, yw - 0.16), (a + 0.48, yw - 0.16), (a + 0.48, yw), (a - 0.06, yw)], 0.0, 0.14, F)
        for v0, v1, o in ((yw, yw + 0.17, 0.10), (yw + 0.17, yw + 0.35, 0.22)):  # the entablature
            _sides(b, "trav_d", [(-o * 0.6, v0), (W + o * 0.6, v0), (W + o * 0.6, v1), (-o * 0.6, v1)], 0.0, o, F)
        for sg in (-1, 1):  # the raking cornice
            p, q = F.P(W / 2 + sg * (W / 2 + 0.12), yw + 0.40, -0.12 + sg * 0.004), F.P(W / 2, ap + 0.10, -0.12 + sg * 0.004)
            b.m.beam(R["trav_d"], p, q, 0.68, 0.15, up=UP, caps=(True, lod == 0))
        _sides(b, "trav_d", [(1.42, 2.52), (3.08, 2.52), (3.08, 2.64), (1.42, 2.64)], 0.0, 0.17, F)  # the door's hood
    steps(b, "trav_d", 0, 3.12, 1.7, 1, 0.17, 0.4)
    G = Fr((0, 0, 3.02), (1, 0, 0), (0, 0, 1))
    cote(b, "trav", G, 0, 1.0, ap - 0.15, ap + 1.15, 0.42, ("round", 0.5, ap + 0.18, 0.82), ring_="trav_q")
    b.gabled("tile", "z", 2.6, 3.02, 0, 0.5, ap + 1.15, math.atan(0.64), 0.14, (0.08, 0.08), th=0.05, rk="ridge" if lod == 0 else None)
    b.cross(0, ap + 1.5, 2.81, 0.8, ball=False)
    return b.m


def chapel_2(R, lod):
    """A country chapel of white weatherboard, as they stand in Norway and in New Zealand alike: a little louvred belfry, a grey roof."""
    b = B(R, lod, 7400)
    b.n = 10
    t = 1.12
    x, z0, z1, yb, yw = 2.05, -3.0, 2.95, 0.42, 3.05
    b.box("alp", (-x - 0.04, -FOOT, z0 - 0.04), (x + 0.04, yb, z1 + 0.04), "-y") if lod == 2 else box_foot(b, "alp", -x, x, z0, z1, yb - 0.02, 0.03)
    win = lambda u: op_("point", u, 1.15, 0.72, 1.75, "sash", 0.10, "wtrim", "wtrim", 0.10, None, 0.03)  # noqa: E731
    b.shell("board", -x, x, z0, z1, yw, {"S": [op_("point", x, 0.45, 1.15, 2.35, "door3", 0.14, "wtrim", "wtrim", 0.12, None, 0.03), op_("disc", x, 3.35, 0.5, 0.5, "glass", 0.1, "wtrim", "wtrim", 0.09)],
                                         "E": [win(u) for u in (1.15, 2.98, 4.8)], "W": [win(u) for u in (1.15, 2.98, 4.8)], "N": [win(x)]}, (("S", "N"), yw + x * t), y0=yb if lod == 0 else yb, vo=-yb)
    steps(b, "alp_d", 0, z1, 1.5, 2, 0.2, 0.3)
    yr = b.gabled("slate", "z", z0, z1, 0, x, yw, math.atan(t), 0.28, (0.22, 0.24), th=0.07, rk="lead", under="wtrim")
    if lod < 2:
        for sx in (-1, 1):  # corner boards, the barge boards
            for zc, sz in ((z0, -1), (z1, 1)):
                b.box("wtrim", (min(sx * x, sx * (x + 0.03)) - (0.11 if sx > 0 else 0), yb, min(zc, zc + sz * 0.03) - (0.11 if sz > 0 else 0)),
                      (max(sx * x, sx * (x + 0.03)) + (0.11 if sx < 0 else 0), yw - 0.1, max(zc, zc + sz * 0.03) + (0.11 if sz < 0 else 0)), "-y+y", grain=1)
            for zc in (z0 - 0.235, z1 + 0.255):
                p, q = V(sx * (x + 0.30), yw - 0.30 * t - 0.06, zc + sx * 0.004), V(0, yr - 0.17, zc + sx * 0.004)
                b.m.beam(R["wtrim"], p, q, 0.035, 0.19, up=UP, caps=(True, False))
    # the belfry
    h, bz, y0, y1 = 0.62, 1.95, yr - 0.95, yr + 0.95
    lv = [op_("point", h, yr - 0.08 + 0.12, 0.56, 0.78, "louvre", 0.08, "wtrim", "wtrim", 0.07, None, 0.02)]
    b.shell("board", -h, h, bz - h, bz + h, y1, {s: lv for s in "SENW"}, y0=y0, vo=-y0 + HF)
    b.string("wtrim", -h, h, bz - h, bz + h, y1 - 0.1, 0.12, 0.1)
    e, yt = h + 0.2, y1 + 0.02
    for k in range(4):
        c = lambda r, y, k: V((-1, 1, 1, -1)[k % 4] * r, y, bz + (1, 1, -1, -1)[k % 4] * r)  # noqa: E731
        if lod < 2:
            b.slope("slate", [c(e, yt, k), c(e, yt, k + 1), c(0.42, yt + 0.45, k + 1), c(0.42, yt + 0.45, k)], 0.05, "wtrim")
            facet(b, "slate", [c(0.42, yt + 0.45, k), c(0.42, yt + 0.45, k + 1), V(0, yt + 1.75, bz)], 0.3 * k)
            if lod == 0:
                b.ridge("lead", c(0.42, yt + 0.45, k), V(0, yt + 1.75, bz), 0.05, 0.03, ends=False)
        else:
            facet(b, "slate", [c(0.72, yt, k), c(0.72, yt, k + 1), V(0, yt + 1.75, bz)])
    b.cross(0, yt + 1.68, bz, 0.75, ball=False)
    return b.m


def stavechurch(R, lod):
    """A stave church after Borgund's manner: roofs in tiers of tarred shingles, an arcaded gallery round the foot,
    dragons on the gables, a turret astride the ridge."""
    b = B(R, lod, 7500)
    m = b.m
    b.box("alp", (-5.05, -FOOT, -3.62), (5.05, 0.35, 3.62), "-y")
    # the gallery: boarded to a rider's chest, a row of little arches over it, dark behind
    gx, gz, yt = 4.85, 3.42, 2.25
    for s in "SENW":
        F, W = side(-gx, gx, -gz, gz, s)
        n = int(round((W - 0.3) / 0.74))
        us = [W * 0.5 + (i - (n - 1) / 2) * (W - 0.3) / n for i in range(n)]
        if s == "S":
            us = [u for u in us if abs(u - W / 2) > 1.0]
        poly = [(0, 0.35), (W, 0.35), (W, yt), (0, yt)]
        if lod == 2:
            b.lay("plank", F, poly)
            m.quad(R["dark"], F.P(0.3, 1.35, 0.05), F.P(W - 0.3, 1.35, 0.05), F.P(W - 0.3, 1.9, 0.05), F.P(0.3, 1.9, 0.05), F.n)
            continue
        b.wall("plank", F, poly, [op_("round", u, 1.28, 0.5, 0.72, None if lod == 0 else "dark", 0.09, "tar") for u in us])
        if lod == 0:
            for u in us:  # turned posts between
                if u + 0.5 > W - 0.2:
                    continue
                c = F.P(u + (W - 0.3) / n / 2, 0, 0.02)
                m.beam(R["tar"], V(c[0], 1.22, c[2]), V(c[0], 1.76, c[2]), 0.10, 0.10, up=F.n, caps=(False, False))
        for v, h in ((0.36, 0.15), (1.13, 0.12), (yt - 0.2, 0.15)):
            _sides(b, "tar", [(-0.05, v), (W + 0.05, v), (W + 0.05, v + h), (-0.05, v + h)], 0.0, 0.06, F)
        for u in (0.0, W - 0.2):
            _sides(b, "tar", [(u, 0.37), (u + 0.2, 0.37), (u + 0.2, yt), (u, yt)], 0.0, 0.075, F)
        if lod == 0:
            fi, w2 = side(-gx + 0.95, gx - 0.95, -gz + 0.95, gz - 0.95, s)
            b.lay("plank", fi, [(0, 0.35), (w2, 0.35), (w2, 2.9), (0, 2.9)])
            m.quad(R["tar"], F.P(0.02, 0.4, -0.02), F.P(W - 0.02, 0.4, -0.02), F.P(W - 0.95, 0.4, -0.95), F.P(0.95, 0.4, -0.95), UP)
    skirt(b, "shingle", (5.3, 3.87), 1.95, (3.85, 2.42), 3.85, 0.08)
    b.shell("plank", -3.95, 3.95, -2.52, 2.52, 4.6, y0=3.5)
    skirt(b, "shingle", (4.3, 2.87), 4.3, (2.95, 1.52), 6.2, 0.08)
    # the nave: its clear storey and the great gable
    t, hz, yw = 1.55, 1.65, 7.65
    ports = [op_("disc", u, 6.75, 0.34, 0.34, "dark", 0.12, "tar", "tar", 0.07) for u in (0.9, 2.3, 3.8, 5.2)]
    b.shell("plank", -3.05, 3.05, -hz, hz, yw, {} if lod == 2 else {"S": ports, "N": ports, "E": [op_("disc", hz, 8.5, 0.4, 0.4, "dark", 0.12, "tar", "tar", 0.08)], "W": [op_("disc", hz, 8.5, 0.4, 0.4, "dark", 0.12, "tar", "tar", 0.08)]},
            (("E", "W"), yw + hz * t), y0=5.6)
    if lod < 2:
        for s in "SENW":
            F, W = side(-3.05, 3.05, -hz, hz, s)
            _sides(b, "tar", [(0.0, 7.2 if s in "SN" else yw - 0.05), (W, 7.2 if s in "SN" else yw - 0.05), (W, 7.35 if s in "SN" else yw + 0.12), (0, 7.35 if s in "SN" else yw + 0.12)], 0.0, 0.06, F)
            for u in (0.0, W - 0.22):
                _sides(b, "tar", [(u, 5.7), (u + 0.22, 5.7), (u + 0.22, yw), (u, yw)], 0.0, 0.07, F)
    yr = b.gabled("shingle", "x", -3.05, 3.05, 0, hz, yw, math.atan(t), 0.42, (0.42, 0.42), th=0.09, under="tar")
    if lod < 2:
        for sx in (-1, 1):  # barge boards crossed at the ridge, the dragons
            for sz in (-1, 1):
                m.beam(R["tar"], V(sx * 3.5 + sz * 0.007, yw - 0.45 * t - 0.12, sz * (hz + 0.45)), V(sx * 3.5 + sz * 0.007, yr - 0.10, 0), 0.07, 0.26, up=UP, caps=(True, False))
            dragon(b, sx * 3.5, yr, 0, sx, 1.05)
        m.beam(R["tar"], V(-3.4, yr + 0.05, 0), V(3.4, yr + 0.05, 0), 0.10, 0.16)
        if lod == 0:  # the crest: a board cut in a comb
            g = R["tar"]
            for i in range(34):
                x = -3.3 + 6.6 * (i + 0.5) / 34
                if abs(x) < 1.0:
                    continue
                for o in (1, -1):
                    m.poly([V(x - 0.085, yr + 0.12, o * 0.02), V(x + 0.085, yr + 0.12, o * 0.02), V(x + 0.05, yr + 0.27, o * 0.02), V(x - 0.05, yr + 0.27, o * 0.02)], [g.uv(0.1, 0.05), g.uv(0.27, 0.05), g.uv(0.24, 0.2), g.uv(0.13, 0.2)], V(0, 0, o))
    # the turret
    lv = [op_("round", 0.82 + s * 0.36, 10.65, 0.42, 0.85, "louvre", 0.1, "tar") for s in (-1, 1)]
    b.shell("plank", -0.82, 0.82, -0.82, 0.82, 11.9, {s: lv for s in "SENW"} if lod < 2 else {}, y0=9.0)
    skirt(b, "shingle", (1.25, 1.25), 11.72, (0.55, 0.55), 12.75, 0.06)
    b.shell("plank", -0.6, 0.6, -0.6, 0.6, 13.55, {s: [op_("round", 0.6, 12.95, 0.5, 0.42, "dark", 0.1)] for s in "SENW"} if lod == 0 else {}, y0=12.5)
    skirt(b, "shingle", (0.95, 0.95), 13.42, (0.36, 0.36), 14.6, 0.06) if lod < 2 else None
    e, y0 = (0.40, 14.55) if lod < 2 else (0.95, 13.42)
    c = [V(-e, y0, e), V(e, y0, e), V(e, y0, -e), V(-e, y0, -e)]
    for k in range(4):
        facet(b, "shingle", [c[k], c[(k + 1) % 4], V(0, 17.9, 0)], 0.4 * k)
    b.cross(0, 17.75, 0, 1.15)
    if lod == 0:
        for sx in (-1, 1):
            dragon(b, sx * 1.15, 11.86, 0, sx, 0.55)
    # the porch on the south side, and a gablet over the skirt behind it
    ph, pz, py = 0.95, 4.02, 2.35
    if lod == 2:
        F, W = side(-ph, ph, 3.3, pz, "S")
        b.lay("plank", F, [(0, 0.2), (W, 0.2), (W, py), (W / 2, py + ph * t), (0, py)])
        m.quad(R["dark"], F.P(0.4, 0.35, 0.05), F.P(1.5, 0.35, 0.05), F.P(1.5, 2.3, 0.05), F.P(0.4, 2.3, 0.05), F.n)
    else:
        b.shell("plank", -ph, ph, 3.2, pz, py, {"S": [op_("round", ph, 0.36, 1.05, 2.15, "door", 0.35, "tar", "tar", 0.16, None, 0.05)]}, (("S",), py + ph * t), skip="N", y0=0.2)
        b.box("alp", (-ph - 0.05, -FOOT, 3.5), (ph + 0.05, 0.3, pz + 0.06), "-y-z")
    b.gabled("shingle", "z", 2.2, pz, 0, ph, py, math.atan(t), 0.22, (0.0, 0.16), th=0.07, under="tar")
    if lod < 2:
        ry = py + ph * t + 0.07 / math.cos(math.atan(t))
        for sx in (-1, 1):
            m.beam(R["tar"], V(sx * (ph + 0.25), py - 0.25 * t - 0.06, pz + 0.2 + sx * 0.004), V(0, ry - 0.06, pz + 0.2 + sx * 0.004), 0.05, 0.19, up=UP, caps=(True, False))
        m.beam(R["tar"], V(0, ry - 0.3, pz + 0.2), V(0, ry + 0.55, pz + 0.2), 0.07, 0.07, up=V(0, 0, 1))
    return m


def town_gate(R, lod):
    """A medieval Tuscan town gate across the road (which runs through it along X): an arch between two square towers,
    battlements all along, the stumps of the town's wall either side."""
    b = B(R, lod, 7600)
    m = b.m
    hw, sp, top, ty = 3.92, 2.35, 8.0, 10.2
    cr = sp + hw
    F, W = side(-1.3, 1.3, -4.05, 4.05, "E")
    for s in "EW":
        F, W = side(-1.3, 1.3, -4.05, 4.05, s)
        o = op_("round", W / 2, -FOOT, 2 * hw, cr + FOOT, None, 2.6 if s == "E" else 0.0, "warm", "warm_q", 0.62, None, 0.04, True)
        if lod == 2:
            arc = arch_pts(W / 2 - hw, W / 2 + hw, cr, hw, 4)
            for p, q in zip(arc, arc[1:]):
                b.lay("warm", F, [p, q, (q[0], top), (p[0], top)])
                if s == "E":
                    m.quad(R["warm"], F.P(*p), F.P(*q), F.P(*q, -2.6), F.P(*p, -2.6), F.P(W / 2, 0) - F.P((p[0] + q[0]) / 2, (p[1] + q[1]) / 2))
        else:
            f = b.opening
            if s == "W":
                b.opening = lambda o_, F_, lp, key: b.ring("warm_q", F_, o_, lp, 0.62, 0.04, True)
            b.wall("warm", F, [(0, -FOOT), (W, -FOOT), (W, top), (0, top)], [o])
            b.opening = f
    b.string("lime_d", -1.3, 1.3, -4.0, 4.0, top - 0.55, 0.2, 0.12, skip="SN")
    slot = lambda u, v: op_("rect", u, v, 0.16, 1.15, "dark", 0.35, None, "warm_q", 0.16)  # noqa: E731
    battlement(b, "warm", -1.42, 1.42, -4.02, 4.02, top, 0.5, 0.72, 0.42, 0.8, 0.62, "lime_d", skip="SN", lost=0.12)
    if lod == 0:  # corbels carrying the parapet
        for s in "EW":
            F, W = side(-1.3, 1.3, -4.05, 4.05, s)
            for i in range(12):
                u = W * (i + 0.5) / 12
                _corbel(b, F, u, top - 0.35)
            m.quad(R["warm"], F.P(0, top, 0), F.P(W, top, 0), F.P(W, top, 0.12), F.P(0, top, 0.12), -UP)
    for sg in (-1, 1):
        z0, z1 = sorted((sg * 4.0, sg * 7.25))
        d = {"E": [slot(1.62, 3.0), slot(1.62, 7.0)], "W": [slot(1.62, 3.0), slot(1.62, 7.0)], "N" if sg < 0 else "S": [slot(2.0, 7.2)]}
        b.shell("warm", -2, 2, z0, z1, ty, d, quoin="warm_q")
        box_foot(b, "warm", -2, 2, z0, z1, 0.75, 0.10, skip="N" if sg > 0 else "S", dress="lime_d")
        b.string("lime_d", -2, 2, z0, z1, 6.35, 0.16, 0.08)
        b.string("lime_d", -2, 2, z0, z1, ty - 0.14, 0.2, 0.16)
        battlement(b, "warm", -2.12, 2.12, z0 - 0.12, z1 + 0.12, ty + 0.06, 0.45, 0.75, 0.42, 0.78, 0.6, "lime_d", skip="" if lod < 2 else "NS", lost=0.2)
        for s in "EWS" if sg > 0 else "EWN":
            F, w = side(-2, 2, z0, z1, s)
            putlogs(b, F, 0.75, w - 0.75, 2.15, 9.4)
        # the town's wall comes up to it: the first two metres, the game lays the rest (town_wall_0, _1)
        a_, c_ = sorted((sg * 7.25, sg * GATE_END))
        curtain(b, V(0, 0, (a_ + c_) / 2), (0, 0, -1), (1, 0, 0), c_ - a_)
    return m


# The town's wall: from the ground to the walk along its top, the breast wall's top and the merlons', the wall's half
# thickness; how far it runs on below the ground it follows; how far out the gate's own piece of it reaches.
WALK, BREAST, MERLON, WALL_T, WALL_FOOT, GATE_END = 5.0, 6.05, 6.95, 0.75, 2.4, 9.35
PANEL = 6.0  # a length of it


def curtain(b, at, eu, n, W, variant=0):
    """A length of a town's wall, W long, its middle at `at` on the ground: along eu, its outer face looking along n.
    A walk behind a breast wall and merlons. Its courses run on over the ends: lengths meet end to end."""
    m, at, eu, n = b.m, np.asarray(at, float), np.asarray(eu, float), np.asarray(n, float)
    F = Fr(at - eu * W / 2 + n * WALL_T, eu, n)
    G = Fr(at + eu * W / 2 - n * WALL_T, -eu, -n)
    t = 0.42  # the breast wall's thickness
    y0 = -WALL_FOOT
    opens = []
    if b.lod == 0 and W > 4:
        opens = [op_("rect", W * 0.5, 2.6, 0.13, 1.0, "dark", 0.3, None, "warm_q", 0.15)] if variant == 0 else []
    k = 1 if W < 3 else 2 if b.lod == 2 else int(round(W / 1.5))
    cell = W / k
    mw = cell * 0.56
    b.wall("warm", F, [(0, y0), (W, y0), (W, BREAST), (0, BREAST)], opens, uo=0.4 + variant * 1.1)
    b.wall("warm", G, [(0, y0), (W, y0), (W, WALK), (0, WALK)], (), uo=0.9 + variant * 1.3)
    q = b.R["lime_d"]
    H = Fr(F.P(W, 0, -t), -F.eu, -F.n)
    P = F.P
    if b.lod < 2:
        nw = max(1, int(round(W / 1.5)))
        for i in range(nw):  # the walk, flags
            u0, u1 = W * i / nw, W * (i + 1) / nw
            m.quad(q, P(u0, WALK, -t), P(u1, WALK, -t), P(u1, WALK, -2 * WALL_T), P(u0, WALK, -2 * WALL_T), UP)
        b.lay("warm", H, [(0, WALK), (W, WALK), (W, BREAST), (0, BREAST)], uo=0.3)
    else:
        m.quad(q, P(0, WALK, -t), P(W, WALK, -t), P(W, WALK, -2 * WALL_T), P(0, WALK, -2 * WALL_T), UP)
        b.lay("warm", H, [(0, WALK), (W, WALK), (W, BREAST), (0, BREAST)])
    rng = np.random.default_rng(7650 + variant)
    for i in range(k):
        u0, u1 = cell * (i + 0.5) - mw / 2, cell * (i + 0.5) + mw / 2
        top = MERLON
        if b.lod == 0:
            top += rng.uniform(-0.05, 0.05) - (rng.uniform(0.25, 0.5) if variant == 1 and i == 2 else 0)
            for a_, c_ in ((cell * i, u0), (u1, cell * (i + 1))):  # the gaps' sills
                m.quad(q, P(a_, BREAST, 0), P(c_, BREAST, 0), P(c_, BREAST, -t), P(a_, BREAST, -t), UP)
        b.lay("warm", F, [(u0, BREAST), (u1, BREAST), (u1, top), (u0, top)], uo=1.3)
        b.lay("warm", H, [(W - u1, BREAST), (W - u0, BREAST), (W - u0, top), (W - u1, top)], uo=2.0)
        for u, sg in ((u0, -1), (u1, 1)):
            m.quad(b.R["warm"], P(u, BREAST, 0), P(u, BREAST, -t), P(u, top, -t), P(u, top, 0), F.eu * sg)
        if b.lod == 0:
            e, h = 0.035, 0.07
            for f, g in (((u0 - e, e), (u1 + e, e)), ((u1 + e, e), (u1 + e, -t - e)), ((u1 + e, -t - e), (u0 - e, -t - e)), ((u0 - e, -t - e), (u0 - e, e))):
                o = (P(f[0], 0, f[1]) + P(g[0], 0, g[1])) / 2 - P((u0 + u1) / 2, 0, -t / 2)
                m.quad(q, P(f[0], top, f[1]), P(g[0], top, g[1]), P(g[0], top + h, g[1]), P(f[0], top + h, f[1]), o)
            m.quad(q, P(u0 - e, top + h, e), P(u1 + e, top + h, e), P(u1 + e, top + h + 0.06, -t / 2), P(u0 - e, top + h + 0.06, -t / 2), UP)
            m.quad(q, P(u0 - e, top + h + 0.06, -t / 2), P(u1 + e, top + h + 0.06, -t / 2), P(u1 + e, top + h, -t - e), P(u0 - e, top + h, -t - e), UP)
        else:
            m.quad(q, P(u0, top, 0), P(u1, top, 0), P(u1, top, -t), P(u0, top, -t), UP)
    if b.lod == 0 and W > 4:
        putlogs(b, F, 0.7, W - 0.7, 1.7 + 0.35 * variant, 5.2, 1.6, 1.55)
        putlogs(b, G, 0.7, W - 0.7, 1.6, 4.6, 1.9, 1.5)


def town_wall(variant):
    def build(R, lod):
        """A length of the town's wall along X, its outer face to +Z; the game lays them end to end, tipped to the ground."""
        b = B(R, lod, 7640 + variant)
        curtain(b, (0, 0, 0), (1, 0, 0), (0, 0, 1), PANEL, variant)
        return b.m
    return build


def town_tower(R, lod):
    """A square tower on the town's wall, at its corners and along it, standing out from it to +Z."""
    b = B(R, lod, 7660)
    slot = lambda u, v: op_("rect", u, v, 0.15, 1.1, "dark", 0.35, None, "warm_q", 0.16)  # noqa: E731
    h, z0, z1, ty = 2.3, -1.7, 2.6, 8.9
    b.shell("warm", -h, h, z0, z1, ty, {"S": [slot(h, 2.7), slot(h, 6.3)], "E": [slot(2.1, 6.3)], "W": [slot(2.2, 6.3)], "N": [op_("round", h, 5.05, 0.85, 1.95, "dark", 0.4, None, "warm_q", 0.2)]}, y0=-WALL_FOOT, quoin="warm_q")
    b.string("lime_d", -h, h, z0, z1, ty - 0.14, 0.2, 0.14)
    battlement(b, "warm", -h - 0.1, h + 0.1, z0 - 0.1, z1 + 0.1, ty + 0.06, 0.45, 0.75, 0.42, 0.78, 0.6, "lime_d", lost=0.2)
    for s in "SEW":
        F, w = side(-h, h, z0, z1, s)
        putlogs(b, F, 0.75, w - 0.75, 1.95, 8.2)
    return b.m


def _corbel(b, F, u, v, w=0.17, h=0.35, out=0.12):
    g = b.R["lime_d"]
    P = F.P
    b.m.quad(g, P(u - w / 2, v, 0.02), P(u + w / 2, v, 0.02), P(u + w / 2, v + h, out), P(u - w / 2, v + h, out), F.n - UP)
    for s in (-1, 1):
        b.m.poly([P(u + s * w / 2, v, 0.02), P(u + s * w / 2, v + h, out), P(u + s * w / 2, v + h, 0)], [g.uv(0, 0), g.uv(0.1, 0.3), g.uv(0, 0.3)], F.eu * s)


def church_2(R, lod):
    """A parish church of Devon or Cornwall: a granite west tower in three stages, battlements and pinnacles, traceried
    windows, rubble walls under slate, a south porch."""
    b = B(R, lod, 7150)
    b.small = 9.0
    m = b.m
    zc = -0.68
    # the tower
    tx, st = -7.45, ((1.80, 4.35), (1.70, 7.9), (1.60, 10.9))
    y = -FOOT
    bell = [op_("point", 1.60, 8.55, 1.0, 1.75, "louvre", 0.24, None, "gran_q", 0.17, "gran_d")]
    for k, (h, y1) in enumerate(st if lod < 2 else ((1.7, 10.9),)):
        k = 2 if lod == 2 else k
        ops = {}
        if k == 0:
            ops = {"W": [op_("point", h, 0.02, 1.25, 2.2, "door", 0.35, None, "gran_q", 0.24)], "S": []}
        elif k == 1:
            ops = {"W": [op_("point", h, 4.85, 1.35, 2.3, "tracery", 0.24, None, "gran_q", 0.17, "gran_d")], "S": [op_("rect", h, 5.9, 0.3, 0.85, "dark", 0.25, None, "gran_q", 0.15)], "N": [op_("rect", h, 5.9, 0.3, 0.85, "dark", 0.25)]}
        else:
            ops = {s: bell for s in "SENW"}
        b.shell("gran", tx - h, tx + h, zc - h, zc + h, y1, ops, y0=y)
        b.string("gran_d", tx - h, tx + h, zc - h, zc + h, y1 - 0.08, 0.2, 0.14)
        y = y1 + (0.0 if lod == 2 else 0.05)
    box_foot(b, "gran", tx - 1.8, tx + 1.8, zc - 1.8, zc + 1.8, 0.7, 0.12, skip="E", gaps={"W": [(0.95, 2.65)]})
    if lod < 2:  # buttresses in pairs at the corners, set back stage by stage
        for sx in (-1, 1):
            for sz in (-1, 1):
                for lo, hi, d, h in ((-FOOT, 4.1, 0.52, 1.80), (4.1, 7.5, 0.34, 1.70)):
                    for ax in (0, 1):
                        if sx > 0 and ax == 0:
                            continue
                        e, wd = h - 0.06, 0.58
                        if ax == 0:
                            p0, p1 = (tx + sx * h, zc + sz * e), (tx + sx * (h + d), zc + sz * (e - wd))
                        else:
                            p0, p1 = (tx + sx * e, zc + sz * h), (tx + sx * (e - wd), zc + sz * (h + d))
                        xa, xb, za, zb = min(p0[0], p1[0]), max(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[1], p1[1])
                        n = V(sx, 0, 0) if ax == 0 else V(0, 0, sz)
                        inn = ("E" if sx < 0 else "W") if ax == 0 else ("N" if sz > 0 else "S")
                        b.shell("gran", xa, xb, za, zb, hi, skip=inn, y0=lo)
                        q = [V(xa, hi, zb), V(xb, hi, zb), V(xb, hi, za), V(xa, hi, za)]
                        q = [p + UP * (0.55 if np.dot(p - V(tx, 0, zc), n) < h + 0.01 else 0.0) for p in q]
                        m.quad(R["gran_d"], *q, UP + n)
                        if lod == 0:
                            F0 = [(q[i], q[(i + 1) % 4]) for i in range(4)]
                            for p, r in F0:
                                if abs(p[1] - r[1]) > 0.1:
                                    l_, u_ = (p, r) if p[1] < r[1] else (r, p)
                                    c = (q[0] + q[1] + q[2] + q[3]) / 4
                                    o = (l_ + u_) / 2 - c
                                    m.poly([l_, V(u_[0], hi, u_[2]), u_], [R["gran"].uv(0.2, 0.2), R["gran"].uv(0.2 + d, 0.2), R["gran"].uv(0.2 + d, 0.75)], V(o[0], 0, o[2]))
    h = 1.72
    battlement(b, "gran", tx - h, tx + h, zc - h, zc + h, 11.05, 0.35, 0.5, 0.3, 0.6, 0.45, "gran_d")
    if lod < 2:
        m.quad(R["gran_d"], V(tx - h, 11.05, zc + h), V(tx + h, 11.05, zc + h), V(tx + h, 11.05, zc - h), V(tx - h, 11.05, zc - h), -UP)
    for sx in (-1, 1):  # the pinnacles, crocketed
        for sz in (-1, 1):
            px, pz, e = tx + sx * (h - 0.13), zc + sz * (h - 0.13), 0.24
            if lod < 2:
                b.shell("gran", px - e, px + e, pz - e, pz + e, 12.55, y0=10.95)
            e = e if lod < 2 else 0.36
            yb = 12.55 if lod < 2 else 11.3
            c = [V(px + i * e * 1.15, yb, pz + j * e * 1.15) for i, j in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
            for k in range(4):
                m.poly([c[k], c[(k + 1) % 4], V(px, 14.1, pz)], [R["gran_d"].uv(0, 0), R["gran_d"].uv(0.5, 0), R["gran_d"].uv(0.25, 0.5)], (c[k] + c[(k + 1) % 4]) / 2 - V(px, 12.3, pz))
            if lod == 0:
                for i in range(3):
                    f = 0.2 + 0.24 * i
                    r = e * 1.15 * (1 - f)
                    for ax, az in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                        x, z, yy = px + ax * r, pz + az * r, 12.55 + 1.55 * f
                        m.beam(R["gran_d"], V(x, yy, z), V(x + ax * 0.07, yy + 0.09, z + az * 0.07), 0.07, 0.07, caps=(False, True))
                m.box(R["gran_d"], (px - 0.06, 14.0, pz - 0.06), (px + 0.06, 14.12, pz + 0.06))
    # the nave, its chancel, the porch
    pit = math.radians(46)
    hn, x0, x1, yw = 2.6, tx + 1.8, 4.3, 4.05
    tr = lambda u, y=1.35, w=1.5, h=2.25: op_("point", u, y, w, h, "tracery", 0.26, None, "gran_q", 0.17, "gran_d")  # noqa: E731
    W = x1 - x0
    b.shell("alp", x0, x1, zc - hn, zc + hn, yw, {"S": [tr(W - 1.62), tr(W - 3.95), tr(1.2, w=1.3)], "N": [tr(1.4), tr(4.2), tr(7.0)]}, (("E", "W"), yw + hn * math.tan(pit)), quoin="gran_q", qskip=((-1, -1), (-1, 1)))
    yr = b.gabled("slate", "x", x0, x1, zc, hn, yw, pit, 0.22, (-0.02, 0.10), rk="lead", under="wood")
    hc, xc, yc = 2.1, 8.45, 3.3
    b.shell("alp", x1, xc, zc - hc, zc + hc, yc, {"S": [tr(1.35, 1.15, 1.2, 1.9), tr(3.1, 1.15, 1.0, 1.9)], "N": [tr(2.2, 1.15, 1.2, 1.9)], "E": [tr(hc, 1.3, 1.9, 2.75)]}, (("E",), yc + hc * math.tan(pit)), skip="W", quoin="gran_q", qskip=((-1, -1), (-1, 1)))
    yq = b.gabled("slate", "x", x1, xc, zc, hc, yc, pit, 0.2, (-0.01, 0.10), rk="lead", under="wood")
    for s, a, c, zz in (("n", x0, x1, hn), ("c", x1, xc, hc)):
        box_foot(b, "alp", a, c, zc - zz, zc + zz, 0.42, 0.07, dress="gran_d", gaps={"S": [(2.35, 4.55)]} if s == "n" else None)
    coping(b, "gran_d", "x", x1 + 0.03, zc, hn + 0.24, yw - 0.10, yr + 0.04, 0.28, 0.14)
    coping(b, "gran_d", "x", xc + 0.03, zc, hc + 0.22, yc - 0.10, yq + 0.04, 0.28, 0.14)
    if lod < 2:
        for x, y in ((x1 + 0.03, yr + 0.1), (xc + 0.03, yq + 0.1)):
            t = 0.10
            b.box("gran_d", (x - t / 2, y - 0.1, zc - t / 2), (x + t / 2, y + 0.55, zc + t / 2), "-y", 1)
            b.box("gran_d", (x - t * 0.45, y + 0.25, zc - 0.2), (x + t * 0.45, y + 0.35, zc + 0.2), "", 2)
        for x in (W - 2.79, W - 5.1) if lod == 0 else ():  # buttresses along the south wall
            _buttress(b, x0 + x, zc + hn, 1, 0.42, 2.9)
            _buttress(b, x0 + x, zc - hn, -1, 0.42, 2.9)
    px0, px1, pz1, pt = x0 + 2.2, x0 + 4.7, 3.6, 2.35
    ph = (px1 - px0) / 2
    b.shell("alp", px0, px1, zc + hn - 0.02, pz1, pt, {"S": [op_("point", ph, 0.115, 1.35, 2.25, "door", 0.9, None, "gran_q", 0.22)]}, (("S",), pt + ph * 0.95), skip="N")
    yp = b.gabled("slate", "z", zc + hn - 1.0 if lod < 2 else zc + hn, pz1, (px0 + px1) / 2, ph, pt, math.atan(0.95), 0.16, (0.0, 0.08), rk="lead", under="wood")
    coping(b, "gran_d", "z", pz1 + 0.02, (px0 + px1) / 2, ph + 0.18, pt - 0.085, yp + 0.035, 0.24, 0.12)
    steps(b, "gran_d", (px0 + px1) / 2, pz1, 1.5, 1, 0.1, 0.25)
    return m


def _buttress(b, x, z, sz, d, y, w=0.5):
    """A buttress against a wall at z (which faces sz), its head sloped."""
    za, zb = sorted((z, z + sz * d))
    b.shell("alp", x - w / 2, x + w / 2, za, zb, y, skip="N" if sz > 0 else "S")
    g = b.R["gran_d"]
    P = lambda sx, o, v: V(x + sx * w / 2, y + v, z + sz * o)  # noqa: E731
    b.m.quad(g, P(-1, d + 0.03, 0), P(1, d + 0.03, 0), P(1, 0, 0.6), P(-1, 0, 0.6), UP + V(0, 0, sz))
    for s in (-1, 1):
        b.m.poly([P(s, d, 0), P(s, 0, 0), P(s, 0, 0.58)], [g.uv(0, 0), g.uv(0.4, 0), g.uv(0.4, 0.4)], V(s, 0, 0))


def abbey(R, lod):
    """A Tuscan abbey after Sant'Antimo: travertine, a tall nave with an aisle, a great apse with its chapels round it, a
    campanile standing at its north side."""
    b = B(R, lod, 7700)
    b.small, b.coarse, b.n, b.tent = 9.0, 1.7, 4, True
    m = b.m
    zc, hn, yw = -0.5, 3.0, 7.6
    pit = math.radians(25)
    win = lambda u, y, w=0.6, h=1.5: op_("round", u, y, w, h, "glass", 0.4, None, "trav_q", 0.16, None, 0.025, y < 5)  # noqa: E731
    # the nave
    b.shell("trav", -8.5, 8.5, zc - hn, zc + hn, yw, {"S": [win(u, 5.75, 0.6, 1.3) for u in ((1.7, 5.1, 8.5, 11.9, 15.3) if lod < 2 else (2.4, 8.5, 14.6))], "N": [win(u, 5.2, 0.6, 1.4) for u in (6.4, 9.6, 12.8, 15.4)],
                                                     "W": [op_("round", hn, 0.32, 1.7, 3.0, "door", 0.6, None, "trav_q", 0.42), op_("round", hn, 5.2, 1.15, 2.1, "glass", 0.4, None, "trav_q", 0.22, "trav_d")][: 1 if lod == 2 else 2],
                                                     "E": [op_("round", hn, 7.35, 0.5, 0.95, "glass", 0.3, None, "trav_q", 0.13)]}, (("E", "W"), yw + hn * math.tan(pit)), quoin="trav_q", qskip=((1, -1), (1, 1)))
    b.gabled("tile", "x", -8.5, 8.5, zc, hn, yw, pit, 0.32, (0.14, 0.14), rk="ridge", plain=True)
    b.string("trav_d", -8.5, 8.5, zc - hn, zc + hn, yw - 0.2, 0.2, 0.14, skip="EW")
    # the south aisle
    za, zb, yl, yh = zc + hn, 5.05, 3.75, 5.2
    F, W = side(-8.5, 8.5, za, zb, "S")
    b.wall("trav", F, [(0, -FOOT), (W, -FOOT), (W, yl), (0, yl)], [win(1.5, 1.75, 0.5, 1.35), op_("round" if lod < 2 else "rect", 4.45, 0.2, 1.35, 2.45, "door", 0.5, None, "trav_q", 0.3), win(7.5, 1.75, 0.5, 1.35), win(10.5, 1.75, 0.5, 1.35), win(13.5, 1.75, 0.5, 1.35)])
    for s in "EW":
        G, w = side(-8.5, 8.5, za, zb, s)
        p = [(0, -FOOT), (w, -FOOT), (w, yh if s == "E" else yl), (0, yl if s == "E" else yh)]
        b.wall("trav", G, p, [win(w / 2, 1.8, 0.45, 1.3)] if lod < 2 else [])
    for sx in (-1, 1):
        b.quoins("trav_q", sx * 8.5, zb, sx, 1, -FOOT, yl)
    e = 0.3
    k = (yh - yl) / (zb - za)
    b.slope("tile", [V(-8.64, yl - e * k + 0.07, zb + e), V(8.64, yl - e * k + 0.07, zb + e), V(8.64, yh + 0.07, za), V(-8.64, yh + 0.07, za)], 0.07, "wood", (1, 3))
    if lod == 0:  # lesenes between the bays, a band of little arches under the eaves
        for u in (3.0, 5.95, 9.0, 12.0, 15.2):
            lesene(b, "trav", F, u - 0.18, u + 0.18, -FOOT, yl - 0.5, 0.09)
        lombard(b, "trav", F, 0.3, W - 0.3, yl - 0.02, 15, 0.10, 0.5)
    box_foot(b, "trav", -8.5, 8.5, zc - hn, zb, 0.35, 0.12, gaps={"S": [(3.45, 5.45)], "W": [(zc - (zc - hn) - 1.4, zc - (zc - hn) + 1.4)]})
    steps(b, "trav_d", -8.5 + 4.45, zb, 1.9, 1, 0.17, 0.35)
    # the east end: the high apse, the ambulatory round it, three chapels off that
    n = {0: 10, 1: 6, 2: 3}[lod]
    ay = {0: {j: [win(2.05 * math.pi / n / 2, 5.55, 0.36, 1.1)] for j in (2, 5, 8)}, 1: {}, 2: {}}[lod]
    round_wall(b, "trav", (8.5, zc), 2.05, 6.95, n, 0, math.pi, ay, y0=3.5)
    fan(b, "tile", (8.5, zc), 2.05, 6.95, 7.85, n, 0, math.pi, 0.2, plain=True)
    r2 = 2.62
    fr = round_wall(b, "trav", (8.5, zc), r2, 4.15, n, 0, math.pi)
    fan(b, "tile", (8.5, zc), r2, 4.15, 5.0, n, 0, math.pi, 0.22, r1=1.95)
    if lod == 0:
        for F, w in fr:
            lombard(b, "trav", F, -0.0128, w + 0.0128, 4.13, 2 - (w < 0.7), 0.08, 0.42)
    for a in (28, 90, 152) if lod < 2 else ():
        a = math.radians(a)
        c = (8.5 + 2.1 * math.sin(a), zc + 2.1 * math.cos(a))
        q = {0: 7, 1: 3, 2: 2}[lod]
        r = 0.88
        o = {3: [op_("round", r * math.pi * 0.62 / 7 * 1.0, 1.35, 0.26, 0.95, "glass", 0.25)]} if lod == 0 else {}
        round_wall(b, "trav", c, r, 2.75, q, a - math.pi * 0.6, a + math.pi * 0.6, o)
        fan(b, "tile", c, r, 2.75, 3.3, q, a - math.pi * 0.6, a + math.pi * 0.6, 0.15)
    # the campanile, at the north side
    x0, x1, z0, z1 = 3.3, 7.3, -7.75, -3.75
    top = 19.8
    b.shell("trav", x0, x1, z0, z1, 15.6, {s: [op_("round", 2.0, 11.7, 0.7, 1.7, "dark", 0.4, None, "trav_q", 0.18), op_("rect", 2.0, 6.0, 0.22, 1.0, "dark", 0.3, None, "trav_q", 0.14)] for s in "SENW"})
    b.coarse = 2.2
    for sx, x in ((-1, x0), (1, x1)):
        for sz, z in ((-1, z0), (1, z1)):
            b.quoins("trav_q", x, z, sx, sz, -FOOT, top, 0.7, 0.4)
    bi = [op_("round", 2.0 + s * 0.56, 16.35, 0.88, 2.0, None, 0.5, None, "trav_q", 0.115, None, 0.02, False) for s in (-1, 1)]
    belfry(b, "trav", x0, x1, z0, z1, 15.6, top, bi, 0.5, 0.45)
    box_foot(b, "trav", x0, x1, z0, z1, 0.6, 0.1, skip="S")
    for y in (8.6, 15.5):
        b.string("trav_d", x0, x1, z0, z1, y, 0.18, 0.1)
        if lod == 0 and y > 11:
            for s in "SENW":
                F, w = side(x0, x1, z0, z1, s)
                lombard(b, "trav", F, 0.35, w - 0.35, y + 0.02, 6, 0.09, 0.5, plain=s in "NW")
    for s in "SEW":
        F, w = side(x0, x1, z0, z1, s)
        putlogs(b, F, 0.8, w - 0.8, 7.7, 14.8, 1.2, 1.7)
    b.string("trav_d", x0, x1, z0, z1, top - 0.18, 0.2, 0.14)
    pyramid(b, "tile", x0, x1, z0, z1, top, top + 1.75, 0.34, hip="ridge", plain=True)
    b.cross(5.3, top + 1.75, -5.75, 1.3)
    return m


def chateau(R, lod):
    """A small chateau of Provence: limestone, two round towers under pepperpot roofs at its front corners, rows of
    shuttered windows, a roof of tiles over a deep cornice."""
    b = B(R, lod, 7800)
    b.small = 9.0
    m = b.m
    hx, hz, yw = 7.5, 4.0, 7.75
    bays = (-4.35, -2.2, 2.2, 4.35)
    lo = lambda u: op_("rect", u, 1.25, 1.0, 2.05, "sash", 0.2, None, "lime_q", 0.15, "lime_d", 0.02, False)  # noqa: E731
    hi = lambda u: op_("rect", u, 4.85, 1.0, 1.8, "sash", 0.2, None, "lime_q", 0.15, "lime_d", 0.02, False)  # noqa: E731
    door = op_("round", hx, 0.46, 1.5, 2.95, "door3", 0.35, None, "lime_q", 0.32, None, 0.05)
    ops = {"S": [lo(hx + u) for u in bays] + [door, hi(hx)] + [hi(hx + u) for u in bays],
           "N": [f(hx + u) for u in (-5.2, -2.6, 0, 2.6, 5.2) for f in (lo, hi)], "E": [f(u) for u in (4.6, 6.6) for f in (lo, hi)], "W": [f(u) for u in (1.4, 3.4) for f in (lo, hi)]}
    if lod == 2:
        ops = {"S": ops["S"]}
    b.shell("lime", -hx, hx, -hz, hz, yw, ops, quoin="lime_q", qskip=((-1, 1), (1, 1)))
    g = R["shut"]
    for s, us in (("S", bays + (0,)), ("N", (-5.2, -2.6, 0, 2.6, 5.2)), ("E", (4.6 - hz, 6.6 - hz)), ("W", (1.4 - hz, 3.4 - hz))):  # the shutters, thrown open
        F, W = side(-hx, hx, -hz, hz, s)
        for u in us:
            for y, h in ((1.25, 2.05), (4.85, 1.8)):
                if s == "S" and u == 0 and y < 2:
                    continue
                for sg in (-1, 1):
                    a, c = sorted((W / 2 + u + sg * 0.515, W / 2 + u + sg * 1.0))
                    w = 0.055 if lod < 2 else 0.05
                    if lod == 2 and s != "S":
                        continue
                    q = [F.P(a, y, w), F.P(c, y, w), F.P(c, y + h, w), F.P(a, y + h, w)]
                    b.fit("shut", q, F.n)
                    if lod == 0:
                        for i, o in ((0, -UP), (1, F.eu), (2, UP), (3, -F.eu)):
                            p, r = q[i], q[(i + 1) % 4]
                            m.poly([p - F.n * 0.045, r - F.n * 0.045, r, p], [g.uv(0.01, 0.1), g.uv(0.01, 0.9), g.uv(0.04, 0.9), g.uv(0.04, 0.1)], o)
    box_foot(b, "lime", -hx, hx, -hz, hz, 0.6, 0.08, gaps={"S": [(hx - 1.1, hx + 1.1)]})
    b.string("lime_d", -hx, hx, -hz, hz, 4.1, 0.18, 0.09)
    b.string("lime_d", -hx, hx, -hz, hz, yw - 0.42, 0.22, 0.12)
    b.string("lime_d", -hx, hx, -hz, hz, yw - 0.2, 0.2, 0.3)
    if lod == 0:  # the cornice's brackets
        for s in "SEW":
            F, W = side(-hx, hx, -hz, hz, s)
            k = int(W / 0.8)
            for i in range(k):
                u = W * (i + 0.5) / k
                b.box("lime_d", *_minmax(F.P(u - 0.08, yw - 0.36, 0.0), F.P(u + 0.08, yw - 0.12, 0.22)), "+y" + ("-z" if s == "S" else "+z" if s == "N" else "-x" if s == "E" else "+x"))
    steps(b, "lime_d", 0, hz, 2.6, 3, 0.15, 0.34)
    # the roof, hipped
    e, t, th = 0.42, math.tan(math.radians(30)), 0.08
    ye, yr = yw - 0.0 + th, yw + (hz + e) * t + th
    rx = hx + e - (hz + e)
    A, C = V(-rx, yr, 0), V(rx, yr, 0)
    c = [V(-hx - e, ye, hz + e), V(hx + e, ye, hz + e), V(hx + e, ye, -hz - e), V(-hx - e, ye, -hz - e)]
    b.slope("tile", [c[0], c[1], C, A], th, "wood")
    b.slope("tile", [c[1], c[2], C], th, "wood")
    b.slope("tile", [c[2], c[3], A, C], th, "wood")
    b.slope("tile", [c[3], c[0], A], th, "wood")
    b.ridge("ridge", A, C)
    for p, q in ((c[0], A), (c[1], C), (c[2], C), (c[3], A)):
        b.ridge("ridge", p + (q - p) * 0.01, q, 0.12, 0.10)
    for x in (-3.0, 3.0):  # chimneys
        b.shell("lime", x - 0.65, x + 0.65, -0.75, -0.15, yr + 0.95, y0=yr - 0.6, skip="N" if lod == 2 else "")
        if lod < 2:
            b.string("lime_d", x - 0.65, x + 0.65, -0.75, -0.15, yr + 0.85, 0.14, 0.09)
            b.lay("lime_d", Fr((x - 0.65, yr + 0.98, -0.15), (1, 0, 0), UP, (0, 0, -1)), [(0, 0), (1.3, 0), (1.3, 0.6), (0, 0.6)], whole=True)
        if lod == 0:
            for dx in (-0.36, 0.0, 0.36):
                m.cyl(R["ridge"], V(x + dx, yr + 0.96, -0.45), V(x + dx, yr + 1.36, -0.45), 0.13, 0.10, 8, end=R["dark"], caps=(False, True))
    # the towers
    for sx in (-1, 1):
        at, r, ty = (sx * hx, hz), 1.95, 9.3
        n = {0: 15, 1: 8, 2: 4}[lod]
        a0 = -math.pi / 2 if sx > 0 else -math.pi
        w = 2 * r * math.sin(math.pi * 0.75 / n)
        sm = lambda y, h: op_("rect", w / 2, y, 0.52, h, "sash", 0.18, None, "lime_q", 0.10, "lime_d", 0.02, False)  # noqa: B023,E731
        k = (5, 8) if sx > 0 else (6, 9)
        o = {k[0]: [sm(2.0, 1.15), sm(5.1, 1.15)], k[1]: [sm(2.0, 1.15), sm(5.1, 1.15)]} if lod == 0 else {}
        fr = round_wall(b, "lime", at, r, ty, n, a0, a0 + 1.5 * math.pi, o)
        if lod:
            for j in (n // 2,) if lod == 2 else (3, 5):
                for y in (2.0, 5.1):
                    F, w_ = fr[j]
                    b.fit("sash", [F.P(w_ / 2 - 0.3, y, 0.03), F.P(w_ / 2 + 0.3, y, 0.03), F.P(w_ / 2 + 0.3, y + 1.2, 0.03), F.P(w_ / 2 - 0.3, y + 1.2, 0.03)], F.n)
        if lod < 2:
            f = lambda pr: b.cone("lime_d", pr, n, at, 0.0, a0, a0 + 1.5 * math.pi)  # noqa: B023,E731
            if lod:
                f([(r + 0.09, 4.1), (r + 0.09, 4.28)])
                f([(r + 0.02, ty - 0.4), (r + 0.26, ty - 0.10)])
            else:
                f([(r, 4.1), (r + 0.09, 4.18), (r + 0.09, 4.28), (r, 4.30)])
                f([(r, ty - 0.45), (r + 0.10, ty - 0.35), (r + 0.10, ty - 0.22), (r + 0.26, ty - 0.10), (r + 0.26, ty + 0.02)])
                f([(r + 0.09, -FOOT), (r + 0.09, 0.62), (r, 0.70)])
        kk = 16 if lod == 0 else 8 if lod == 1 else 4 + (sx > 0)
        if lod < 2:
            b.cone("slate", [(r + 0.42, ty + 0.0), (r * 0.62, ty + 1.75), (0.04, 13.75)], kk, at)
            c_ = ring(r + 0.42, ty, kk, 0, at)
            m.poly(c_[::-1], [R["wood"].uv(0.1 + 0.05 * i, 0.1 + 0.1 * (i % 2)) for i in range(kk)], -UP)
        else:
            b.cone("slate", [(r + 0.42, ty), (0.0, 13.75)], kk, at, smooth=False)
        if lod == 0:
            loft(m, R["lead"], [ring(q, y, 8, 0, at) for q, y in ((0.13, 13.35), (0.09, 13.7), (0.03, 14.3))], True, fit=True)
            m.merge(_ball(R["gold"], V(at[0], 13.95, at[1]), 0.11))
    return m


def _minmax(a, c):
    return np.minimum(a, c), np.maximum(a, c)


def refuge(R, lod):
    """A mountain hut of the French or Italian Alpine clubs: rubble walls, a steel roof, red and white shutters, a table
    and benches on the terrace, firewood stacked against the wall."""
    b = B(R, lod, 7900)
    m = b.m
    hx, hz, yw = 5.0, 3.2, 5.2
    pit = math.radians(32)
    lo, hi = 1.0, 3.55
    xs = (-3.75, -1.8, 1.8, 3.75)
    w_ = lambda u, y: op_("rect", u, y, 0.84, 1.05, "pane", 0.24, None, "alp_q", 0.13, "alp_d", 0.02, False)  # noqa: E731
    ops = {"S": [w_(hx + x, y) for x in xs for y in (lo, hi)] + [op_("rect", hx, 0.22, 1.05, 2.1, "door2", 0.3, None, "alp_q", 0.18), w_(hx, hi)],
           "N": [w_(hx + x, hi) for x in (-3.4, 0, 3.4)] + [w_(hx + x, lo) for x in (-3.4, 3.4)], "E": [w_(hz + x, hi) for x in (-1.3, 1.3)] + [w_(hz + 1.3, lo)], "W": [w_(hz + x, y) for x in (-1.3, 1.3) for y in (lo, hi)]}
    b.shell("alp", -hx, hx, -hz, hz, yw, ops, (("E", "W"), yw + hz * math.tan(pit)), quoin="alp_q")
    g = R["hut"]
    for s in "SENW":
        F, W = side(-hx, hx, -hz, hz, s)
        for o in ops[s]:
            if o[5] != "pane" or (lod == 2 and s != "S"):
                continue
            for sg in (-1, 1):
                e = o[1] if sg < 0 else o[3]
                a, c = sorted((e + sg * 0.03, e + sg * 0.46))
                y, h = o[2] - 0.02, 1.08
                q = [F.P(a, y, 0.065), F.P(c, y, 0.065), F.P(c, y + h, 0.065), F.P(a, y + h, 0.065)]
                b.fit("hut", q, F.n)
                if lod == 0:
                    for i, out in ((0, -UP), (1, F.eu), (2, UP), (3, -F.eu)):
                        p, r = q[i], q[(i + 1) % 4]
                        m.poly([p - F.n * 0.04, r - F.n * 0.04, r, p], [g.uv(0.01, 0.4), g.uv(0.01, 0.6), g.uv(0.03, 0.6), g.uv(0.03, 0.4)], out)
    yr = b.gabled("metal", "x", -hx, hx, 0, hz, yw, pit, 0.6, (0.5, 0.5), th=0.10, rk="lead")
    if lod < 2:
        for sx in (-1, 1):  # bargeboards, the purlins' ends
            for sz in (-1, 1):
                t = math.tan(pit)
                m.beam(R["wood"], V(sx * (hx + 0.44) + sz * 0.004, yw - 0.6 * t - 0.09, sz * (hz + 0.6)), V(sx * (hx + 0.44) + sz * 0.004, yr - 0.24, 0), 0.05, 0.22, up=UP, caps=(True, False))
                if lod == 0:
                    for d in (0.15, 1.6, 3.0):
                        y = yw + (hz - d) * t - 0.12
                        m.beam(R["wood"], V(sx * (hx - 0.05), y, sz * d), V(sx * (hx + 0.44), y, sz * d), 0.16, 0.18, caps=(False, False))
    if lod == 0:
        for sz in (-1, 1):  # rafters' feet, snow boards on the roof
            t = math.tan(pit)
            for i in range(14):
                x = -hx + 0.3 + (2 * hx - 0.6) * i / 13
                p = V(x, yw + 0.05 * t - 0.09, sz * (hz - 0.05))
                m.beam(R["wood"], p, p + V(0, -0.58 * t, sz * 0.58), 0.10, 0.12, caps=(False, True))
            for d in (0.45, ):
                y = yw - (0.6 - d) * t + 0.12 + 0.06
                m.beam(R["wood"], V(-hx - 0.4, y, sz * (hz + 0.6 - d)), V(hx + 0.4, y, sz * (hz + 0.6 - d)), 0.05, 0.16)
    # the chimney
    cx, cz = 3.2, -0.6
    b.shell("alp", cx - 0.42, cx + 0.42, cz - 0.38, cz + 0.38, 8.1, y0=6.0)
    if lod < 2:
        b.box("alp_d", (cx - 0.52, 8.1, cz - 0.48), (cx + 0.52, 8.2, cz + 0.48), "")
        for ax in (-1, 1):
            b.box("alp_d", (cx + ax * 0.3 - 0.1, 8.2, cz - 0.3), (cx + ax * 0.3 + 0.1, 8.42, cz + 0.3), "-y+y")
        b.box("alp_d", (cx - 0.55, 8.42, cz - 0.5), (cx + 0.55, 8.5, cz + 0.5), "")
    # the terrace: slabs on a low wall
    if lod < 2:
        tx, tz = 5.0, 5.75
        for s in "SEW":
            F, W = side(-tx, tx, hz, tz, s)
            b.lay("alp", F, [(0, -FOOT), (W, -FOOT), (W, 0.16), (0, 0.16)])
        b.lay("alp_d", Fr((-tx, 0.16, tz), (1, 0, 0), UP, (0, 0, -1)), [(0, 0), (2 * tx, 0), (2 * tx, tz - hz), (0, tz - hz)])
        b.box("alp_d", (-0.75, 0.16, hz - 0.02), (0.75, 0.25, hz + 0.4), "-y-z")
        wd = R["wood"]
        y = 0.16
        for x in (-2.7, ):  # a table of planks and its benches
            z = 4.75
            for i in range(4 if lod == 0 else 1):
                q = 0.19 if lod == 0 else 0.76
                zz = z - 0.38 + q * (i + 0.5)
                m.beam(wd, V(x - 1.05, y + 0.75, zz), V(x + 1.05, y + 0.75, zz), q - 0.012, 0.045)
            for dz in (-0.72, 0.72):
                m.beam(wd, V(x - 1.05, y + 0.45, z + dz), V(x + 1.05, y + 0.45, z + dz), 0.28, 0.045)
            for dx in (-0.75, 0.75):
                for sz in (-1, 1):
                    m.beam(wd, V(x + dx, y - 0.02, z + sz * 0.72), V(x + dx, y + 0.73, z + sz * 0.2), 0.045, 0.10, caps=(False, False))
                if lod == 0:
                    m.beam(wd, V(x + dx + 0.045, y + 0.40, z - 0.82), V(x + dx + 0.045, y + 0.40, z + 0.82), 0.045, 0.10)
                    m.beam(wd, V(x + dx + 0.045, y + 0.69, z - 0.36), V(x + dx + 0.045, y + 0.69, z + 0.36), 0.045, 0.08)
        # a bench under the windows: a split log on two stones
        m.beam(wd, V(-4.4, y + 0.44, hz + 0.32), V(-2.4, y + 0.44, hz + 0.32), 0.34, 0.07)
        for x in (-4.1, -2.7):
            b.box("alp_d", (x - 0.12, y - 0.02, hz + 0.18), (x + 0.12, y + 0.405, hz + 0.46), "-y+y")
        # the firewood, stacked under the eaves
        F, W = side(1.15, 4.75, hz, hz + 0.42, "S")
        g = R["logs"]
        n, tops = (6, (0.84, 0.90, 0.80, 0.92, 0.88, 0.76, 0.70)) if lod == 0 else (3, (0.84, 0.85, 0.85, 0.72))
        for i in range(n):
            u0, u1 = W * i / n, W * (i + 1) / n
            a = 0.6 * (i % 2)
            m.poly([F.P(u0, y, 0), F.P(u1, y, 0), F.P(u1, y + tops[i + 1], 0), F.P(u0, y + tops[i], 0)], [g.uv(a, 0), g.uv(a + W / n, 0), g.uv(a + W / n, tops[i + 1]), g.uv(a, tops[i])], F.n)
            m.quad(wd, F.P(u0, y + tops[i], 0), F.P(u1, y + tops[i + 1], 0), F.P(u1, y + tops[i + 1], -0.42), F.P(u0, y + tops[i], -0.42), UP)
        for u, sg, t in ((0, -1, tops[0]), (W, 1, tops[-1])):
            m.quad(wd, F.P(u, y, 0), F.P(u, y, -0.42), F.P(u, y + t, -0.42), F.P(u, y + t, 0), F.eu * sg)
    return m


GRASS, DRY, GRAVEL = (0.09, 0.10, 0.045), (0.24, 0.21, 0.11), (0.26, 0.24, 0.20)
MODELS = {  # name -> build(regions, the level of detail: 0 full, 1 mid, 2 far)
    "church_0": church_0, "church_1": church_1, "chapel": chapel, "chapel_1": chapel_1, "chapel_2": chapel_2, "stavechurch": stavechurch, "town_gate": town_gate, "town_wall_0": town_wall(0), "town_wall_1": town_wall(1), "town_tower": town_tower, "church_2": church_2, "abbey": abbey, "chateau": chateau, "refuge": refuge}
# The flat-coloured models these replace: their bounds (min, max); the two new churches' and chapels' are their pattern's.
OLD = {"church_0": ((-10.1, 0.0, -3.65), (8.63, 22.6, 3.65)), "church_1": ((-9.7, 0.0, -3.65), (8.63, 14.3, 3.65)), "chapel": ((-2.4, 0.0, -3.3), (2.4, 8.27, 3.3)),
       "stavechurch": ((-5.5, 0.0, -4.0), (5.5, 18.94, 4.0)), "abbey": ((-9.0, 0.0, -8.6), (11.59, 24.3, 5.45)), "chateau": ((-9.7, 0.0, -5.1), (9.7, 14.5, 6.09)),
       "town_gate": ((-2.12, 0.0, -7.4), (2.12, 11.3, 7.4)), "refuge": ((-6.5, 0.0, -4.1), (8.3, 8.12, 5.7))}
OLD["church_2"], OLD["chapel_1"], OLD["chapel_2"] = OLD["church_1"], OLD["chapel"], OLD["chapel"]
VIEWS = {
    "church_1": ("church_1, 24 m away", [("church_1", 0, 0, -20)], (-0.5, 0, 5.6), -90, 24.0, 30, (5.5, -7.5), DRY),
    "church_1b": ("church_1 from the east, 20 m", [("church_1", 0, 0, -75)], (0, 0, 5.2), -90, 20.0, 24, None, DRY),
    "church_0": ("church_0, 30 m away", [("church_0", 0, 0, -22)], (-0.5, 0, 9.0), -90, 30.0, 26, (5.5, -7.5), GRASS),
    "chapel": ("chapel, 14 m away", [("chapel", 0, 0, -32)], (0, 0, 3.7), -90, 14.0, 30, (2.8, -3.6), GRASS),
    "chapel_1": ("chapel_1, 14 m away", [("chapel_1", 0, 0, -32)], (0, 0, 3.7), -90, 14.0, 30, (2.8, -3.6), DRY),
    "chapel_2": ("chapel_2, 14 m away", [("chapel_2", 0, 0, -32)], (0, 0, 4.0), -90, 14.0, 28, (2.8, -3.6), GRASS),
    "stavechurch": ("stavechurch, 24 m away", [("stavechurch", 0, 0, -32)], (0, 0, 7.8), -90, 24.0, 28, (4.5, -6.0), GRASS),
    "town_gate": ("town_gate from the road, 22 m", [("town_gate", 0, 0, 90)], (0, 0, 5.0), -90, 22.0, 30, (3.4, -4.0), GRAVEL),
    "town_wall": ("town_gate with its wall and a tower, from outside, 34 m", [("town_gate", 0, 0, 90)] + [("town_wall_%d" % (i % 2), 12.35 + 6 * i, 0, 0) for i in range(3)] + [("town_wall_%d" % (i % 2), -12.35 - 6 * i, 0, 0) for i in range(3)] + [("town_tower", 24.35, 0, 0), ("town_tower", -27.35, 0, 0)], (3, 0, 4.4), -90, 34.0, 24, (3.4, -4.0), DRY),
    "town_wallin": ("town_wall from inside the town, 16 m", [("town_gate", 0, 0, -90)] + [("town_wall_%d" % (i % 2), 12.35 + 6 * i, 0, 180) for i in range(3)] + [("town_tower", 24.35, 0, 180)], (12, 0, 4.0), -100, 16.0, 24, (9, -4.0), DRY),
    "town_far": ("town_wall_far, town_tower_far, _mid, 70 m", [("town_gate_far", 0, 0, 90)] + [("town_wall_%d_far" % (i % 2), 12.35 + 6 * i, 0, 0) for i in range(3)] + [("town_tower_far", 24.35, 0, 0), ("town_tower_mid", -13, 0, 0)], (3, 0, 4.4), -90, 70.0, 50, None, DRY),
    "town_gate2": ("town_gate, 11 m, to one side", [("town_gate", 0, 0, 65)], (-1, 0, 3.6), -90, 11.0, 22, None, GRAVEL),
    "church_2": ("church_2, 26 m away", [("church_2", 0, 0, 22)], (0, 0, 6.6), -90, 26.0, 29, (3.5, -7.0), GRASS),
    "church_2b": ("church_2 from the south-east, 24 m", [("church_2", 0, 0, -40)], (0, 0, 5.4), -90, 24.0, 28, None, GRASS),
    "abbey": ("abbey, 34 m away", [("abbey", 0, 0, -28)], (0.5, 0, 9.5), -90, 34.0, 26, (3.0, -10.0), DRY),
    "abbeyb": ("abbey from the east, 30 m", [("abbey", 0, 0, -80)], (0, 0, 8.5), -90, 30.0, 24, None, DRY),
    "chateau": ("chateau, 30 m away", [("chateau", 0, 0, -24)], (0, 0, 6.0), -90, 30.0, 32, (4.0, -9.0), DRY),
    "refuge": ("refuge, 20 m away", [("refuge", 0, 0, -26)], (0, 0, 3.8), -90, 20.0, 34, (4.0, -7.0), GRASS),
    "mid": ("the _mid twins, 60 m away: church_0, chapel, church_1, chapel_1, stavechurch, chapel_2", [("church_0_mid", -30, 4, -22), ("chapel_mid", -16, -6, -30), ("church_1_mid", -3, 4, -22), ("chapel_1_mid", 11, -6, -30), ("stavechurch_mid", 22, 4, -30), ("chapel_2_mid", 34, -6, -30)],
            (2, 0, 8.0), -90, 60.0, 27, None, GRASS),
    "mid2": ("the _mid twins, 60 m away: abbey, town_gate, church_2, refuge, chateau", [("abbey_mid", -29, 4, -22), ("town_gate_mid", -9, 0, 75), ("church_2_mid", 10, 4, -18), ("refuge_mid", 22, -9, -25), ("chateau_mid", 34, 8, -18)], (1, 0, 8.0), -90, 60.0, 27, None, GRASS),
    "far": ("the _far twins, 120 m away: the same", [("church_0_far", -30, 4, -22), ("chapel_far", -16, -6, -30), ("church_1_far", -3, 4, -22), ("chapel_1_far", 11, -6, -30), ("stavechurch_far", 22, 4, -30), ("chapel_2_far", 34, -6, -30)],
            (2, 0, 8.0), -90, 120.0, 54, None, GRASS),
    "far2": ("the _far twins, 120 m away: the same", [("abbey_far", -29, 4, -22), ("town_gate_far", -9, 0, 75), ("church_2_far", 10, 4, -18), ("refuge_far", 22, -9, -25), ("chateau_far", 34, 8, -18)], (1, 0, 8.0), -90, 120.0, 54, None, GRASS),
}


# ----------------------------------------------------------------------------------------------
# export, check, views
# ----------------------------------------------------------------------------------------------
BUDGET = (8000, 1500, 120)
SUF = ("", "_mid", "_far")


def lods(name):
    """Its levels of detail (the town's wall is laid in one piece with the land's tiles: in full, or far)."""
    return (0, 2) if name.startswith("town_wall") else (0, 1, 2)


def foot_of(name):
    """How far a model runs on below the ground: the town's wall is laid along slopes."""
    return WALL_FOOT if name.startswith("town_") else FOOT


def deliver(name, lod, R):
    m = MODELS[name](R, lod)
    lo = min(v[1] for v in m.verts)
    if abs(lo + foot_of(name)) > 1e-6:
        raise SystemExit("%s%s: lowest point %g" % (name, SUF[lod], lo))
    if len(m.tris) > BUDGET[lod]:
        print("OVER BUDGET: %s%s: %d triangles" % (name, SUF[lod], len(m.tris)))
    bp.export_model(name + SUF[lod], ATLAS, m)


def check(names=None):
    bad = []
    mean = np.array(bp.atlas_mean_linear(ATLAS))
    for base in names or MODELS:
        for lod in lods(base):
            name = base + SUF[lod]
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
            ok(tris <= BUDGET[lod], "triangles %d <= %d" % (tris, BUDGET[lod]))
            ok(np.isfinite(pos).all() and np.isfinite(nrm).all() and np.isfinite(uv).all(), "finite")
            ok(j["materials"][0]["name"] == "plant:" + ATLAS, "material name")
            bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
            ok(np.abs(bcf[:3] - mean).max() < 2e-3, "baseColorFactor")
            ok(abs(pos[:, 1].min() + foot_of(base)) < 1e-4, "foot at y = %g (%g)" % (-foot_of(base), pos[:, 1].min()))
            ok(uv.min() >= 0 and uv.max() <= 1, "uv range %g..%g" % (uv.min(), uv.max()))
            ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
            t = pos[idx.reshape(-1, 3)].astype(np.float64)
            gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ar = np.linalg.norm(gn, axis=1)
            ok((ar > 1e-11).all(), "no degenerate triangles (%d)" % (ar <= 1e-11).sum())
            back = ((gn * nrm[idx.reshape(-1, 3)].sum(1)).sum(1) <= 0).sum()
            if back and os.environ.get('ZF'):
                bi = np.nonzero((gn * nrm[idx.reshape(-1, 3)].sum(1)).sum(1) <= 0)[0][:6]
                print('      back', t[bi].round(3).tolist(), nrm[idx.reshape(-1, 3)[bi]].round(2).tolist())
            ok(back == 0, "normals agree with winding (%d)" % back)
            zf = coplanar(t, gn, ar)
            ok(zf < 0.15, "faces lying in one another (%.3f sq m)" % zf)
            lo, hi = pos.min(0), pos.max(0)
            print("%-18s tris %4d  verts %5d  min %s  max %s" % (name, tris, len(pos), [round(float(v), 2) for v in lo], [round(float(v), 2) for v in hi]))
            if lod == 0 and base in OLD:
                print("%-18s %s  min %s  max %s" % ("", "the old one:       ", list(OLD[base][0]), list(OLD[base][1])))
    for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
        p = os.path.join(TEX, ATLAS + suf)
        if not (os.path.exists(p) and Image.open(p).size == (S, S)):
            bad.append("texture " + suf)
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


def coplanar(t, gn, ar, eps=0.004):
    """Square metres of triangles that lie on one another facing the same way: they would flicker."""
    n = gn / np.maximum(ar, 1e-12)[:, None]
    d = (n * t[:, 0]).sum(1)
    groups = {}
    for i in range(len(t)):
        if ar[i] > 2e-4:
            groups.setdefault(tuple(np.round(n[i], 2) + 0.0), []).append(i)
    tot = 0.0
    for key, ids in groups.items():
        if len(ids) < 2:
            continue
        a = int(np.argmin(np.abs(key)))
        e1 = unit(np.cross(np.array(key), np.eye(3)[a]))
        e2 = np.cross(np.array(key), e1)
        ids = sorted(ids, key=lambda i: d[i])
        q = [np.stack([t[i] @ e1, t[i] @ e2], 1) for i in ids]
        lo, hi = np.array([x.min(0) for x in q]), np.array([x.max(0) for x in q])
        dd = d[ids]
        for x in range(len(ids)):
            y1 = np.searchsorted(dd, dd[x] + eps)
            if y1 <= x + 1:
                continue
            ys = np.arange(x + 1, y1)
            hit = ys[((lo[ys] < hi[x] - 1e-4) & (hi[ys] > lo[x] + 1e-4)).all(1)]
            for y in hit:
                A, C = [tuple(p) for p in q[x]], [tuple(p) for p in q[y]]
                ccw = lambda T: T if (T[1][0] - T[0][0]) * (T[2][1] - T[0][1]) - (T[1][1] - T[0][1]) * (T[2][0] - T[0][0]) > 0 else T[::-1]  # noqa: E731
                c = clip_convex(ccw(A), ccw(C))
                if len(c) >= 3:
                    s = abs(sum(p[0] * r[1] - r[0] * p[1] for p, r in zip(c, c[1:] + c[:1]))) / 2
                    if s > 2e-4:
                        tot += s
                        if os.environ.get("ZF"):
                            print("      zf %.4f at %s n %s" % (s, t[ids[x]].mean(0).round(2), np.round(n[ids[x]], 2)))
    return tot


def load(name, x=0.0, y=0.0, rot=0.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    for ob in [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]:
        ob.location.x += x
        ob.location.y += y
        ob.rotation_mode = "XYZ"
        ob.rotation_euler.z += rot
        for mt in ob.data.materials:
            bb.atlas_material(mt, ATLAS)
            mt.use_backface_culling = True
    bpy.context.view_layer.update()




def view(path, items, target, az, dist, lens=35, pole=None, ground=GRASS, res=(900, 640), sun=(52, -30), samples=None, eye=1.5):
    """Daylight, the camera at a rider's eye height `dist` from the target. items: (name, x, y, degrees) in Blender's axes
    (the model's +Z is Blender's -Y)."""
    import bpy
    bp.reset_scene()
    for it in items:
        load(it[0], it[1], it[2], math.radians(it[3]))
    if pole:
        ref_post(*pole)
    sc = bb.stage(res, ground, samples=samples or 16, sun=sun)
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 2
    el = math.degrees(math.asin(max(-1.0, min(1.0, (eye - target[2]) / dist))))
    bb.camera(sc, target, az, el, dist, lens)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("rendered", path)


def lineup(out, only=None):
    prev = "/tmp/prev-churches"
    os.makedirs(prev, exist_ok=True)
    tiles_ = []
    for key, (label, items, target, az, dist, lens, pole, ground) in VIEWS.items():
        p = os.path.join(prev, key + ".png")
        if only is None or key in only:
            view(p, items, target, az, dist, lens, pole, ground)
        if os.path.exists(p):
            im = Image.open(p).convert("RGB")
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, im.width, 30], fill=(20, 22, 20))
            d.text((10, 15), label + ("   (pole: 1.75 m)" if pole else ""), fill=(240, 240, 230), font=font(19), anchor="lm")
            tiles_.append(im)
    if not tiles_:
        return
    w, h = tiles_[0].size
    sheet_ = Image.new("RGB", (3 * w, ((len(tiles_) + 2) // 3) * h), (20, 22, 20))
    for i, im in enumerate(tiles_):
        sheet_.paste(im, ((i % 3) * w, (i // 3) * h))
    sheet_.save(out, quality=88)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    steps_ = [a for a in args if a in ("textures", "models", "check", "lineup")] or ["textures", "models", "check"]
    names = [a for a in args if a in MODELS] or list(MODELS)
    only = [a for a in args if a in VIEWS] or None
    out = next((a for a in args if a.endswith(".jpg")), "/tmp/prev-churches/churches-lineup.jpg")
    os.makedirs(TEX, exist_ok=True)
    if "textures" in steps_ or "models" in steps_:
        atl = paint()
        R = atl.pack()
        if "textures" in steps_:
            atl.write()
        if "models" in steps_:
            for name in names:
                for lod in lods(name):
                    deliver(name, lod, R)
    if "check" in steps_ and not check(names):
        sys.exit(1)
    if "lineup" in steps_:
        lineup(out, only)


if __name__ == "__main__":
    main()
