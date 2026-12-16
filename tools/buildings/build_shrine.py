# build_shrine.py - the landmark buildings of the cherry blossom valley, and the rainforest's house, textured:
#
#     pagoda     a small five-storey pagoda (goju-no-to) of the size of Kaijusen-ji's or Muro-ji's (about 18 m): a
#                cut-stone podium with a step in each face, three bays square, bengara-red timber gone dull with
#                the weather and white shikkui plaster, plank doors in the middle bays and green lattice windows
#                (renji-mado) beside them, bracket courses under each of the five roofs, the roofs of grey
#                hongawara (pan tiles under half-round cover tiles) with eaves that lift at the corners, the red
#                rafters' white ends showing under them, hip ridges ending in onigawara with a wind bell under
#                each corner, a railed gallery round each upper storey, and a bronze sorin: dew basin, bowl, nine
#                rings, the water flame, the jewel.
#     temple     a temple's main hall (hondo), five bays by three: a podium of cut granite with stone steps up
#                its front, a raised timber floor with a railed veranda all round it on short posts, round red
#                columns, white plaster, the middle doors open on the dark hall, lattice shutters either side of
#                them and lattice windows in the end bays, timber steps with bronze-capped newels and an
#                offering box at their head, a great hip-and-gable (irimoya) roof of hongawara curving up to its
#                corners, lattice in its gables under curved barge boards, ridges stacked high with onigawara.
#     longhouse  the Rainforest's house (Costa Rica: the Bribri and Cabecar country of Talamanca): a long house
#                on hardwood stilts above the wet ground, a floor and walls of split chonta palm lashed to
#                rails, a steep hipped roof of suita palm thatch laid in shaggy courses, grey and mossy, its
#                ridge roll held down by crossed poles, an open veranda along the front under the eave with a
#                hammock, a notched log for a stair, washing on a line, plantains hung to ripen, a dugout canoe
#                and firewood kept dry under the floor.
#
# pagoda and temple share the atlas `shrine`; longhouse has its own (`longhouse`) and, being a village house, a
# lighter "_mid" twin. All have a flat-coloured "_far" twin. Built with build_buildings.py's kit and
# build_japan.py's ridges and onigawara (imported; neither file is changed), with the same conventions: Y up,
# metres, origin at the base centre on the ground, the front towards +Z; one mesh / one primitive per .glb with
# POSITION, NORMAL, TEXCOORD_0, material "plant:<atlas>", no images embedded; DirectX normal maps. The stone and
# the stilts run on 0.8 m below y = 0 (the game sinks them a little and the ground is never quite level).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_shrine.py              # textures + models + previews + check
#     python3 -I tools/buildings/build_shrine.py textures     # only the atlases
#     python3 -I tools/buildings/build_shrine.py models       # only the .glb files
#     python3 -I tools/buildings/build_shrine.py previews     # only the preview renders
#     python3 -I tools/buildings/build_shrine.py close        # close views into /tmp/prev-shrine
#     python3 -I tools/buildings/build_shrine.py lineup       # /tmp/prev-variants/landmarks-shrine.png
#     python3 -I tools/buildings/build_shrine.py check        # verify the written files
#     python3 -I tools/buildings/build_shrine.py temple ...   # any step, only for that building
#
# Output (relative to the repo root):
#     game/assets/models/{pagoda,temple,longhouse}.glb, their _far.glb, longhouse_mid.glb
#     game/assets/plants/textures/{shrine,longhouse}_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/{pagoda,temple,longhouse}.png
#
# Everything is procedural with fixed seeds, so the build is deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
import build_buildings as bb  # noqa: E402
sys.path.insert(0, HERE)  # (first again: tools/plants has a build_japan.py of its own, the valley's plants)
import build_japan as bj  # noqa: E402,F401
from build_buildings import Atlas, Far, Layer, Mesh, V, Wall, boards, clip_convex, cracks, end_grain, foot, lathe, log_ends, mix, palette, plaster, streaks  # noqa: E402
from build_japan import KAWARA, LICHEN, MOSS, MOSS2, band, bar3, lerp, mark, oni, put_wood, ridge_run, stonework, wood  # noqa: E402
from build_plants import blur, rgb, smoothstep, unit  # noqa: E402

TEX, PREV, MODEL_DIR = bp.TEX, bp.PREV, bp.MODEL_DIR
FOOT = 0.8
UP = V(0, 1, 0)
LIMIT, MID_LIMIT = 8000, 1500
KP, KE = 0.30, 0.25  # hongawara: the cover tiles' spacing, and how much of a tile's length shows
ONE = lambda L: np.ones_like(L.hgt)  # noqa: E731

VERM = (rgb(122, 38, 27), rgb(182, 68, 40), 0.10, rgb(152, 128, 114))  # bengara red on timber: dark, light, how grey, the grey
VERM_D = (rgb(70, 26, 20), rgb(112, 44, 30), 0.0, rgb(120, 110, 100))  # the same in shadow (reveals, the under side of things)
BARE = (rgb(92, 72, 54), rgb(150, 124, 94), 0.35, rgb(150, 144, 132))  # bare timber, trodden or rained on
SHIK = (rgb(233, 229, 215), rgb(210, 206, 191))  # white plaster
ROKU = rgb(62, 108, 84)  # the green of a lattice window's bars
GRANITE = [rgb(150, 146, 136), rgb(132, 129, 121), rgb(164, 159, 146), rgb(120, 118, 112), rgb(142, 134, 120), rgb(156, 153, 146)]
BRONZE_D, BRONZE_L, VERDIGRIS = rgb(52, 46, 36), rgb(108, 92, 58), rgb(92, 138, 120)

# The four sides of a building, from the front round by the right: (along the wall, out of it).
SIDES = [(V(1, 0, 0), V(0, 0, 1)), (V(0, 0, -1), V(1, 0, 0)), (V(-1, 0, 0), V(0, 0, -1)), (V(0, 0, 1), V(-1, 0, 0))]


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def paint_hongawara(L, ncol, nrow, moss=0.5):
    """Temple tiles, the eave at the bottom: broad shallow pans with a half-round cover tile over each joint, so
    the roof is ribbed from eave to ridge. Tiles across and up it exactly, so it can be laid end to end."""
    cx, fx = np.floor(L.X / KP).astype(int) % ncol, (L.X / KP) % 1.0
    ry, fy = np.floor(L.Y / KE).astype(int) % nrow, (L.Y / KE) % 1.0
    rnd = L.rng.random((nrow, ncol, 3)).astype(np.float32)[ry, cx]
    rr = np.clip(1 - ((fx - 0.5) / 0.23) ** 2, 0, 1)
    roll = np.sqrt(rr)  # the cover tile's round back
    on = smoothstep(0.0, 0.12, rr)
    pan = 1 - on
    big, fine = L.noise(0.6, beta=2.0), L.noise(0.02, beta=1.0)
    col = palette(KAWARA, rnd[..., 0]) * (1 + 0.10 * (rnd[..., 1] - 0.5) + 0.05 * big + 0.04 * fine)[..., None]
    lip = smoothstep(0.86, 1.0, fy)
    col = col * ((0.70 + 0.42 * roll * on) * (1 - 0.45 * lip * (0.4 + 0.6 * on)) * (1 + 0.12 * smoothstep(0.10, 0.0, fy) * on))[..., None]
    col = col * (1 - 0.35 * pan * smoothstep(0.12, 0.0, np.abs(np.abs(fx - 0.5) - 0.25)))[..., None]  # the dark where a cover tile meets the pan
    hgt = 0.060 * roll * on + 0.012 * (1 - fy) * (0.5 + 0.5 * on) - 0.006 * pan * np.sin(np.clip((fx + 0.5) % 1.0, 0, 1) * math.pi)
    L.put(ONE(L), col, hgt, 0.58 + 0.08 * fine.clip(-1, 1), 1 - 0.35 * pan - 0.2 * lip)
    L.tint(pan * smoothstep(-0.6, 1.4, L.noise(0.05, 1.5, 1.6)), rgb(54, 56, 58), 0.3)  # where the water runs
    li = smoothstep(1.2, 2.0, L.noise(0.35, beta=2.2) + 0.5 * L.noise(0.03, beta=1.2))
    L.tint(li * on, LICHEN, 0.42)
    ms = smoothstep(0.9, 1.7, L.noise(0.5, beta=2.2) + 0.8 * pan - 0.4 + 0.6 * L.noise(0.04, beta=1.3)) * moss
    L.tint(ms, MOSS, 0.75)
    L.hgt += 0.006 * ms
    L.rough = np.clip(L.rough + 0.35 * np.maximum(ms, li), 0, 1)


def paint_door(L, x0, y0, x1, y1, seed, leaves=2):
    """Plank doors painted red: boards, cross rails with their rows of nail heads, a ring to pull each by."""
    D = Layer(L.wm, L.hm, L.ppm, 7000 + seed)
    mt, _ = boards(D, False, 0.16, VERM[0] * 0.9, VERM[1] * 0.9, 0.004, 0.12, VERM[3], 0.2, phase=-x0)
    m = L.rect(x0, y0, x1, y1, 0.6)
    L.put(m, mt[0], mt[1] - 0.004, mt[2], 0.95)
    rails = np.zeros_like(L.hgt)
    studs = []
    for yy in np.linspace(y0, y1, 5)[1:-1]:
        rails = np.maximum(rails, L.rect(x0, yy - 0.04, x1, yy + 0.04, 0.6))
        studs += [(x, yy, 0.016) for x in np.arange(x0 + 0.08, x1 - 0.04, 0.16)]
    L.shade(np.clip(blur(rails, 1.5) - rails, 0, 1) * m, 0.4, 0.2)
    L.put(rails * m, mt[0] * 0.92, 0.01, 0.75)
    L.put(L.discs(studs, 0.8) * m, BRONZE_D, 0.016, 0.45)
    for i in range(1, leaves):
        xm = x0 + (x1 - x0) * i / leaves
        L.shade(L.rect(xm - 0.007, y0, xm + 0.007, y1, 0.5), 0.6)
        for sg in (-1, 1):
            L.put(L.discs([(xm + sg * 0.09, y0 + 0.48 * (y1 - y0), 0.035)], 0.8), BRONZE_D * 1.2, 0.012, 0.4)
            L.put(L.discs([(xm + sg * 0.09, y0 + 0.48 * (y1 - y0), 0.018)], 0.8), BRONZE_L, 0.016, 0.4)
    L.tint(m * smoothstep(0.7, 0.0, L.Y - y0) * (0.4 + 0.6 * smoothstep(-0.5, 1.2, L.noise(0.2, 0.6, 1.6))), VERM[3], 0.55)  # the paint gone at the foot
    L.shade(m * (1 - L.rect(x0 + 0.012, y0 + 0.01, x1 - 0.012, y1 - 0.012, 0.8)), 0.5)


def paint_lattice(L, x0, y0, x1, y1, pitch=0.15, bar=0.036, fr=0.055):
    """A lattice shutter (shitomi): a dark grid of bars over whitened boards, in a frame."""
    m = L.rect(x0, y0, x1, y1, 0.6)
    L.put(m, np.asarray(rgb(206, 198, 176), np.float32) * (0.92 + 0.07 * L.noise(0.3, beta=2.0))[..., None], -0.012, 0.8, 0.8)
    fx, fy = (L.X - x0 - fr) % pitch, (L.Y - y0 - fr) % pitch
    bars = np.maximum(1 - smoothstep(bar / 2 - 0.006, bar / 2 + 0.004, np.minimum(fx, pitch - fx) + 0.0), 1 - smoothstep(bar / 2 - 0.006, bar / 2 + 0.004, np.minimum(fy, pitch - fy)))
    edge = 1 - L.rect(x0 + fr, y0 + fr, x1 - fr, y1 - fr, 0.6)
    bars = np.maximum(bars, edge) * m
    L.shade(np.clip(blur(bars, 1.4) - bars, 0, 1) * m, 0.45, 0.3)
    L.put(bars, np.asarray(rgb(74, 34, 26), np.float32) * (1 + 0.12 * L.noise(0.05, 0.5, 1.2))[..., None], 0.006, 0.7, 1.0)
    L.tint(m * smoothstep(0.5, 0.0, L.Y - y0) * smoothstep(-0.5, 1.0, L.noise(0.3, beta=2.0)), rgb(140, 128, 110), 0.4)


def paint_elev(L, xs, kinds, vv, seed, colw=0.30, bt=(0.12, 0.14, 0.20)):
    """A hall's wall as an elevation: posts at xs, between them what `kinds` says; vv = the heights of the ground
    sill's top, the window sill's top (koshi-nageshi), the door head (uchinori-nageshi)."""
    W, H = L.wm, L.hm
    sill, koshi, uchi = vv
    L.mat(ONE(L), plaster(L, *SHIK, feat=0.9, bump=0.002, wave=0.003))
    L.tint(smoothstep(0.2, 1.6, L.noise(0.7, beta=2.0)), rgb(178, 174, 160), 0.22)
    sk = streaks(L)
    L.tint(smoothstep(0.1, 1.5, sk) * smoothstep(0.3, H, L.Y), rgb(122, 118, 106), 0.2)  # the rain's grime down the plaster
    pat = smoothstep(2.3, 2.55, L.noise(0.5, beta=2.6) + 0.2 * L.noise(0.05, beta=1.5))  # a patch fallen to the earth coat
    L.put(pat, np.asarray(rgb(170, 140, 100), np.float32) * (1 + 0.08 * L.noise(0.02, beta=1.0))[..., None], -0.006, 0.95)
    L.shade(np.clip(blur(pat, 1.2) - pat, 0, 1), 0.3)
    L.shade(cracks(L, max(2, int(W / 2)), 0.4, 0.004, region=(0, koshi, W, H)), 0.2)
    wv, wh = wood(L, False, VERM), wood(L, True, VERM)
    bands = [(-1, sill), (koshi - bt[0], koshi), (uchi, uchi + bt[1]), (H - bt[2], H + 1)]
    tm = sum(L.rect(-1, a, W + 1, b) for a, b in bands)
    for x in xs:
        tm = np.maximum(tm, L.rect(x - colw / 2, 0, x + colw / 2, H))
    L.shade(blur(np.clip(tm, 0, 1), 2.5), 0.3, 0.4)
    for a, b in bands:
        put_wood(L, L.rect(-1, a, W + 1, b, 0.6), wh, 0.014)
        L.shade(L.rect(-1, a - 0.03, W + 1, a, 1.5), 0.35, 0.3)
    feats = []
    for i, ((x0, x1), kind) in enumerate(zip(zip(xs, xs[1:]), kinds)):
        a, b = x0 + colw / 2, x1 - colw / 2
        if kind == "renji":  # a window of upright green bars, dark behind
            wa, wb = a + min(0.16, (b - a) * 0.12), b - min(0.16, (b - a) * 0.12)
            fr = 0.06
            put_wood(L, L.rect(wa, koshi, wb, uchi, 0.6), wv, 0.012)
            ia, ib, ja, jb = wa + fr, wb - fr, koshi + fr, uchi - fr
            inner = L.rect(ia, ja, ib, jb, 0.6)
            L.put(inner, rgb(18, 20, 18), -0.03, 0.9, 0.45)
            n = max(3, int(round((ib - ia) / 0.085)))
            p = (ib - ia) / n
            bars = inner * (((L.X - ia) % p) > p * 0.22) * (((L.X - ia) % p) < p * 0.78)
            L.put(bars, ROKU * (0.82 + 0.2 * L.noise(0.03, 0.5, 1.2) + 0.25 * smoothstep(ja, jb, L.Y))[..., None], 0.0, 0.7, 0.85)
            feats.append(("renji", wa, koshi, wb, uchi))
        elif kind == "door":  # plank doors, shut
            da, db = a + 0.04, b - 0.04
            paint_door(L, da, sill, db, uchi, seed + i)
            feats.append(("door", da, sill, db, uchi))
        elif kind == "open":  # the doors folded back: the dark of the hall, a little gold far inside
            m = L.rect(a, sill, b, uchi, 0.6)
            xm = (a + b) / 2
            g = np.exp(-(((L.X - xm) / 0.42) ** 2 + ((L.Y - sill - 0.95) / 0.5) ** 2))
            c = mix(rgb(13, 11, 10), rgb(120, 88, 34), 0.55 * g * (0.6 + 0.4 * np.sin(L.X * 46) * np.sin(L.Y * 31)))
            L.put(m, c * (1 + 0.2 * L.noise(0.3, beta=2.0))[..., None], -0.03, 0.9, 0.4)
            L.put(m * L.rect(a, sill, b, sill + 0.22, 3.0), rgb(40, 30, 24), -0.02, 0.8)  # the floor running in
            feats.append(("open", a, sill, b, uchi))
        elif kind == "shitomi":  # lattice shutters, one over the other
            paint_lattice(L, a, sill, b, koshi - bt[0])
            paint_lattice(L, a, koshi, b, uchi)
            feats.append(("shitomi", a, sill, b, uchi))
    for x in xs:
        put_wood(L, L.rect(x - colw / 2, -1, x + colw / 2, H + 1, 0.6), wv, 0.018)
    # The weather: the red bleached and peeling low down, where the rain splashes back off the stone; dust.
    low = smoothstep(0.75, 0.0, L.Y) * smoothstep(-0.8, 1.0, L.noise(0.15, 0.5, 1.6))
    L.tint(low * np.clip(tm, 0, 1), VERM[3], 0.6)
    foot(L, rgb(110, 98, 78), 0.4, 0.4, green=rgb(86, 102, 56))
    L.shade(smoothstep(H - 0.7, H, L.Y), 0.22, 0.45)  # under the eaves
    return feats


def paint_strip(atl, key, wm, hm, ppm, seed, spec, horiz=True, k=1.0):
    L = Layer(wm, hm, ppm, seed)
    wd = wood(L, horiz, spec)
    L.put(ONE(L), wd[0] * k, wd[1], wd[2])
    atl.add(key, L)
    return L


def shrine_paint(atl):
    s = 500
    L = Layer(7 * KP, 9 * KE, 88, s + 1)
    paint_hongawara(L, 7, 9, 0.5)
    atl.add("roof", L)
    L = Layer(0.54, 0.08, 100, s + 2)  # the tiles' butts
    L.put(ONE(L), np.asarray(KAWARA[2], np.float32) * (0.75 + 0.1 * L.noise(0.05, beta=1.0))[..., None], 0.0, 0.6)
    L.shade(smoothstep(0.03, 0.0, L.Y), 0.5)
    atl.add("tedge", L)
    # The eave tiles' ends, cut out: a round boss closing each cover tile, the pans' curved lips between.
    L = Layer(6 * KP, 0.12, 110, s + 3)
    fx = (L.X / KP) % 1.0
    d = np.hypot((fx - 0.5) * KP, L.Y - 0.064)
    boss = np.clip((0.058 - d) * L.ppm + 0.5, 0, 1)
    apron = np.clip((L.Y - (0.060 - 0.022 * np.cos(fx * 2 * math.pi))) * L.ppm + 0.5, 0, 1)
    L.put(ONE(L), np.asarray(KAWARA[0], np.float32) * (0.74 + 0.08 * L.noise(0.05, beta=1.2))[..., None], 0.0, 0.5)
    L.put(boss, np.asarray(KAWARA[1], np.float32) * (0.80 + 0.3 * smoothstep(0.058, 0.036, d) - 0.25 * smoothstep(0.026, 0.014, d) + 0.25 * smoothstep(0.014, 0.0, d))[..., None],
          0.012 * smoothstep(0.058, 0.04, d), 0.5)
    L.shade(smoothstep(0.08, 0.11, L.Y) * (1 - boss), 0.35)
    L.tint(smoothstep(0.8, 1.8, L.noise(0.2, 0.05, 1.5)), MOSS, 0.35)
    L.a = np.maximum(boss, apron).astype(np.float32)
    atl.add("noki", L)
    # Under the tiles' edge: the eave board, and the rafters' ends below it painted white, cut out between them.
    L = Layer(6 * KP, 0.16, 110, s + 4)
    wd = wood(L, True, VERM)
    L.put(ONE(L), wd[0] * 0.95, wd[1], wd[2])
    fx = (L.X / KP) % 1.0
    end = (np.abs(fx - 0.5) < 0.17) & (L.Y < 0.105)
    L.put(end.astype(np.float32), np.asarray(rgb(214, 204, 178), np.float32) * (0.9 + 0.1 * L.noise(0.03, beta=1.0))[..., None], 0.004, 0.8)
    L.shade(smoothstep(0.125, 0.105, L.Y) * (L.Y > 0.105), 0.4)
    L.tint(smoothstep(0.4, 1.6, L.noise(0.3, 0.05, 1.6)), rgb(120, 112, 100), 0.3)
    L.a = np.maximum(end, L.Y >= 0.105).astype(np.float32)
    atl.add("fascia", L)
    # The eaves from below: red rafters, whitened boards between them.
    L = Layer(6 * KP, 2.3, 56, s + 5)
    L.put(ONE(L), np.asarray(rgb(206, 198, 178), np.float32) * (0.9 + 0.08 * L.noise(0.4, beta=2.0))[..., None], 0.0, 0.85)
    fx = (L.X / KP) % 1.0
    raf = 1 - smoothstep(0.15, 0.19, np.abs(fx - 0.5))
    L.shade(np.clip(1 - smoothstep(0.17, 0.30, np.abs(fx - 0.5)) - raf, 0, 1), 0.4, 0.4)
    wd = wood(L, False, VERM)
    L.put(raf, wd[0] * 0.9, 0.05, 0.75)
    L.tint(smoothstep(0.6, 1.8, L.noise(0.4, beta=2.0)), rgb(110, 104, 92), 0.25)
    L.shade(smoothstep(0.5, 2.3, L.Y), 0.35, 0.5)  # darker in towards the wall
    atl.add("soffit", L)
    # The bracket courses (kumimono) under an eave, as two bands that step out: bearing blocks and bracket arms
    # in red, white plaster between them, deep shadow under.
    for i, key in enumerate(("kumi1", "kumi2")):
        L = Layer(1.8, 0.30, 90, s + 6 + i)
        L.put(ONE(L), np.asarray(SHIK[1], np.float32) * (0.62 + 0.08 * L.noise(0.2, beta=2.0))[..., None], -0.02, 0.9, 0.55)
        wd = wood(L, True, VERM)
        p = 0.60
        fx = ((L.X + (0.3 if i else 0.0)) % p) / p
        arm = (np.abs(fx - 0.5) < (0.36 if i == 0 else 0.44)) & (L.Y > 0.07) & (L.Y < 0.19)  # the bracket arm, its ends curved up
        arm &= L.Y > 0.07 + 0.05 * smoothstep(0.26, 0.42, np.abs(fx - 0.5))
        blk = np.zeros_like(arm)
        for c in ((0.5,) if i == 0 else ()) + (0.18, 0.82) + ((0.5,) if i else ()):
            y0, y1 = (0.0, 0.08) if (c == 0.5 and i == 0) else (0.185, 0.27)
            hw = 0.095 if (c == 0.5 and i == 0) else 0.075
            blk |= (np.abs(fx - c) < hw * (0.75 + 0.25 * smoothstep(y0, y1, L.Y))) & (L.Y >= y0) & (L.Y <= y1)  # a bearing block, splayed
        if i:
            blk |= (np.abs(fx - 0.5) < 0.07) & (L.Y >= 0.185) & (L.Y <= 0.27)
        tb = L.Y > 0.27  # the beam the blocks carry
        mk = (arm | blk | tb).astype(np.float32)
        L.shade(np.clip(blur(mk, 2.0) - mk, 0, 1), 0.5, 0.4)
        L.put(mk, wd[0] * (0.92 if i == 0 else 1.0), 0.02 + wd[1], wd[2])
        L.shade(blk.astype(np.float32) * smoothstep(0.5, 0.0, (L.Y % 0.09) / 0.09) * 0.3, 0.5)
        L.tint(smoothstep(0.6, 1.8, L.noise(0.3, beta=2.0)), rgb(110, 100, 90), 0.2)
        atl.add(key, L)
    # A ridge's side: flat tiles stacked in courses on a bed of plaster; the round cap tiles; an onigawara.
    L = Layer(1.8, 0.62, 84, s + 8)
    rh = 0.058
    k, fy = np.floor(L.Y / rh), (L.Y / rh) % 1.0
    fxj = ((L.X + 0.15 * (k % 2)) / 0.30) % 1.0
    tn = np.sin(k * 12.9898 + np.floor((L.X + 0.15 * (k % 2)) / 0.30) * 78.233) * 0.5
    col = palette(KAWARA, np.clip(0.5 + tn, 0, 0.99)) * (1 + 0.06 * L.noise(0.05, beta=1.2))[..., None]
    gapm = np.maximum(1 - smoothstep(0.0, 0.2, np.minimum(fy, 1 - fy) * 2), 1 - smoothstep(0.0, 0.03, np.minimum(fxj, 1 - fxj)))
    L.put(ONE(L), col * (1 - 0.55 * gapm)[..., None], 0.008 * (1 - gapm) + 0.004 * fy, 0.5, 1 - 0.3 * gapm)
    bed = smoothstep(0.066 + 0.012 * L.noise(0.15, beta=1.5), 0.048, L.Y)
    L.put(bed, np.asarray(rgb(206, 204, 194), np.float32) * (1 + 0.06 * L.noise(0.04, beta=1.2))[..., None], 0.004, 0.85)
    L.tint(smoothstep(0.5, 1.8, L.noise(0.2, beta=2.0)), LICHEN, 0.4)
    L.tint(smoothstep(1.0, 2.0, L.noise(0.25, beta=2.0)) * smoothstep(0.25, 0.0, L.Y), MOSS, 0.6)
    atl.add("mune", L)
    L = Layer(1.8, 0.27, 84, s + 9)
    fxc = (L.X / 0.30) % 1.0
    collar = 1 - smoothstep(0.08, 0.11, fxc)
    L.put(ONE(L), np.asarray(KAWARA[0], np.float32) * (1 + 0.1 * collar + 0.07 * L.noise(0.08, beta=1.4))[..., None], 0.008 * collar, 0.48)
    L.shade(np.exp(-((fxc - 0.125) / 0.015) ** 2), 0.5)
    L.tint(smoothstep(0.6, 1.8, L.noise(0.25, beta=2.0)), LICHEN, 0.45)
    atl.add("gan", L)
    L = Layer(0.5, 0.5, 128, s + 10)
    body = np.maximum(L.discs([(0.25, 0.30, 0.175), (0.085, 0.10, 0.085), (0.415, 0.10, 0.085)]), L.rect(0.10, 0.06, 0.40, 0.30))
    body = np.maximum(body, L.discs([(0.25, 0.455, 0.04)]))  # a horn
    body = body * (1 - L.discs([(0.25, -0.02, 0.10)]))
    dc = np.hypot(L.X - 0.25, L.Y - 0.30)
    rel = 0.018 * smoothstep(0.075, 0.055, dc) + 0.010 * smoothstep(0.02, 0.0, np.abs(dc - 0.14)) + 0.008 * L.discs([(0.085, 0.10, 0.05), (0.415, 0.10, 0.05)], 3.0)
    L.put(ONE(L), np.asarray(KAWARA[2], np.float32) * (0.85 + 12 * rel + 0.08 * L.noise(0.06, beta=1.3))[..., None], rel, 0.5)
    L.tint(smoothstep(0.4, 1.6, L.noise(0.15, beta=2.0)), LICHEN, 0.4)
    L.a = body.astype(np.float32)
    atl.add("oni", L)
    # Stone: the podium's face of cut granite (a plinth course, tall slabs, a coping), its paving, a step's face.
    L = Layer(3.0, FOOT + 0.9, 64, s + 11)
    H = FOOT + 0.9
    mt, stone = stonework(L, 0.34, 0.86, GRANITE, rgb(70, 66, 56), joint=0.008, r=0.012, bulge=0.004, jh=0.0, jw=0.12, wob=0.003, tone=0.1)
    L.mat(ONE(L), mt)
    cope = L.rect(-1, H - 0.16, 4, H + 1, 0.6)
    L.put(cope, np.asarray(GRANITE[2], np.float32) * (0.95 + 0.06 * L.noise(0.3, beta=2.0) + 0.04 * L.noise(0.01, beta=0.6))[..., None], 0.012, 0.8)
    L.shade(L.rect(-1, H - 0.19, 4, H - 0.16, 1.2), 0.45)
    L.shade(np.exp(-((((L.X + 0.3) % 1.5) - 0.75) / 0.006) ** 2) * cope, 0.5)
    L.tint(smoothstep(1.0, 2.2, L.noise(0.01, beta=0.4)), rgb(70, 68, 66), 0.4)  # the granite's dark grains
    L.tint((1 - stone) * smoothstep(-0.5, 1.0, L.noise(0.4, beta=2.0)), MOSS, 0.5)
    L.tint(smoothstep(0.7, 1.9, L.noise(0.25, beta=2.0)), LICHEN, 0.35)
    L.tint(smoothstep(0.2, 1.4, streaks(L)) * smoothstep(H - 0.9, H - 0.16, L.Y), rgb(92, 90, 80), 0.3)  # rain off the coping
    g = smoothstep(0.55, 0.0, L.Y - FOOT + 0.25 * L.noise(0.5, beta=2.0))
    L.tint(g * smoothstep(-0.8, 1.0, L.noise(0.3, beta=2.0)), rgb(78, 92, 50), 0.5)  # green where the wet ground meets it
    L.tint(smoothstep(0.3, 0.0, L.Y - FOOT), rgb(96, 84, 64), 0.4)
    atl.add("ishi", L)
    L = Layer(2.4, 1.8, 56, s + 12)  # paving: square slabs
    mt, stone = stonework(L, 0.6, 0.6, GRANITE, rgb(72, 68, 56), joint=0.008, r=0.012, bulge=0.003, jh=0.0, jw=0.0, wob=0.003, tone=0.1, stagger=False)
    L.mat(ONE(L), mt)
    L.tint(smoothstep(1.0, 2.2, L.noise(0.01, beta=0.4)), rgb(70, 68, 66), 0.4)
    L.tint((1 - stone) * smoothstep(-0.8, 0.8, L.noise(0.4, beta=2.0)), MOSS, 0.6)
    L.tint(smoothstep(0.6, 1.8, L.noise(0.35, beta=2.0)), LICHEN, 0.3)
    L.tint(smoothstep(0.9, 1.9, L.noise(0.5, beta=2.0)), MOSS2, 0.35)
    atl.add("pave", L)
    L = Layer(2.0, 0.5, 64, s + 13)  # a step: one long worn stone
    L.mat(ONE(L), plaster(L, GRANITE[0], GRANITE[3], feat=0.4, bump=0.006, wave=0.006))
    L.tint(smoothstep(1.0, 2.2, L.noise(0.01, beta=0.4)), rgb(70, 68, 66), 0.45)
    L.tint(smoothstep(0.7, 1.8, L.noise(0.2, beta=2.0)), LICHEN, 0.35)
    L.tint(smoothstep(0.9, 2.0, L.noise(0.3, beta=2.0)), MOSS, 0.4)
    L.shade(np.exp(-(((L.X % 1.0) - 0.5) / 0.006) ** 2), 0.45)
    atl.add("step", L)
    # Timber: red beams and posts, the same in shade; bare boards for the veranda; ends.
    paint_strip(atl, "beam", 2.4, 0.30, 72, s + 14, VERM)
    L = paint_strip(atl, "post", 2.9, 0.5, 64, s + 15, VERM)
    L.tint(smoothstep(0.7, 0.0, L.X) * smoothstep(-0.6, 1.0, L.noise(0.3, 0.1, 1.6)), VERM[3], 0.6)  # (its foot is at the strip's left)
    L.shade(smoothstep(2.4, 2.9, L.X), 0.25)
    paint_strip(atl, "beamd", 1.2, 0.3, 48, s + 16, VERM_D)
    L = paint_strip(atl, "plank", 2.4, 0.3, 72, s + 27, BARE)
    L.tint(smoothstep(0.3, 1.5, L.noise(0.3, 0.1, 1.8)), BARE[3], 0.4)
    L = Layer(0.16, 0.16, 100, s + 17)
    end_grain(L, VERM[0] * 1.3, VERM[1] * 1.2, 9)
    atl.add("bend", L)
    L = Layer(2.0, 1.2, 64, s + 18)
    mt, _ = boards(L, False, 0.18, BARE[0], BARE[1], 0.005, BARE[2], BARE[3], 0.22)
    L.mat(ONE(L), mt)
    L.tint(smoothstep(0.4, 0.0, L.Y) * (0.5 + 0.5 * L.noise(0.2, beta=2.0).clip(-1, 1)), BARE[3], 0.45)  # the rain greys its edge
    atl.add("deck", L)
    L = Layer(1.6, 0.7, 40, s + 19)  # the dark under a floor: boards and joists one can just make out
    mt, _ = boards(L, True, 0.2, rgb(20, 17, 15), rgb(40, 33, 28), 0.01, 0.0, None, 0.2)
    L.mat(ONE(L), mt)
    L.ao *= 0.5
    atl.add("under", L)
    # A balustrade (koran), cut out: ground rail, middle rail, a round top rail on short posts.
    L = Layer(1.8, 0.62, 90, s + 20)
    wd = wood(L, True, VERM)
    L.put(ONE(L), wd[0], wd[1], wd[2])
    a = (L.Y < 0.07) | ((L.Y > 0.27) & (L.Y < 0.33)) | (L.Y > 0.54)
    px = np.abs(((L.X + 0.225) % 0.45) - 0.225)
    a |= (px < 0.03) & (L.Y < 0.56)
    a |= (px < 0.045) & (L.Y > 0.33) & (L.Y < 0.37)
    L.shade(((L.Y > 0.50) & (L.Y < 0.54)).astype(np.float32), 0.4)
    L.tint(smoothstep(0.5, 1.6, L.noise(0.3, 0.05, 1.6)) * (L.Y > 0.5), VERM[3], 0.45)
    L.a = a.astype(np.float32)
    atl.add("rail", L)
    # Bronze, green with age; the water flame of the spire, cut out.
    L = Layer(0.8, 0.4, 80, s + 21)
    L.put(ONE(L), mix(BRONZE_D, BRONZE_L, np.clip(0.45 + 0.35 * L.noise(0.2, beta=2.0), 0, 1)), 0.002 * L.noise(0.03, beta=1.0), 0.42)
    L.tint(smoothstep(-0.2, 1.3, L.noise(0.15, beta=2.0) + 0.5 * streaks(L)), VERDIGRIS, 0.6)
    atl.add("bronze", L)
    L = Layer(0.5, 0.9, 100, s + 22)
    L.put(ONE(L), mix(BRONZE_D, BRONZE_L, np.clip(0.5 + 0.35 * L.noise(0.2, beta=2.0), 0, 1)), 0.0, 0.42)
    L.tint(smoothstep(-0.2, 1.3, L.noise(0.15, beta=2.0)), VERDIGRIS, 0.6)
    ax = np.abs(L.X - 0.25)
    env = 0.22 * np.sin(np.clip(L.Y / 0.9, 0, 1) ** 0.75 * math.pi) ** 0.8 * (1 - 0.35 * (L.Y / 0.9))
    fl = (ax < env) & ~((ax > 0.035) & (ax < env - 0.03) & (((L.Y + 2.2 * ax) % 0.15) < 0.085))  # flames licking up from a spine: openwork
    L.a = (fl | (ax < 0.022)).astype(np.float32)
    atl.add("suien", L)
    # The offering box: slats across its top, boards round it.
    L = Layer(1.2, 0.6, 72, s + 23)
    mt, _ = boards(L, True, 0.15, BARE[0] * 0.8, BARE[1] * 0.85, 0.006, 0.2, BARE[3], 0.2)
    L.mat(ONE(L), mt)
    L.put(L.rect(0.5, 0.2, 0.7, 0.4, 0.8), BRONZE_D, 0.004, 0.5)
    atl.add("box", L)
    L = Layer(1.2, 0.6, 72, s + 24)
    L.put(ONE(L), rgb(14, 12, 10), -0.05, 0.9, 0.4)
    sl = ((L.Y % 0.1) > 0.045).astype(np.float32)
    wd = wood(L, True, BARE)
    L.put(np.maximum(sl, 1 - L.rect(0.05, 0.05, 1.15, 0.55, 0.6)), wd[0] * 0.85, 0.0, 0.8, 1.0)
    atl.add("boxtop", L)
    L = Layer(1.2, 0.12, 100, s + 26)  # the bell rope: three strands twisted, red, white and indigo
    ph = (L.X * 26 + L.Y * 52) % 3.0
    L.put(ONE(L), np.where((ph < 1)[..., None], rgb(168, 50, 40), np.where((ph < 2)[..., None], rgb(214, 206, 186), rgb(60, 58, 110))) * (0.75 + 0.25 * np.sin(ph * math.pi * 2) ** 2)[..., None],
          0.004 * np.sin(ph * math.pi) ** 2, 0.9)
    L.tint(smoothstep(0.2, 1.5, L.noise(0.2, beta=2.0)), rgb(120, 110, 96), 0.35)
    atl.add("rope", L)
    # A door's leaf, for the doors that stand open.
    L = Layer(0.86, 1.95, 64, s + 25)
    paint_door(L, 0, 0, 0.86, 1.95, 3, leaves=1)
    atl.add("leaf", L)
    # The walls. The pagoda's five storeys (all four sides alike); the temple's front, back and ends.
    c = pg_dims()
    for k in range(5):
        W, H = 2 * c["b"][k], c["h"][k]
        L = Layer(W, H, 80, s + 30 + k)
        paint_elev(L, c["xs"][k], ["renji", "door", "renji"], c["vv"][k], s + 40 + k, colw=c["colw"], bt=c["bt"][k])
        atl.add("pg%d" % k, L)
    t = TP
    for key, W, xs, kinds in (("tfront", 2 * t["hx"], t["xf"], T_FRONT), ("tback", 2 * t["hx"], t["xf"], T_BACK), ("tside", 2 * t["hz"], t["xsd"], T_SIDE)):
        L = Layer(W, t["H"], 80 if key != "tback" else 56, s + 50 + len(key) + len(kinds[0]))
        paint_elev(L, xs, kinds, t["vv"], s + 60 + len(key), colw=0.30)
        atl.add(key, L)
    # A gable of the temple's roof: a fine red lattice (kitsune-goshi) over the dark, a beam along its foot.
    gw, gh = 2 * (t["ze"] - t["dg"]), t["gh"]
    L = Layer(gw, gh, 40, s + 70)
    L.put(ONE(L), rgb(26, 20, 18), -0.02, 0.9, 0.5)
    p = 0.2
    fx, fy = (L.X % p) / p, (L.Y % p) / p
    bars = ((fx < 0.4) | (fy < 0.4)).astype(np.float32)
    wd = wood(L, False, VERM)
    L.put(bars, wd[0] * 0.9, 0.01, 0.75, 0.9)
    L.put(L.rect(-1, -1, gw + 1, 0.3, 0.6), wd[0], 0.02, 0.75)
    L.put(L.rect(gw / 2 - 0.16, 0, gw / 2 + 0.16, gh, 0.6), wd[0], 0.02, 0.75)  # the king post
    L.tint(smoothstep(0.2, 1.6, L.noise(0.5, beta=2.0)), rgb(120, 104, 92), 0.3)
    L.shade(smoothstep(gh * 0.3, gh, L.Y), 0.25)
    atl.add("gable", L)


# ----------------------------------------------------------------------------------------------
# geometry: a roof whose slopes curve (steeper towards the ridge, the eaves lifting to the corners)
# ----------------------------------------------------------------------------------------------
class Sweep:
    """One side of a curved roof. A point of it is named by t (metres along the eave from its middle) and d
    (metres in from the eave, on plan): O + A t + I d + UP (prof(d) + lift(t, d))."""

    def __init__(self, O, A, I, prof, lift=None, dmax=8.0):
        self.O, self.A, self.I, self.prof = V(*O), unit(A), unit(I), prof
        self.lift = lift or (lambda t, d: 0.0)
        self._d = np.linspace(0, dmax, 161)
        h = np.array([prof(float(d)) for d in self._d])
        self._s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(self._d), np.diff(h)))])

    def P(self, t, d, n=0.0):
        p = self.O + self.A * t + self.I * d + UP * (self.prof(d) + self.lift(t, d))
        return p + self.N(t, d) * n if n else p

    def N(self, t, d):
        e = 2e-3
        n = unit(np.cross(self.P(t + e, d) - self.P(t - e, d), self.P(t, d + e) - self.P(t, d - e)))
        return n if n[1] > 0 else -n

    def S(self, d):
        """The slope's length from the eave to d."""
        return float(np.interp(d, self._d, self._s))


def corner_lift(c, lc):
    """The eaves' rise to a corner: c at the corner itself, gone lc metres from it. qa, qb: how far in from the
    two eaves that meet there (so both slopes agree along the hip)."""
    g = lambda q: max(0.0, 1 - max(q, 0.0) / lc) ** 2  # noqa: E731
    return lambda qa, qb: c * g(qa) * g(qb)


def grid(a, b, step):
    n = max(1, int(math.ceil((b - a) / step - 1e-6)))
    return [a + (b - a) * i / n for i in range(n + 1)]


def tile_sweep(m, reg, sw, poly, ts, ds, n=0.03):
    """Tiles over the part of a Sweep inside the convex polygon `poly` [(t, d)], cut along the lines ts and ds.
    The cover tiles run straight up the slope; each piece takes the tiles from a whole tile's corner."""
    for ta, tb in zip(ts, ts[1:]):
        for da, db in zip(ds, ds[1:]):
            c = clip_convex([(ta, da), (tb, da), (tb, db), (ta, db)], poly)
            c = [p for i, p in enumerate(c) if math.hypot(p[0] - c[i - 1][0], p[1] - c[i - 1][1]) > 1e-6]
            if len(c) < 3:
                continue
            sa = sw.S(da)
            ub, vb = ta % KP, sa % KE
            assert tb - ta + ub <= reg.wm + 1e-6 and sw.S(db) - sa + vb <= reg.hm + 1e-6, "tile_sweep: a piece is bigger than the tiles' region"
            m.poly([sw.P(t, d, n) for t, d in c], [reg.uv(t - ta + ub, sw.S(d) - sa + vb) for t, d in c], UP, [sw.N(t, d) for t, d in c])


def eave_trim(m, R, sw, ts):
    """Along a Sweep's eave: the tiles' round ends, and under them the eave board with the rafters' ends."""
    nk, fa = R["noki"], R["fascia"]
    out = -sw.I
    for ta, tb in zip(ts, ts[1:]):
        u0 = ta % KP
        p, q = sw.P(ta, 0) + out * 0.02, sw.P(tb, 0) + out * 0.02
        m.poly([p - UP * 0.07, q - UP * 0.07, q + UP * 0.05, p + UP * 0.05], [nk.uv(u0, 0), nk.uv(u0 + tb - ta, 0), nk.uv(u0 + tb - ta, nk.hm), nk.uv(u0, nk.hm)], out)
        p, q = sw.P(ta, 0) - out * 0.04 - UP * 0.06, sw.P(tb, 0) - out * 0.04 - UP * 0.06
        m.poly([p - UP * fa.hm, q - UP * fa.hm, q, p], [fa.uv(u0, 0), fa.uv(u0 + tb - ta, 0), fa.uv(u0 + tb - ta, fa.hm), fa.uv(u0, fa.hm)], out)


def eave_soffit(m, reg, sw, ts, inner, th=0.20):
    """The eave from below: from under the rafters' ends in to inner(t), a point of the bracket course."""
    for ta, tb in zip(ts, ts[1:]):
        u0 = ta % KP
        oa, ob = sw.P(ta, 0) + sw.I * 0.10 - UP * th, sw.P(tb, 0) + sw.I * 0.10 - UP * th
        ia, ib = inner(ta), inner(tb)
        va, vb = min(np.linalg.norm(ia - oa), reg.hm), min(np.linalg.norm(ib - ob), reg.hm)
        m.poly([oa, ob, ib, ia], [reg.uv(u0, 0), reg.uv(u0 + tb - ta, 0), reg.uv(u0 + tb - ta, vb), reg.uv(u0, va)], -UP)


def hip_ridge(m, R, pts, full, w=0.24, hs=0.10, capr=0.07, size=0.4):
    """A ridge down a hip through pts (from the eave up), an onigawara closing its lower end."""
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        ridge_run(m, R, a, b, w, hs, capr, 0.07, full=full, ends=(i == 0, False))
    oni(m, R, pts[0], pts[0] - pts[1], size, 0.0)


def ring_face(m, reg, hx, hz, y0, y1, v0=None, hx1=None, hz1=None):
    """The four upright (or leaning) faces of a square ring: hx, hz at y0; hx1, hz1 at y1."""
    hx1, hz1 = hx if hx1 is None else hx1, hz if hz1 is None else hz1
    for A, N in SIDES:
        ha, hn = (hx, hz) if abs(A[0]) > 0.5 else (hz, hx)
        ha1, hn1 = (hx1, hz1) if abs(A[0]) > 0.5 else (hz1, hx1)
        band(m, reg, N * hn - A * ha + UP * y0, N * hn + A * ha + UP * y0, N * hn1 - A * ha1 + UP * y1, N * hn1 + A * ha1 + UP * y1, N, v0=v0)


def ring_flat(m, reg, hx0, hz0, hx1, hz1, y, up=True):
    """A level ring between the rectangle hx0 x hz0 and the bigger hx1 x hz1, facing up or down."""
    for A, N in SIDES:
        a0, n0 = (hx0, hz0) if abs(A[0]) > 0.5 else (hz0, hx0)
        a1, n1 = (hx1, hz1) if abs(A[0]) > 0.5 else (hz1, hx1)
        band(m, reg, N * n1 - A * a1 + UP * y, N * n1 + A * a1 + UP * y, N * n0 - A * a0 + UP * y, N * n0 + A * a0 + UP * y, UP if up else -UP)


def card(m, reg, a, b, h, out, both=True, tile=True):
    """A cut-out card standing on the line a -> b, h high (the region's height), seen from both sides."""
    a0, b0 = V(*a), V(*b)
    for o in ((out, -np.asarray(out)) if both else (out,)):
        e = unit(o) * 0.006  # (its two faces a little apart: neither shades the other)
        a, b = a0 + e, b0 + e
        if tile:
            band(m, reg, a, b, a + UP * h, b + UP * h, o, v0=0.0)
        else:
            m.quad(reg, a, b, b + UP * h, a + UP * h, o, fit=True)


def hall_wall(m, R, key, o, A, N, feats, xs, vv, H, full, bt=(0.12, 0.14, 0.20), posts=0.0, colw=0.30):
    """A wall from its elevation: the openings set back, the beams (and the posts, if `posts`) standing proud."""
    w = Wall(m, R[key], o, A, N)
    W = xs[-1]
    sill, koshi, uchi = vv
    dep = {"open": 0.45, "door": 0.07, "renji": 0.07, "shitomi": 0.04}
    ops = [(f[1], f[2], f[3], f[4]) for f in feats] if full else [(f[1], f[2], f[3], f[4]) for f in feats if f[0] == "open"]
    w.fill([(0, 0), (W, 0), (W, H), (0, H)], ops)
    for f in feats:
        if full or f[0] == "open":
            w.opening(f[1], f[2], f[3], f[4], dep[f[0]], R["beamd"])
    if not full:
        return w
    pr = 0.045
    w.ebox(0, 0, W, sill, pr, sides="t")
    w.ebox(0, H - bt[2], W, H, pr, sides="b")
    w.ebox(0, uchi, W, uchi + bt[1], pr, sides="tb")
    u = 0.0
    for f in sorted(f for f in feats if f[0] in ("door", "open", "shitomi")) + [("end", W, 0, W, 0)]:  # the sill rail stops at a door
        if f[1] - u > 0.05:
            w.ebox(u, koshi - bt[0], f[1], koshi, pr, sides="tb")
        u = f[3]
    if posts:
        for x in xs[1:-1]:
            w.ebox(x - colw / 2, 0, x + colw / 2, H, posts, sides="lr")
    return w


# ----------------------------------------------------------------------------------------------
# pagoda
# ----------------------------------------------------------------------------------------------
PG = dict(px=3.7, py=0.6, b=[2.3, 2.05, 1.8, 1.55, 1.3], e=[4.0, 3.72, 3.44, 3.16, 2.9], h=[2.4, 1.1, 1.1, 1.1, 1.1], kz=0.86, gap=0.22, colw=0.24,
          lift=0.36, lc=2.2, top=0.26)


def pg_prof(k):
    return (lambda d: 0.25 * d + 0.13 * d * d) if k < 4 else (lambda d: 0.30 * d + 0.20 * d * d)


def pg_dims():
    c = dict(PG)
    F, ye, yt = [c["py"]], [], []
    for k in range(5):
        wt = F[k] + c["h"][k]
        over = c["e"][k] - c["b"][k]
        ye.append(wt + c["kz"] - pg_prof(k)(over))  # the tiles' bed at the eave: it passes kz over the wall's top
        D = c["e"][k] - (c["b"][k + 1] if k < 4 else c["top"])
        yt.append(ye[k] + pg_prof(k)(D))
        if k < 4:
            F.append(yt[k] + c["gap"])
    c.update(F=F, ye=ye, yt=yt)
    c["xs"] = [[0, 2 * b * 0.31, 2 * b * 0.69, 2 * b] for b in c["b"]]
    c["vv"] = [(0.14, 0.86, 1.86)] + [(0.10, 0.28, 0.82)] * 4
    c["bt"] = [(0.12, 0.14, 0.20)] + [(0.08, 0.10, 0.16)] * 4
    return c


def podium(m, R, x0, x1, z0, z1, y, full):
    """A stone podium: its faces of cut granite down to the footing, its top paved."""
    ih, pv = R["ishi"], R["pave"]
    cs = [V(x0, 0, z1), V(x1, 0, z1), V(x1, 0, z0), V(x0, 0, z0)]
    for i in range(4):
        a, b = cs[i], cs[(i + 1) % 4]
        out = unit(np.cross(b - a, UP))
        band(m, ih, a - UP * FOOT, b - UP * FOOT, a + UP * y, b + UP * y, out, v0=ih.hm - (y + FOOT))
    nx, nz = max(1, int(math.ceil((x1 - x0) / pv.wm))), max(1, int(math.ceil((z1 - z0) / pv.hm)))
    for i in range(nx):
        for j in range(nz):
            xa, xb = x0 + (x1 - x0) * i / nx, x0 + (x1 - x0) * (i + 1) / nx
            za, zb = z0 + (z1 - z0) * j / nz, z0 + (z1 - z0) * (j + 1) / nz
            m.quad(pv, (xa, y, zb), (xb, y, zb), (xb, y, za), (xa, y, za), UP, rnd=False, u0=0.0, v0=0.0)


def pagoda_build(R, mid=False):
    c = pg_dims()
    m = Mesh(71)
    full = not mid
    px, py = c["px"], c["py"]
    st, bm, bz = R["step"], R["beam"], R["bronze"]
    podium(m, R, -px, px, -px, px, py, full)
    for A, N in SIDES:  # a step up to each door
        o = N * px
        lo, hi = o - A * 0.9 - UP * FOOT, o + A * 0.9 + N * 0.3 + UP * (py / 2)
        m.box(st, np.minimum(lo, hi), np.maximum(lo, hi), "x" if abs(A[0]) > 0.5 else "z", skip="-y" + ("-z" if N[2] > 0.5 else "+z" if N[2] < -0.5 else "-x" if N[0] > 0.5 else "+x"))
    mark(m, "podium")
    lf = corner_lift(c["lift"], c["lc"])
    for k in range(5):
        b, e, F, H = c["b"][k], c["e"][k], c["F"][k], c["h"][k]
        wt, ye = F + H, c["ye"][k]
        top = c["b"][k + 1] if k < 4 else c["top"]
        D = e - top
        prof = pg_prof(k)
        # The walls: three bays a side, a round column at each corner.
        for A, N in SIDES:
            feats = [("renji", *f) for f in ()]
            xs, vv = c["xs"][k], c["vv"][k]
            cw = c["colw"]
            wa, wb = xs[0] + cw / 2, xs[1] - cw / 2
            ins = min(0.16, (wb - wa) * 0.12)
            feats = [("renji", wa + ins + 0.06, vv[1] + 0.06, wb - ins - 0.06, vv[2] - 0.06), ("door", xs[1] + cw / 2 + 0.04, vv[0], xs[2] - cw / 2 - 0.04, vv[2]),
                     ("renji", xs[2] + cw / 2 + ins + 0.06, vv[1] + 0.06, xs[3] - cw / 2 - ins - 0.06, vv[2] - 0.06)]
            hall_wall(m, R, "pg%d" % k, N * b - A * b + UP * F, A, N, feats, xs, vv, H, full and k < 2, bt=c["bt"][k], posts=0.05, colw=cw)
        for sx in (-1, 1):
            for sz in (-1, 1):
                m.cyl(R["post"], (sx * b, F, sz * b), (sx * b, wt, sz * b), 0.15, 0.15, 8 if k == 0 else 6, caps=(False, False), ref=(sx, 0, sz), wrap=0.5)
        mark(m, "walls %d" % k)
        # The bracket courses stepping out under the eave.
        ring_face(m, R["kumi1"], b + 0.20, b + 0.20, wt, wt + 0.28, v0=0.0)
        ring_flat(m, R["beamd"], b, b, b + 0.20, b + 0.20, wt, up=False)
        ring_face(m, R["kumi2"], b + 0.42, b + 0.42, wt + 0.15, wt + 0.43, v0=0.0)
        ring_flat(m, R["beamd"], b + 0.20, b + 0.20, b + 0.42, b + 0.42, wt + 0.15, up=False)
        yi = wt + 0.43
        # The roof.
        ts = sorted(set([round(x, 6) for x in grid(-e, e, 1.0 if full else 2.2)] + [-(b + 0.42), b + 0.42]))
        ds = grid(0, D, 0.7 if full else 1.4)
        for A, N in SIDES:
            sw = Sweep(N * e + UP * ye, A, -N, prof, lambda t, d, e=e: lf(e - abs(t), d))
            tile_sweep(m, R["roof"], sw, [(-e, 0), (e, 0), (e - D, D), (-(e - D), D)], ts, ds)
            eave_trim(m, R, sw, ts)
            eave_soffit(m, R["soffit"], sw, ts, lambda t, A=A, N=N: N * (b + 0.42) + A * min(max(t, -(b + 0.42)), b + 0.42) + UP * yi)
            hp = [sw.P(e - d, d, 0.03) for d in ([0.12, D * 0.4, D] if full else [0.12, D])]
            hip_ridge(m, R, hp, False, size=0.42 if full else 0.36)
            if full:  # a wind bell under the corner
                p = sw.P(e, 0) - (N + A) * 0.16 - UP * 0.30
                m.cyl(bz, p, p - UP * 0.2, 0.035, 0.06, 5, caps=(False, False))
        mark(m, "roof %d" % k)
        if k == 4:
            break
        # The gallery of the storey above: a deck on a bracket course, a balustrade round it.
        Fn, bn = c["F"][k + 1], c["b"][k + 1]
        hd = bn + 0.50
        ring_face(m, R["kumi1"], bn + 0.22, bn + 0.22, Fn - 0.42, Fn - 0.14, v0=0.0)
        ring_face(m, bm, hd, hd, Fn - 0.14, Fn)
        ring_flat(m, R["deck"], bn, bn, hd, hd, Fn)
        ring_flat(m, R["beamd"], bn + 0.22, bn + 0.22, hd, hd, Fn - 0.14, up=False)
        for A, N in SIDES:
            p, q = N * (hd - 0.06) - A * (hd - 0.06) + UP * Fn, N * (hd - 0.06) + A * (hd - 0.06) + UP * Fn
            card(m, R["rail"], p, q, R["rail"].hm, N)
            if full:
                m.beam(bm, p - A * 0.22 + UP * 0.58, q + A * 0.22 + UP * 0.58, 0.07, 0.07, caps=(True, True))
        mark(m, "gallery %d" % k)
    # The sorin: the dew basin, the upturned bowl, nine rings on the mast, the water flame, the jewel.
    y = c["yt"][4] + 0.02
    m.box(bz, (-0.38, y - 0.06, -0.38), (0.38, y + 0.30, 0.38), None, skip="-y")
    m.box(bz, (-0.44, y + 0.30, -0.44), (0.44, y + 0.36, 0.44), None)
    y += 0.36
    lathe(m, bz, [(0.33, y), (0.30, y + 0.12), (0.20, y + 0.22), (0.09, y + 0.27)], 8)
    lathe(m, bz, [(0.09, y + 0.27), (0.20, y + 0.36), (0.07, y + 0.42)], 8)
    m.cyl(bz, (0, y + 0.27, 0), (0, y + 3.25, 0), 0.055, 0.035, 6, caps=(False, False))
    for i in range(9):
        r, yr = 0.40 - 0.022 * i, y + 0.55 + 0.215 * i
        lathe(m, bz, [(r, yr), (r, yr + 0.07)], 8 if full else 6)
        n = 8 if full else 6
        pts = [V(r * math.sin(2 * math.pi * j / n), 0, r * math.cos(2 * math.pi * j / n)) for j in range(n)]
        for yy, o in ((yr + 0.07, UP), (yr, -UP)):
            m.poly([p + UP * yy for p in pts], [bz.uv(0.4 + 0.45 * p[0], 0.2 + 0.45 * p[2]) for p in pts], o)
    ys = y + 0.55 + 0.215 * 9 + 0.02
    for A, N in SIDES[:2]:
        card(m, R["suien"], A * -0.26 + UP * ys, A * 0.26 + UP * ys, 0.9, N, tile=False)
    lathe(m, bz, [(0.03, ys + 0.86), (0.10, ys + 0.93), (0.085, ys + 1.02), (0.0, ys + 1.12)], 6)
    mark(m, "sorin")
    return m


def pagoda_far(f):
    c = pg_dims()
    px, py = c["px"], c["py"]
    f.box(f.group("stone", f.colour((-9, -1, -9), (9, py - 0.05, 9))), (-px, -FOOT, -px), (px, py, px), "-y+y")
    b0, b4 = c["b"][0], c["b"][4]
    body = f.group("walls", f.colour((-b0 - 0.2, py, -b0 - 0.2), (b0 + 0.2, c["F"][4] + 1.2, b0 + 0.2)))
    y1 = c["F"][4] + c["h"][4] + 0.4
    for A, N in SIDES:
        f.poly(body, [N * b0 - A * b0 + UP * py, N * b0 + A * b0 + UP * py, N * b4 + A * b4 + UP * y1, N * b4 - A * b4 + UP * y1], N)
    tiles = f.group("tiles", f.colour(lo=(-9, 3, -9), ny=(0.5, 1)))
    for k in range(5):
        e, ye = c["e"][k], c["ye"][k] + 0.1
        top = c["b"][k + 1] if k < 4 else 0.05
        for A, N in SIDES:
            f.poly(tiles, [N * e - A * e + UP * ye, N * e + A * e + UP * ye, N * top + A * top + UP * c["yt"][k], N * top - A * top + UP * c["yt"][k]], N + UP)
    ya = c["yt"][4]
    sp = f.group("spire", f.colour((-1, ya + 0.5, -1), (1, 99, 1), (-1, 1)))
    for j in range(3):
        a0, a1 = 2 * math.pi * j / 3, 2 * math.pi * (j + 1) / 3
        f.poly(sp, [V(0.3 * math.sin(a0), ya, 0.3 * math.cos(a0)), V(0.3 * math.sin(a1), ya, 0.3 * math.cos(a1)), V(0, ya + 3.6, 0)], V(math.sin((a0 + a1) / 2), 0.1, math.cos((a0 + a1) / 2)))


# ----------------------------------------------------------------------------------------------
# temple
# ----------------------------------------------------------------------------------------------
TP = dict(hx=5.2, hz=3.8, yf=1.45, H=2.55, xe=7.2, ze=5.8, ye=3.95, dg=2.7, px=7.0, pz=5.2, py=0.9, en=0.9, vv=(0.16, 0.92, 1.96),
          lift=0.50, lc=3.2, sx=1.7)
TP["xf"] = [2.08 * i for i in range(6)]
TP["xsd"] = [7.6 / 3 * i for i in range(4)]
T_FRONT = ["renji", "shitomi", "open", "shitomi", "renji"]
T_BACK = ["plaster", "renji", "door", "renji", "plaster"]
T_SIDE = ["door", "plaster", "renji"]
tp_prof = lambda d: 0.30 * d + 0.074 * d * d  # noqa: E731
TP["gh"] = tp_prof(TP["ze"]) - tp_prof(TP["dg"])


def tp_feats(xs, kinds, vv, colw=0.30):
    """Where paint_elev() put a wall's openings (the same arithmetic)."""
    sill, koshi, uchi = vv
    out = []
    for (x0, x1), kind in zip(zip(xs, xs[1:]), kinds):
        a, b = x0 + colw / 2, x1 - colw / 2
        if kind == "renji":
            ins = min(0.16, (b - a) * 0.12)
            out.append(("renji", a + ins + 0.06, koshi + 0.06, b - ins - 0.06, uchi - 0.06))
        elif kind == "door":
            out.append(("door", a + 0.04, sill, b - 0.04, uchi))
        elif kind in ("open", "shitomi"):
            out.append((kind, a, sill, b, uchi))
    return out


def temple_build(R, mid=False):
    c = TP
    m = Mesh(72)
    full = not mid
    hx, hz, yf, H, xe, ze, ye, dg = c["hx"], c["hz"], c["yf"], c["H"], c["xe"], c["ze"], c["ye"], c["dg"]
    px, pz, py, en = c["px"], c["pz"], c["py"], c["en"]
    bm, bd, bend, st, dk, un, bz = R["beam"], R["beamd"], R["bend"], R["step"], R["deck"], R["under"], R["bronze"]
    wt = yf + H
    ex, ez = hx + en, hz + en
    # The podium, and the stone steps up its front.
    podium(m, R, -px, px, -pz, pz, py, full)
    n, tr, sw_ = 5, 0.35, 2.0
    for i in range(1, n):
        m.box(st, (-sw_, -FOOT, pz + (i - 1) * tr), (sw_, py - i * py / n, pz + i * tr), "x", skip="-y-z")
    mark(m, "podium")
    # The raised floor: the veranda's deck on short posts, the dark under it.
    ring_face(m, un, hx, hz, py, yf - 0.16)
    ring_flat(m, un, hx, hz, ex, ez, yf - 0.16, up=False)
    ring_flat(m, dk, hx, hz, ex, ez, yf)
    ring_face(m, bm, ex, ez, yf - 0.16, yf)
    for A, N in SIDES:
        ha, hn = (ex, ez) if abs(A[0]) > 0.5 else (ez, ex)
        for t in grid(-ha + 0.12, ha - 0.12, 2.3)[:-1]:
            p = N * (hn - 0.12) + A * t
            if abs(N[2]) > 0.5 and N[2] > 0 and abs(t) < c["sx"]:
                continue
            m.box(bm, p - V(0.08, 0, 0.08) + UP * py, p + V(0.08, 0, 0.08) + UP * (yf - 0.16), "y", skip="-y+y")
            if full:
                m.box(st, p - V(0.16, 0, 0.16) + UP * py, p + V(0.16, 0, 0.16) + UP * (py + 0.07), None, skip="-y")
    mark(m, "floor")
    # The timber steps, a bronze-capped newel either side, the offering box at their head.
    sx = c["sx"]
    rise = (yf - py) / 3
    for j in (1, 2):
        m.box(R["plank"], (-sx, py, ez + (j - 1) * 0.24), (sx, yf - j * rise, ez + j * 0.24), "x", skip="-y-z")
    for s in (-1, 1):
        x = s * (sx + 0.09)
        m.box(bm, (x - 0.06, py, ez - 0.02), (x + 0.06, yf - 0.05, ez + 0.48), "z", skip="-y-z")
        m.box(bm, (x - 0.08, py, ez + 0.02), (x + 0.08, yf + 0.92, ez + 0.18), "y", skip="-y+y")
        lathe(m, bz, [(0.085, yf + 0.92), (0.10, yf + 0.96), (0.06, yf + 1.0), (0.105, yf + 1.08), (0.07, yf + 1.17), (0.0, yf + 1.27)], 6, at=(x, 0, ez + 0.10))
    m.box(R["box"], (-0.65, yf, hz + 0.25), (0.65, yf + 0.5, hz + 0.8), "x", end=R["box"], skip="-y+y")
    m.quad(R["boxtop"], (-0.65, yf + 0.5, hz + 0.8), (0.65, yf + 0.5, hz + 0.8), (0.65, yf + 0.5, hz + 0.25), (-0.65, yf + 0.5, hz + 0.25), UP, fit=True)
    # The balustrade round the veranda, open at the steps.
    rl = R["rail"]
    runs = [(V(-ex + 0.07, yf, ez - 0.07), V(-sx - 0.17, yf, ez - 0.07), V(0, 0, 1)), (V(sx + 0.17, yf, ez - 0.07), V(ex - 0.07, yf, ez - 0.07), V(0, 0, 1)),
            (V(ex - 0.07, yf, ez - 0.07), V(ex - 0.07, yf, -ez + 0.07), V(1, 0, 0)), (V(ex - 0.07, yf, -ez + 0.07), V(-ex + 0.07, yf, -ez + 0.07), V(0, 0, -1)),
            (V(-ex + 0.07, yf, -ez + 0.07), V(-ex + 0.07, yf, ez - 0.07), V(-1, 0, 0))]
    for a, b, o in runs:
        card(m, rl, a, b, rl.hm, o)
        if full:
            t = unit(b - a)
            m.beam(bm, a - t * 0.2 + UP * 0.58, b + t * 0.2 + UP * 0.58, 0.075, 0.075, end=bend)
    mark(m, "veranda")
    # The walls, a round column at every bay.
    feats = {"tfront": tp_feats(c["xf"], T_FRONT, c["vv"]), "tback": tp_feats(c["xf"], T_BACK, c["vv"]), "tside": tp_feats(c["xsd"], T_SIDE, c["vv"])}
    for (A, N), key in zip(SIDES, ("tfront", "tside", "tback", "tside")):
        ha, hn = (hx, hz) if abs(A[0]) > 0.5 else (hz, hx)
        xs = c["xf"] if abs(A[0]) > 0.5 else c["xsd"]
        hall_wall(m, R, key, N * hn - A * ha + UP * yf, A, N, feats[key], xs, c["vv"], H, full)
        for x in xs[:-1]:
            p = N * hn + A * (x - ha)
            m.cyl(R["post"], p + UP * yf, p + UP * wt, 0.17, 0.16, 8 if full else 5, caps=(False, False), ref=N + A * (0.001 if x else -1.0), wrap=0.5)
    if full:  # the middle doors, folded back against the shutters
        a, b = c["xf"][2] + 0.15 - hx, c["xf"][3] - 0.15 - hx
        for x, s in ((a, -1), (b, 1)):
            p, q = V(x, yf + c["vv"][0], hz + 0.03), V(x + s * 0.30, yf + c["vv"][0], hz + 0.82)
            hgt = c["vv"][2] - c["vv"][0] - 0.02
            for o in (V(-s, 0, 0.3), V(s, 0, -0.3)):
                e = unit(o) * 0.02
                m.quad(R["leaf"], p + e, q + e, q + e + UP * hgt, p + e + UP * hgt, o, fit=True)
    mark(m, "walls")
    # The bracket courses.
    ring_face(m, R["kumi1"], hx + 0.22, hz + 0.22, wt, wt + 0.28, v0=0.0)
    ring_flat(m, bd, hx, hz, hx + 0.22, hz + 0.22, wt, up=False)
    ring_face(m, R["kumi2"], hx + 0.46, hz + 0.46, wt + 0.14, wt + 0.42, v0=0.0)
    ring_flat(m, bd, hx + 0.22, hz + 0.22, hx + 0.46, hz + 0.46, wt + 0.14, up=False)
    yi, bi = wt + 0.42, 0.46
    mark(m, "brackets")
    if full:  # a bronze lantern hung under the eave either side of the steps; the gong and its rope over the offering box
        for s in (-1, 1):
            x, z, y = s * 3.15, hz + 1.25, yf + 1.95
            m.cyl(bz, (x, y + 0.42, z), (x, ye + tp_prof(ze - z) - 0.25, z), 0.01, 0.01, 3, caps=(False, False))
            lathe(m, bz, [(0.07, y), (0.10, y + 0.03), (0.085, y + 0.06), (0.085, y + 0.26), (0.17, y + 0.30), (0.05, y + 0.40), (0.0, y + 0.44)], 6, at=(x, 0, z))
            m.poly([V(x + 0.07 * math.sin(j * math.pi / 3), y, z + 0.07 * math.cos(j * math.pi / 3)) for j in range(6)], [bz.uv(0.4 + 0.1 * math.sin(j), 0.2 + 0.1 * math.cos(j)) for j in range(6)], -UP)
        z = hz + 0.62
        yt_ = ye + tp_prof(ze - z) - 0.3
        m.cyl(R["rope"], (0, yf + 0.75, z), (0, yt_ - 0.3, z), 0.04, 0.035, 5, caps=(True, False))
        lathe(m, bz, [(0.0, 0), (0.16, 0.04), (0.19, 0.10), (0.16, 0.16), (0.0, 0.20)], 6, at=(0, yt_ - 0.36, z))
    # The roof: hipped below, gabled above (irimoya).
    lf = corner_lift(c["lift"], c["lc"])
    xg = xe - dg
    stp = 0.9 if full else 2.4
    for sg in (1, -1):
        A, N = V(sg, 0, 0), V(0, 0, sg)
        sw = Sweep(N * ze + UP * ye, A, -N, tp_prof, lambda t, d: lf(xe - abs(t), d))
        ts = sorted(set([round(x, 6) for x in grid(-xe, xe, stp)] + [-(hx + bi), hx + bi, -xg, xg]))
        ds = sorted(set([round(x, 6) for x in grid(0, dg, 0.8 if full else 2.3) + grid(dg, ze, 0.9 if full else 1.8)]))
        tile_sweep(m, R["roof"], sw, [(-xe, 0), (xe, 0), (xg, dg), (-xg, dg)], ts, [d for d in ds if d <= dg + 1e-6])
        tile_sweep(m, R["roof"], sw, [(-xg, dg), (xg, dg), (xg, ze), (-xg, ze)], ts, [d for d in ds if d >= dg - 1e-6])
        eave_trim(m, R, sw, ts)
        eave_soffit(m, R["soffit"], sw, ts, lambda t, A=A, N=N: N * (hz + bi) + A * min(max(t, -(hx + bi)), hx + bi) + UP * yi)
        for s2 in (1, -1):
            hip_ridge(m, R, [sw.P(s2 * (xe - d), d, 0.03) for d in ([0.15, dg * 0.33, dg * 0.66, dg] if full else [0.15, dg])], full, 0.30, 0.16, 0.08, 0.5)
            # down the slope beside the gable: a ridge of its own, and the tiles' edge over the barge board
            hip_ridge(m, R, [sw.P(s2 * (xg - 0.42), d, 0.03) for d in ([dg + 0.35, (dg + ze) / 2, ze - 0.45] if full else [dg + 0.35, ze - 0.45])], full, 0.26, 0.10, 0.075, 0.42)
            vd = grid(dg, ze, 0.9 if full else 1.8)
            for da, db in zip(vd, vd[1:]):
                p, q = sw.P(s2 * xg, da), sw.P(s2 * xg, db)
                m.quad(R["tedge"], p - UP * 0.02, q - UP * 0.02, q + UP * 0.06, p + UP * 0.06, A * s2)
        # the ends
        A2, N2 = V(0, 0, -sg), V(sg, 0, 0)
        se = Sweep(N2 * xe + UP * ye, A2, -N2, tp_prof, lambda t, d: lf(ze - abs(t), d))
        ts = sorted(set([round(x, 6) for x in grid(-ze, ze, stp)] + [-(hz + bi), hz + bi]))
        tile_sweep(m, R["roof"], se, [(-ze, 0), (ze, 0), (ze - dg, dg), (-(ze - dg), dg)], ts, grid(0, dg, 0.8 if full else 2.3))
        eave_trim(m, R, se, ts)
        eave_soffit(m, R["soffit"], se, ts, lambda t, A2=A2, N2=N2: N2 * (hx + bi) + A2 * min(max(t, -(hz + bi)), hz + bi) + UP * yi)
    mark(m, "roof")
    # The gables: lattice set back under the verge, curved barge boards, a pendant where they meet.
    gb = R["gable"]
    hg = ze - dg
    y0 = ye + tp_prof(dg)
    yr = ye + tp_prof(ze)
    for sg in (1, -1):
        xw = sg * (xg - 0.35)
        zs = grid(-hg, hg, 0.9 if full else 1.75)
        top = [V(xw, ye + tp_prof(ze - abs(z)) - 0.06, z) for z in zs]
        uv = lambda p: gb.uv((p[2] + hg) if sg < 0 else (hg - p[2]), p[1] - y0 + 0.02)  # noqa: E731
        ctr = V(xw, y0 - 0.02, 0)
        for a, b in zip(top, top[1:]):
            m.poly([ctr, a, b], [uv(ctr), uv(a), uv(b)], (sg, 0, 0))
        m.quad(bd, (xw, y0 - 0.02, -hg), (xw, y0 - 0.02, hg), (sg * xg, y0 - 0.02, hg), (sg * xg, y0 - 0.02, -hg), UP)  # (the sill the lattice stands on)
        xb = sg * (xg - 0.10)
        for a, b in zip(top, top[1:]):  # the barge board
            a, b = V(xb, a[1] + 0.02, a[2]), V(xb, b[1] + 0.02, b[2])
            m.quad(bm, a - UP * 0.32, b - UP * 0.32, b, a, (sg, 0, 0))
            if full:
                m.quad(bd, a - UP * 0.32 - V(sg * 0.07, 0, 0), b - UP * 0.32 - V(sg * 0.07, 0, 0), b - UP * 0.32, a - UP * 0.32, -UP)
                m.quad(R["soffit"], V(xw, a[1], a[2]), V(xw, b[1], b[2]), b, a, -UP, fit=False)
        pts = [(0.0, 0.0), (0.26, -0.20), (0.18, -0.52), (0.0, -0.74), (-0.18, -0.52), (-0.26, -0.20)]  # the pendant (gegyo)
        m.poly([V(xb + sg * 0.03, yr - 0.08 + q[1], q[0]) for q in pts], [bm.uv(1.0 + q[0], 0.02 + (q[1] + 0.74) * 0.36) for q in pts], (sg, 0, 0))
    mark(m, "gables")
    # The great ridge, an onigawara at each end.
    ridge_run(m, R, (-xg - 0.06, yr + 0.03, 0), (xg + 0.06, yr + 0.03, 0), 0.46, 0.46, 0.10, 0.10, full=full)
    for sg in (1, -1):
        oni(m, R, (sg * (xg + 0.06), yr + 0.03, 0), (sg, 0, 0), 0.95, 0.04)
    mark(m, "ridge")
    return m


def temple_far(f):
    c = TP
    hx, hz, yf, H, xe, ze, ye, dg, px, pz, py = c["hx"], c["hz"], c["yf"], c["H"], c["xe"], c["ze"], c["ye"], c["dg"], c["px"], c["pz"], c["py"]
    stone = f.group("stone", f.colour((-9, -1, -9), (9, py - 0.05, 9)))
    f.box(stone, (-px, -FOOT, -pz), (px, py, pz), "-y")
    f.box(stone, (-2.0, -FOOT, pz), (2.0, py * 0.5, pz + 1.6), "-y-z")
    f.box(f.group("walls", f.colour((-hx - 0.3, yf, -hz - 0.3), (hx + 0.3, yf + H, hz + 0.3))), (-hx, py, -hz), (hx, yf + H + 0.4, hz), "-y+y")
    tiles = f.group("tiles", f.colour(lo=(-9, ye, -9), ny=(0.4, 1)))
    xg, yg, yr = xe - dg, ye + tp_prof(dg) + 0.1, ye + tp_prof(ze) + 0.3
    for sg in (1, -1):
        f.poly(tiles, [(-xe, ye, sg * ze), (xe, ye, sg * ze), (xg, yg, sg * (ze - dg)), (-xg, yg, sg * (ze - dg))], (0, 1, sg))
        f.poly(tiles, [(-xg, yg, sg * (ze - dg)), (xg, yg, sg * (ze - dg)), (xg, yr, 0), (-xg, yr, 0)], (0, 1, sg))
        f.poly(tiles, [(sg * xe, ye, ze), (sg * xe, ye, -ze), (sg * xg, yg, -(ze - dg)), (sg * xg, yg, ze - dg)], (sg, 1, 0))
    gab = f.group("gable", f.colour((-9, yg, -ze + dg), (9, yr, ze - dg), (-0.3, 0.3)))
    for sg in (1, -1):
        f.poly(gab, [(sg * xg, yg, ze - dg), (sg * xg, yg, -(ze - dg)), (sg * xg, yr, 0)], (sg, 0, 0))


# ----------------------------------------------------------------------------------------------
# longhouse: a house on stilts of the Talamanca rainforest (Bribri / Cabecar country, Costa Rica)
# ----------------------------------------------------------------------------------------------
LH = dict(hx=4.4, z0=-2.9, z1=1.6, zv=3.7, yf=1.5, H=2.1, xe=5.2, zb=-3.9, zf=4.05, ye=3.0, tn=0.76, hr=2.2,
          px=[-4.3, -2.15, 0.0, 2.15, 4.3], pz=[-2.8, -0.6, 1.5], vx=[-4.3, -2.6, -0.85, 0.85, 2.6, 4.3], vz=3.6)
LH_FRONT = [("door", 1.55, 0.0, 2.40, 1.85), ("win", 3.95, 0.95, 4.85, 1.65), ("door", 6.20, 0.0, 7.05, 1.85)]  # on the wall's elevation, from its left end
LH_BACK = [("win", 1.6, 0.95, 2.4, 1.6), ("win", 6.1, 0.95, 6.9, 1.6)]
LH_SIDE = [("win", 1.9, 0.95, 2.7, 1.6)]
CHONTA = (rgb(54, 42, 33), rgb(124, 100, 76), 0.45, rgb(138, 132, 120))  # split chonta palm: dark, light, how grey, the grey
POLE = (rgb(74, 56, 40), rgb(132, 106, 78), 0.4, rgb(140, 134, 122))  # a peeled hardwood pole
PALM_D, PALM_L, PALM_G = rgb(62, 48, 34), rgb(172, 144, 100), rgb(128, 120, 106)
JMOSS = rgb(62, 88, 40)
CLAY = rgb(110, 70, 44)
CW = bj.KAW_E  # a course of thatch


def lh_dims():
    c = dict(LH)
    c["zr"] = (c["zb"] + c["zf"]) / 2
    c["run"] = (c["zf"] - c["zb"]) / 2
    c["rise"] = c["run"] * c["tn"]
    c["yr"] = c["ye"] + c["rise"]
    c["xr"] = c["xe"] - c["hr"]
    return c


def palm_thatch(L, cw, moss=0.6):
    """Palm-leaf thatch, the eave at the bottom: split leaves tied to laths in courses, each hanging shaggy over
    the one below; grey with years of rain, moss on it. (col, hgt, rough)."""
    st, leaf, big = L.noise(0.035, 0.7, 1.2), L.noise(0.09, 0.6, 1.6), L.noise(1.2, beta=2.2)
    yy = L.Y + cw * (0.22 * L.noise(0.10, 0.3, 1.5) + 0.16 * L.noise(0.03, 0.3, 1.0))
    k = np.floor(yy / cw)
    fy = yy / cw - k
    tn = np.sin(k * 12.9898 + 4.1) * 0.5
    t = np.clip(0.46 + 0.24 * st + 0.18 * leaf + 0.10 * big + 0.08 * tn, 0, 1)
    col = mix(PALM_D, PALM_L, t)
    col = mix(col, PALM_G * (0.7 + 0.5 * t)[..., None], np.clip(0.45 + 0.3 * L.noise(1.0, beta=2.4) + 0.15 * leaf, 0, 1) * 0.4)
    sh = smoothstep(0.78, 1.0, fy)
    col = col * (1 - 0.6 * sh * (0.75 + 0.25 * leaf.clip(-1, 1)))[..., None] * (1 + 0.14 * smoothstep(0.16, 0.0, fy))[..., None]
    col = col * (1 - 0.35 * smoothstep(0.9, 1.8, L.noise(0.012, 0.25, 0.8)))[..., None]  # the slits between leaves
    ms = smoothstep(0.7, 1.7, L.noise(0.9, beta=2.4) + 0.25 * L.noise(0.12, beta=1.8) + 0.3 * fy) * moss
    col = mix(col, JMOSS * (0.8 + 0.3 * leaf.clip(-1, 1))[..., None], ms * 0.65)
    hgt = 0.04 * (1 - fy) ** 0.7 + 0.006 * st + 0.010 * leaf + 0.006 * ms
    return col, hgt, 0.9 + 0.04 * st.clip(-1, 1)


def lh_wall(L, W, H, feats, seed):
    """A wall of split palm slats stood upright and lashed to three rails; doorways and window holes in it."""
    D = Layer(L.wm, L.hm, L.ppm, seed + 1)
    mt, gap = boards(D, False, 0.075, CHONTA[0], CHONTA[1], 0.009, CHONTA[2], CHONTA[3], 0.32, depth=0.012, cup=0.006)
    L.mat(ONE(L), mt)
    L.shade(gap * smoothstep(-0.3, 1.2, L.noise(0.4, 0.05, 1.5)), 0.5)  # the dark of the room through the gaps
    new = smoothstep(1.5, 1.7, L.noise(0.075, 30.0, 0.2))  # a slat or two put in lately
    L.tint(new * (1 - gap), rgb(176, 150, 106), 0.5)
    wh = wood(L, True, POLE)
    for yy in (0.22, 1.02, H - 0.2):
        r = L.rect(-1, yy - 0.04, W + 1, yy + 0.04, 0.8)
        L.shade(L.rect(-1, yy - 0.075, W + 1, yy - 0.04, 1.5), 0.4, 0.3)
        L.put(r, wh[0] * (0.85 + 0.3 * smoothstep(-0.04, 0.04, L.Y - yy))[..., None], 0.03, 0.75)
        lash = r * np.exp(-((((L.X + 0.2) % 0.6) - 0.3) / 0.02) ** 2)
        L.put(lash, rgb(46, 36, 26), 0.036, 0.8)
    for kind, x0, y0, x1, y1 in feats:
        fr = 0.07
        m = L.rect(x0 - fr, y0 - (fr if kind == "win" else 0), x1 + fr, y1 + fr, 0.6)
        L.put(m, wh[0] * 1.05, 0.03, 0.75)
        inner = L.rect(x0, y0, x1, y1, 0.6)
        L.put(inner, np.asarray(rgb(16, 13, 10), np.float32) * (1 + 0.3 * L.noise(0.3, beta=2.0))[..., None], -0.03, 0.9, 0.4)
        if kind == "door":
            L.put(inner * L.rect(x0, y0, x1, y0 + 0.16, 3.0), rgb(40, 32, 24), -0.02, 0.85)
    # The weather: green and damp low down, where the rain blows in under the eave; dry and pale up under it.
    L.tint(smoothstep(0.2, 1.5, streaks(L, 0.08, 1.2)) * smoothstep(H, 0.2, L.Y), rgb(70, 66, 56), 0.3)
    g = smoothstep(0.9, 0.0, L.Y + 0.4 * L.noise(0.5, beta=2.0)) * smoothstep(-0.8, 1.0, L.noise(0.3, beta=2.0))
    L.tint(g, rgb(74, 92, 50), 0.5)
    L.tint(smoothstep(0.35, 0.0, L.Y), rgb(60, 50, 38), 0.35)
    L.shade(smoothstep(H - 0.6, H, L.Y), 0.2, 0.4)


def longhouse_paint(atl):
    c = lh_dims()
    s = 800
    L = Layer(2.4, 8 * CW, 84, s + 1)
    L.mat(ONE(L), palm_thatch(L, CW))
    atl.add("roof", L)
    L = Layer(0.54, 0.09, 100, s + 2)  # a course's butts: leaf ends, dark between
    L.put(ONE(L), mix(PALM_D * 0.6, PALM_L * 0.8, np.clip(0.5 + 0.5 * L.noise(0.015, 0.2, 0.8), 0, 1)), 0.004 * L.noise(0.015, beta=1.0), 0.9, 0.7)
    L.shade(smoothstep(0.035, 0.0, L.Y), 0.5)
    atl.add("tedge", L)
    # The eave's fringe, cut out: the last leaves hanging ragged.
    L = Layer(2.4, 0.34, 84, s + 3)
    col, hgt, rough = palm_thatch(L, 0.34, 0.4)
    L.put(ONE(L), col * 0.9, hgt * 0.3, rough)
    ragged = 0.13 + 0.09 * L.noise(0.03, 3.0, 1.0) + 0.05 * L.noise(0.25, 3.0, 1.6)
    L.a = ((L.Y > ragged) & ~((L.Y < 0.22) & (L.noise(0.012, 0.4, 0.6) > 1.1))).astype(np.float32)
    L.shade(smoothstep(0.26, 0.34, L.Y), 0.3)
    atl.add("fringe", L)
    # The roof from inside: pole rafters, the laths, the leaves' pale backs tied to them, smoked dark.
    L = Layer(2.4, 2.4, 48, s + 4)
    L.put(ONE(L), mix(rgb(34, 28, 22), rgb(92, 76, 54), np.clip(0.4 + 0.3 * L.noise(0.04, 0.4, 1.2) + 0.2 * L.noise(0.8, beta=2.0), 0, 1)), 0.0, 0.9, 0.6)
    lath = np.exp(-(((L.Y % 0.3) - 0.15) / 0.02) ** 2)
    L.put(lath, rgb(70, 56, 40), 0.02, 0.8)
    raf = 1 - smoothstep(0.035, 0.06, np.abs((L.X % 0.6) - 0.3))
    L.shade(np.clip(1 - smoothstep(0.05, 0.14, np.abs((L.X % 0.6) - 0.3)) - raf, 0, 1), 0.4)
    wv = wood(L, False, POLE)
    L.put(raf, wv[0] * 0.7, 0.05, 0.8)
    atl.add("under", L)
    L = Layer(2.4, 0.66, 72, s + 5)  # the ridge roll: leaves laid over the ridge, their ends down either slope
    col, hgt, rough = palm_thatch(L, 0.33, 0.45)
    L.put(ONE(L), col, hgt, rough)
    atl.add("ridge", L)
    # Timber: a peeled pole (posts, rails, rafters), its end; the floor of split palm; the notched log.
    L = Layer(2.4, 0.4, 72, s + 6)
    wd = wood(L, True, POLE)
    L.put(ONE(L), wd[0], wd[1], wd[2])
    L.shade(cracks(L, 5, 0.5, 0.004, down=0.0), 0.35)
    L.tint(smoothstep(0.6, 1.8, L.noise(0.3, beta=2.0)), rgb(98, 106, 84), 0.3)
    atl.add("pole", L)
    L = Layer(2.4, 0.72, 64, s + 7)  # a stilt: its foot (the strip's left end) dark and green with the wet
    wd = wood(L, True, (rgb(60, 46, 36), rgb(112, 92, 70), 0.5, rgb(132, 128, 118)))
    L.put(ONE(L), wd[0], wd[1], wd[2])
    L.shade(cracks(L, 6, 0.6, 0.005, down=0.0), 0.4)
    L.tint(smoothstep(1.5, 0.5, L.X + 0.3 * L.noise(0.3, beta=2.0)), rgb(66, 84, 46), 0.55)
    L.tint(smoothstep(1.0, 0.6, L.X), rgb(72, 54, 38), 0.5)
    atl.add("stilt", L)
    L = Layer(0.24, 0.24, 100, s + 8)
    end_grain(L, POLE[0] * 1.2, POLE[1] * 1.15, 10)
    atl.add("pend", L)
    L = Layer(2.4, 1.2, 72, s + 9)
    mt, gap = boards(L, False, 0.09, CHONTA[0] * 1.1, CHONTA[1] * 1.1, 0.008, 0.35, CHONTA[3], 0.3, depth=0.01, cup=0.005)
    L.mat(ONE(L), mt)
    L.tint(smoothstep(0.5, 1.6, L.noise(0.4, beta=2.0)), rgb(110, 84, 60), 0.3)  # mud trodden in
    L.tint(smoothstep(0.5, 0.0, L.Y) * (0.5 + 0.5 * L.noise(0.2, beta=2.0).clip(-1, 1)), rgb(96, 104, 80), 0.4)  # green along the wet edge
    atl.add("deck", L)
    L = Layer(1.6, 0.8, 40, s + 10)  # under the floor
    mt, _ = boards(L, False, 0.09, rgb(26, 21, 17), rgb(58, 47, 37), 0.01, 0.0, None, 0.25)
    L.mat(ONE(L), mt)
    L.ao *= 0.6
    atl.add("below", L)
    L = Layer(1.2, 0.5, 72, s + 11)  # the log stair: adzed, its treads worn pale and muddy
    wd = wood(L, True, (rgb(66, 50, 36), rgb(128, 104, 76), 0.3, rgb(140, 134, 122)))
    L.put(ONE(L), wd[0], wd[1] + 0.004 * L.noise(0.04, beta=1.2), wd[2])
    L.tint(smoothstep(0.3, 1.5, L.noise(0.2, beta=2.0)), CLAY, 0.3)
    atl.add("log", L)
    L = Layer(0.6, 0.3, 72, s + 12)
    wd = wood(L, True, (rgb(120, 96, 70), rgb(176, 150, 112), 0.2, rgb(150, 144, 132)))
    L.put(ONE(L), wd[0], wd[1], wd[2])
    L.tint(smoothstep(0.0, 1.4, L.noise(0.12, beta=2.0)), CLAY, 0.45)
    atl.add("tread", L)
    # The dugout: adzed hull, grey outside, mud and old water in it.
    L = Layer(2.4, 0.6, 64, s + 13)
    wd = wood(L, True, (rgb(70, 54, 40), rgb(126, 104, 80), 0.5, rgb(136, 132, 122)))
    L.put(ONE(L), wd[0], wd[1] + 0.003 * L.noise(0.05, 0.03, 1.2), wd[2])
    L.tint(smoothstep(0.3, 0.0, L.Y) * 0.8, rgb(60, 78, 44), 0.5)
    L.shade(cracks(L, 3, 0.6, 0.004, down=0.0), 0.4)
    atl.add("hull", L)
    L = Layer(0.6, 0.3, 48, s + 14)
    L.put(ONE(L), mix(rgb(34, 27, 21), rgb(70, 56, 42), np.clip(0.5 + 0.4 * L.noise(0.2, 0.03, 1.5), 0, 1)), 0.0, 0.9, 0.6)
    atl.add("hullin", L)
    # Firewood under the floor; a stone at the stair's foot.
    L = Layer(1.7, 1.55, 72, s + 15)
    log_ends(L, 0.062, rgb(112, 78, 48), rgb(200, 164, 112), rgb(60, 50, 40), split=0.6)
    L.tint(smoothstep(0.6, 0.0, L.Y), rgb(60, 70, 44), 0.4)
    atl.add("logs", L)
    L = Layer(0.5, 1.2, 64, s + 16)
    mt, _ = boards(L, True, 0.10, rgb(54, 42, 32), rgb(122, 96, 68), 0.014, 0.3, rgb(134, 128, 116), 0.3, depth=0.02, cup=0.012)
    L.mat(ONE(L), mt)
    atl.add("logside", L)
    L = Layer(1.2, 0.9, 64, s + 17)
    L.mat(ONE(L), plaster(L, rgb(112, 110, 100), rgb(78, 78, 72), feat=0.3, bump=0.01, wave=0.015))
    L.tint(smoothstep(0.2, 1.4, L.noise(0.25, beta=2.0)), JMOSS, 0.6)
    L.tint(smoothstep(0.5, 0.0, L.Y - 0.3), CLAY, 0.4)
    atl.add("stone", L)
    # Things about the house: cloth (four pieces of washing side by side), a hammock's netting, plantains, a pot.
    L = Layer(1.6, 0.6, 72, s + 18)
    for i, (c0, c1) in enumerate(((rgb(176, 52, 44), rgb(150, 40, 36)), (rgb(210, 172, 60), rgb(190, 150, 48)), (rgb(222, 216, 200), rgb(196, 190, 176)), (rgb(52, 110, 140), rgb(40, 90, 120)))):
        m = L.rect(0.4 * i, -1, 0.4 * (i + 1), 2, 0.5)
        fold = L.noise(0.08, 0.6, 1.8)
        L.put(m, mix(c0, c1, np.clip(0.5 + 0.4 * fold, 0, 1)) * (0.9 + 0.1 * L.noise(0.01, beta=0.6))[..., None], 0.004 * fold, 0.85)
        if i == 0:
            L.tint(m * (((L.Y % 0.12) < 0.03)), rgb(226, 214, 190), 0.7)
    L.tint(smoothstep(0.5, 1.8, L.noise(0.3, beta=2.0)), rgb(120, 110, 96), 0.2)
    atl.add("cloth", L)
    L = Layer(1.2, 0.7, 72, s + 19)
    w = np.maximum(np.abs(np.sin((L.X + L.Y) * 60)), np.abs(np.sin((L.X - L.Y) * 60)))
    L.put(ONE(L), mix(rgb(120, 98, 66), rgb(196, 174, 130), np.clip(w ** 3 + 0.2 * L.noise(0.3, beta=2.0), 0, 1)), 0.003 * w, 0.9)
    for yy in (0.03, 0.67):
        L.put(L.rect(-1, yy - 0.025, 2, yy + 0.025, 0.8), rgb(150, 126, 88), 0.006, 0.85)
    atl.add("net", L)
    L = Layer(0.9, 0.6, 72, s + 20)
    L.put(ONE(L), rgb(30, 40, 20), -0.01, 0.8, 0.5)
    fx, fy = (L.X % 0.075) / 0.075, ((L.Y + 0.05 * np.floor(L.X / 0.075)) % 0.2) / 0.2
    fin = (1 - np.abs(fx - 0.5) * 2) ** 0.5 * smoothstep(0.0, 0.15, fy) * smoothstep(1.0, 0.8, fy)
    L.put(smoothstep(0.2, 0.5, fin), mix(rgb(70, 110, 40), rgb(150, 170, 66), np.clip(fin + 0.2 * L.noise(0.2, beta=2.0), 0, 1)), 0.02 * fin, 0.55)
    atl.add("plantain", L)
    L = Layer(0.9, 0.5, 64, s + 21)
    L.mat(ONE(L), plaster(L, rgb(150, 92, 60), rgb(110, 66, 44), feat=0.3, bump=0.004, wave=0.002))
    L.tint(smoothstep(0.25, 0.0, L.Y) + smoothstep(0.8, 1.8, L.noise(0.2, beta=2.0)), rgb(40, 32, 28), 0.6)  # soot from the fire
    atl.add("pot", L)
    L = Layer(2.4, 0.1, 84, s + 22)  # split bamboo, weathered
    node = np.exp(-((((L.X + 0.02 * L.noise(0.3, 0.02)) % 0.38) - 0.19) / 0.007) ** 2)
    L.put(ONE(L), mix(rgb(112, 110, 70), rgb(176, 162, 110), np.clip(0.5 + 0.35 * L.noise(0.5, 0.02, 1.5) + 0.2 * L.noise(0.4, beta=2.0), 0, 1)) * (1 - 0.5 * node)[..., None], 0.003 * node, 0.5)
    L.tint(smoothstep(0.3, 1.5, L.noise(0.3, beta=2.0)), rgb(70, 84, 50), 0.4)
    atl.add("bamboo", L)
    L = Layer(1.9, 1.7, 56, s + 23)  # a steel drum: blue paint, rust through it, ribs round it
    L.put(ONE(L), mix(rgb(40, 74, 110), rgb(58, 98, 136), np.clip(0.5 + 0.4 * L.noise(0.3, beta=2.0), 0, 1)), 0.0, 0.5)
    rust = smoothstep(0.3, 1.2, L.noise(0.25, beta=2.0) + 0.5 * L.noise(0.04, beta=1.2) + 0.8 * smoothstep(0.6, 0.0, L.Y - FOOT) + 0.5 * smoothstep(1.5, 1.7, L.Y))
    L.put(rust, mix(rgb(96, 52, 30), rgb(140, 84, 44), np.clip(0.5 + 0.5 * L.noise(0.05, beta=1.2), 0, 1)), 0.002, 0.85)
    for yy in (FOOT + 0.30, FOOT + 0.58):
        rib = np.exp(-((L.Y - yy) / 0.018) ** 2)
        L.hgt += 0.012 * rib
        L.shade(np.exp(-((L.Y - yy + 0.03) / 0.015) ** 2), 0.3)
    L.tint(smoothstep(0.5, 0.0, L.Y - FOOT), CLAY, 0.5)
    atl.add("drum", L)
    L = Layer(0.6, 0.6, 48, s + 24)
    L.put(ONE(L), mix(rgb(22, 28, 24), rgb(70, 92, 96), np.clip(0.3 + 0.3 * L.noise(0.4, beta=2.2), 0, 1)), 0.0, 0.08)
    atl.add("water", L)
    # The walls.
    W = 2 * c["hx"]
    for key, w, feats in (("front", W, LH_FRONT), ("back", W, LH_BACK), ("side", c["z1"] - c["z0"], LH_SIDE)):
        L = Layer(w, c["H"], 80 if key != "back" else 64, s + 30 + len(key))
        lh_wall(L, w, c["H"], feats, s + 40 + len(key))
        atl.add(key, L)
    L = Layer(0.9, 0.7, 72, s + 50)  # a window's flap of slats on a pole frame
    mt, gap = boards(L, False, 0.075, CHONTA[0], CHONTA[1], 0.009, CHONTA[2], CHONTA[3], 0.3, depth=0.012)
    L.mat(ONE(L), mt)
    wh = wood(L, True, POLE)
    L.put(1 - L.rect(0.05, 0.05, 0.85, 0.65, 0.6), wh[0], 0.02, 0.75)
    atl.add("flap", L)


def tube(m, reg, pts, r, n=5, end=None, caps=(True, True)):
    """A pole through pts."""
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        m.cyl(reg, a, b, r, r, n, end=end, caps=(caps[0] and i == 0, caps[1] and i == len(pts) - 2))


def lh_roof(m, R, c, full):
    xe, zb, zf, ye, tn, hr, zr, run, rise, yr, xr = (c[k] for k in ("xe", "zb", "zf", "ye", "tn", "hr", "zr", "run", "rise", "yr", "xr"))
    Lm, Le = math.hypot(run, rise), math.hypot(hr, rise)
    cp, sp, ce, se = run / Lm, rise / Lm, hr / Le, rise / Le
    step, lap = (1, 0.05) if full else (4, 0.09)
    # The thatch, in courses.
    for sg in (1, -1):
        lim = lambda s: xe - hr * s / Lm  # noqa: E731
        bj.kawara_slope(m, R, (0, ye, zr + sg * run), (sg, 0, 0), (0, sp, -sg * cp), Lm, lambda s: -lim(s), lim, True, step, lap)
        lime = lambda s: run * (1 - s / Le)  # noqa: E731
        bj.kawara_slope(m, R, (sg * xe, ye, zr), (0, 0, -sg), (-sg * ce, se, 0), Le, lambda s: -lime(s), lime, True, step, lap)
    mark(m, "thatch")
    # The eaves: the thatch's thick edge, the fringe hanging from it; the roof's dark underside.
    un, fr, te = R["under"], R["fringe"], R["tedge"]
    cs = [V(-xe, ye, zf), V(xe, ye, zf), V(xe, ye, zb), V(-xe, ye, zb)]
    rd = [V(-xr, yr, zr), V(xr, yr, zr)]
    for i in range(4):
        a, b = cs[i], cs[(i + 1) % 4]
        out = unit(np.cross(b - a, UP))
        band(m, fr, a + out * 0.03 - UP * 0.24, b + out * 0.03 - UP * 0.24, a + out * 0.03 + UP * 0.10, b + out * 0.03 + UP * 0.10, out, v0=0.0)
        if full:
            band(m, fr, b - out * 0.10 - UP * 0.20, a - out * 0.10 - UP * 0.20, b - out * 0.10 + UP * 0.14, a - out * 0.10 + UP * 0.14, out, v0=0.0)
    lo = UP * 0.03
    for a, b, p, q in ((cs[0], cs[1], rd[0], rd[1]), (cs[2], cs[3], rd[1], rd[0])):
        band(m, un, a - lo, b - lo, p - lo, q - lo, -UP)
    for a, b, p in ((cs[1], cs[2], rd[1]), (cs[3], cs[0], rd[0])):
        mid = (a + b) / 2
        for u, w in ((a, mid), (mid, b)):
            m.poly([u - lo, w - lo, p - lo], [un.uv(0.0 if u is a else 1.2, 0), un.uv(1.2 if u is a else 2.4, 0), un.uv(1.2, 2.4)], -UP)
    mark(m, "eaves")
    # The ridge: a roll of leaves over it, held down by crossed poles; a roll down each hip.
    rg = R["ridge"]
    r, nseg = 0.20, 4 if full else 2
    a, b = V(-xr - 0.25, yr + 0.05, zr), V(xr + 0.25, yr + 0.05, zr)
    arc = [(-math.cos(math.pi * (j / nseg)) * r * 1.5, math.sin(math.pi * (j / nseg)) * r - 0.06 * abs(math.cos(math.pi * (j / nseg)))) for j in range(nseg + 1)]
    for k in range(3):
        pa, pb = lerp(a, b, k / 3), lerp(a, b, (k + 1) / 3)
        for j in range(nseg):
            (z0, y0), (z1, y1) = arc[j], arc[j + 1]
            n0, n1 = unit(V(0, y0 + 0.1, z0)), unit(V(0, y1 + 0.1, z1))
            va, vb = rg.hm * j / nseg, rg.hm * (j + 1) / nseg
            m.poly([pa + V(0, y0, z0), pb + V(0, y0, z0), pb + V(0, y1, z1), pa + V(0, y1, z1)], [rg.uv(0, va), rg.uv(rg.wm, va), rg.uv(rg.wm, vb), rg.uv(0, vb)], n0 + n1, [n0, n0, n1, n1])
    for p, sg in ((a, -1), (b, 1)):
        m.poly([p + V(0, y, z) for z, y in arc], [rg.uv(1.2 + z, 0.1 + y) for z, y in arc], (sg, 0, 0))
    for sx in (1, -1):
        for sz in (1, -1):
            top, bot = V(sx * xr, yr + 0.02, zr), V(sx * (xe - 0.15), ye + 0.12, zr + sz * (run - 0.15))
            t = unit(top - bot)
            sd = unit(np.cross(UP, t))
            up = np.cross(t, sd)
            pr = [(-0.22, -0.02), (-0.09, 0.11), (0.09, 0.11), (0.22, -0.02)]
            ln = np.linalg.norm(top - bot)
            for (x0, y0), (x1, y1), v in zip(pr, pr[1:], (0.0, 0.22, 0.44)):
                n0, n1 = unit(sd * x0 + up * 0.15), unit(sd * x1 + up * 0.15)
                m.poly([bot + sd * x0 + up * y0, top + sd * x0 + up * y0, top + sd * x1 + up * y1, bot + sd * x1 + up * y1],
                       [rg.uv(0, v), rg.uv(min(ln, rg.wm), v), rg.uv(min(ln, rg.wm), v + 0.2), rg.uv(0, v + 0.2)], up, [n0, n0, n1, n1])
    n = 8 if full else 4
    for i in range(n):
        x = -xr + 0.1 + (2 * xr - 0.2) * i / (n - 1)
        for sg in (1, -1):
            p = V(x + sg * 0.05, yr + 0.20, zr)
            d = V(0, sp, -sg * cp)
            m.beam(R["pole"], p - d * 1.15 + UP * 0.02, p + d * 0.42 + UP * 0.02, 0.055, 0.055, end=R["pend"], caps=(True, True) if full else (False, False))
    mark(m, "ridge")
    return cp, sp


def longhouse_build(R, mid=False):
    c = lh_dims()
    m = Mesh(81)
    full = not mid
    hx, z0, z1, zv, yf, H, xe, zb, zf, ye, tn = (c[k] for k in ("hx", "z0", "z1", "zv", "yf", "H", "xe", "zb", "zf", "ye", "tn"))
    pl, sl, pe, dk, bl = R["pole"], R["stilt"], R["pend"], R["deck"], R["below"]
    wt = yf + H
    # The stilts, the beams on them, the floor.
    yb = yf - 0.36
    ns = 6 if full else 4
    for x in c["px"]:
        for z in c["pz"]:
            if full or z != c["pz"][1]:
                m.cyl(sl, (x, -FOOT, z), (x, yb, z), 0.12, 0.105, ns, caps=(False, False), ref=(0, 0, 1))
    for x in c["vx"]:
        m.cyl(sl, (x, -FOOT, c["vz"]), (x, yb, c["vz"]), 0.11, 0.095, ns, caps=(False, False), ref=(0, 0, 1))
    for x in sorted(set(c["px"] + c["vx"])) if full else (c["px"][0], c["px"][-1]):  # girders across, on the stilts
        m.box(pl, (x - 0.07, yb, z0 - 0.15), (x + 0.07, yb + 0.14, zv + 0.02), "z", end=pe, skip="+y")
    for z in grid(c["pz"][0], c["vz"], 0.72) if full else (c["pz"][0], c["vz"]):  # joists along, on the girders
        m.box(pl, (-hx - 0.2, yb + 0.14, z - 0.06), (hx + 0.2, yf - 0.08, z + 0.06), "x", end=pe, skip="+y")
    fx0, fx1, fz0, fz1 = -hx - 0.12, hx + 0.12, z0 - 0.10, zv + 0.06
    for i in range(4):
        xa, xb = lerp(fx0, fx1, i / 4), lerp(fx0, fx1, (i + 1) / 4)
        for j, (za, zc) in enumerate(((fz0, z1), (z1, fz1))):
            if j == 1 or not full or True:
                m.quad(dk, (xa, yf, zc), (xb, yf, zc), (xb, yf, za), (xa, yf, za), UP, rnd=False, u0=0.0, v0=0.0 if j == 1 else None)
    m.quad(bl, (fx0, yf - 0.08, fz0), (fx1, yf - 0.08, fz0), (fx1, yf - 0.08, fz1), (fx0, yf - 0.08, fz1), -UP, fit=True)
    for a, b, o in ((V(fx0, 0, fz1), V(fx1, 0, fz1), V(0, 0, 1)), (V(fx1, 0, fz1), V(fx1, 0, fz0), V(1, 0, 0)), (V(fx1, 0, fz0), V(fx0, 0, fz0), V(0, 0, -1)), (V(fx0, 0, fz0), V(fx0, 0, fz1), V(-1, 0, 0))):
        band(m, pl, a + UP * (yf - 0.08), b + UP * (yf - 0.08), a + UP * yf, b + UP * yf, o)
    mark(m, "floor")
    # The walls: slats on rails; the door and window holes cut in, a flap propped open over each window.
    walls = [("front", V(-hx, yf, z1), V(1, 0, 0), V(0, 0, 1), LH_FRONT), ("side", V(hx, yf, z1), V(0, 0, -1), V(1, 0, 0), LH_SIDE),
             ("back", V(hx, yf, z0), V(-1, 0, 0), V(0, 0, -1), LH_BACK), ("side", V(-hx, yf, z0), V(0, 0, 1), V(-1, 0, 0), LH_SIDE)]
    for key, o, A, N, feats in walls:
        w = Wall(m, R[key], o, A, N)
        W = R[key].wm
        ops = [f[1:] for f in feats] if full else []
        w.fill([(0, 0), (W, 0), (W, H), (0, H)], ops)
        for f in feats:
            if not full:
                continue
            w.opening(f[1], f[2], f[3], f[4], 0.25 if f[0] == "door" else 0.12, pl)
            if f[0] == "win":  # the flap, hinged at its top, on a prop
                fl = R["flap"]
                a, b = w.P(f[1] - 0.04, f[4] + 0.05, 0.03), w.P(f[3] + 0.04, f[4] + 0.05, 0.03)
                dn = (-UP * 0.80 + N * 0.52) * 0.78
                for oo in (N + UP * 0.5, -N - UP * 0.5):
                    e = unit(oo) * 0.012
                    m.quad(fl, a + dn + e, b + dn + e, b + e, a + e, oo, fit=True)
                m.cyl(pl, w.P(f[3] - 0.1, f[2], 0.02), b + dn - A * 0.14, 0.014, 0.014, 3, caps=(False, False))
        if full:
            for yy in (0.22, 1.02, H - 0.2):  # the rails stand proud of the slats
                u = 0.0
                for f in sorted(f for f in feats if f[2] < yy < f[4]) + [("end", W, 0, W, 0)]:
                    if f[1] - 0.07 - u > 0.05:
                        w.ebox(u, yy - 0.04, f[1] - 0.07, yy + 0.04, 0.035, sides="tb")
                    u = f[3] + 0.07
    for sx in (-1, 1):  # the corner posts, up to the plate
        for z in (z0, z1):
            m.cyl(pl, (sx * hx, yf, z), (sx * hx, wt + 0.05, z), 0.085, 0.08, ns, caps=(False, False), ref=(sx, 0, 1 if z == z1 else -1))
    if full:  # the plate along each wall's top, the tie beams' ends
        for a, b in ((V(-hx - 0.25, wt, z1), V(hx + 0.25, wt, z1)), (V(-hx - 0.25, wt, z0), V(hx + 0.25, wt, z0)), (V(hx, wt, z0 - 0.25), V(hx, wt, z1 + 0.25)), (V(-hx, wt, z0 - 0.25), V(-hx, wt, z1 + 0.25))):
            m.cyl(pl, a, b, 0.07, 0.07, 5, end=pe)
    mark(m, "walls")
    cp, sp = lh_roof(m, R, c, full)
    zr, run = c["zr"], c["run"]
    yat = lambda z: ye + (run - abs(z - zr)) * tn - 0.03  # noqa: E731  (the roof's underside over z)
    # The veranda: posts up to the eave beam, pole rails, the rafters over it.
    vz = c["vz"]
    yv = yat(vz) - 0.08
    for x in c["vx"]:
        m.cyl(pl, (x, yf, vz), (x, yv, vz), 0.075, 0.065, ns, caps=(False, False), ref=(0, 0, 1))
    m.cyl(pl, (-hx - 0.3, yv, vz), (hx + 0.3, yv, vz), 0.07, 0.07, 5 if full else 4, end=pe)
    vx = c["vx"]
    runs = [(V(vx[i], 0, vz), V(vx[i + 1], 0, vz)) for i in (0, 1, 3, 4)] + [(V(sx * (hx - 0.1), 0, z1), V(sx * (hx - 0.1), 0, vz)) for sx in (-1, 1)]
    for a, b in runs:
        for yy in (0.50, 0.95) if full else (0.95,):
            m.cyl(pl, a + UP * (yf + yy), b + UP * (yf + yy), 0.032, 0.032, 5 if full else 3, caps=(False, False))
    if full:
        for i in range(15):  # pole rafters, front and back
            x = -4.9 + 9.8 * i / 14
            for zs, ze_, sg in ((zf - 0.25, z1 - 0.3, 1), (zb + 0.25, z0 + 0.3, -1)):
                zh = zr + sg * run * (1 - max(0.0, (xe - abs(x)) / c["hr"] - 0.08))  # (no further than the hip)
                ze_ = max(ze_, zh) if sg > 0 else min(ze_, zh)
                if abs(ze_ - zs) > 0.3:
                    m.cyl(pl, (x, yat(zs) - 0.06, zs), (x, yat(ze_) - 0.06, ze_), 0.04, 0.04, 4, caps=(False, False))
        for sx in (-1, 1):
            for i in range(6):
                z = zr - 3.0 + 6.0 * i / 5
                f0, f1 = 0.06, min(0.5, 1 - abs(z - zr) / run - 0.05)
                if f1 > f0 + 0.05:
                    p = lambda f: V(sx * (xe - c["hr"] * f), ye + c["rise"] * f - 0.09, z)  # noqa: E731
                    m.cyl(pl, p(f0), p(f1), 0.04, 0.04, 4, caps=(False, False))
    mark(m, "veranda")
    # The stair: a log with steps cut in it, its foot on a stone; a pole to hold by.
    top, bot = V(0, yf + 0.02, zv + 0.0), V(0, 0.10, 4.82)
    d = unit(bot - top)
    nrm = unit(np.cross(V(1, 0, 0), d))
    nrm = nrm if nrm[1] > 0 else -nrm
    ln = np.linalg.norm(bot - top)
    m.cyl(R["log"], top - d * 0.25 - nrm * 0.10, bot + d * 0.1 - nrm * 0.10, 0.15, 0.17, 6 if full else 4, end=pe, ref=(1, 0, 0))
    k = 7
    for i in range(k):
        p = top + d * (ln * (i + 0.35) / k) + nrm * 0.02  # the notch's inner corner, on the log's back
        tr = 0.20
        q = p + V(0, 0, tr)  # the tread's nose
        b2 = p + d * (ln / k) * 0.98  # where the cut runs out, at the next notch
        hw = 0.14
        X = V(hw, 0, 0)
        m.quad(R["tread"], p - X, p + X, q + X, q - X, UP)
        m.quad(R["log"], q - X, q + X, b2 + X, b2 - X, nrm + V(0, 0, 0.5))
        for sg in (-1, 1):
            m.poly([p + X * sg, q + X * sg, b2 + X * sg], [R["log"].uv(0.1, 0.05), R["log"].uv(0.3, 0.05), R["log"].uv(0.25, 0.25)], (sg, 0, 0))
    bj.rock(m, R["stone"], 0.05, -FOOT, 4.78, 0.62, 0.42, FOOT + 0.10, n=7 if full else 5, seed=5)
    if full:
        m.cyl(pl, (0.72, -0.3, 4.9), (0.82, yf + 1.0, zv - 0.05), 0.028, 0.024, 4, caps=(False, True))
    mark(m, "stair")
    if mid:
        return m
    # About the house. A hammock slung across the veranda's end; washing on a line; plantains hung to ripen;
    # a bench, cooking pots; under the floor a dugout on two poles, and firewood out of the rain.
    a, b = V(-4.25, yf + 1.55, vz - 0.05), V(-2.7, yf + 1.5, z1 + 0.1)
    t = unit(b - a)
    sd = unit(np.cross(UP, t))
    nt = R["net"]
    hs = []
    for i in range(7):
        f = i / 6
        ctr = lerp(a, b, f) - UP * (0.85 * 4 * f * (1 - f))
        wd_ = 0.04 + 0.34 * math.sin(math.pi * f) ** 0.8
        hs.append((ctr - sd * wd_ + UP * 0.10 * math.sin(math.pi * f), ctr - UP * 0.10 * math.sin(math.pi * f), ctr + sd * wd_ + UP * 0.10 * math.sin(math.pi * f), f))
    for (l0, c0, r0, f0), (l1, c1, r1, f1) in zip(hs, hs[1:]):
        for p0, p1, q0, q1, va, vb in ((l0, l1, c0, c1, 0.0, 0.35), (c0, c1, r0, r1, 0.35, 0.7)):
            for o in (UP, -UP):
                e = o * 0.005
                m.poly([p0 + e, p1 + e, q1 + e, q0 + e], [nt.uv(1.2 * f0, va), nt.uv(1.2 * f1, va), nt.uv(1.2 * f1, vb), nt.uv(1.2 * f0, vb)], o)
    cl = R["cloth"]
    la, lb = V(vx[3], yf + 1.62, vz - 0.02), V(vx[5], yf + 1.60, vz - 0.02)
    tube(m, pl, [la, lerp(la, lb, 0.5) - UP * 0.05, lb], 0.008, 3, caps=(False, False))
    for i, (f, wd_, hg) in enumerate(((0.16, 0.5, 0.75), (0.36, 0.42, 0.5), (0.58, 0.62, 0.85), (0.82, 0.46, 0.6))):
        p = lerp(la, lb, f) - UP * 0.045
        q = [p - V(wd_ / 2, 0, 0), p + V(wd_ / 2, 0, 0), p + V(wd_ / 2 - 0.02, -hg, 0.03), p - V(wd_ / 2 - 0.02, hg, -0.05)]
        uv = [cl.uv(0.4 * i + 0.02, 0.58), cl.uv(0.4 * i + 0.38, 0.58), cl.uv(0.4 * i + 0.38, max(0.02, 0.58 - hg * 0.65)), cl.uv(0.4 * i + 0.02, max(0.02, 0.58 - hg * 0.65))]
        for o in (V(0, 0, 1), V(0, 0, -1)):
            m.poly([x + o * 0.004 for x in q], uv, o)
    px_, pz_ = -0.6, z1 + 0.5
    m.cyl(pl, (px_, yat(pz_) - 0.1, pz_), (px_, yf + 1.75, pz_), 0.012, 0.02, 3, caps=(False, False))
    lathe(m, R["plantain"], [(0.03, yf + 1.15), (0.17, yf + 1.25), (0.21, yf + 1.48), (0.15, yf + 1.68), (0.03, yf + 1.76)], 6, at=(px_, 0, pz_))
    m.box(dk, (1.2, yf + 0.36, z1 + 0.12), (3.2, yf + 0.41, z1 + 0.46), "x", end=pe)
    for x in (1.45, 2.95):
        m.cyl(R["log"], (x, yf, z1 + 0.29), (x, yf + 0.36, z1 + 0.29), 0.11, 0.10, 5, caps=(False, False))
    for x, z, sc in ((3.75, z1 + 0.35, 1.0), (4.0, z1 + 0.75, 0.7)):
        lathe(m, R["pot"], [(0.10 * sc, yf), (0.21 * sc, yf + 0.12 * sc), (0.23 * sc, yf + 0.26 * sc), (0.15 * sc, yf + 0.38 * sc), (0.17 * sc, yf + 0.43 * sc)], 6, at=(x, 0, z))
        m.poly([V(x + 0.15 * sc * math.sin(j * math.pi / 3), yf + 0.40 * sc, z + 0.15 * sc * math.cos(j * math.pi / 3)) for j in range(6)], [R["below"].uv(0.3 + 0.2 * math.sin(j), 0.3 + 0.2 * math.cos(j)) for j in range(6)], UP)
    mark(m, "veranda things")
    # The dugout, upside up on two poles lashed between the stilts.
    cy, cz = 0.62, -1.7
    for x in (-2.15, 0.0):
        m.cyl(pl, (x, cy - 0.06, c["pz"][0] - 0.2), (x, cy - 0.06, c["pz"][1] + 0.2), 0.05, 0.05, 4, end=pe)
    hu, hi_ = R["hull"], R["hullin"]
    xs_ = [-3.75, -3.3, -2.4, -1.0, 0.4, 1.2, 1.6]
    wd_ = [0.03, 0.2, 0.3, 0.33, 0.28, 0.17, 0.03]
    dp = [0.10, 0.26, 0.33, 0.35, 0.32, 0.24, 0.10]
    sh_ = [0.22, 0.06, 0.0, 0.0, 0.02, 0.08, 0.2]  # the ends sweep up
    st_ = []
    for x, w_, dd, s_ in zip(xs_, wd_, dp, sh_):
        top_ = cy + 0.36 + s_
        st_.append([V(x, top_, cz - w_), V(x, top_ - dd * 0.75, cz - w_ * 0.8), V(x, top_ - dd, cz), V(x, top_ - dd * 0.75, cz + w_ * 0.8), V(x, top_, cz + w_)])
    for i in range(len(st_) - 1):
        for j in range(4):
            a_, b_, c_, d_ = st_[i][j], st_[i + 1][j], st_[i + 1][j + 1], st_[i][j + 1]
            ctr = V((a_[0] + b_[0]) / 2, cy + 0.3, cz)
            u0, u1 = (xs_[i] + 3.75) * 0.44, (xs_[i + 1] + 3.75) * 0.44
            m.poly([a_, b_, c_, d_], [hu.uv(u0, 0.14 * j), hu.uv(u1, 0.14 * j), hu.uv(u1, 0.14 * (j + 1)), hu.uv(u0, 0.14 * (j + 1))], (a_ + c_) / 2 - ctr)
            k_ = 0.82
            ia, ib, ic, id_ = (ctr + (p - ctr) * k_ + UP * 0.0 for p in (a_, b_, c_, d_))
            m.poly([ia, ib, ic, id_], [hi_.uv(0.05, 0.05), hi_.uv(0.5, 0.05), hi_.uv(0.5, 0.25), hi_.uv(0.05, 0.25)], ctr + UP * 0.3 - (ia + ic) / 2)
        for j in (0, 4):  # the gunwale's thickness
            a_, b_ = st_[i][j], st_[i + 1][j]
            ctr = V((a_[0] + b_[0]) / 2, cy + 0.3, cz)
            m.poly([a_, b_, ctr + (b_ - ctr) * 0.82, ctr + (a_ - ctr) * 0.82], [hu.uv(0.1, 0.5), hu.uv(0.6, 0.5), hu.uv(0.6, 0.56), hu.uv(0.1, 0.56)], UP)
    # Firewood, stacked between two stilts.
    lg, sd_ = R["logs"], R["logside"]
    x0, x1, zc, dz, y1 = 2.3, 4.15, c["pz"][0] + 0.25, 0.45, 0.72
    for zz, o in ((zc + dz, V(0, 0, 1)), (zc, V(0, 0, -1))):
        m.quad(lg, (x0, -FOOT, zz), (x1, -FOOT, zz), (x1, y1, zz), (x0, y1, zz), o, rnd=False, u0=0.0, v0=0.0)
    for xx, o in ((x0, V(-1, 0, 0)), (x1, V(1, 0, 0))):
        m.quad(sd_, (xx, -FOOT, zc), (xx, -FOOT, zc + dz), (xx, y1, zc + dz), (xx, y1, zc), o, fit=True)
    m.quad(sd_, (x0, y1, zc), (x0, y1, zc + dz), (x1, y1, zc + dz), (x1, y1, zc), UP, fit=True)
    # Rain: a split-bamboo gutter under the front eave, a drum at its low end to catch what it brings.
    bbo = R["bamboo"]
    ga, gb = V(-xe + 0.3, ye - 0.20, zf + 0.10), V(xe - 0.1, ye - 0.38, zf + 0.10)
    for j in range(3):
        a0, a1 = math.pi * (1 + j / 3), math.pi * (1 + (j + 1) / 3)
        o0, o1 = V(0, math.sin(a0), math.cos(a0)) * 0.065, V(0, math.sin(a1), math.cos(a1)) * 0.065
        for o in (1, -1):
            e = unit(o0 + o1) * o * 0.004
            m.poly([ga + o0 + e, gb + o0 + e, gb + o1 + e, ga + o1 + e], [bbo.uv(0, 0.03 * j), bbo.uv(2.4, 0.03 * j), bbo.uv(2.4, 0.03 * (j + 1)), bbo.uv(0, 0.03 * (j + 1))], (o0 + o1) * o)
    for x in (-4.3, -0.85, 2.6):  # hung from the rafters on loops of vine
        g = lerp(ga, gb, (x - ga[0]) / (gb[0] - ga[0]))
        m.cyl(pl, g - UP * 0.06, V(x, yat(zf - 0.3) - 0.04, zf - 0.3), 0.012, 0.012, 3, caps=(False, False))
    dx, dz_ = xe - 0.15, zf + 0.12
    lathe(m, R["drum"], [(0.29, -FOOT), (0.29, 0.86), (0.275, 0.88)], 10, rep=1, at=(dx, 0, dz_), fit=True)
    m.poly([V(dx + 0.27 * math.sin(j * math.pi / 5), 0.80, dz_ + 0.27 * math.cos(j * math.pi / 5)) for j in range(10)], [R["water"].uv(0.3 + 0.27 * math.sin(j * math.pi / 5), 0.3 + 0.27 * math.cos(j * math.pi / 5)) for j in range(10)], UP)
    lathe(m, R["drum"], [(0.275, 0.88), (0.275, 0.80)], 10, at=(dx, 0, dz_), sign=-1)
    mark(m, "under the floor")
    return m


def longhouse_far(f):
    c = lh_dims()
    hx, z0, z1, zv, yf, H, xe, zb, zf, ye, yr, xr, zr = (c[k] for k in ("hx", "z0", "z1", "zv", "yf", "H", "xe", "zb", "zf", "ye", "yr", "xr", "zr"))
    f.box(f.group("walls", f.colour((-hx - 0.1, yf + 0.1, z0 - 0.1), (hx + 0.1, yf + H, z1 + 0.1))), (-hx, yf, z0), (hx, yf + H, z1), "-y+y")
    f.box(f.group("floor", f.colour((-9, yf - 0.4, -9), (9, yf + 0.02, 9), (-1, 1))), (-hx - 0.12, yf - 0.3, z0 - 0.1), (hx + 0.12, yf, zv + 0.06), "")
    th = f.group("thatch", f.colour(lo=(-9, ye, -9), ny=(0.3, 1)))
    cs = [V(-xe, ye, zf), V(xe, ye, zf), V(xe, ye, zb), V(-xe, ye, zb)]
    rd = [V(-xr, yr + 0.15, zr), V(xr, yr + 0.15, zr)]
    f.poly(th, [cs[0], cs[1], rd[1], rd[0]], (0, 1, 1))
    f.poly(th, [cs[2], cs[3], rd[0], rd[1]], (0, 1, -1))
    f.poly(th, [cs[1], cs[2], rd[1]], (1, 1, 0))
    f.poly(th, [cs[3], cs[0], rd[0]], (-1, 1, 0))
    f.poly(f.group("under", f.colour(lo=(-9, ye - 0.2, -9), ny=(-1, -0.3))), [cs[0], cs[1], cs[2], cs[3]], (0, -1, 0))
    st = f.group("stilts", f.colour((-9, -1, -9), (9, yf - 0.4, 9), (-0.5, 0.5)))
    for x, z in ((-4.3, c["vz"]), (4.3, c["vz"]), (-4.3, z0 + 0.1), (4.3, z0 + 0.1), (0.85, c["vz"]), (-0.85, c["vz"])):
        f.poly(st, [(x - 0.12, -FOOT, z), (x + 0.12, -FOOT, z), (x + 0.12, yf - 0.3, z), (x - 0.12, yf - 0.3, z)], (0, 0, 1))
        f.poly(st, [(x, -FOOT, z - 0.12), (x, -FOOT, z + 0.12), (x, yf - 0.3, z + 0.12), (x, yf - 0.3, z - 0.12)], (1 if x > 0 else -1, 0, 0))
    f.poly(f.group("stair", f.colour((-0.5, 0, zv), (0.5, yf, 5.5), (-1, 1))), [(-0.17, yf, zv), (0.17, yf, zv), (0.17, -FOOT, 5.2), (-0.17, -FOOT, 5.2)], (0, 1, 1))


# ----------------------------------------------------------------------------------------------
HOUSES = {"pagoda": ("shrine", shrine_paint, pagoda_build, pagoda_far, False), "temple": ("shrine", shrine_paint, temple_build, temple_far, False),
          "longhouse": ("longhouse", longhouse_paint, longhouse_build, longhouse_far, True)}
GROUND = {"shrine": (0.11, 0.17, 0.05), "longhouse": (0.13, 0.10, 0.05)}
DIST = {"pagoda": 46.0, "temple": 34.0, "longhouse": 24.0}
CLOSE = {  # suffix, az, el, dist, target (Blender's: x, -z, y), lens
    "pagoda": [("_front", -90, 3, 40.0, (0, 0, 8.5), 50), ("_base", -70, 4, 14.0, (0, -1.5, 2.6), 50), ("_eaves", -60, -14, 10.0, (2.5, -2.5, 4.0), 50),
               ("_mid3", -55, 2, 14.0, (0, 0, 8.5), 50), ("_top", -60, 8, 16.0, (0, 0, 15.5), 50), ("_above", -50, 35, 30.0, (0, 0, 8.0), 50)],
    "longhouse": [("_front", -90, 4, 16.0, (0, 0, 2.6), 50), ("_veranda", -70, 5, 8.0, (-1.5, -3.0, 2.3), 50), ("_stair", -110, 8, 7.0, (0.5, -4.0, 1.2), 50),
                  ("_eaves", -60, -10, 7.0, (3.5, -3.0, 2.8), 50), ("_under", -80, 2, 8.0, (0.5, -1.0, 0.8), 40), ("_roof", -50, 30, 17.0, (1.0, 0, 4.0), 50),
                  ("_back", 120, 8, 20.0, (0, 0, 2.6), 50), ("_side", -5, 5, 17.0, (0, 0, 2.8), 50)],
    "temple": [("_front", -90, 4, 26.0, (0, 0, 3.5), 50), ("_steps", -75, 6, 11.0, (0, -5.0, 1.8), 50), ("_eaves", -60, -10, 9.0, (5.5, -4.5, 3.6), 50),
               ("_corner", -45, 6, 14.0, (6.0, -4.5, 2.5), 50), ("_roof", -50, 30, 26.0, (2.0, 0, 6.0), 50), ("_side", -5, 5, 26.0, (0, 0, 3.5), 50),
               ("_back", 120, 8, 30.0, (0, 0, 3.5), 50)],
}


def render_lineup(names, out):
    import bpy
    bp.reset_scene()
    xs = {"temple": -13.0, "pagoda": 3.0, "longhouse": 15.0}
    for name in names:
        bb.load_model(name, x=xs[name])
    sc = bb.stage((2200, 1100), GROUND["shrine"], samples=24 if os.environ.get("QUICK") else 64)
    bb.camera(sc, (0, 0, 8.0), -90 + 12, 4, 100, lens=85)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "previews", "close", "lineup", "check")] or ["textures", "models", "previews", "check"]
    names = [a for a in args if a in HOUSES] or list(HOUSES)
    os.makedirs(TEX, exist_ok=True)
    os.makedirs(PREV, exist_ok=True)
    for name, (atlas, paint, build, far, mid) in HOUSES.items():
        bb.GROUND[atlas] = GROUND[atlas]
        if atlas != name:
            bb.ATLAS[name] = atlas
        bb.BUILDINGS[name], bb.LIMIT[name], bb.FOOTING[name] = (paint, build), LIMIT, FOOT
        if mid:
            bb.MIDS[name] = build
    packed = {}
    for name in names:
        atlas, paint, build, far, mid = HOUSES[name]
        if "textures" not in steps and "models" not in steps:
            continue
        if atlas not in packed:
            atl = Atlas(atlas)
            paint(atl)
            packed[atlas] = atl.pack()
            if "textures" in steps:
                atl.write()
        regs = packed[atlas]
        if "models" in steps:
            m = build(regs)
            lo = min(v[1] for v in m.verts)
            assert abs(lo + FOOT) < 1e-6, "%s: lowest point %g" % (name, lo)
            assert len(m.tris) <= LIMIT, "%s: %d triangles" % (name, len(m.tris))
            bp.export_model(name, atlas, m)
            if mid:
                mm = build(regs, mid=True)
                assert abs(min(v[1] for v in mm.verts) - lo) < 1e-6
                assert len(mm.tris) <= MID_LIMIT and len(mm.tris) * 3 <= len(m.tris), "%s: mid twin %d triangles" % (name, len(mm.tris))
                bp.export_model(name + "_mid", atlas, mm)
            f = Far(atlas, m)
            far(f)
            assert sum(len(t) for _, _, t in f.groups) <= bb.FAR_BUDGET, "%s: far twin %d triangles" % (name, sum(len(t) for _, _, t in f.groups))
            f.write(name)
    if "previews" in steps:
        for name in names:
            bb.render_one(name, dist=DIST[name])
    if "close" in steps:
        bb.PREV = os.environ.get("CLOSE_DIR", "/tmp/prev-shrine")
        os.makedirs(bb.PREV, exist_ok=True)
        for name in names:
            for suffix, az, el, dist, target, lens in CLOSE[name]:
                if not os.environ.get("VIEWS") or suffix[1:] in os.environ["VIEWS"].split(","):
                    bb.render_one(name, suffix, az=az, el=el, dist=dist, target=target, lens=lens)
            if HOUSES[name][4] and (not os.environ.get("VIEWS") or "mid" in os.environ["VIEWS"].split(",")):
                bb.render_one(name, "_midtwin", twin="_mid", dist=DIST[name])
        bb.PREV = PREV
    if "lineup" in steps:
        render_lineup(list(HOUSES), "/tmp/prev-variants/landmarks-shrine.png")
    if "check" in steps and not bb.check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
