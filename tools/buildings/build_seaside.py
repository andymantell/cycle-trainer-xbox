# build_seaside.py - the British seaside (the Coast stage: Cornwall and Devon, the South West Coast Path), textured:
#
#     lighthouse      a headland light of the Trinity House kind (Pendeen, Trevose Head, Start Point): a tapering
#                     round tower of white-painted rendered masonry on a tarred plinth, 11.3 m to the gallery; small
#                     deep-set sash windows up the stair, a dressed granite doorcase and granite steps with an iron
#                     handrail; a coved cornice carrying the gallery with its black iron railing; a black lantern:
#                     the murette, the diagonal (helical) glazing bars with the optic standing inside them, the
#                     domed roof with its ventilator ball and vane. Against its east side (+X) the keeper's store:
#                     one low white room under scantle slate, a stack on its gable, an iron gutter and downpipe.
#                     Weather: rust running from the gallery's stanchions and the sills, algae on the north side
#                     and above the plinth, paint flaking off the stone low down, a copper lightning conductor.
#     beachhut_0..3   four timber beach huts as they stand in a row at the back of a beach: 2.1 m by 2.2 m on a
#                     deck carried on posts, painted boards (shiplap or upright tongue and groove), a felted gable
#                     roof with battens, bargeboards and a finial, double doors on strap hinges with a hasp and
#                     padlock, a step down to the sand. 0: pale blue shiplap, a lifebelt on the gable; 1: yellow
#                     upright boards with a veranda under the roof; 2: sea-green shiplap with a shuttered side
#                     window; 3: red and white stripes. The paint sand-blasted and flaking at the foot, rust
#                     from the hinges and nails, sand on the deck.
#
# All share one atlas, "seaside", and are built with build_buildings.py's kit (its Layer, Atlas, Mesh and Wall: each
# wall painted whole as an elevation), with the same conventions: Y up, metres, origin at the base centre on the
# ground, the front (the door) towards +Z; one mesh / one primitive per .glb with POSITION, NORMAL, TEXCOORD_0,
# material "plant:seaside", no images embedded; DirectX normal maps; baseColorFactor = the mean linear colour of
# the atlas's opaque texels. Each has a flat-coloured "_far" twin. Every model's footing runs 0.8 m below y = 0
# (the game sinks them into sloping ground). The lighthouse keeps the old flat-coloured model's origin, facing and
# size (the game sets it down by name at 1.2-1.3 times), and so do the huts.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_seaside.py              # textures + models + previews + check
#     python3 -I tools/buildings/build_seaside.py textures     # only the atlas
#     python3 -I tools/buildings/build_seaside.py models       # only the .glb files
#     python3 -I tools/buildings/build_seaside.py previews     # only the preview renders
#     python3 -I tools/buildings/build_seaside.py check        # verify the written files
#     python3 -I tools/buildings/build_seaside.py lineup       # all five in a row -> /tmp/prev-variants/seaside-lineup.png
#
# Output (relative to the repo root):
#     game/assets/models/{lighthouse,beachhut_0..3}.glb and their _far.glb twins
#     game/assets/plants/textures/seaside_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/{lighthouse,beachhut_0..3}.png
#
# Everything is procedural with fixed seeds, so the build is deterministic.
import json
import math
import os
import struct
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
import build_buildings as bb  # noqa: E402
from build_buildings import Atlas, Far, Layer, Mesh, V, Wall, mix, palette  # noqa: E402
from build_plants import blur, rgb, smoothstep, unit  # noqa: E402

TEX, PREV, MODEL_DIR, S = bp.TEX, bp.PREV, bp.MODEL_DIR, bb.S
ATLAS = "seaside"
FOOTING = 0.8
BUDGET = {"lighthouse": 8000, "beachhut_0": 1500, "beachhut_1": 1500, "beachhut_2": 1500, "beachhut_3": 1500}
FAR_BUDGET = 60
UP = V(0, 1, 0)

WHITE = rgb(238, 237, 230)
WHITE2 = rgb(226, 226, 219)
TAR = rgb(40, 40, 42)
IRON = rgb(30, 31, 33)
RUST = rgb(150, 84, 42)
ALGAE = rgb(104, 122, 78)
GRIME = rgb(138, 136, 126)
GRANITE = [rgb(164, 158, 148), rgb(146, 142, 134), rgb(176, 168, 154), rgb(156, 146, 132)]
XANTH = rgb(214, 170, 56)  # the orange lichen of sea air
LICHEN = rgb(190, 194, 178)
WOODGREY = rgb(132, 126, 114)
SAND = rgb(214, 196, 152)
DOORGREEN = rgb(34, 74, 58)
SLATE = [rgb(88, 92, 100), rgb(76, 80, 88), rgb(100, 102, 106), rgb(84, 86, 84), rgb(94, 98, 108)]
CLAY = rgb(160, 92, 60)

# ----------------------------------------------------------------------------------------------
# the lighthouse
# ----------------------------------------------------------------------------------------------
N = 24  # the tower's sides
A0 = math.pi / 2  # where the tower's elevation begins and ends: behind the store, towards +X
TW = dict(r0=1.85, r1=1.12, y1=11.3, plinth=0.5, pout=0.10, wm=9.6, hm=12.12)
TPPM = 48
# The cornice that carries the gallery, from the tower's top: (radius, height); and the lantern's parts.
CORNICE = [(1.12, 11.3), (1.20, 11.42), (1.38, 11.62), (1.50, 11.70), (1.50, 11.86)]
DECK, MUR_R, MUR_TOP, GLAZE_TOP = 11.86, 0.82, 12.5, 13.7
RAIL_R, RAIL_N, RAIL_H = 1.45, 12, 1.0
# Windows up the stair: (column, sill height); each a column wide and 0.78 m tall.
LH_WINS = [(20, 3.2), (14, 5.5), (3, 4.4), (8, 7.7), (17, 9.6), (23, 8.2)]
WIN_H = 0.78
DOOR_COLS, DOOR_TOP = (17, 18), 2.55
# The keeper's store: where it stands (the old model's cottage: 3.6 m east, 0.6 m back).
ST = dict(cx=3.6, cz=-0.6, hx=1.9, hz=1.5, y2=2.3, pitch=math.radians(35), over=0.24, l0=-2.15, l1=2.1, thick=0.06)
ST_FRONT = [("door", 2.35, 0.12, 3.2, 2.0), ("win", 0.6, 0.95, 1.4, 1.85)]
ST_END = [("win", 1.1, 0.95, 1.9, 1.85)]
CPPM = 64


def tr(y):
    """The tower's radius at height y."""
    return TW["r0"] + (TW["r1"] - TW["r0"]) * y / TW["y1"]


def tdir(j):
    a = A0 + 2 * math.pi * j / N
    return V(math.sin(a), 0, math.cos(a))


def tu(j):
    """Where column j's left edge is along the tower's elevation."""
    return TW["wm"] * j / N


def course_lines(L, rh, sw, seed):
    """The joints of big squared stones showing through paint: a mask."""
    D = Layer(L.wm, L.hm, L.ppm, seed)
    cid, X0, X1, Y0, Y1 = bb.courses(D, rh, sw, 0.08, 0.25, True)
    d = np.minimum(np.minimum(L.X - X0, X1 - L.X), np.minimum(L.Y - Y0, Y1 - L.Y))
    return 1 - smoothstep(0.004, 0.02, d), bb.per_cell(D, cid)


def whitewash(L, joints=True, seed=5):
    """White masonry paint over render and stone: lumpy, the courses ghosting through, a little grey."""
    one = np.ones_like(L.hgt)
    L.mat(one, bb.plaster(L, WHITE, WHITE2, feat=0.9, bump=0.0015, wave=0.004))
    L.rough[:] = 0.78
    if joints:
        jm, rnd = course_lines(L, 0.38, 0.85, seed)
        L.col *= (1 + 0.03 * (rnd - 0.5))[..., None]
        jm = jm * smoothstep(-0.6, 1.2, L.noise(1.2, beta=2.0))  # (here and there: the paint is thick)
        L.shade(jm, 0.07, 0.1)
        L.hgt -= 0.003 * jm
    L.tint(smoothstep(0.0, 1.6, bb.streaks(L, 0.08, 2.5)), GRIME, 0.12)


def worn(L, bias, lo=1.3, hi=2.6, feat=0.8):
    """Where the paint has failed: patches `feat` metres across, more of them where `bias` is high. 0..1."""
    return smoothstep(lo, hi, L.noise(feat, beta=2.2) + bias)


def flake(L, base, amount, depth=0.003):
    """Paint gone in ragged patches, showing what is under it, where `amount` (0..1) says it has failed."""
    n = L.noise(0.3, beta=2.6) + 0.25 * L.noise(0.06, beta=1.5)
    t = 2.2 - 2.2 * amount
    m = smoothstep(t, t + 0.06, n) * smoothstep(0.2, 0.45, amount)
    edge = np.clip(blur(m, 1.0) - m, 0, 1)
    L.put(m, np.asarray(base, np.float32) * (1 + 0.10 * L.noise(0.05, beta=1.2))[..., None], L.hgt - depth, 0.92)
    L.shade(edge * 2, 0.18, 0.1)
    return m


def run(L, x, y, length, width, col, k, seed=0):
    """A stain running down the wall from (x, y)."""
    rng = np.random.default_rng(1000 + seed)
    wob = 0.02 * np.sin((y - L.Y) * rng.uniform(3, 6) + rng.uniform(0, 6))
    w = width * (1 + 0.8 * (y - L.Y) / max(length, 1e-3))
    across = np.exp(-((L.X - x - wob) / w) ** 2)
    down = smoothstep(0.0, 0.03, y - L.Y) * smoothstep(length, length * 0.25, y - L.Y)
    L.tint(across * down, col, k)


def tower_paint(atl):
    c = TW
    L = Layer(c["wm"], c["hm"], TPPM, 11)
    whitewash(L)
    cw = c["wm"] / N
    # North is -Z (the old model's back): algae there, and everywhere just above the plinth.
    tn = ((math.pi - A0) % (2 * math.pi)) / (2 * math.pi) * c["wm"]
    dn = np.abs((L.X - tn + c["wm"] / 2) % c["wm"] - c["wm"] / 2)
    north = smoothstep(2.6, 0.4, dn)
    gn = smoothstep(-0.3, 1.0, L.noise(1.2, 3.0, 2.0) + 0.5 * bb.streaks(L, 0.1, 2.0))
    L.tint(north * gn * smoothstep(11.3, 9.0, L.Y), ALGAE, 0.30)
    L.tint(smoothstep(1.6 + 0.5 * L.noise(0.7), 0.5, L.Y) * (0.35 + 0.65 * gn), ALGAE, 0.34)
    # The wash off the gallery: grey down from the cornice, and rust from each stanchion's foot.
    L.tint(smoothstep(8.6, 11.3, L.Y + 0.8 * bb.streaks(L, 0.07, 3.0)) * (L.Y < 11.3), GRIME, 0.30)
    rng = np.random.default_rng(3)
    for k in range(RAIL_N):
        x = (((2 * math.pi * k / RAIL_N - A0) % (2 * math.pi)) / (2 * math.pi) * c["wm"] + 0.03) % c["wm"]
        ln, wd = rng.uniform(0.6, 2.8), rng.uniform(0.025, 0.06)
        for xx in (x, x - c["wm"], x + c["wm"]):
            run(L, xx, 11.3, ln, wd, RUST, rng.uniform(0.35, 0.6) if xx == x else 0.5, k)
            run(L, xx, 11.86, 0.5, wd, RUST, 0.5, k + 50)
    # Paint gone from the stone, mostly low down and on the weather side (south-west: +Z, -X).
    tw_ = ((math.radians(315) - A0) % (2 * math.pi)) / (2 * math.pi) * c["wm"]
    dw = np.abs((L.X - tw_ + c["wm"] / 2) % c["wm"] - c["wm"] / 2)
    flake(L, rgb(178, 171, 157), worn(L, 1.6 * smoothstep(2.6, 0.5, L.Y) + 0.5 * smoothstep(3.0, 0.5, dw) - 0.6))
    # The lightning conductor: a copper tape clipped down the wall.
    xc = tu(11) + 0.05
    L.put(L.rect(xc - 0.014, 0.4, xc + 0.014, 11.9, 0.7), rgb(74, 104, 92), L.hgt + 0.006, 0.6)
    L.put(L.rect(xc - 0.04, 0, xc + 0.04, 99, 0.7) * (np.abs((L.Y % 1.1) - 0.5) < 0.03), rgb(60, 62, 60), L.hgt + 0.01, 0.6)
    L.tint(np.exp(-((L.X - xc) / 0.05) ** 2) * smoothstep(-0.5, 1, L.noise(0.3, 2.0)) * (L.Y < 11.3), rgb(110, 150, 130), 0.25)
    # The windows: a painted band round each, the sill's drip and its stain.
    for i, (j, y0) in enumerate(LH_WINS):
        u0, u1, y1 = tu(j), tu(j) + cw, y0 + WIN_H
        band = L.rect(u0 - 0.09, y0 - 0.02, u1 + 0.09, y1 + 0.10, 0.8) * (1 - L.rect(u0, y0, u1, y1, 0.8))
        L.put(band, WHITE * 1.03, L.hgt + 0.012, 0.7)
        L.shade(np.clip(blur(band, 1.3) - band, 0, 1) * 2, 0.22)
        L.put(L.rect(u0, y0, u1, y1, 0.6), rgb(22, 26, 30), -0.02, 0.3)
        for x, k in ((u0 - 0.02, 0.5), (u1 + 0.02, 0.5), ((u0 + u1) / 2, 0.22)):
            run(L, x, y0 - 0.06, 1.5 + 0.3 * (i % 3), 0.035 if k > 0.3 else 0.16, mix(GRIME * 0.75, RUST, 0.35), k, 20 + i)
    # The doorcase: dressed granite left bare, long and short down the jambs, a lintel stone.
    u0, u1 = tu(DOOR_COLS[0]), tu(DOOR_COLS[1] + 1)
    kq = np.floor((L.Y - c["plinth"]) / 0.34)
    jw = np.where(kq % 2 == 0, 0.30, 0.19)
    jamb = ((L.X > u0 - jw) & (L.X < u1 + jw) & (L.Y > c["plinth"]) & (L.Y < DOOR_TOP)) | \
           ((L.X > u0 - 0.36) & (L.X < u1 + 0.36) & (L.Y >= DOOR_TOP) & (L.Y < DOOR_TOP + 0.34))
    jamb = blur(jamb.astype(np.float32), 0.6)
    gc = palette(GRANITE, (np.sin(kq * 12.9898 + (L.X > (u0 + u1) / 2) * 3.1) * 43758.5453) % 1.0)
    gc = gc * (1 + 0.07 * L.noise(0.12, beta=1.4) + 0.06 * L.noise(0.012, beta=0.6))[..., None]
    L.put(jamb, gc, L.hgt + 0.014, 0.85)
    fq = (L.Y - c["plinth"]) / 0.34 - kq
    L.shade(jamb * (1 - smoothstep(0.0, 0.05, np.minimum(fq, 1 - fq))) * (L.Y < DOOR_TOP), 0.3)
    L.shade(np.clip(blur(jamb, 1.5) - jamb, 0, 1) * 2, 0.25)
    L.put(L.rect(u0, c["plinth"], u1, DOOR_TOP, 0.6), rgb(20, 22, 22), -0.02, 0.5)
    run(L, u0 - 0.2, DOOR_TOP + 0.2, 0.01, 0.01, RUST, 0.0)
    # The plinth: tarred, the tar greyed and salted; splash and green just above it.
    pm = smoothstep(c["plinth"] + 0.085, c["plinth"] + 0.065, L.Y)
    tar = TAR * (1 + 0.25 * L.noise(0.3, beta=1.6) + 0.12 * L.noise(0.02, beta=0.8))[..., None]
    tar = mix(tar, rgb(120, 120, 112), 0.35 * smoothstep(0.0, 1.2, L.noise(0.5, 1.5) + bb.streaks(L, 0.05, 0.6)))
    L.put(pm, tar, 0.004 * L.noise(0.06, beta=1.5), 0.7)
    L.tint(pm * smoothstep(0.3, 0.0, L.Y), rgb(120, 112, 92), 0.5)
    L.shade(smoothstep(0.10, 0.0, np.abs(L.Y - c["plinth"] - 0.10)) * (1 - pm), 0.25)
    # The cornice: in the gallery's shadow, darker into the cove; the gallery's edge black iron.
    cm = smoothstep(11.28, 11.32, L.Y)
    L.shade(cm * smoothstep(11.9, 11.3, L.Y) * 0.6, 0.22, 0.35)
    L.shade(np.exp(-((L.Y - 11.3) / 0.03) ** 2), 0.3)
    em = smoothstep(11.845, 11.86, L.Y)
    L.put(em, IRON * (1 + 0.2 * L.noise(0.1, beta=1.3))[..., None], 0.004, 0.55)
    L.tint(em * smoothstep(0.2, 1.2, L.noise(0.25, beta=1.5)), RUST, 0.45)
    atl.add("tower", L)


def sash(L, x0, y0, x1, y1, frame=WHITE):
    """A two-over-two sash in a white box frame."""
    bb.window(L, x0, y0, x1, y1, frame, fw=0.045, nx=2, ny=2, mw=0.02, sky=0.9)
    ym = (y0 + y1) / 2
    L.put(L.rect(x0, ym - 0.022, x1, ym + 0.022, 0.6), np.asarray(frame) * 0.96, 0.016, 0.6)
    L.shade(L.rect(x0 + 0.04, ym - 0.05, x1 - 0.04, ym - 0.022, 0.8), 0.4)


def green_door(L, x0, y0, x1, y1, light=None):
    """A boarded door in dark gloss green, its paint chalked by the salt; strap hinges, a brass knob."""
    bb.plank_door(L, x0, y0, x1, y1, DOORGREEN * 0.8, DOORGREEN * 1.15, bw=0.14, iron=True, seed=3)
    m = L.rect(x0, y0, x1, y1, 0.6)
    L.tint(m * smoothstep(-0.5, 1.5, L.noise(0.4, 1.0)), rgb(120, 150, 132), 0.22)
    L.tint(m * smoothstep(y0 + 0.5, y0, L.Y + 0.1 * L.noise(0.2)), rgb(120, 116, 100), 0.4)
    L.rough = L.rough * (1 - m) + 0.45 * m
    L.put(L.discs([(x1 - 0.1, y0 + 0.5 * (y1 - y0), 0.035)]), rgb(170, 140, 70), 0.014, 0.35)
    if light:
        bb.window(L, x0 + 0.06, y1 - light, x1 - 0.06, y1 - 0.05, WHITE, fw=0.035, nx=3, ny=1, mw=0.02, sky=0.6)


def store_wall(L, opens, gable=False, seed=0):
    whitewash(L, joints=False)
    L.tint(smoothstep(-0.2, 1.2, bb.streaks(L, 0.06, 1.2)) * smoothstep(L.hm - 1.4, L.hm, L.Y), GRIME, 0.22)
    flake(L, rgb(174, 167, 152), worn(L, 1.5 * smoothstep(1.4, 0.3, L.Y) - 0.6))
    for i, (kind, x0, y0, x1, y1) in enumerate(opens):
        band = L.rect(x0 - 0.10, y0 - (0.0 if kind == "door" else 0.02), x1 + 0.10, y1 + 0.12, 0.8)
        L.put(band, WHITE * 1.02, L.hgt + 0.012, 0.7)
        L.shade(np.clip(blur(band, 1.3) - band, 0, 1) * 2, 0.22)
        if kind == "door":
            green_door(L, x0, y0, x1, y1)
            L.put(L.rect(x0 - 0.12, y0 - 0.12, x1 + 0.12, y0, 0.6), GRANITE[0] * (1 + 0.08 * L.noise(0.05))[..., None], 0.02, 0.85)  # threshold
        else:
            sash(L, x0, y0, x1, y1)
            sm = L.rect(x0 - 0.08, y0 - 0.075, x1 + 0.08, y0, 0.6)
            L.put(sm, SLATE[0] * (1.05 + 0.1 * L.noise(0.1))[..., None], 0.02, 0.7)  # a slate sill
            for x in (x0 - 0.06, x1 + 0.06):
                run(L, x, y0 - 0.08, 0.8, 0.03, GRIME * 0.7, 0.5, seed * 7 + i)
            run(L, (x0 + x1) / 2, y0 - 0.08, 0.7, 0.25, GRIME * 0.85, 0.2, seed * 7 + i + 3)
    pm = smoothstep(0.37, 0.35, L.Y + 0.004 * np.sin(L.X * 9))
    tar = TAR * (1 + 0.25 * L.noise(0.3, beta=1.6) + 0.12 * L.noise(0.02, beta=0.8))[..., None]
    tar = mix(tar, rgb(120, 120, 112), 0.3 * smoothstep(0.0, 1.2, L.noise(0.5, 1.5)))
    door = sum(L.rect(o[1] - 0.12, -1, o[3] + 0.12, o[4], 0.6) for o in opens if o[0] == "door") if any(o[0] == "door" for o in opens) else 0
    L.put(pm * (1 - door), tar, 0.006, 0.7)
    L.tint(smoothstep(1.0 + 0.4 * L.noise(0.6), 0.36, L.Y) * (1 - pm) * (1 - door), ALGAE, 0.28)
    L.tint(smoothstep(0.25, 0.0, L.Y), rgb(120, 112, 92), 0.5)
    L.ao *= 1 - 0.3 * smoothstep(0.2, 0.0, L.Y)
    if gable:
        L.shade(smoothstep(0.0, 1.0, 0.0 * L.X), 0.0)


def lighthouse_paint(atl):
    tower_paint(atl)
    c = ST
    L = Layer(2 * c["hx"], c["y2"] + 0.04, CPPM, 21)
    store_wall(L, ST_FRONT, seed=1)
    atl.add("swall", L)
    L = Layer(2 * c["hz"], c["y2"] + c["hz"] * math.tan(c["pitch"]) + 0.04, CPPM, 22)
    store_wall(L, ST_END, gable=True, seed=2)
    atl.add("sgable", L)
    # Scantle slate, small and random, wet-laid; orange lichen and grey on it, as on every roof by the sea.
    L = Layer(c["l1"] - c["l0"], (c["hz"] + c["over"]) / math.cos(c["pitch"]) + 0.03, CPPM, 23)
    L.mat(np.ones_like(L.hgt), bb.tiles(L, 0.17, 0.26, SLATE, thick=0.012, jw=0.3, tone=0.12, ragged=0.01, jh=0.1))
    L.tint(smoothstep(0.6, 1.6, L.noise(0.25, beta=1.6) + 0.5 * L.noise(0.04, beta=1.0)), LICHEN, 0.5)
    L.tint(smoothstep(1.25, 1.7, L.noise(0.18, beta=1.4) + 0.5 * L.noise(0.03, beta=1.0)), XANTH, 0.75)
    L.tint(smoothstep(0.3, 0.0, L.hm - L.Y) * smoothstep(-0.5, 1, L.noise(0.3)), rgb(180, 176, 164), 0.5)  # the ridge's mortar washed down
    L.tint(smoothstep(-0.3, 1.0, bb.streaks(L, 0.05, 1.0)), rgb(60, 62, 64), 0.15)
    atl.add("slate", L)
    # Plain render for reveals and the stack; clay ridge tiles; granite; lead; iron; the lantern's own.
    L = Layer(1.2, 0.6, 48, 24)
    whitewash(L, joints=False)
    L.tint(smoothstep(0.0, 1.2, bb.streaks(L, 0.05, 0.6)), GRIME, 0.2)
    atl.add("render", L)
    L = Layer(1.2, 0.34, 56, 25)
    k = np.floor(L.X / 0.4)
    f = L.X / 0.4 - k
    L.put(np.ones_like(L.hgt), CLAY * (1 + 0.1 * np.sin(k * 5.1) + 0.08 * L.noise(0.1, beta=1.3))[..., None], 0.01 * np.sin(np.clip(L.Y / L.hm, 0, 1) * math.pi), 0.85)
    jm = 1 - smoothstep(0.02, 0.06, np.minimum(f, 1 - f))
    L.put(jm, rgb(176, 170, 156), 0.004, 0.9)
    L.tint(smoothstep(0.5, 1.3, L.noise(0.12, beta=1.5)), XANTH, 0.6)
    L.tint(smoothstep(0.7, 1.4, L.noise(0.1, beta=1.5)), LICHEN, 0.5)
    atl.add("ridge", L)
    L = Layer(1.5, 0.6, 56, 26)
    st, sm = bb.stonework(L, 0.3, 0.75, GRANITE, rgb(150, 144, 132), joint=0.008, r=0.01, bulge=0.004, jh=0.0, jw=0.2, wob=0.002, tone=0.08)
    L.mat(np.ones_like(L.hgt), st)
    L.col *= (1 + 0.10 * L.noise(0.008, beta=0.4))[..., None]  # the grain of it
    L.tint(smoothstep(0.6, 1.4, L.noise(0.2, beta=1.6)), LICHEN, 0.4)
    L.tint(smoothstep(1.2, 1.6, L.noise(0.15, beta=1.4)), XANTH, 0.6)
    atl.add("granite", L)
    L = Layer(1.0, 0.5, 48, 27)
    L.put(np.ones_like(L.hgt), rgb(96, 100, 104) * (1 + 0.10 * L.noise(0.3, beta=1.8) + 0.05 * L.noise(0.02, beta=0.8))[..., None], 0.002 * L.noise(0.2), 0.6)
    L.tint(smoothstep(0.3, 1.4, L.noise(0.2, beta=1.5)), rgb(150, 152, 150), 0.4)
    atl.add("lead", L)
    L = Layer(1.2, 0.3, 56, 28)
    L.put(np.ones_like(L.hgt), IRON * (1 + 0.22 * L.noise(0.2, beta=1.5) + 0.1 * L.noise(0.015, beta=0.7))[..., None], 0.002 * L.noise(0.05), 0.5)
    L.tint(smoothstep(1.1, 1.8, L.noise(0.12, beta=1.4) + 0.4 * L.noise(0.02, beta=0.8)), RUST, 0.6)
    L.tint(smoothstep(0.9, 1.6, L.noise(0.3, 0.05, 1.5)), rgb(150, 150, 144), 0.2)  # salt
    atl.add("iron", L)
    # The murette: iron plates bolted at their flanges, a row of round ventilators, rust at its foot.
    L = Layer(2 * math.pi * MUR_R / 4, MUR_TOP - DECK, 60, 29)
    L.put(np.ones_like(L.hgt), IRON * (1.15 + 0.2 * L.noise(0.3, beta=1.6) + 0.08 * L.noise(0.02, beta=0.8))[..., None], 0.0, 0.45)
    pw = L.wm / 3
    fx = L.X / pw - np.floor(L.X / pw)
    fl = 1 - smoothstep(0.03, 0.06, np.minimum(fx, 1 - fx) * pw)
    L.put(fl, IRON * 1.5, 0.012, 0.5)
    L.shade(np.clip(blur(fl, 1.5) - fl, 0, 1) * 2, 0.4)
    L.put(L.discs([(pw * (i + 0.5), 0.2, 0.06) for i in range(3)]), rgb(12, 12, 13), -0.01, 0.6)
    L.put(L.discs([(pw * (i + 0.5) + s * 0.045, y, 0.012) for i in range(3) for s in (-3.6, 3.6) for y in (0.1, 0.3, 0.5)]), IRON * 1.8, 0.008, 0.4)
    L.tint(smoothstep(0.16, 0.0, L.Y + 0.06 * L.noise(0.1)) + 0.5 * smoothstep(1.1, 1.8, L.noise(0.1, 0.4, 1.5)), RUST, 0.5)
    L.tint(smoothstep(0.1, 0.0, L.hm - L.Y), rgb(140, 140, 136), 0.3)
    atl.add("murette", L)
    # The dome: black-painted copper sheets on ribs; verdigris where the paint has gone; the gulls' white.
    L = Layer(2 * math.pi * 0.92 / 3, 1.2, 56, 30)
    L.put(np.ones_like(L.hgt), IRON * (1.0 + 0.15 * L.noise(0.3, beta=1.6) + 0.06 * L.noise(0.02, beta=0.8))[..., None], 0.0, 0.36)
    gw = L.wm / 4
    fx = L.X / gw - np.floor(L.X / gw)
    rib = 1 - smoothstep(0.012, 0.03, np.minimum(fx, 1 - fx) * gw)
    L.put(rib, IRON * 1.7, 0.014, 0.45)
    L.shade(np.clip(blur(rib, 1.5) - rib, 0, 1) * 2, 0.35)
    L.tint(smoothstep(1.2, 1.8, L.noise(0.2, beta=1.5) + 0.3 * L.noise(0.03, beta=0.8)), rgb(96, 150, 128), 0.5)
    gull = smoothstep(1.2, 1.7, bb.streaks(L, 0.05, 0.5) + 0.5 * L.noise(0.3)) * smoothstep(0.2, 0.9, L.Y / L.hm)
    L.tint(gull, rgb(226, 226, 216), 0.7)
    atl.add("dome", L)
    # The optic: a barrel of glass prisms in a gunmetal frame, the bullseye belt across its middle.
    L = Layer(0.66, 1.0, 72, 31)
    yy = L.Y / L.hm
    ring = 0.5 + 0.5 * np.sin(L.Y * 2 * math.pi / 0.055)
    g = mix(rgb(84, 128, 118), rgb(214, 236, 226), ring ** 2 * (0.55 + 0.45 * np.sin(L.X / L.wm * math.pi) ** 2))
    belt = smoothstep(0.12, 0.08, np.abs(yy - 0.5))
    bull = np.exp(-(((L.X - L.wm / 2) / 0.16) ** 2 + ((L.Y - 0.5) / 0.1) ** 2))
    g = mix(g, rgb(236, 246, 232), belt * (0.35 + 0.65 * bull))
    L.put(np.ones_like(L.hgt), g, 0.004 * ring, 0.12)
    fr = np.maximum(1 - smoothstep(0.012, 0.022, np.minimum(L.X, L.wm - L.X)), 1 - smoothstep(0.01, 0.018, np.abs(np.abs(yy - 0.5) - 0.14) * L.hm))
    L.put(fr, rgb(150, 126, 70), 0.006, 0.35)
    atl.add("optic", L)
    # The tower's windows and door, finer than the tower's own elevation.
    L = Layer(0.44, WIN_H, 100, 32)
    sash(L, 0.0, 0.0, 0.44, WIN_H)
    L.tint(smoothstep(0.2, 0.0, L.Y) * smoothstep(-0.5, 1, L.noise(0.1)), GRIME, 0.3)
    atl.add("lwin", L)
    L = Layer(0.96, DOOR_TOP - TW["plinth"], 72, 33)
    L.put(np.ones_like(L.hgt), DOORGREEN, 0, 0.5)
    green_door(L, 0.0, 0.0, 0.96, L.hm, light=0.42)
    atl.add("ldoor", L)


def tower_wall(m, reg, y0, y1, holes, extra=0.0, cols=None):
    """The tower's wall from y0 to y1, less the holes {column: [(ya, yb)]}; textured from its elevation by height."""
    k = (TW["r0"] - TW["r1"]) / TW["y1"]
    for j in (range(N) if cols is None else cols):
        d0, d1 = tdir(j), tdir(j + 1)
        n0, n1 = unit(d0 + UP * k), unit(d1 + UP * k)
        y, spans = y0, []
        for a, b in sorted(holes.get(j, [])):
            if a > y + 1e-6:
                spans.append((y, a))
            y = max(y, b)
        if y1 > y + 1e-6:
            spans.append((y, y1))
        for a, b in spans:
            P = lambda d, yy: d * (tr(yy) + extra) + UP * yy  # noqa: E731
            m.poly([P(d0, a), P(d1, a), P(d1, b), P(d0, b)], [reg.uv(tu(j), a), reg.uv(tu(j + 1), a), reg.uv(tu(j + 1), b), reg.uv(tu(j), b)],
                   d0 + d1, [n0, n1, n1, n0])


def recess(m, R, pts, inward, depth, pane, rev="render"):
    """An opening whose outline `pts` (counter-clockwise seen from outside, first the bottom left) lies on the
    wall: its reveals `depth` in, and the pane (fitted to its region) across the bottom-left, bottom-right,
    top-right and top-left corners `pane` = (reg, i0, i1, i2, i3)."""
    q = [p + inward * depth for p in pts]
    ctr = sum(pts) / len(pts) + inward * depth / 2
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        m.quad(R[rev], pts[i], pts[j], q[j], q[i], ctr - (pts[i] + pts[j]) / 2)
    reg, i0, i1, i2, i3 = pane
    m.quad(reg, q[i0], q[i1], q[i2], q[i3], -inward, fit=True)


def ring(m, reg, r, y, n, w, h, phase=0.0):
    """A hoop of bar, n straight pieces."""
    for k in range(n):
        a, b = phase + 2 * math.pi * k / n, phase + 2 * math.pi * (k + 1) / n
        m.beam(reg, V(r * math.sin(a), y, r * math.cos(a)), V(r * math.sin(b), y, r * math.cos(b)), w, h, caps=(False, False))


def lighthouse_build(R):
    m = Mesh(101)
    c = TW
    T, cw = R["tower"], c["wm"] / N
    pl, po = c["plinth"], c["pout"]
    # The plinth (down to the footing) and its weathered top; the wall above it, less the door and windows.
    tower_wall(m, T, -FOOTING, pl, {}, extra=po)
    for j in range(N):
        d0, d1 = tdir(j), tdir(j + 1)
        a, b = tr(pl) + po, tr(pl + 0.07)
        m.poly([d0 * a + UP * pl, d1 * a + UP * pl, d1 * b + UP * (pl + 0.07), d0 * b + UP * (pl + 0.07)],
               [T.uv(tu(j), pl), T.uv(tu(j + 1), pl), T.uv(tu(j + 1), pl + 0.07), T.uv(tu(j), pl + 0.07)], d0 + d1 + UP * 3,
               [unit(d0 + UP), unit(d1 + UP), unit(d1 + UP), unit(d0 + UP)])
    holes = {DOOR_COLS[0]: [(pl + 0.07, DOOR_TOP)], DOOR_COLS[1]: [(pl + 0.07, DOOR_TOP)]}
    for j, y0 in LH_WINS:
        holes.setdefault(j, []).append((y0, y0 + WIN_H))
    tower_wall(m, T, pl + 0.07, c["y1"], holes)
    for j, y0 in LH_WINS:
        d0, d1 = tdir(j), tdir(j + 1)
        dc = unit(d0 + d1)
        y1 = y0 + WIN_H
        pts = [d0 * tr(y0) + UP * y0, d1 * tr(y0) + UP * y0, d1 * tr(y1) + UP * y1, d0 * tr(y1) + UP * y1]
        recess(m, R, pts, -dc, 0.24, (R["lwin"], 0, 1, 2, 3))
        m.beam(R["granite"], pts[0] - unit(d1 - d0) * 0.05 + dc * 0.03 - UP * 0.03, pts[1] + unit(d1 - d0) * 0.05 + dc * 0.03 - UP * 0.03, 0.14, 0.06)  # the sill
    # The door: two columns wide, set back in its granite case; the threshold, and a hood stone over it.
    dl, dm, dr = tdir(DOOR_COLS[0]), tdir(DOOR_COLS[1]), tdir(DOOR_COLS[1] + 1)
    yb, yt = pl + 0.07, DOOR_TOP
    pts = [dl * tr(yb) + UP * yb, dm * tr(yb) + UP * yb, dr * tr(yb) + UP * yb, dr * tr(yt) + UP * yt, dm * tr(yt) + UP * yt, dl * tr(yt) + UP * yt]
    recess(m, R, pts, -dm, 0.34, (R["ldoor"], 0, 2, 3, 5), rev="granite")
    zf = tr(yt)
    m.box(R["granite"], (-0.78, yt + 0.30, zf * 0.93), (0.78, yt + 0.40, zf + 0.16), grain=None)
    # The steps: granite, three risers down to the ground, an iron handrail on the right.
    for k, (z1, top) in enumerate(((2.12, pl + 0.07), (2.31, 0.38), (2.5, 0.19))):
        m.box(R["granite"], (-0.8 - 0.0 * k, -FOOTING, 1.45), (0.8, top, z1), grain=None, skip="-y-z")
    for x in (0.74,):
        a, b = V(x, pl + 0.07, 1.98), V(x, 0.19, 2.44)
        m.beam(R["iron"], a, a + UP * 0.9, 0.035, 0.035, caps=(False, True))
        m.beam(R["iron"], b, b + UP * 0.9, 0.035, 0.035, caps=(False, True))
        m.beam(R["iron"], a + UP * 0.9 - (b - a) * 0.3, b + UP * 0.9 + (b - a) * 0.25, 0.04, 0.04)
        m.beam(R["iron"], a + UP * 0.45, b + UP * 0.45, 0.025, 0.025, caps=(False, False))
    # The cornice and the gallery's floor; the railing: stanchions, three rails.
    bb.lathe(m, T, CORNICE, N, phase=A0, v0=c["y1"])
    for j in range(N):
        d0, d1 = tdir(j), tdir(j + 1)
        m.quad(R["lead"], d0 * 1.5 + UP * DECK, d1 * 1.5 + UP * DECK, d1 * (MUR_R - 0.02) + UP * DECK, d0 * (MUR_R - 0.02) + UP * DECK, UP)
    for k in range(RAIL_N):
        a = 2 * math.pi * k / RAIL_N
        p = V(RAIL_R * math.sin(a), DECK, RAIL_R * math.cos(a))
        m.beam(R["iron"], p, p + UP * (RAIL_H + 0.04), 0.04, 0.04, up=(math.sin(a), 0, math.cos(a)), caps=(False, True))
    ring(m, R["iron"], RAIL_R, DECK + RAIL_H, RAIL_N, 0.05, 0.035)
    ring(m, R["iron"], RAIL_R, DECK + 0.66, RAIL_N, 0.025, 0.025)
    ring(m, R["iron"], RAIL_R, DECK + 0.33, RAIL_N, 0.025, 0.025)
    # The lantern: the murette, the lattice of glazing bars, the optic on its pedestal inside, the dome.
    LN = 12
    bb.lathe(m, R["murette"], [(MUR_R, DECK), (MUR_R, MUR_TOP)], LN, rep=4, fit=True)
    bb.lathe(m, R["iron"], [(MUR_R, MUR_TOP), (MUR_R + 0.05, MUR_TOP), (MUR_R + 0.05, MUR_TOP + 0.06), (MUR_R - 0.04, MUR_TOP + 0.06)], LN, rep=4)
    rg = MUR_R - 0.02
    for k in range(LN):
        for s in (1, -1):
            pts = [V(rg * math.sin(2 * math.pi * (k + s * i) / LN), MUR_TOP + 0.05 + (GLAZE_TOP - MUR_TOP - 0.05) * i / 2, rg * math.cos(2 * math.pi * (k + s * i) / LN)) for i in range(3)]
            for a, b in zip(pts, pts[1:]):
                m.beam(R["iron"], a, b, 0.035, 0.04, up=a + b - UP * (a[1] + b[1]), caps=(False, False))
    ring(m, R["iron"], rg, (MUR_TOP + 0.05 + GLAZE_TOP) / 2, LN, 0.03, 0.03)
    fl = [V(rg * math.sin(2 * math.pi * k / LN), MUR_TOP + 0.02, rg * math.cos(2 * math.pi * k / LN)) for k in range(LN)]
    le = R["lead"]
    m.poly(fl, [le.uv(le.wm / 2 + 0.24 * p[0] / rg, le.hm / 2 + 0.24 * p[2] / rg) for p in fl], UP)
    cl = [p + UP * (GLAZE_TOP - MUR_TOP - 0.02) for p in fl]
    ir = R["iron"]
    m.poly(cl, [ir.uv(ir.wm / 2 + 0.14 * p[0] / rg, ir.hm / 2 + 0.14 * p[2] / rg) for p in cl], -UP)
    bb.lathe(m, R["iron"], [(0.26, MUR_TOP + 0.02), (0.26, MUR_TOP + 0.16)], 8, rep=2)
    bb.lathe(m, R["optic"], [(0.30, MUR_TOP + 0.14), (0.44, MUR_TOP + 0.34), (0.44, MUR_TOP + 0.84), (0.30, MUR_TOP + 1.04), (0.0, MUR_TOP + 1.08)], 12, rep=4, fit=True)
    bb.lathe(m, R["iron"], [(MUR_R - 0.04, GLAZE_TOP), (0.93, GLAZE_TOP + 0.03), (0.93, GLAZE_TOP + 0.13)], LN, rep=4)
    y = GLAZE_TOP + 0.13
    bb.lathe(m, R["dome"], [(0.93, y), (0.86, y + 0.07), (0.74, y + 0.34), (0.52, y + 0.60), (0.24, y + 0.76), (0.15, y + 0.79), (0.15, y + 0.90)], LN, rep=3, fit=True)
    y += 0.90
    bb.lathe(m, R["iron"], [(0.15, y), (0.20, y + 0.10), (0.20, y + 0.17), (0.0, y + 0.27)], 8, rep=2)
    top = 15.2
    m.cyl(R["iron"], V(0, y + 0.25, 0), V(0, top, 0), 0.016, 0.01, 4, caps=(False, True))
    for sg in (1, -1):  # the vane
        m.quad(R["iron"], V(-0.22, top - 0.16, 0), V(0.16, top - 0.16, 0), V(0.16, top - 0.08, 0), V(-0.22, top - 0.08, 0), V(0, 0, sg))
        m.poly([V(-0.34, top - 0.21, 0), V(-0.22, top - 0.21, 0), V(-0.22, top - 0.03, 0)], [ir.uv(0.1, 0.05), ir.uv(0.3, 0.05), ir.uv(0.3, 0.25)], V(0, 0, sg))
    store_build(m, R)
    return m


def store_build(m, R):
    c = ST
    cx, cz, hx, hz, y2 = c["cx"], c["cz"], c["hx"], c["hz"], c["y2"]
    tn = math.tan(c["pitch"])
    yr = y2 + hz * tn
    x0, x1, z0, z1 = cx - hx, cx + hx, cz - hz, cz + hz
    sw, sg = R["swall"], R["sgable"]

    def openings(w, opens, length):
        for kind, u0, v0, u1, v1 in opens:
            w.opening(u0, v0, u1, v1, 0.16 if kind == "win" else 0.12, R["render"])
            if kind == "win":
                w.ebox(u0 - 0.08, v0 - 0.075, u1 + 0.08, v0, 0.06)
            else:
                w.ebox(u0 - 0.12, v0 - 0.12, u1 + 0.12, v0, 0.10)
    for o, ud, nd in (((x0, 0, z1), (1, 0, 0), (0, 0, 1)), ((x1, 0, z0), (-1, 0, 0), (0, 0, -1))):
        w = Wall(m, sw, o, ud, nd)
        w.fill([(0, -FOOTING), (2 * hx, -FOOTING), (2 * hx, y2), (0, y2)], [o_[1:] for o_ in ST_FRONT])
        openings(w, ST_FRONT, 2 * hx)
    for o, ud, nd, ops in (((x1, 0, z1), (0, 0, -1), (1, 0, 0), ST_END), ((x0, 0, z0), (0, 0, 1), (-1, 0, 0), [])):
        w = Wall(m, sg, o, ud, nd)
        w.fill([(0, -FOOTING), (2 * hz, -FOOTING), (2 * hz, y2), (hz, yr), (0, y2)], [o_[1:] for o_ in ops])
        openings(w, ops, 2 * hz)
    # The roof: slates, a clay ridge, cement fillets at the verges (their edge is render).
    rm = Mesh(102)
    bb.gable_roof(rm, "x", hz, c["over"], y2, c["pitch"], c["l0"], c["l1"], c["thick"], R["slate"], R["render"], R["render"])
    m.merge(rm, lambda p: p + V(cx, 0, cz))
    yt = yr + c["thick"] / math.cos(c["pitch"])
    for s in (1, -1):
        a = V(cx + c["l0"], yt + 0.045, cz)
        b = V(cx + c["l1"] + 0.02, yt + 0.045, cz)
        dn = V(0, -0.15 * tn - 0.02, s * 0.15)
        m.quad(R["ridge"], a if s > 0 else b, b if s > 0 else a, (b if s > 0 else a) + dn, (a if s > 0 else b) + dn, V(0, 1, s), rnd=False)
    m.poly([b, b + V(0, -0.15 * tn - 0.02, 0.15), b + V(0, -0.15 * tn - 0.02, -0.15)], [R["ridge"].uv(0.2, 0.3), R["ridge"].uv(0.35, 0.05), R["ridge"].uv(0.05, 0.05)], V(1, 0, 0))
    # The stack on the gable; its pot.
    sx0, sx1, sz0, sz1 = x1 - 0.46, x1 + 0.02, cz - 0.3, cz + 0.3
    m.box(R["render"], (sx0, yr - 0.4, sz0), (sx1, 4.0, sz1), grain=None, skip="-y")
    m.box(R["granite"], (sx0 - 0.05, 4.0, sz0 - 0.05), (sx1 + 0.05, 4.09, sz1 + 0.05), grain=None)
    m.cyl(R["ridge"], V((sx0 + sx1) / 2, 4.09, cz), V((sx0 + sx1) / 2, 4.42, cz), 0.12, 0.10, 7, end=R["iron"])
    # The gutter along the front eave, its downpipe at the far corner.
    ye = y2 - c["over"] * tn
    zg = z1 + c["over"] + 0.05
    m.beam(R["iron"], V(cx + c["l0"] + 0.3, ye - 0.01, zg), V(cx + c["l1"], ye - 0.01, zg), 0.10, 0.07)
    px = x1 - 0.18
    m.cyl(R["iron"], V(px, ye - 0.04, zg), V(px, ye - 0.3, z1 + 0.07), 0.035, 0.035, 5, caps=(False, False))
    m.cyl(R["iron"], V(px, ye - 0.3, z1 + 0.07), V(px, 0.12, z1 + 0.07), 0.035, 0.035, 5, caps=(False, False))
    m.cyl(R["iron"], V(px, 0.12, z1 + 0.07), V(px, 0.02, z1 + 0.2), 0.035, 0.035, 5, caps=(False, True))


def lighthouse_far(f):
    c = ST
    cx, cz, hx, hz, y2 = c["cx"], c["cz"], c["hx"], c["hz"], c["y2"]
    K = 6
    d = [V(math.sin(2 * math.pi * (j + 0.5) / K), 0, math.cos(2 * math.pi * (j + 0.5) / K)) for j in range(K + 1)]
    white = f.group("tower", f.colour((-2, 1.0, -2), (1.6, 11.2, 2)))
    black = f.group("iron", f.colour((-2, DECK - 0.1, -2), (2, MUR_TOP, 2), (-1, 1)))
    dome = f.group("dome", f.colour((-2, GLAZE_TOP + 0.2, -2), (2, 15, 2), (-1, 1)))
    k = 1 / math.cos(math.pi / K)
    for j in range(K):
        f.poly(white, [d[j] * 1.98 * k - UP * FOOTING, d[j + 1] * 1.98 * k - UP * FOOTING, d[j + 1] * 1.14 * k + UP * 11.4, d[j] * 1.14 * k + UP * 11.4], d[j] + d[j + 1])
        f.poly(black, [d[j] * 1.14 * k + UP * 11.4, d[j + 1] * 1.14 * k + UP * 11.4, d[j + 1] * 1.5 * k + UP * 11.9, d[j] * 1.5 * k + UP * 11.9], d[j] + d[j + 1] - UP)
    f.poly(black, [d[j] * 1.5 * k + UP * 11.9 for j in range(K)], UP)
    q = [V(s * 0.8, 0, t * 0.8) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        f.poly(black, [a + UP * 11.9, b + UP * 11.9, b + UP * 13.8, a + UP * 13.8], a + b)
        f.poly(dome, [a * 1.12 + UP * 13.8, b * 1.12 + UP * 13.8, UP * 15.2], a + b + UP)
    x0, x1, z0, z1 = cx - hx, cx + hx, cz - hz, cz + hz
    wall = f.group("store", f.colour((x0 - 0.1, 0.5, z0 - 0.1), (x1 + 0.1, y2, z1 + 0.1)))
    f.poly(wall, [(x0, -FOOTING, z1), (x1, -FOOTING, z1), (x1, y2, z1), (x0, y2, z1)], (0, 0, 1))
    f.poly(wall, [(x0, -FOOTING, z0), (x1, -FOOTING, z0), (x1, y2, z0), (x0, y2, z0)], (0, 0, -1))
    yr = y2 + hz * math.tan(c["pitch"])
    f.poly(wall, [(x1, -FOOTING, z0), (x1, -FOOTING, z1), (x1, y2, z1), (x1, yr, cz), (x1, y2, z0)], (1, 0, 0))
    slate = f.group("slate", f.colour((x0, y2 - 0.3, z0 - 0.5), (x1 + 0.5, 3.7, z1 + 0.5), (0.5, 1)))
    ov, ye = c["over"], y2 - c["over"] * math.tan(c["pitch"])
    for s in (1, -1):
        f.poly(slate, [(x0 - 0.2, ye, cz + s * (hz + ov)), (cx + c["l1"], ye, cz + s * (hz + ov)), (cx + c["l1"], yr + 0.07, cz), (x0 - 0.2, yr + 0.07, cz)], (0, 1, s))


# ----------------------------------------------------------------------------------------------
# the beach huts
# ----------------------------------------------------------------------------------------------
HT = dict(hx=1.05, z0=-1.1, z1=1.1, base=0.4, wall=2.0, peak=0.75, over=0.2, verge=0.2, thick=0.05, deck_x=1.3, deck_z=2.05)
HT["pitch"] = math.atan(HT["peak"] / HT["hx"])
HPPM = 80
DOOR = dict(w=1.2, h=1.76, fr=0.07, u0=0.45, v0=0.02)  # the doors' opening in the gable, from its left end and the floor
# (walls' paint, a second paint for stripes, boards lying (shiplap) or upright, the trim, the doors' paint, lights in the doors)
HUTS = [
    dict(paint=rgb(138, 184, 212), stripe=None, horiz=True, trim="trimw", door=rgb(236, 236, 228), lights=True),
    dict(paint=rgb(240, 200, 82), stripe=None, horiz=False, trim="trimw", door=rgb(108, 176, 190), lights=False),
    dict(paint=rgb(134, 196, 168), stripe=None, horiz=True, trim="trimw", door=rgb(236, 236, 228), lights=False),
    dict(paint=rgb(196, 52, 44), stripe=rgb(236, 234, 226), horiz=False, trim="trimr", door=None, lights=False),
]
BW_H, BW_V = 0.125, 0.105


def painted_boards(L, h, seed, phase=0.0, door=False):
    """Painted softwood boards: shiplap lying, each lapping the one under it, or upright tongue and groove."""
    D = Layer(L.wm, L.hm, L.ppm, seed)
    bw = BW_H if h["horiz"] else BW_V
    pc = np.asarray(h["door"] if door and h["door"] is not None else h["paint"], np.float32)
    mt, gap = bb.boards(D, h["horiz"], bw, pc * 0.90, pc * 1.06, gap=0.007 if h["horiz"] else 0.005, tone=0.10, depth=0.006, phase=phase, cup=0.001)
    col = mt[0]
    T = (L.Y if h["horiz"] else L.X) + phase
    kk = np.floor(T / bw)
    f = T / bw - kk
    if h["stripe"] is not None:
        sc = np.asarray(h["stripe"], np.float32)
        col = np.where(((kk // 2) % 2 == 1)[..., None], col / pc * sc, col)
    L.put(np.ones_like(L.hgt), col, mt[1], 0.62)
    if h["horiz"]:  # each board leans out to its lower edge, and shades the one below
        L.hgt += 0.008 * (1 - f)
        L.shade(smoothstep(0.75, 1.0, f), 0.22, 0.3)
        L.col *= (1.04 - 0.07 * f)[..., None]
    else:
        L.shade(smoothstep(0.12, 0.0, np.minimum(f, 1 - f)), 0.08, 0.1)
    return kk, f, gap


def hut_weather(L, h, kk, f, floor=0.0, k=1.0, seed=0):
    """Sun, salt, sand and rust on the paint: bleached and chalky, gone to grey wood low down and on the boards' ends."""
    L.tint(smoothstep(-0.6, 1.4, L.noise(0.6, beta=1.8)), rgb(240, 238, 228), 0.14 * k)  # chalking
    L.tint(smoothstep(-0.2, 1.3, bb.streaks(L, 0.05, 1.0)), GRIME * 0.9, 0.13 * k)
    low = smoothstep(floor + 0.9, floor, L.Y)
    edge = (smoothstep(0.25, 0.0, f) if h["horiz"] else 0.3 * smoothstep(0.2, 0.0, np.minimum(f, 1 - f)))
    flake(L, WOODGREY, worn(L, 1.5 * low * k + 0.3 * edge * k + 0.3 * np.sin(kk * 7.3) - 0.35, feat=0.5), depth=0.0015)
    L.tint(smoothstep(floor + 0.45 + 0.2 * L.noise(0.4), floor, L.Y), SAND * 0.92, 0.38 * k)  # sand-blasted, sand-stained
    L.tint(smoothstep(0.3, 1.2, L.noise(0.7, beta=2.0)) * smoothstep(floor + 1.1, floor + 0.1, L.Y), ALGAE, 0.22 * k)
    L.ao *= 1 - 0.3 * smoothstep(floor + 0.12, floor, L.Y)


def nails(L, xs, ys, seed, k=0.45):
    """Rows of nail heads, some of them bleeding rust."""
    rng = np.random.default_rng(seed)
    pts = [(x, y, 0.007) for x in xs for y in ys]
    L.put(L.discs(pts, 0.8), rgb(70, 60, 54), L.hgt - 0.001, 0.6)
    for (x, y, _) in pts:
        if rng.random() < 0.35:
            run(L, x, y, rng.uniform(0.06, 0.3), 0.012, RUST, k * rng.uniform(0.5, 1.0), int(rng.integers(1 << 20)))


def strap(L, x0, x1, y, seed):
    """A black T-hinge's strap across a door, and the rust that runs from it."""
    L.put(L.rect(min(x0, x1), y - 0.022, max(x0, x1), y + 0.022, 0.6), rgb(30, 28, 27), L.hgt + 0.005, 0.5)
    L.put(L.rect(x0 - 0.02, y - 0.07, x0 + 0.02, y + 0.07, 0.6), rgb(30, 28, 27), L.hgt + 0.005, 0.5)
    for i in range(3):
        run(L, x0 + (x1 - x0) * (0.1 + 0.4 * i), y - 0.02, 0.25 + 0.1 * i, 0.014, RUST, 0.5, seed + i)


def hut_paint(atl, i):
    h, c = HUTS[i], HT
    w, d, wall, peak = 2 * c["hx"], c["z1"] - c["z0"], c["wall"], c["peak"]
    tc = (rgb(236, 236, 228) if h["trim"] == "trimw" else rgb(196, 52, 44))
    # The gable (front and back wear it; the doors go on over it).
    L = Layer(w, wall + peak + 0.02, HPPM, 300 + i)
    kk, f, gap = painted_boards(L, h, 310 + i)
    if h["horiz"]:
        nails(L, (0.05, 0.56, 1.05, 1.54, 2.05), [BW_H * (k + 0.55) for k in range(22)], 320 + i)
    else:
        nails(L, [BW_V * (k + 0.5) for k in range(20)], (0.08, 1.0, 1.95), 320 + i)
    hut_weather(L, h, kk, f, seed=i)
    L.shade(smoothstep(0.14, 0.0, (wall + peak * (1 - np.abs(L.X - w / 2) / (w / 2))) - L.Y), 0.3, 0.4)  # under the verge
    atl.add("h%dgable" % i, L)
    # The side.
    L = Layer(d, wall + 0.02, HPPM, 330 + i)
    kk, f, gap = painted_boards(L, h, 340 + i)
    if h["horiz"]:
        nails(L, (0.05, 0.6, 1.1, 1.6, 2.15), [BW_H * (k + 0.55) for k in range(16)], 350 + i)
    else:
        nails(L, [BW_V * (k + 0.5) for k in range(21)], (0.08, 1.0, 1.9), 350 + i)
    if i == 2:  # a window behind a pair of shutters, bolted for the winter
        x0, y0, x1, y1 = 0.7, 0.85, 1.5, 1.6
        fm = L.rect(x0 - 0.06, y0 - 0.06, x1 + 0.06, y1 + 0.06, 0.6)
        L.put(fm, tc * (1 + 0.05 * L.noise(0.1))[..., None], 0.02, 0.6)
        D = Layer(L.wm, L.hm, L.ppm, 77)
        mt, _ = bb.boards(D, False, 0.1, tc * 0.86, tc * 1.0, gap=0.005, tone=0.08)
        sm = L.rect(x0, y0, x1, y1, 0.6)
        L.put(sm, mt[0], 0.012 + mt[1], 0.6)
        L.shade(L.rect((x0 + x1) / 2 - 0.008, y0, (x0 + x1) / 2 + 0.008, y1, 0.6), 0.6)
        for y in (y0 + 0.15, y1 - 0.15):
            strap(L, x0 + 0.01, x0 + 0.3, y, 60)
            strap(L, x1 - 0.01, x1 - 0.3, y, 64)
        L.put(L.rect((x0 + x1) / 2 - 0.1, (y0 + y1) / 2 - 0.02, (x0 + x1) / 2 + 0.1, (y0 + y1) / 2 + 0.02, 0.6), rgb(30, 28, 27), 0.02, 0.5)
        L.shade(np.clip(blur(fm, 1.5) - fm, 0, 1) * 2, 0.3)
        run(L, (x0 + x1) / 2, y0 - 0.06, 0.6, 0.3, GRIME * 0.8, 0.25, 9)
    hut_weather(L, h, kk, f, k=1.15, seed=i + 10)
    L.shade(smoothstep(wall - 0.16, wall, L.Y), 0.3, 0.4)  # under the eaves
    atl.add("h%dside" % i, L)
    # The doors in their frame: two leaves, T-hinges, a hasp and padlock where they meet.
    dw, dh, fr = DOOR["w"], DOOR["h"], DOOR["fr"]
    L = Layer(dw + 2 * fr, dh + fr, HPPM + 8, 360 + i)
    hd = dict(h, horiz=False)
    kk, f, gap = painted_boards(L, hd, 370 + i, phase=-fr, door=True)
    for s, xe, xm in ((0, fr, fr + dw / 2), (1, fr + dw, fr + dw / 2)):
        for y in (0.3, dh - 0.3):
            strap(L, xe + (0.02 if s == 0 else -0.02), xe + (0.42 if s == 0 else -0.42), y, 380 + 10 * s)
        if h["lights"]:
            x0 = min(xe, xm) + 0.14
            bb.window(L, x0, dh - 0.62, x0 + 0.32, dh - 0.22, tc, fw=0.035, nx=2, ny=2, mw=0.018, sky=0.7)
    hut_weather(L, hd, kk, f, k=0.8, seed=i + 20)
    L.shade(L.rect(fr + dw / 2 - 0.006, 0, fr + dw / 2 + 0.006, dh, 0.6), 0.75)
    L.put(L.rect(fr + dw / 2 - 0.09, 0.86, fr + dw / 2 + 0.07, 0.92, 0.6), rgb(60, 58, 56), L.hgt + 0.008, 0.45)
    L.put(L.rect(fr + dw / 2 + 0.01, 0.78, fr + dw / 2 + 0.07, 0.87, 0.7), rgb(176, 148, 70), L.hgt + 0.014, 0.35)
    run(L, fr + dw / 2 + 0.04, 0.78, 0.3, 0.02, RUST, 0.5, 5)
    frm = 1 - L.rect(fr, -1, fr + dw, dh, 0.6)
    L.put(frm, tc * (1 + 0.05 * L.noise(0.3, 0.02, 1.2) + 0.04 * L.noise(0.02))[..., None], 0.015, 0.6)
    FL = Layer(L.wm, L.hm, L.ppm, 390 + i)
    FL.col, FL.hgt, FL.rough, FL.ao = L.col, L.hgt, L.rough, L.ao
    am = worn(FL, 1.4 * smoothstep(0.6, 0.0, L.Y) - 0.2, feat=0.4)
    tt = 2.2 - 2.2 * am
    fk = frm * smoothstep(tt, tt + 0.06, FL.noise(0.3, beta=2.6) + 0.25 * FL.noise(0.06, beta=1.5)) * smoothstep(0.2, 0.45, am)
    L.put(fk, WOODGREY, L.hgt - 0.0015, 0.9)
    L.shade(np.clip(blur(frm, 1.2) - frm, 0, 1) * 2 * (1 - frm), 0.3)
    L.tint(smoothstep(0.3, 0.0, L.Y), SAND * 0.9, 0.3)
    atl.add("h%ddoor" % i, L)


def huts_paint(atl):
    for i in range(4):
        hut_paint(atl, i)
    c = HT
    # Roofing felt: green mineral felt in strips over the ridge, lapped and nailed; lichen, the gulls.
    L = Layer(c["z1"] - c["z0"] + 2 * c["verge"], (c["hx"] + c["over"]) / math.cos(c["pitch"]) + 0.02, HPPM, 401)
    g = rgb(74, 88, 76) * (1 + 0.10 * L.noise(0.4, beta=1.8) + 0.10 * L.noise(0.008, beta=0.3))[..., None]
    L.put(np.ones_like(L.hgt), g, 0.0015 * L.noise(0.01, beta=0.4) + 0.006 * L.noise(0.5, beta=2.5), 0.95)
    sw = 0.9
    fx = (L.X + 0.3) / sw - np.floor((L.X + 0.3) / sw)
    lap = 1 - smoothstep(0.0, 0.012, fx * sw)
    L.hgt += 0.004 * smoothstep(0.08, 0.0, fx * sw)
    L.shade(lap, 0.45)
    L.tint(smoothstep(0.10, 0.02, fx * sw) * smoothstep(-0.5, 1, L.noise(0.2)), rgb(28, 30, 30), 0.35)  # the lap's bitumen
    L.put(L.discs([(sw * k - 0.3 + 0.04, 0.05 + 0.15 * j, 0.008) for k in range(5) for j in range(12)], 0.8), rgb(150, 150, 146), L.hgt + 0.002, 0.5)
    L.tint(smoothstep(0.6, 1.5, L.noise(0.2, beta=1.6) + 0.4 * L.noise(0.03, beta=0.9)), rgb(150, 156, 132), 0.45)
    L.tint(smoothstep(1.3, 1.7, L.noise(0.15, beta=1.4) + 0.5 * L.noise(0.03, beta=1.0)), XANTH, 0.6)
    L.tint(smoothstep(0.3, 0.0, L.Y) * smoothstep(-0.3, 1, L.noise(0.3)), rgb(52, 62, 46), 0.5)  # damp at the eaves
    gull = smoothstep(1.1, 1.6, bb.streaks(L, 0.06, 0.5) + 0.5 * L.noise(0.3)) * smoothstep(0.5, 1.0, L.Y / L.hm)
    L.tint(gull, rgb(228, 228, 218), 0.8)
    atl.add("felt", L)
    # The deck: bare softwood boards gone silver, sand in the gaps and drifted on them.
    L = Layer(2 * c["deck_x"], 1.0, HPPM, 402)
    mt, gap = bb.boards(L, True, 0.118, rgb(128, 118, 100), rgb(176, 168, 150), gap=0.01, grey=0.5, cgrey=rgb(160, 158, 150), tone=0.25, depth=0.008)
    L.mat(np.ones_like(L.hgt), mt)
    L.put(gap * smoothstep(-0.8, 0.6, L.noise(0.4)), SAND * 0.8, L.hgt + 0.004, 0.95)
    L.tint(smoothstep(0.3, 1.3, L.noise(0.5, beta=2.2) + 0.3 * L.noise(0.05, beta=1.0)), SAND, 0.6)
    L.put(L.discs([(x, 0.118 * (k + 0.5) + s * 0.03, 0.006) for x in (0.06, 0.9, 1.7, 2.54) for k in range(9) for s in (-1, 1)], 0.8), rgb(84, 62, 48), L.hgt, 0.6)
    atl.add("deck", L)
    # Bare timber (posts, bearers, the roof's underside), and the painted trims.
    L = Layer(1.3, 0.3, HPPM, 403)
    mt, gap = bb.boards(L, True, 0.15, rgb(98, 88, 74), rgb(150, 140, 122), gap=0.004, grey=0.4, cgrey=rgb(150, 148, 140), tone=0.2)
    L.mat(np.ones_like(L.hgt), mt)
    L.tint(smoothstep(0.3, 1.3, L.noise(0.3, beta=1.8)), ALGAE * 0.8, 0.25)
    atl.add("wood", L)
    for key, tc, seed in (("trimw", rgb(236, 236, 228), 404), ("trimr", rgb(196, 52, 44), 405)):
        L = Layer(1.3, 0.2, HPPM, seed)
        L.put(np.ones_like(L.hgt), tc * (1 + 0.05 * L.noise(0.5, 0.02, 1.4) + 0.04 * L.noise(0.02, beta=0.8))[..., None], 0.001 * L.noise(0.5, 0.01, 1.2), 0.6)
        L.tint(smoothstep(-0.3, 1.3, L.noise(0.03, 0.4, 1.5)), GRIME, 0.14)
        flake(L, WOODGREY, worn(L, -0.1, feat=0.4), depth=0.0015)
        atl.add(key, L)
    # A lifebelt: red and white quarters, its grab line.
    L = Layer(0.5, 0.5, HPPM, 406)
    dx, dy = L.X - 0.25, L.Y - 0.25
    r, th = np.hypot(dx, dy), np.arctan2(dy, dx)
    red = (np.floor((th + math.pi / 8) / (math.pi / 4)) % 2 == 0)
    cc = np.where(red[..., None], rgb(206, 50, 40), rgb(238, 236, 228)) * (1 + 0.06 * L.noise(0.1))[..., None]
    L.put(np.ones_like(L.hgt), cc, 0.03 * np.sqrt(np.clip(1 - ((r - 0.185) / 0.065) ** 2, 0, 1)), 0.55)
    L.tint(smoothstep(0.2, 1.2, L.noise(0.15, beta=1.5)), GRIME, 0.25)
    atl.add("belt", L)


def hut_build(R, i):
    h, c = HUTS[i], HT
    m = Mesh(200 + i)
    hx, z0, z1, base, wall, peak = c["hx"], c["z0"], c["z1"], c["base"], c["wall"], c["peak"]
    ye, ya = base + wall, base + wall + peak
    G, Sd, Dr, tr_, wood, deck = R["h%dgable" % i], R["h%dside" % i], R["h%ddoor" % i], R[h["trim"]], R["wood"], R["deck"]
    veranda = i == 1
    dx, dz = c["deck_x"], c["deck_z"]
    # The posts it stands on (down to the footing), the bearers on them, the deck.
    for x in (-dx + 0.12, 0.0, dx - 0.12):
        for z in (z0 - 0.02, (z0 + dz) / 2, dz - 0.1):
            m.box(wood, (x - 0.06, -FOOTING, z - 0.06), (x + 0.06, base - 0.17, z + 0.06), grain="y", skip="-y+y")
    for x in (-dx + 0.12, 0.0, dx - 0.12):
        m.box(wood, (x - 0.045, base - 0.17, z0 - 0.14), (x + 0.045, base - 0.03, dz - 0.02), grain="z")
    zb = z0 - 0.16
    m.quad(deck, V(-dx, base, dz), V(dx, base, dz), V(dx, base, z1), V(-dx, base, z1), UP, rnd=False)
    for xa, xb in ((-dx, -hx), (hx, dx)):
        m.quad(deck, V(xa, base, z1), V(xb, base, z1), V(xb, base, zb), V(xa, base, zb), UP)
    m.quad(deck, V(-hx, base, z0), V(hx, base, z0), V(hx, base, zb), V(-hx, base, zb), UP)
    for a, b, out in ((V(-dx, 0, dz), V(dx, 0, dz), V(0, 0, 1)), (V(dx, 0, dz), V(dx, 0, zb), V(1, 0, 0)), (V(dx, 0, zb), V(-dx, 0, zb), V(0, 0, -1)), (V(-dx, 0, zb), V(-dx, 0, dz), V(-1, 0, 0))):
        m.quad(wood, a + UP * (base - 0.03), b + UP * (base - 0.03), b + UP * base, a + UP * base, out)
    m.quad(wood, V(-dx, base - 0.03, zb), V(dx, base - 0.03, zb), V(dx, base - 0.03, dz), V(-dx, base - 0.03, dz), -UP)
    # The step (two for the third): a box of boards on the sand.
    steps = [(dz + 0.2, base - 0.2)] if i != 2 else [(dz + 0.1, base - 0.13), (dz + 0.2, base - 0.26)]
    for zs, top in steps:
        m.box(deck, (-0.55, -FOOTING, dz - 0.02), (0.55, top, zs), grain="x", skip="-y")
    # The walls.
    wf = Wall(m, G, (-hx, base, z1), (1, 0, 0), (0, 0, 1))
    wb = Wall(m, G, (hx, base, z0), (-1, 0, 0), (0, 0, -1))
    pent = [(0, 0), (2 * hx, 0), (2 * hx, wall), (hx, wall + peak), (0, wall)]
    wf.fill(pent)
    wb.fill(pent)
    for o, ud, nd in (((hx, base, z1), (0, 0, -1), (1, 0, 0)), ((-hx, base, z0), (0, 0, 1), (-1, 0, 0))):
        ws = Wall(m, Sd, o, ud, nd)
        ws.fill([(0, 0), (z1 - z0, 0), (z1 - z0, wall), (0, wall)])
        if i == 2:
            ws.ebox(0.64, 0.79, 1.56, 1.66, 0.03)
    for x in (-hx, hx):  # corner boards
        for z in (z0, z1):
            m.box(tr_, (x - 0.05 if x < 0 else x - 0.035, base, z - 0.05 if z < 0 else z - 0.035), (x + 0.035 if x < 0 else x + 0.05, ye, z + 0.035 if z < 0 else z + 0.05), grain="y", skip="-y+y")
    # The doors: their frame proud of the boards, the leaves a little back in it.
    dw, dh, fr, u0, v0 = DOOR["w"], DOOR["h"], DOOR["fr"], DOOR["u0"], DOOR["v0"]
    wd = Wall(m, Dr, (-hx + u0 - fr, base + v0, z1), (1, 0, 0), (0, 0, 1))
    wd.face([(fr, 0, 0.018), (fr + dw, 0, 0.018), (fr + dw, dh, 0.018), (fr, dh, 0.018)])
    wd.ebox(0, 0, fr, dh + fr, 0.045, sides="lr")
    wd.ebox(fr + dw, 0, 2 * fr + dw, dh + fr, 0.045, sides="lr")
    wd.ebox(fr, dh, fr + dw, dh + fr, 0.045, sides="tb")
    m.box(wood, (-hx + u0 - 0.02, base, z1), (-hx + u0 + dw + 0.02, base + v0, z1 + 0.06), grain="x")  # the sill
    # The roof: felt on boards, battens over the felt, bargeboards, a finial.
    l0, l1 = z0 - c["verge"], (dz - 0.05 if veranda else z1 + c["verge"])
    bb.gable_roof(m, "z", hx, c["over"], ye, c["pitch"], l0, l1, c["thick"], R["felt"], wood, tr_)
    tn, cs, sn = math.tan(c["pitch"]), math.cos(c["pitch"]), math.sin(c["pitch"])
    tv = c["thick"] / cs
    for s in (1, -1):
        for z in ([l0 + 0.05, (l0 + l1) / 2, l1 - 0.05] if not veranda else [l0 + 0.05, l0 + (l1 - l0) / 3, l0 + 2 * (l1 - l0) / 3, l1 - 0.05]):
            a = V(s * (hx + c["over"] - 0.02), ye - (c["over"] - 0.02) * tn + tv + 0.008, z)
            b = V(s * 0.03, ya - 0.03 * tn + tv + 0.008, z)
            m.beam(wood, a, b, 0.045, 0.018, up=(s * sn, cs, 0))
        for z, out in ((l1 + 0.012, 1), (l0 - 0.012, -1)):  # bargeboards
            a = V(s * (hx + c["over"] + 0.02), ye - (c["over"] + 0.02) * tn - 0.05, z)
            b = V(0, ya - 0.05, z)
            m.beam(tr_, a, b + V(0, 0, 0), 0.024, 0.15, up=(s * sn, cs, 0), caps=(True, False))
    m.beam(wood, V(0, ya + tv + 0.012, l0), V(0, ya + tv + 0.012, l1), 0.10, 0.02)  # the ridge's capping batten
    m.beam(tr_, V(0, ya - 0.22, l1 + 0.035), V(0, 3.53 - 0.12, l1 + 0.035), 0.05, 0.05, caps=(True, False))
    fb, ft = V(0, 3.53 - 0.12, l1 + 0.035), V(0, 3.53, l1 + 0.035)
    q = [V(-0.045, 0, -0.045), V(0.045, 0, -0.045), V(0.045, 0, 0.045), V(-0.045, 0, 0.045)]
    for k in range(4):
        a, b = fb + q[k], fb + q[(k + 1) % 4]
        m.poly([a, b, ft], [tr_.uv(0.1, 0.02), tr_.uv(0.2, 0.02), tr_.uv(0.15, 0.14)], a + b - 2 * fb + UP * 0.03)
    if veranda:  # posts under the roof's front, a rail each side
        for s in (1, -1):
            x = s * (hx - 0.03)
            m.box(tr_, (x - 0.04, base, l1 - 0.2), (x + 0.04, ye, l1 - 0.12), grain="y", skip="-y+y")
            m.beam(tr_, V(x, base + 0.85, z1 + 0.035), V(x, base + 0.85, l1 - 0.2), 0.05, 0.06, caps=(False, False))
            m.beam(tr_, V(x, base + 0.12, z1 + 0.035), V(x, base + 0.12, l1 - 0.2), 0.04, 0.05, caps=(False, False))
            for k in range(5):
                z = z1 + 0.035 + (l1 - 0.2 - z1 - 0.035) * (k + 0.5) / 5
                m.box(tr_, (x - 0.012, base + 0.12, z - 0.03), (x + 0.012, base + 0.85, z + 0.03), grain="y", skip="-y+y")
        m.beam(tr_, V(-hx + 0.01, ye - 0.06, l1 - 0.16), V(hx - 0.01, ye - 0.06, l1 - 0.16), 0.04, 0.12, caps=(False, False))
    if i == 0:  # the lifebelt on the gable
        B = R["belt"]
        cy, zz, K = ye + 0.16, z1 + 0.012, 12
        ro, ri, th = 0.25, 0.12, 0.07
        for k in range(K):
            a0, a1 = 2 * math.pi * k / K, 2 * math.pi * (k + 1) / K
            P = lambda a, r, w: V(r * math.cos(a), cy + r * math.sin(a), zz + w)  # noqa: E731
            T = lambda a, r: B.uv(0.25 + r * math.cos(a), 0.25 + r * math.sin(a))  # noqa: E731
            ro2, ri2 = ro - 0.03, ri + 0.03
            m.poly([P(a0, ri2, th), P(a1, ri2, th), P(a1, ro2, th), P(a0, ro2, th)], [T(a0, ri2), T(a1, ri2), T(a1, ro2), T(a0, ro2)], V(0, 0, 1))
            m.poly([P(a0, ro2, th), P(a1, ro2, th), P(a1, ro, 0), P(a0, ro, 0)], [T(a0, ro2), T(a1, ro2), T(a1, ro), T(a0, ro)], V(math.cos(a0), math.sin(a0), 0.5))
            m.poly([P(a0, ri2, th), P(a1, ri2, th), P(a1, ri, 0), P(a0, ri, 0)], [T(a0, ri2), T(a1, ri2), T(a1, ri), T(a0, ri)], V(-math.cos(a0), -math.sin(a0), 0.5))
    return m


def hut_far(f, i):
    c = HT
    hx, z0, z1, base, wall, peak = c["hx"], c["z0"], c["z1"], c["base"], c["wall"], c["peak"]
    ye, ya, dx, dz = base + wall, base + wall + peak, c["deck_x"], c["deck_z"]
    veranda = i == 1
    front = f.group("front", f.colour((-hx, base + 1.8, z1 - 0.01), (hx, 9, z1 + 0.01), (-1, 1)))
    side = f.group("side", f.colour((-9, base, z0), (9, ye, z1 - 0.1)))
    f.poly(front, [(-hx, base, z1), (hx, base, z1), (hx, ye, z1), (0, ya, z1), (-hx, ye, z1)], (0, 0, 1))
    f.poly(side, [(-hx, base, z0), (hx, base, z0), (hx, ye, z0), (0, ya, z0), (-hx, ye, z0)], (0, 0, -1))
    for s in (1, -1):
        f.poly(side, [(s * hx, base, z0), (s * hx, base, z1), (s * hx, ye, z1), (s * hx, ye, z0)], (s, 0, 0))
    u0, v0, dw, dh = DOOR["u0"], DOOR["v0"], DOOR["w"], DOOR["h"]
    f.poly(f.group("door", f.colour((-hx + u0, base + v0, z1), (-hx + u0 + dw, base + dh, z1 + 0.05), (-1, 1))),
           [(-hx + u0, base + v0, z1 + 0.03), (-hx + u0 + dw, base + v0, z1 + 0.03), (-hx + u0 + dw, base + v0 + dh, z1 + 0.03), (-hx + u0, base + v0 + dh, z1 + 0.03)], (0, 0, 1))
    felt = f.group("felt", f.colour(lo=(-9, ye - 0.3, -9), ny=(0.5, 1)))
    under = f.group("under", f.colour(lo=(-9, ye - 0.3, -9), ny=(-1, -0.5)))
    l0, l1 = z0 - c["verge"], (dz - 0.05 if veranda else z1 + c["verge"])
    tn = math.tan(c["pitch"])
    for s in (1, -1):
        q = [V(s * (hx + c["over"]), ye - c["over"] * tn + 0.06, l0), V(s * (hx + c["over"]), ye - c["over"] * tn + 0.06, l1), V(0, ya + 0.3, l1), V(0, ya + 0.3, l0)]
        f.poly(felt, q, (s, 1, 0))
        f.poly(under, [p - UP * 0.06 for p in q[:2]] + [V(0, ya, l1), V(0, ya, l0)], (-s, -1, 0))
    dk = f.group("deck", f.colour((-9, base - 0.01, z1), (9, base + 0.01, 9), (0.5, 1)))
    f.poly(dk, [(-dx, base, z1), (dx, base, z1), (dx, base, dz + 0.2), (-dx, base, dz + 0.2)], UP)
    wood = f.group("wood", f.colour((-9, -1, -9), (9, base - 0.05, 9), (-1, 1)))
    f.box(wood, (-dx, -FOOTING, z0 - 0.16), (dx, base, dz + 0.2), "-y+y")


# ----------------------------------------------------------------------------------------------
# export, check, previews
# ----------------------------------------------------------------------------------------------
MODELS = {"lighthouse": (lighthouse_build, lighthouse_far)}
for _i in range(4):
    MODELS["beachhut_%d" % _i] = ((lambda R, i=_i: hut_build(R, i)), (lambda f, i=_i: hut_far(f, i)))
# The flat-coloured models these replace (game/blender/biomes.py's): their bounds, which the new ones keep to.
OLD = {"lighthouse": ((-2.0, 0.0, -2.4), (5.75, 15.2, 2.5)), "beachhut": ((-1.3, 0.0, -1.3), (1.3, 3.53, 2.25))}
GROUND = {"lighthouse": (0.13, 0.17, 0.06), "beachhut": (0.55, 0.47, 0.30)}  # cliff-top turf; sand
for _n in MODELS:
    bb.ATLAS[_n] = ATLAS


def paint():
    atl = Atlas(ATLAS)
    lighthouse_paint(atl)
    huts_paint(atl)
    return atl


def read_glb(path):
    d = open(path, "rb").read()
    n = struct.unpack_from("<I", d, 12)[0]
    j = json.loads(d[20:20 + n])
    b = d[20 + n + 8:]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        ty = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a["componentType"]]
        return np.frombuffer(b, ty, a["count"] * k, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], k)
    return j, acc


def check(names=None):
    bad = []
    for name in names or MODELS:
        j, acc = read_glb(os.path.join(MODEL_DIR, name + ".glb"))

        def ok(cond, what):
            if not cond:
                bad.append(name + ": " + what)
                print("   FAIL:", what)
        ok(len(j["meshes"]) == 1 and len(j["meshes"][0]["primitives"]) == 1, "one mesh, one primitive")
        ok(len(j["nodes"]) == 1 and not any(k in j["nodes"][0] for k in ("translation", "rotation", "scale", "matrix")), "node transform")
        for k in ("images", "textures", "skins", "animations"):
            ok(not j.get(k), "no " + k)
        pr = j["meshes"][0]["primitives"][0]
        ok(sorted(pr["attributes"]) == ["NORMAL", "POSITION", "TEXCOORD_0"], "attributes")
        pos, nrm, uv = (acc(pr["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
        idx = acc(pr["indices"]).ravel()
        tris = len(idx) // 3
        ok(tris <= BUDGET[name], "triangles %d <= %d" % (tris, BUDGET[name]))
        ok(j["materials"][0]["name"] == "plant:" + ATLAS, "material name")
        bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
        ok(np.abs(bcf[:3] - np.array(bp.atlas_mean_linear(ATLAS))).max() < 2e-3, "baseColorFactor")
        ok(abs(pos[:, 1].min() + FOOTING) < 1e-4, "footing at y = %g (%g)" % (-FOOTING, pos[:, 1].min()))
        ok(uv.min() >= 0 and uv.max() <= 1, "uv range")
        ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
        t = pos[idx.reshape(-1, 3)]
        gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ok((np.linalg.norm(gn, axis=1) > 1e-10).all(), "no degenerate triangles")
        ok(((gn * nrm[idx.reshape(-1, 3)].sum(1)).sum(1) > 0).all(), "normals agree with winding")
        lo, hi = (np.array(v) for v in OLD[name.split("_")[0]])
        nlo, nhi = pos.min(0), pos.max(0)
        nlo[1] = max(nlo[1], 0.0)
        ok(np.abs((nhi - nlo) / (hi - lo) - 1).max() < 0.10, "the old model's size: %s against %s" % ((nhi - nlo).round(2).tolist(), (hi - lo).round(2).tolist()))
        ok(np.abs(nlo - lo).max() < 0.35 and np.abs(nhi - hi).max() < 0.35, "the old model's bounds")
        for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
            p = os.path.join(TEX, ATLAS + suf)
            ok(os.path.exists(p) and Image.open(p).size == (S, S), "texture " + suf)
        print("%-11s tris %4d  verts %5d  min %s  max %s" % (name, tris, len(pos), pos.min(0).round(2).tolist(), pos.max(0).round(2).tolist()))
        j, acc = read_glb(os.path.join(MODEL_DIR, name + "_far.glb"))
        fp = np.concatenate([acc(p["attributes"]["POSITION"]) for p in j["meshes"][0]["primitives"]])
        ok(len(fp) // 3 <= FAR_BUDGET, "far twin: triangles %d <= %d" % (len(fp) // 3, FAR_BUDGET))
        ok(abs(fp[:, 1].min() + FOOTING) < 1e-4, "far twin: footing at y = %g" % -FOOTING)
        ok(np.abs((fp.max(0) - fp.min(0)) / (pos.max(0) - pos.min(0)) - 1).max() < 0.25, "far twin: size %s" % ((fp.max(0) - fp.min(0)) / (pos.max(0) - pos.min(0))).round(2))
        print("%-11s  far %4d tris, %d colours" % ("", len(fp) // 3, len(j["materials"])))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


def load(name, x=0.0, y=0.0, rot=0.0, scale=1.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.location.x += x
        ob.location.y += y
        ob.rotation_mode = "XYZ"
        ob.rotation_euler.z += rot
        ob.scale = (scale, scale, scale)
        if not name.endswith("_far"):
            for mt in ob.data.materials:
                bb.atlas_material(mt, ATLAS)
    bpy.context.view_layer.update()
    return obs


def render(name, path, az=-58, el=6, dist=None, res=(960, 720), target=None, lens=50, sun=(52, -38)):
    """The model from its front's side: Blender's -Y is the model's +Z."""
    import bpy
    bp.reset_scene()
    load(name)
    tall = name.startswith("lighthouse")
    if os.environ.get("QUICK"):
        res = (res[0] * 2 // 3, res[1] * 2 // 3)
    sc = bb.stage(res, GROUND[name.split("_")[0]], samples=24 if os.environ.get("QUICK") else 64, sun=sun)
    bb.camera(sc, target or ((1.6, 0, 7.3) if tall else (0, -0.4, 1.7)), az, el, dist or (36.0 if tall else 9.5), lens)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("rendered", path)


def render_lineup(path, far=False):
    import bpy
    bp.reset_scene()
    load("lighthouse" + ("_far" if far else ""), x=-9.0, y=4.0, rot=math.radians(-20), scale=1.25)
    for i in range(4):
        load("beachhut_%d" % i + ("_far" if far else ""), x=2.9 * i, y=0.0)
        if not far:
            load("beachhut_%d" % ((i + 2) % 4), x=2.9 * (i + 4), y=0.0)
    sc = bb.stage((2400, 1400), GROUND["beachhut"], samples=24 if os.environ.get("QUICK") else 64)
    bb.camera(sc, (3.0, 0, 9.0), -90 + 24, 3, 60, lens=40)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("rendered", path)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "previews", "check", "lineup")] or ["textures", "models", "previews", "check"]
    names = [a for a in args if a in MODELS] or list(MODELS)
    os.makedirs(TEX, exist_ok=True)
    os.makedirs(PREV, exist_ok=True)
    if "textures" in steps or "models" in steps:
        atl = paint()
        regs = atl.pack()
        if "textures" in steps:
            atl.write()
    if "models" in steps:
        for name in names:
            build, far = MODELS[name]
            m = build(regs)
            lo = min(v[1] for v in m.verts)
            assert abs(lo + FOOTING) < 1e-6, "%s: lowest point %g" % (name, lo)
            assert len(m.tris) <= BUDGET[name], "%s: %d triangles" % (name, len(m.tris))
            bp.export_model(name, ATLAS, m)
            f = Far(ATLAS, m)
            far(f)
            assert sum(len(t) for _, _, t in f.groups) <= FAR_BUDGET, name
            f.write(name)
    if "previews" in steps:
        for name in names:
            render(name, os.path.join(PREV, name + ".png"), res=(720, 960) if name == "lighthouse" else (960, 720))
    if "lineup" in steps:
        os.makedirs("/tmp/prev-variants", exist_ok=True)
        render_lineup("/tmp/prev-variants/seaside-lineup.png")
        render_lineup("/tmp/prev-variants/seaside-lineup-far.png", far=True)
    if "check" in steps and not check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
