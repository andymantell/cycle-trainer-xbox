"""Build the rider and bike the game assembles (game/core/rider.cpp): the
28 part models in game/assets/models, their four detail atlases in
game/assets/rider/textures, and Cycles previews in game/assets/rider/previews.

    python3 -I tools/rider/build_rider.py              # models, textures, previews
    python3 -I tools/rider/build_rider.py --no-previews
    python3 -I tools/rider/build_rider.py --previews-only
    python3 -I tools/rider/build_rider.py --previews-only mtb --game-views <folder>   # the game's camera angles

Everything is made from code (meshkit.py for the geometry, hero.py for the
mountain biker's body and the cloth on it, atlas.py for the textures);
Blender (the bpy module) renders the previews. Game axes: X
forward, Y up, Z to the rider's right; metres. Each part's origin is its
pivot, exactly as rider.cpp expects:
    frame, body      the bike's origin: on the ground, between the wheels
    front, arms      the same origin; rider.cpp turns the front (fork, stem,
                     bars) about the steering axis, and swings each arm from
                     its shoulder so the hand stays on the bar
    wheel            its axle            crank   the bottom bracket
    pedal            its axle            thigh   the hip, hanging down -Y, 0.44 m
    shin             the knee, hanging down -Y, 0.45 m to the ankle
    foot             the ankle, kept level; the pedal's axle 0.065 m ahead, 0.075 m below
The same thigh, shin, foot, pedal and wheel are drawn on both sides, so
they are symmetric about Z.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import anatomy  # noqa: E402
import atlas  # noqa: E402
import hero  # noqa: E402
from meshkit import Part, Region, catmull, norm, read_glb, rgb, rot_x, rot_y, rot_z, shade  # noqa: E402

PI = math.pi
ROOT = os.path.dirname(os.path.dirname(HERE))
MODELS = os.path.join(ROOT, "game", "assets", "models")
RIDER = os.path.join(ROOT, "game", "assets", "rider")
TEX = os.path.join(RIDER, "textures")
PREVIEWS = os.path.join(RIDER, "previews")
ORIGINALS = "/tmp/rider_orig"        # copies of the models this replaces, for the bounds report

RR = atlas.regions("rider", "rider2")
BR = atlas.regions("bike", "bike2")

# ---------------------------------------------------------------- colours (sRGB)
KIT = (62, 110, 146)                  # kJerseys[0].colour: the game swaps these four for the player's kit
TRIM = (214, 178, 96)                # kJerseys[0].trim
KIT_D, TRIM_D = shade(KIT, 0.86), shade(TRIM, 0.86)
SKIN = rgb("#dcaa88")
HAIR = rgb("#4a3628")
LIP = rgb("#a86b5a")
EAR = rgb("#d99f82")                # and his ears, flushed
MLENS = rgb("#3b3029")              # his glasses' lens: a brown smoke you can just see through (atlas.p_mlens)
MOUTH = rgb("#5e3a33")
SHORTS = rgb("#1d1e24")
GRIPPER = rgb("#2c2d35")
BLACK = rgb("#25252a")
WHITE = rgb("#f2f1ec")
HELMET = rgb("#f4f4f4")
LENS = rgb("#1b1e28")
LENS_EDGE = rgb("#2a3140")
SOLE = rgb("#1a1a1d")
CLEAT = rgb("#d8433b")
BAGGY = rgb("#3f424b")
MTB_SHOE = rgb("#35363c")
GUM = rgb("#b08a5e")
FOXING = rgb("#8d8a83")
MTB_SOCK = rgb("#2e3036")
PEAK = rgb("#2c2d33")
EPS = rgb("#4a4b50")
PACK = rgb("#30353a")                # his pack: a dark slate, its pocket darker,
PACK_D = rgb("#25282c")
PACK_WEB = rgb("#1c1d20")            # black webbing,
PACK_TAB = rgb("#b4b7ba")            # and one reflective tab
SHELL = rgb("#474b51")              # the trail helmet: a matt charcoal shell,
SHELL_BAND = rgb("#26272b")         # a darker band round its rim,
SHELL_EPS = rgb("#1b1c1f")          # black foam in its vents
HELMET_TAPE = rgb("#aeb2b6")        # and a strip of reflective tape across its tail
KNEE_STRAP = rgb("#5a5d63")         # the knee pads' straps: grey webbing, so the pad reads as a pad from behind
SOCK_BAND = rgb("#7d8086")          # a pale band round each sock's cuff
HEEL = rgb("#26272b")               # the shoes' heel counters, and the tab on each
HEEL_TAB = rgb("#a9acb0")

ROAD_PAINT = rgb("#e8472f")
MTB_PAINT = rgb("#3b5c4c")           # a deep satin green: a frame's paint, not a toy's
CARBON = rgb("#232327")
TYRE = rgb("#232326")
RIM = rgb("#1f2024")
STEEL = rgb("#c3c7cc")
DARK_STEEL = rgb("#74777d")
CHAIN = rgb("#8f9197")
CASSETTE = rgb("#a4a7ad")
HUB = rgb("#34363c")
BOTTLE = rgb("#f4f4f2")
BOTTLE_MTB = rgb("#3a3d44")
GOLD = rgb("#b48f3e")
MTB_PEDAL = rgb("#2b2c30")           # black anodised flats
RING = rgb("#2d2e33")
HOSE = rgb("#1c1c1f")
NIPPLE = rgb("#9a9da3")


def lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def v3(p, z=0.0):
    """(x, y) -> (x, y, z)."""
    return (p[0], p[1], z) if len(p) == 2 else tuple(p)


def zoned(fn, zone, regions, **kw):
    """Call a Part method once per region, with zone(...) -> (colour,
    region name) or None deciding which quads go where."""
    for name in sorted({z for z in zone.names}):
        def colour(*a, _n=name):
            r = zone(*a)
            return r[0] if r and r[1] == _n else None
        fn(colour=colour, region=regions[name], **kw)


def zones(names):
    def deco(f):
        f.names = names
        return f
    return deco


# ================================================================ the bikes
class Bike:
    pass


ROAD = Bike()
ROAD.mtb = False
ROAD.rear, ROAD.front, ROAD.bb = (-0.5, 0.34), (0.5, 0.34), (-0.08, 0.27)
ROAD.wheel_r = 0.34
ROAD.seat_cluster = (-0.22, 0.84)
ROAD.head_top, ROAD.head_bot = (0.31, 0.835), (0.352, 0.695)
ROAD.bar = (0.43, 0.897)
ROAD.hood = (0.505, 0.915)           # the middle of a brake hood, |z| = 0.2
ROAD.hand_z = 0.2
ROAD.saddle_top = 0.945
ROAD.saddle_x = -0.265
ROAD.paint = ROAD_PAINT
ROAD.ring_r = 0.00635 / math.sin(math.pi / 46)                  # the chainring on the shared crank
ROAD.cog_teeth, ROAD.chain_cog = [30, 27, 24, 21, 19, 17, 15, 14, 13, 12, 11], 3      # the cassette, biggest first, and the sprocket the chain is on
ROAD.cog_z = [0.020 + 0.0036 * i for i in range(11)]
ROAD.cog_r = 0.00635 / math.sin(math.pi / 21)
ROAD.pulleys = ((0.012, -0.072), (0.036, -0.137))
ROAD.rotor_r = 0.08
ROAD.axle_z = 0.068

MTB = Bike()
MTB.mtb = True
# A modern long, slack 29er trail bike, at sag: a 64.5 degree head angle, 485 mm of reach, a steep seat angle, 438 mm
# chainstays and a 1245 mm wheelbase (rider.cpp's kMtb).
MTB.rear, MTB.front, MTB.bb = (-0.62, 0.372), (0.625, 0.372), (-0.182, 0.297)
MTB.wheel_r = 0.372
MTB.seat_top = (-0.22, 0.706)
MTB.seat_axis = (-0.2672, 0.9636)      # up the seat tube and the post in it: 74.5 degrees
MTB.steer = (-0.4305, 0.9026)        # up the steering axis: a 64.5 degree head angle
MTB.head_bot, MTB.head_top = (0.3568, 0.8322), (0.303, 0.945)
MTB.bar = (0.326, 1.0)
MTB.grip = (0.306, 1.03)             # the middle of a grip, |z| = 0.335
MTB.sweep, MTB.upsweep = 8.0, 5.0     # the bar's ends sweep back and up (degrees) through the grip's middle
MTB.lever = -0.031                   # where the first finger lies on the brake lever: along the grip from its middle, inboard
MTB.hand_z = 0.335
MTB.saddle_top = 0.987
MTB.saddle_x = -0.31
MTB.body = (-0.020, 0.042)           # where the rider sits, from where body()'s numbers put him
MTB.paint = MTB_PAINT
MTB.ring_r = 0.00635 / math.sin(math.pi / 32)                   # a small single ring
MTB.cog_teeth, MTB.chain_cog = [50, 42, 36, 32, 28, 24, 21, 18, 16, 14, 12, 10], 3
MTB.cog_z = [0.0175 + 0.0036 * i for i in range(12)]
MTB.cog_r = 0.00635 / math.sin(math.pi / 32)
MTB.pulleys = ((0.03, -0.112), (0.072, -0.19))
MTB.rotor_r = 0.09
MTB.axle_z = 0.078
# The rear suspension's pivots (rider.cpp's kMtbLinks): the swingarm's main
# pivot, the rocker's on the seat tube, the seatstays' top and the shock's
# eye on the rocker, and its mount on the down tube.
MTB.pivot, MTB.rock, MTB.stay_top, MTB.eye, MTB.mount = (-0.153, 0.372), (-0.153, 0.539), (-0.2292, 0.5826), (-0.1028, 0.5937), (-0.052, 0.413)
MTB.top_out = 0.04                   # how far the rear axle drops from sag to topped out, where the frame was traced
MTB.stay_top_out = (-0.238, 0.561)   # where the seatstays meet the rocker then


def pick_up(path):
    """A direction no part of a path runs along, to stand a tube's sections on."""
    t = norm(np.gradient(np.asarray(path, float), axis=0))
    best, score = None, 9.0
    for c in ((0, 0, 1), (0, 1, 0), (1, 0, 0), (0.6, 0.6, 0.5), (-0.6, 0.6, 0.5), (0.6, -0.5, 0.6)):
        c = norm(np.array(c, float))
        s = float(np.abs(t @ c).max())
        if s < score:
            best, score = c, s
    return tuple(best)


# before: saddle


def cable(p, pts, r=0.0024, colour=None, region=None, n=5, rings=None):
    """A brake hose or a gear cable's housing through pts."""
    pts = [v3(q) for q in pts]
    dense, _ = catmull(np.array(pts, float), max(12, 6 * len(pts)))
    p.tube(pts, r, colour or HOSE, region or BR["rubber"], n=n, rings=rings or max(10, 5 * len(pts)), up=pick_up(dense))


# before: saddle


def gear(p, centre, teeth, colour, region, thick=0.002, r_in=None, pts=3, phase=0.0, back=True, deep=0.0036, tall=0.0030):
    """A sprocket about Z at centre for a half-inch chain: a flat toothed ring from r_in out, with its edge.
    Returns (the pitch radius, the root radius)."""
    c = np.array(centre, float)
    rp = 0.00635 / math.sin(math.pi / teeth)
    root, tip = rp - deep, rp + tall
    prof = ((0.0, root), (0.36, tip), (0.64, tip)) if pts == 3 else ((0.12, root), (0.38, tip - 0.0004), (0.46, tip), (0.54, tip), (0.62, tip - 0.0004), (0.88, root))
    ang = np.array([phase + 2 * math.pi * (k + t) / teeth for k in range(teeth) for t, _ in prof])
    rad = np.array([r for k in range(teeth) for _, r in prof])
    r_in = root * 0.8 if r_in is None else r_in
    m = len(ang)
    cs = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    O = np.column_stack([c[0] + rad * cs[:, 0], c[1] + rad * cs[:, 1]])
    I = np.column_stack([c[0] + r_in * cs[:, 0], c[1] + r_in * cs[:, 1]])
    j = (np.arange(m) + 1) % m
    tl = region.tile or 0.05
    for zz, nz in ((c[2] + thick / 2, 1.0),) + (((c[2] - thick / 2, -1.0),) if back else ()):
        z = np.full(m, zz)
        a, b, cc, d = (np.column_stack([q, z]) for q in (I, O, O[j], I[j]))
        fv = min(1.0, float(rad.mean() - r_in) / tl)
        fu = min(1.0, 2 * math.pi * rp / teeth / len(prof) / tl)
        uv = region.map(np.array([[0, 0], [0, fv], [fu, fv], [fu, 0]]))
        P = np.concatenate([np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)])
        T = np.concatenate([np.tile(uv[[0, 1, 2]], (m, 1, 1)), np.tile(uv[[0, 2, 3]], (m, 1, 1))])
        p._add(colour, P, np.tile([0, 0, nz], (2 * m, 3, 1)), T, region)
    # the teeth's edge
    e = O[j] - O
    en = norm(np.column_stack([e[:, 1], -e[:, 0], np.zeros(m)]))
    out = np.sum(en[:, :2] * (O + O[j] - 2 * c[:2]), axis=1) < 0
    en[out] = -en[out]
    z0, z1 = np.full(m, c[2] - thick / 2), np.full(m, c[2] + thick / 2)
    a, b, cc, d = np.column_stack([O, z0]), np.column_stack([O[j], z0]), np.column_stack([O[j], z1]), np.column_stack([O, z1])
    uv = region.map(np.array([[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]]))
    P = np.concatenate([np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)])
    T = np.concatenate([np.tile(uv[[0, 1, 2]], (m, 1, 1)), np.tile(uv[[0, 2, 3]], (m, 1, 1))])
    N = np.concatenate([np.repeat(en[:, None, :], 3, 1)] * 2)
    p._add(colour, P, N, T, region)
    return rp, root


def saddle(p, x0, top, colour=BLACK):
    """A saddle with its nose forward, its middle at x0, and its rails."""
    yc = top - 0.014

    def section(th):
        c, s = np.cos(th), np.sin(th)       # c > 0 is up: a flat top, a shallower underside
        return np.where(c > 0, np.sign(c) * np.abs(c) ** 0.7, c * 0.8), np.sign(s) * np.abs(s) ** 0.75
    p.tube([(x0 - 0.135, yc + 0.012, 0), (x0 - 0.11, yc + 0.006, 0), (x0 - 0.05, yc, 0), (x0 + 0.03, yc - 0.002, 0),
            (x0 + 0.095, yc - 0.002, 0), (x0 + 0.132, yc - 0.006, 0)],
           [(0.008, 0.038), (0.014, 0.066), (0.014, 0.062), (0.012, 0.034), (0.011, 0.021), (0.007, 0.014)],
           colour, BR["saddle"], n=24, rings=26, section=section, caps=("round", "round"))
    for s in (-1, 1):
        p.tube([(x0 - 0.1, yc - 0.008, s * 0.03), (x0 - 0.06, yc - 0.03, s * 0.024), (x0 + 0.03, yc - 0.03, s * 0.02),
                (x0 + 0.09, yc - 0.012, s * 0.012)], 0.0035, STEEL, BR["metal"], n=6, rings=10, up=(0, 1, 0.3))


def chain_path(bike):
    """The chain's run in the bike's plane: over the ring, back along the
    bottom, through the derailleur's two pulleys, round a cog and forward
    along the top. Points about half an inch apart, with z."""
    bb, rear = np.array(bike.bb), np.array(bike.rear)
    r1, rc, rp = bike.ring_r, bike.cog_r, 0.00635 / math.sin(math.pi / 12)
    j1, j2 = rear + bike.pulleys[0], rear + bike.pulleys[1]

    def arc(c, r, a0, a1, n):
        a = np.radians(np.linspace(a0, a1, n))
        return [c + r * np.array([math.cos(t), math.sin(t)]) for t in a]
    pts = []
    pts += arc(bb, r1, 92, -95, 22)                       # over the front of the ring
    pts += arc(j2, rp, -95, -215, 5)                      # under and behind the lower pulley
    pts += arc(j1, rp, -40, 55, 5)                        # in front of the upper one
    pts += arc(rear, rc, -70, -268, 10)                   # round the back of the cog
    pts = np.array(pts)
    # even steps of a chain pitch along the closed run
    closed = np.vstack([pts, pts[:1]])
    d = np.hstack([0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    n = int(round(d[-1] / 0.0127 / 2)) * 2
    t = np.linspace(0, d[-1], n, endpoint=False)
    xy = np.stack([np.interp(t, d, closed[:, 0]), np.interp(t, d, closed[:, 1])], axis=1)
    z = np.interp(xy[:, 0], [rear[0] - 0.05, rear[0] + 0.08, bb[0] - 0.05], [bike.cog_z[bike.chain_cog]] * 2 + [0.046])
    return np.hstack([xy, z[:, None]])


def chain(p, bike):
    path = chain_path(bike)
    n = len(path)
    tan = norm(np.roll(path, -1, 0) - np.roll(path, 1, 0))
    up = np.stack([-tan[:, 1], tan[:, 0], 0 * tan[:, 0]], axis=1)
    hh, hw = 0.0043, 0.0034
    zv = np.array([0, 0, 1.0])
    corners = [path + up * hh + zv * hw, path - up * hh + zv * hw, path - up * hh - zv * hw, path + up * hh - zv * hw]
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        P = np.stack([a, b], axis=0)                       # two rows, the run across the columns
        want = (zv, -up[0], -zv, up[0])[k]                   # which way this face looks
        fn = np.cross(P[1, 1] - P[0, 0], P[1, 0] - P[0, 1])
        p.grid(P, CHAIN, BR["chain"] if k % 2 == 0 else BR["chain_top"], wrap=True, urep=n / 2.0, flat=True, flip=bool(np.dot(fn, want) < 0))


def cassette(p, bike):
    """The sprockets, biggest inboard, each a toothed ring from just inside the next one's teeth; the two biggest
    of a mountain bike's are alloy webs."""
    rear = bike.rear
    k = len(bike.cog_teeth)
    roots = []
    for i, (t, z) in enumerate(zip(bike.cog_teeth, bike.cog_z)):
        nxt = 0.00635 / math.sin(math.pi / bike.cog_teeth[i + 1]) - 0.008 if i + 1 < k else 0.012
        web = bike.mtb and i < 2
        col = shade(CASSETTE, (0.62 if web else 1.0) * (0.94 if i % 2 else 1.0))
        rp = 0.00635 / math.sin(math.pi / t)
        _, root = gear(p, (rear[0], rear[1], z), t, col, BR["metal"], thick=0.0019, r_in=rp - 0.011 if web else nxt, pts=3, phase=0.37 * i,
                       back=(i == 0))
        roots.append(root)
        if web:
            card(p, (rear[0], rear[1], z), rp - 0.0102, col, BR["cogface"], gap=0.0)
    z0, z1 = bike.cog_z[0], bike.cog_z[-1]
    p.revolve([(roots[2] * 0.5, z0 - 0.003), (roots[2] * 0.62, z0 + 0.004), (roots[-1] * 0.8, z1 - 0.001), (roots[-1] * 0.85, z1 + 0.0035),
               (0.011, z1 + 0.0045), (0.009, z1 + 0.008)], DARK_STEEL, BR["metal"], n=20, centre=(rear[0], rear[1], 0))


def card(p, centre, r, colour, region, double=False, spin=0.0, gap=0.0012):
    """A flat cut-out disc facing along Z (a rotor, a ring's middle, a cog's web)."""
    c = np.array(centre, float)
    ca, sa = math.cos(spin), math.sin(spin)
    ex, ey = np.array([ca, sa, 0]) * r * 0.976, np.array([-sa, ca, 0]) * r * 0.976
    for s in ((1, -1) if double else (1,)):
        o = c + np.array([0, 0, s * gap])
        q = [o - ex + ey, o + ex + ey, o + ex - ey, o - ex - ey]
        e = 0.012                                              # inset, so filtering never reaches the atlas's next tile
        p.quad(q, colour, region, outward=(0, 0, s), uv=[(e, e), (1 - e, e), (1 - e, 1 - e), (e, 1 - e)],
               double=(gap == 0.0 and not double))


def derailleur(p, bike):
    rear = np.array(bike.rear)
    j1, j2 = rear + bike.pulleys[0], rear + bike.pulleys[1]
    z = bike.cog_z[bike.chain_cog]
    for j in (j1, j2):                                         # the jockey wheels, on their bolts
        gear(p, (j[0], j[1], z), 12, BLACK, BR["black"], thick=0.0022, r_in=0.006, pts=3, deep=0.003, tall=0.0022)
        pin(p, j, 0.0062, z - 0.0085, z + 0.0085, DARK_STEEL, BR["metal"], n=8)
    for dz, r in ((-0.0075, 0.016), (0.0075, 0.013)):          # the cage's two plates
        plate(p, [(j1[0], j1[1], r), (j2[0], j2[1], r)], z + dz - 0.0008, z + dz + 0.0008, BLACK, BR["black"], n=12)
    # the body: the knuckle on the hanger under the axle, the parallelogram's two links, the knuckle on the cage
    k = rear + (0.012, -0.03)
    zo = bike.axle_z + 0.004
    p.tube([(rear[0], rear[1] - 0.004, zo), (k[0], k[1], zo + 0.004), (k[0] + 0.01, k[1] - 0.016, zo + 0.002)],
           [(0.011, 0.007), (0.016, 0.011), (0.014, 0.012)], BLACK, BR["black"], n=12, rings=9, exp=3, caps=("round", "round"))
    kn = np.array([j1[0] + 0.004, j1[1] + 0.016])
    for off, col in ((-0.007, BLACK), (0.007, DARK_STEEL)):
        d = norm(kn - (k + (0.01, -0.016)))
        o = np.array([-d[1], d[0]]) * off
        p.tube([(k[0] + 0.01 + o[0], k[1] - 0.016 + o[1], zo), (kn[0] + o[0], kn[1] + o[1], z + 0.02)], [(0.0045, 0.008)] * 2, col,
               BR["black"] if col == BLACK else BR["metal"], n=6, up=(0, 0, 1), exp=3)
    p.tube([(kn[0] - 0.004, kn[1] + 0.004, z + 0.012), (kn[0], kn[1], z + 0.02), (kn[0] + 0.002, kn[1] - 0.006, z + 0.026)], [0.013, 0.0145, 0.012],
           BLACK, BR["black"], n=12, rings=6, caps=("round", "round"))
    pin(p, j1 + (0.002, 0.006), 0.0125, z + 0.008, z + 0.021, BLACK, BR["black"], n=12)     # the clutch's housing


def caliper(p, centre, ang, z):
    """A disc brake's caliper over the rotor's edge: two halves bolted together, the pads' slot between them,
    the hose's banjo on top."""
    R = rot_z(ang)
    c = np.array([centre[0], centre[1], z])
    at_ = lambda q: tuple(c + R @ np.array(q, float))
    for s in (-1, 1):
        p.box(at_((0, 0, s * 0.0105)), (0.058, 0.03, 0.013), BLACK, BR["black"], rot=R, taper=(0.8, 0.9))
        for x in (-0.019, 0.019):
            p.tube([at_((x, 0.004, s * 0.017)), at_((x, 0.004, s * 0.0195))], 0.0042, STEEL, BR["metal"], n=6, up=(0, 1, 0), caps=("flat", "flat"))
    p.box(at_((0, 0.011, 0)), (0.05, 0.008, 0.012), BLACK, BR["black"], rot=R)                  # the bridge over the rotor
    p.box(at_((0, -0.004, 0)), (0.03, 0.018, 0.0075), DARK_STEEL, BR["metal"], rot=R)            # the pads
    for x in (-0.03, 0.03):                                                                    # the mounting bolts
        p.tube([at_((x, -0.012, -0.004)), at_((x, 0.006, -0.004))], 0.004, STEEL, BR["metal"], n=6, up=(0, 0, 1), caps=("flat", "flat"))
    p.tube([at_((0.012, 0.014, -0.012)), at_((0.012, 0.024, -0.012))], 0.0045, DARK_STEEL, BR["metal"], n=6, up=(0, 0, 1), caps=(None, "flat"))
    return at_((0.012, 0.024, -0.012))                          # where the hose leaves it


def bottle(p, bb, d, out, start, off, colour=None):
    """A bottle in its cage on a tube running along d from bb."""
    base = np.array([bb[0], bb[1]]) + np.array(d) * start + np.array(out) * off
    pt = lambda t: (base[0] + d[0] * t, base[1] + d[1] * t, 0)
    p.tube([pt(0), pt(0.004), pt(0.02), pt(0.075), pt(0.085), pt(0.095), pt(0.13), pt(0.148), pt(0.16), pt(0.185)],
           [0.02, 0.031, 0.036, 0.036, 0.0335, 0.036, 0.036, 0.029, 0.018, 0.016], colour or BOTTLE, BR["paint"], n=20, caps=("flat", None))
    p.tube([pt(0.185), pt(0.195), pt(0.207), pt(0.212), pt(0.222)], [0.019, 0.019, 0.014, 0.008, 0.007], BLACK, BR["rubber"], n=14, caps=(None, "flat"))
    # the cage: a rail up the back, two arms round the sides, a foot
    inn = lambda t, k, z: (base[0] + d[0] * t - out[0] * k, base[1] + d[1] * t - out[1] * k, z)
    p.tube([inn(-0.006, 0.034, 0), inn(0.12, 0.034, 0)], (0.004, 0.009), CARBON, BR["black"], n=6)
    for s in (-1, 1):
        p.tube([inn(0.11, 0.034, s * 0.008), inn(0.1, 0.012, s * 0.036), inn(0.07, -0.02, s * 0.033), inn(0.03, -0.004, s * 0.038),
                inn(0.0, 0.02, s * 0.026), inn(-0.008, 0.03, 0)], 0.0035, CARBON, BR["black"], n=6, rings=16, up=(0.3, 0.2, 1))
    for t in (0.02, 0.085):                                    # its two bolts
        p.tube([inn(t, 0.030, 0), inn(t, 0.026, 0)], 0.004, STEEL, BR["metal"], n=6, up=(0, 0, 1), caps=(None, "flat"))


def road_frame():
    b = ROAD
    p = Part("bike_frame", "bike")
    f = Part("bike_front", "bike")      # what turns with the bars: fork, stem, bars, front brake
    paint, carbon, metal = BR["paint"], BR["carbon"], BR["metal"]
    bb, sc, ht, hb = b.bb, b.seat_cluster, b.head_top, b.head_bot
    c = b.paint

    def panel(s, a, cen):                                     # a pale panel down each side of the down tube
        return WHITE if 0.55 < s < 1.5 and abs(abs(a - 0.5) - 0.25) < 0.09 else c
    p.tube([v3(bb), v3((-0.15, 0.555)), v3(sc)], [(0.025, 0.019), (0.023, 0.017), (0.021, 0.016)], c, paint, n=12, rings=8, exp=2.6)
    p.tube([v3((-0.2, 0.815)), v3((0.05, 0.823)), v3((0.305, 0.818))], [(0.015, 0.019), (0.017, 0.021), (0.021, 0.025)], c, paint,
           n=12, rings=10, exp=3.0)
    p.tube([v3(bb), v3(lerp(bb, (0.338, 0.725), 0.5)), v3((0.338, 0.725))], [(0.030, 0.027), (0.031, 0.026), (0.030, 0.026)], panel,
           paint, n=12, rings=11, exp=3.2)
    p.tube([v3(lerp(hb, ht, 0.0)), v3(lerp(hb, ht, 0.5)), v3(lerp(hb, ht, 1.08))], [(0.031, 0.029), (0.028, 0.026), (0.026, 0.025)], c,
           paint, n=14, rings=6, caps=("flat", "flat"))
    f.tube([v3(lerp(hb, ht, 1.08)), v3(lerp(hb, ht, 1.3))], 0.019, BLACK, carbon, n=10, caps=(None, "flat"))     # spacers, top cap
    p.tube([(bb[0], bb[1], -0.043), (bb[0], bb[1], 0.043)], 0.035, c, paint, n=14, up=(0, 1, 0), caps=("flat", "flat"))
    rear = b.rear
    for s in (-1, 1):
        p.tube([(-0.09, 0.275, s * 0.036), (-0.3, 0.302, s * 0.056), (rear[0], rear[1], s * b.axle_z)],
               [(0.018, 0.010), (0.014, 0.009), (0.011, 0.008)], c, paint, n=8, rings=9, exp=2.8, caps=(None, "round"))
        p.tube([(-0.186, 0.70, s * 0.02), (-0.32, 0.565, s * 0.048), (rear[0], rear[1] + 0.004, s * b.axle_z)],
               [(0.009, 0.007), (0.009, 0.007), (0.008, 0.006)], c, paint, n=8, rings=9, caps=(None, "round"))
        p.box((rear[0], rear[1], s * b.axle_z), (0.036, 0.04, 0.008), c, paint)                    # dropout
        # the fork: a blade from the crown to the axle
        f.tube([(0.358, 0.682, s * 0.044), (0.398, 0.565, s * 0.052), (0.447, 0.445, s * 0.053), (b.front[0], b.front[1], s * 0.053)],
               [(0.022, 0.012), (0.019, 0.010), (0.015, 0.008), (0.011, 0.007)], c, paint, n=10, rings=11, exp=2.6,
               caps=("round", "round"))
    f.tube([(0.358, 0.68, -0.05), (0.358, 0.68, 0.05)], [(0.02, 0.013)] * 2, c, paint, n=10, up=(0.35, 1, 0), exp=2.6,
           caps=("round", "round"))                                                              # fork crown
    for q, ax, zz in ((p, rear, b.axle_z + 0.007), (f, b.front, 0.062)):                           # through axles
        q.tube([(ax[0], ax[1], -zz), (ax[0], ax[1], zz)], 0.007, BLACK, metal, n=8, up=(0, 1, 0), caps=("flat", "flat"))
    # seatpost, saddle
    p.tube([v3(sc), v3((-0.2365, 0.908))], [(0.019, 0.0125), (0.018, 0.012)], CARBON, carbon, n=10, exp=2.6, caps=(None, "flat"))
    p.tube([v3(lerp(sc, bb, 0.012)), v3(lerp(sc, bb, -0.02))], [(0.024, 0.019)] * 2, BLACK, carbon, n=10, exp=2.6)   # clamp
    p.box((-0.243, 0.912, 0), (0.05, 0.016, 0.05), BLACK, carbon)
    saddle(p, b.saddle_x, b.saddle_top)
    # stem, bars, hoods and levers
    steer = lerp(hb, ht, 1.2)
    f.tube([v3(steer), v3(lerp(steer, b.bar, 0.5)), v3(b.bar)], [(0.017, 0.019), (0.015, 0.018), (0.017, 0.021)], BLACK, carbon, n=10,
           rings=5, exp=3.0, caps=("round", "round"))
    bx, by = b.bar
    for s in (-1, 1):
        z = s * b.hand_z
        path = [(bx, by, 0), (bx, by, s * 0.05), (bx, by, s * 0.1), (bx, by, s * 0.165), (bx + 0.018, by, s * 0.195),
                (bx + 0.05, by - 0.001, z), (bx + 0.085, by - 0.009, z), (bx + 0.108, by - 0.035, z), (bx + 0.11, by - 0.072, z),
                (bx + 0.092, by - 0.112, z), (bx + 0.055, by - 0.135, z), (bx - 0.01, by - 0.141, z)]

        @zones(["carbon", "tape"])
        def bar(t, a, cen):
            return (BLACK, "carbon") if t < 1.2 else (BLACK, "tape")
        zoned(f.tube, bar, BR, path=path, radii=[0.0145, 0.0135] + [0.014] * 10, n=8, rings=34, up=(0.55, 0.6, 0.58),
              caps=(None, "flat"))
        hx, hy = b.hood
        f.tube([(hx - 0.04, hy - 0.012, z), (hx - 0.005, hy - 0.002, z), (hx + 0.03, hy + 0.014, z), (hx + 0.047, hy + 0.042, z)],
               [(0.015, 0.016), (0.018, 0.018), (0.017, 0.017), (0.012, 0.013)], BLACK, BR["rubber"], n=10, rings=9,
               caps=("round", "round"))
        f.tube([(hx + 0.046, hy + 0.012, z), (hx + 0.06, hy - 0.04, z), (hx + 0.058, hy - 0.09, z), (hx + 0.046, hy - 0.122, z)],
               [(0.006, 0.009), (0.005, 0.009), (0.004, 0.008), (0.004, 0.007)], DARK_STEEL, metal, n=6, rings=8,
               caps=("round", "round"))
    # brakes: a caliper by each rotor, on the left
    caliper(f, (0.452, 0.418), math.radians(68), -0.052)
    caliper(p, (-0.435, 0.385), math.radians(-25), -0.052)
    # a bottle on the down tube, an empty cage on the seat tube
    d = norm(np.array([0.338, 0.725]) - np.array(bb))
    bottle(p, bb, d, (-d[1], d[0]), 0.27, 0.072)
    # drivetrain on the right: cassette, derailleur and the chain (the ring turns with the crank)
    cassette(p, b)
    derailleur(p, b)
    chain(p, b)
    return p, f


def hull(pts):
    """The convex hull of (x, y) points, anticlockwise."""
    pts = sorted(set((round(float(x), 6), round(float(y), 6)) for x, y in pts))

    def half(seq):
        out = []
        for q in seq:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (q[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(q)
        return out[:-1]
    return np.array(half(pts) + half(pts[::-1]))


def plate(p, discs, z0, z1, colour, region, n=14):
    """A flat plate in the bike's plane from z0 to z1, its outline drawn
    round discs (x, y, r): a link, a dropout, a mounting tab."""
    th = 2 * math.pi * np.arange(n) / n
    o = hull([(x + r * math.cos(t), y + r * math.sin(t)) for x, y, r in discs for t in th])
    P = np.stack([np.column_stack([o, np.full(len(o), z)]) for z in (z0, z1)])
    p.grid(P, colour, region, wrap=True)
    cen = o.mean(0)
    for row, z, nz in ((0, z0, z0 - z1), (1, z1, z1 - z0)):
        p.fan((cen[0], cen[1], z), P[row], (0, 0, nz), colour, region)


def pin(p, c, r, z0, z1, colour, region, n=10):
    """A cylinder across the bike (along Z) at (x, y): a pivot's boss, a bolt, an axle."""
    p.tube([(c[0], c[1], z0), (c[0], c[1], z1)], r, colour, region, n=n, up=(0, 1, 0), caps=("flat", "flat"))


def grip_frame(s, b=None):
    """(G, R): the middle of the grip on side s (+1 the right) and the turn that takes its frame to the bike's. In the
    grip's frame x is forward, y up and z along the bar (outward on the right, inward on the left, as the bike's z),
    so a point given as G + R @ (x, y, s * a) is a along the bar outward from G. The hand (mtb_arm) and everything on
    the bar's end (mtb_cockpit) are made in this frame, so they follow the bar's sweep."""
    b = b or MTB
    be, up = math.radians(b.sweep), math.radians(b.upsweep)
    dz = norm(np.array([-math.tan(be), math.tan(up), 1.0]))
    ex = norm(np.array([1.0, 0.0, 0.0]) - dz[0] * dz)
    R = np.column_stack([ex, np.cross(dz, ex), dz])
    M = np.diag([1.0, 1.0, float(s)])
    return np.array([b.grip[0], b.grip[1], s * b.hand_z]), M @ R @ M


def mtb_cockpit(f, b, s, paint):
    """One end of the riser bar and what is on it, on part f (the front), side s (+1 the right). Lock-on grips with
    a collar at each end; just inboard, a hydraulic disc brake's lever: a band clamp, the master cylinder lying
    along the bar ahead of it with the reservoir on top, and a short one-finger blade swinging out from a pivot
    at the cylinder's outer end, over the grip to where the first finger lies, with a hook at its tip. Under the
    bar, worked by the thumb, the gear shifter's pod and paddles on the right, the dropper post's remote on the
    left. Returns where the brake hose and the shifter's or the dropper's housing leave, and which way."""
    G, R = grip_frame(s, b)
    black, metal, rub = BR["black"], BR["metal"], BR["rubber"]
    ax = R @ np.array([0.0, 0.0, s])                           # along the bar, outward
    A = lambda a, x=0.0, y=0.0: G + R @ np.array([x, y, s * a])  # a along the bar from the grip's middle, x forward, y up
    th = math.radians(36)                                     # the lever is turned down this far about the bar
    ef, eu = R @ np.array([math.cos(th), -math.sin(th), 0.0]), R @ np.array([math.sin(th), math.cos(th), 0.0])
    L = lambda a, fw, u: A(a) + ef * fw + eu * u              # in the lever's frame: forward and up as it is turned
    up_bar = tuple(R @ np.array([0.0, 1.0, 0.0]))
    collar = rgb("#2b2c31")
    # grips: a rubber sleeve, a little fuller at the outer end, between two clamp collars; an end plug
    f.tube([A(-0.066), A(-0.03), A(0.02), A(0.049)], [0.0156, 0.0160, 0.0162, 0.0164], BLACK, BR["grip"], n=18, up=up_bar, caps=("flat", "flat"))
    for a0, a1 in ((-0.077, -0.066), (0.049, 0.056)):
        f.tube([A(a0), A(a1)], 0.0170, collar, metal, n=18, up=up_bar, caps=("flat", "flat"))
    f.tube([A(0.056), A(0.0585)], 0.0130, BLACK, rub, n=14, up=up_bar, caps=(None, "flat"))
    for a in (-0.0715, 0.0525):                               # each collar's pinch bolt, underneath
        f.tube([A(a, -0.004, -0.0168), A(a, -0.004, -0.0195)], 0.0024, DARK_STEEL, metal, n=6, up=tuple(ax), caps=(None, "flat"))
    # the brake's clamp: a band round the bar, its bolt under the front
    ac = -0.087
    f.tube([A(ac - 0.007), A(ac + 0.007)], 0.0146, BLACK, black, n=16, up=up_bar, caps=("flat", "flat"))
    f.tube([L(ac, 0.010, -0.010), L(ac, 0.018, -0.016)], (0.0050, 0.0068), BLACK, black, n=8, up=tuple(ax), caps=("flat", "flat"))
    f.tube([L(ac, 0.018, -0.016), L(ac, 0.0205, -0.018)], 0.0026, DARK_STEEL, metal, n=6, up=tuple(ax), caps=(None, "flat"))
    # the master cylinder: a squared barrel ahead of the bar, from the lever's pivot inboard to the hose's fitting,
    # webbed to the clamp; the reservoir a flat-topped block on its outer half, its lid held by two screws
    mc = lambda a, fw=0.026, u=0.004: L(a, fw, u)
    f.tube([mc(ac + 0.006), mc(ac - 0.010), mc(ac - 0.040), mc(ac - 0.062)], [(0.0098, 0.0100), (0.0100, 0.0104), (0.0090, 0.0094), (0.0078, 0.0080)],
           BLACK, black, n=14, up=tuple(eu), exp=2.6, caps=("round", "flat"))
    f.tube([L(ac + 0.004, 0.006, 0.0), L(ac + 0.004, 0.020, 0.002)], (0.0060, 0.0085), BLACK, black, n=8, up=tuple(ax), exp=2.6, caps=("flat", "flat"))
    f.tube([mc(ac - 0.004, 0.025, 0.010), mc(ac - 0.040, 0.025, 0.010)], (0.0092, 0.0068), BLACK, black, n=12, up=tuple(eu), exp=3.4,
           caps=("flat", "flat"))
    f.tube([mc(ac - 0.006, 0.025, 0.0165), mc(ac - 0.038, 0.025, 0.0165)], (0.0084, 0.0012), rgb("#3b3c42"), black, n=12, up=tuple(eu), exp=4.0,
           caps=("flat", "flat"))
    for a in (ac - 0.010, ac - 0.034):
        f.tube([mc(a, 0.025, 0.0172), mc(a, 0.025, 0.0182)], 0.0017, DARK_STEEL, metal, n=6, up=tuple(ax), caps=(None, "flat"))
    # the hose's fitting, angled forward and down off the cylinder's inboard end
    fit0, fit1 = mc(ac - 0.060), mc(ac - 0.066, 0.034, -0.002)
    f.tube([fit0, fit1], 0.0045, DARK_STEEL, metal, n=8, up=tuple(eu), caps=(None, "flat"))
    # the lever: its pivot boss at the cylinder's outer end, and the blade: forward from the pivot, then out over the
    # grip ahead of the fingers, a flat face for the finger, the tip turned forward in a hook
    pv = L(ac + 0.007, 0.038, -0.001)
    f.tube([pv - eu * 0.011, pv + eu * 0.011], 0.0062, BLACK, black, n=12, up=tuple(ax), caps=("flat", "flat"))
    f.tube([pv + eu * 0.011, pv + eu * 0.013], 0.0030, DARK_STEEL, metal, n=6, up=tuple(ax), caps=(None, "flat"))
    lv = b.lever
    blade = [L(ac + 0.008, 0.040, -0.002), L(ac + 0.016, 0.047, -0.004), L(ac + 0.032, 0.0510, -0.005), L(lv - 0.010, 0.0525, -0.005),
             L(lv + 0.006, 0.0520, -0.005), L(lv + 0.016, 0.0540, -0.005), L(lv + 0.021, 0.0600, -0.005)]
    f.tube(blade, [(0.0048, 0.0070), (0.0042, 0.0068), (0.0038, 0.0072), (0.0036, 0.0080), (0.0036, 0.0080), (0.0036, 0.0076), (0.0034, 0.0066)],
           BLACK, black, n=12, rings=22, up=tuple(eu), exp=2.8, caps=("round", "round"))
    # the reach adjuster's knob, behind the pivot
    f.tube([L(ac + 0.006, 0.044, 0.008), L(ac + 0.002, 0.044, 0.016)], 0.0032, DARK_STEEL, metal, n=8, up=tuple(ef), caps=(None, "flat"))
    if s > 0:
        # the shifter: a pod hung under the bar from the brake's clamp, the thumb's long paddle reaching back under the
        # grip, the short release lever ahead of it for the finger
        pc = lambda a, x, y: A(a, x, y)
        f.tube([pc(ac - 0.004, 0.004, -0.026), pc(ac - 0.036, 0.006, -0.024)], (0.0125, 0.0115), BLACK, black, n=14, up=(0, 1, 0), exp=2.8,
               caps=("round", "round"))
        f.tube([A(ac, 0.0, -0.012), pc(ac - 0.006, 0.003, -0.018)], (0.006, 0.004), BLACK, black, n=8, up=tuple(ax), caps=("flat", "flat"))
        f.tube([pc(ac - 0.012, -0.004, -0.034), pc(ac + 0.004, -0.012, -0.040), pc(ac + 0.020, -0.014, -0.043), pc(ac + 0.027, -0.012, -0.044)],
               [(0.0070, 0.0022), (0.0078, 0.0022), (0.0082, 0.0022), (0.0070, 0.0022)], DARK_STEEL, metal, n=10, rings=12, up=(1, 0, 0),
               exp=3.0, caps=("round", "round"))
        f.tube([pc(ac - 0.008, 0.016, -0.030), pc(ac + 0.008, 0.019, -0.034), pc(ac + 0.016, 0.020, -0.035)], [(0.005, 0.0018), (0.0055, 0.0018),
               (0.005, 0.0018)], BLACK, black, n=8, rings=8, up=(1, 0, 0), exp=3.0, caps=("round", "round"))
        f.tube([pc(ac - 0.036, 0.010, -0.022), pc(ac - 0.044, 0.013, -0.021)], 0.0034, DARK_STEEL, metal, n=8, up=(0, 1, 0), caps=(None, "flat"))   # barrel adjuster
        cab0, cab1 = pc(ac - 0.044, 0.013, -0.021), pc(ac - 0.060, 0.030, -0.024)
    else:
        # the dropper's remote: a round body under the bar on the brake's clamp, its paddle reaching back under the grip
        f.tube([A(ac, 0.0, -0.012), A(ac - 0.004, 0.002, -0.020)], (0.006, 0.004), BLACK, black, n=8, up=tuple(ax), caps=("flat", "flat"))
        f.tube([A(ac - 0.0, 0.004, -0.026), A(ac - 0.022, 0.004, -0.026)], 0.0095, BLACK, black, n=14, up=(0, 1, 0), caps=("flat", "flat"))
        f.tube([A(ac - 0.004, 0.004, -0.028), A(ac + 0.008, -0.006, -0.037), A(ac + 0.022, -0.010, -0.041), A(ac + 0.030, -0.009, -0.042)],
               [(0.0068, 0.0024), (0.0078, 0.0024), (0.0084, 0.0024), (0.0072, 0.0024)], DARK_STEEL, metal, n=10, rings=12, up=(1, 0, 0),
               exp=3.0, caps=("round", "round"))
        f.tube([A(ac - 0.022, 0.006, -0.026), A(ac - 0.030, 0.010, -0.026)], 0.0034, DARK_STEEL, metal, n=8, up=(0, 1, 0), caps=(None, "flat"))
        cab0, cab1 = A(ac - 0.030, 0.010, -0.026), A(ac - 0.046, 0.028, -0.028)
    return (fit1, 2 * fit1 - fit0), (cab0, cab1)


def mtb_frame():
    b = MTB
    p = Part("mtb_frame", "bike")
    f = Part("mtb_front", "bike")       # what turns with the bars: fork crown and stanchions, stem, bars
    # The suspension's moving parts, each made where it sits at sag and
    # moved by rider.cpp: the fork lowers (with the front brake) slide up
    # the stanchions; the swingarm (chainstays, the rear axle, brake,
    # cassette, mech and chain) turns about the main pivot; the seatstays
    # join its dropouts to the rocker, which turns about its pivot on the
    # seat tube and pushes the shock's air can down over its damper body,
    # which stays with the frame on the mount on the down tube.
    lw, sw = Part("mtb_lowers", "bike"), Part("mtb_swing", "bike")
    ss, rk, sh = Part("mtb_stays", "bike"), Part("mtb_rocker", "bike"), Part("mtb_shock", "bike")
    dm = Part("mtb_damper", "bike")     # the shock's damper body, which turns about the lower mount to stay in line with the can
    paint, dust, carbon, metal, black, gold = BR["mpaint"], BR["mpaint_dust"], BR["carbon"], BR["metal"], BR["black"], BR["stanchion"]
    low = lambda cen: cen[1] < 0.43 + 0.012 * math.sin(55 * cen[0])       # where the trail's dust has settled

    def dtube(q, path, radii, colour, clean=paint, dirty=dust, **kw):
        """A tube that is dusty low down."""
        col = colour if callable(colour) else (lambda s, a, cen: colour)
        q.tube(path, radii, lambda s, a, cen: None if low(cen) else col(s, a, cen), clean, **kw)
        return q.tube(path, radii, lambda s, a, cen: col(s, a, cen) if low(cen) else None, dirty, **kw)
    bb, st, ht, hb = b.bb, b.seat_top, b.head_top, b.head_bot
    c = b.paint
    u = np.array(b.steer)
    nfw = np.array([u[1], -u[0]])                             # square to the steering axis, forward
    H = lambda d: np.array(ht) + u * d                        # a point on the steering axis, d above the head tube's top
    B = lambda d: np.array(hb) + u * d                        # and d above its bottom

    # ---- the front triangle of a long, slack trail bike: a massive straight down tube that turns in under the bottom
    # bracket, a long low top tube falling to a short seat tube, both flowing into a tapered head tube
    # The down tube is a dog-leg: straight from under the head tube to a knee ahead of the bottom bracket, then a
    # short run back, nearly level, into it. Deep and flat-sided.
    # Traced from a side photograph laid over the model axle to axle: out of the bottom of the head tube it runs back a
    # short way, barely falling, before it turns down.
    dt = [(0.338, 0.872), (0.295, 0.847), (0.262, 0.822), (0.2275, 0.78), (0.187, 0.7055), (0.124, 0.582), (0.0855, 0.5165), (0.0515, 0.451),
          (0.03, 0.413), (-0.01, 0.385), (-0.04, 0.362), (-0.125, 0.340), (bb[0] + 0.006, bb[1] + 0.004)]
    dt_r = [(0.034, 0.031), (0.032, 0.034), (0.030, 0.035), (0.031, 0.036), (0.031, 0.037), (0.0275, 0.037), (0.029, 0.037), (0.030, 0.037),
            (0.032, 0.037), (0.042, 0.037), (0.033, 0.037), (0.031, 0.037), (0.033, 0.037)]

    def panel(s, a, cen):
        if 6.4 < s < 11.4 and abs(a - 0.5) > 0.29:             # a guard under the knee and the bottom of the down tube
            return BLACK
        return c
    dtube(p, [v3(q) for q in dt], dt_r, panel, n=20, rings=52, exp=3.6)
    p.tube([v3(q) for q in ((-0.19, 0.612), (-0.10, 0.668), (0.0, 0.733), (0.10, 0.802), (0.20, 0.861), (0.27, 0.893), (0.318, 0.908))],
           [(0.017, 0.019), (0.0165, 0.020), (0.018, 0.022), (0.019, 0.024), (0.019, 0.026), (0.026, 0.029), (0.030, 0.031)], c, paint,
           n=20, rings=26, exp=3.0)
    p.tube([v3(B(0.012)), v3(B(0.04)), v3(H(-0.03)), v3(H(0.0))], [0.0335, 0.0325, 0.0285, 0.028], c, paint, n=24, caps=("flat", "flat"))
    p.tube([v3(B(-0.003)), v3(B(0.012))], 0.0345, BLACK, black, n=24, caps=("flat", None))                # the lower headset cup
    pivot, rock, eye, stay_top, mount = b.pivot, b.rock, b.eye, b.stay_top, b.mount
    sa = np.array(b.seat_axis)
    seat = lambda t: v3(np.array(st) + sa * t)                # along the seat tube's axis, and the post's: one straight line
    p.tube([seat(0), seat(-0.175), v3((-0.130, 0.402))], [0.0185, (0.0185, 0.021), (0.030, 0.026)], c, paint, n=20, rings=18)
    p.tube([v3((rock[0] - 0.02, rock[1])), v3(rock)], [(0.013, 0.02), (0.012, 0.02)], c, paint, n=12)         # the rocker's boss on it
    dtube(p, [v3((pivot[0] + 0.002, pivot[1] + 0.02)), v3((pivot[0] - 0.006, pivot[1] - 0.03)), v3(bb)], [(0.024, 0.03), (0.027, 0.034), (0.03, 0.036)],
          c, n=16, rings=10, exp=3.0)                   # the web from the pivot down to the shell
    pin(p, bb, 0.037, -0.046, 0.046, c, dust, n=24)
    for s in (-1, 1):                                          # the bottom bracket's cups
        pin(p, bb, 0.024, s * 0.046, s * 0.052, BLACK, black, n=16)
    # ---- the back end: chainstays on a main pivot just above the bottom bracket, seatstays from the axle up to a rocker
    # on the seat tube, which drives a shock standing in front of the seat tube down onto a tab on the down tube
    rear = b.rear
    pin(p, pivot, 0.022, -0.026, 0.026, c, dust, n=16)
    pin(p, rock, 0.0145, -0.027, 0.027, c, paint, n=14)
    # The swingarm and the stays are traced where the photograph has them, topped out, and put back where they sit at sag.
    Pv, Rr = np.array(pivot), np.array(rear)
    arm_l = float(np.linalg.norm(Rr - Pv))
    drop = Rr[1] - b.top_out - Pv[1]
    A0 = Pv + np.array([-math.sqrt(arm_l ** 2 - drop ** 2), drop])                                     # the axle, topped out
    side = lambda v: math.atan2(v[1], v[0])

    def turn2(q, c0, c1, a):
        cs, sn = math.cos(a), math.sin(a)
        d = np.array(q) - c0
        return (c1[0] + cs * d[0] - sn * d[1], c1[1] + sn * d[0] + cs * d[1])
    a_sw = side(Rr - Pv) - side(A0 - Pv)
    a_ss = side(np.array(stay_top) - Rr) - side(np.array(b.stay_top_out) - A0)
    swp = lambda q, z: turn2(q, Pv, Pv, a_sw) + (z,)
    ssp = lambda q, z: turn2(q, A0, Rr, a_ss) + (z,)
    for s in (-1, 1):
        sw.tube([(pivot[0], pivot[1], s * 0.034), swp((-0.2385, 0.340), s * 0.053), swp((-0.35, 0.333), s * 0.060), swp((-0.45, 0.328), s * 0.068),
                 swp((A0[0] + 0.03, A0[1] - 0.004), s * 0.074)],
                [(0.019, 0.007), (0.018, 0.009), (0.019, 0.009), (0.017, 0.009), (0.014, 0.008)], c, dust, n=14, rings=20, exp=2.8, caps=("round", "round"))
        pin(sw, pivot, 0.0195, s * 0.027, s * 0.040, c, dust, n=16)
        pin(sw, pivot, 0.009, s * 0.040, s * 0.042, STEEL, metal, n=8)
        plate(sw, [(rear[0], rear[1], 0.023), (rear[0] + 0.05, rear[1] + 0.001, 0.012)], s * 0.069, s * 0.079, c, dust)        # dropout
        dtube(ss, [ssp((A0[0] + 0.012, A0[1] + 0.014), s * 0.084), ssp((-0.585, 0.368), s * 0.081), ssp((-0.478, 0.438), s * 0.067),
                 ssp((-0.377, 0.494), s * 0.056), (stay_top[0], stay_top[1], s * 0.044)],
                [(0.013, 0.008), (0.0135, 0.009), (0.014, 0.009), (0.013, 0.009), (0.012, 0.008)], c, n=12, rings=18, exp=2.6, caps=("round", "round"))
        pin(ss, rear, 0.021, s * 0.079, s * 0.089, c, dust, n=16)                                    # the pivot about the axle
        pin(ss, stay_top, 0.0135, s * 0.0355, s * 0.052, c, paint, n=12)
        pin(sw, rear, 0.011, s * 0.089, s * 0.095, BLACK, metal, n=8)                                # the axle's ends
        for end, r in ((stay_top, 0.0125), (eye, 0.0135)):                                           # the rocker's two arms
            plate(rk, [(rock[0], rock[1], 0.0185), (end[0], end[1], r)], s * 0.0275, s * 0.0345, BLACK, black)
        plate(rk, [(stay_top[0], stay_top[1], 0.008), (eye[0], eye[1], 0.008)], s * 0.0275, s * 0.0335, BLACK, black)   # and the web across them
        for pt, r in ((rock, 0.009), (stay_top, 0.007), (eye, 0.007)):
            pin(rk, pt, r, s * 0.0345, s * (0.038 if pt is not stay_top else 0.055), STEEL, metal, n=8)
    sw.tube([(pivot[0] - 0.05, pivot[1] - 0.008, -0.042), (pivot[0] - 0.05, pivot[1] - 0.008, 0.042)], (0.012, 0.010), c, dust, n=12,
            up=(1, 0, 0))                                                                              # the chainstay bridge
    pin(sw, rear, 0.007, -0.089, 0.089, BLACK, metal, n=6)
    pin(rk, eye, 0.006, -0.0275, 0.0275, STEEL, metal, n=6)
    # the shock: its eyelet and air can hang from the rocker; the damper body stands on the mount
    E, M = np.array(eye), np.array(mount)
    L = float(np.linalg.norm(M - E))
    a = (M - E) / L
    S = lambda t: v3(E + a * t)
    pin(sh, eye, 0.0125, -0.011, 0.011, BLACK, black, n=14)
    sh.tube([S(0.004), S(0.014), S(0.028)], [0.014, 0.020, 0.0215], BLACK, black, n=20, caps=("flat", None))
    sh.tube([S(0.028), S(0.033), S(0.068), S(0.073), S(0.108), S(0.113)], [0.0235, 0.0265, 0.0265, 0.025, 0.025, 0.021], BLACK, black,
            n=22, caps=("flat", "flat"))
    sh.tube([S(0.113), S(0.118)], 0.0185, DARK_STEEL, metal, n=18, caps=(None, "flat"))                # the seal head
    sh.tube([S(0.016)[:2] + (0.018,), S(0.016)[:2] + (0.03,)], 0.008, GOLD, metal, n=8, up=(0, 1, 0), caps=(None, "flat"))   # rebound dial
    sh.box(S(0.022)[:2] + (-0.024,), (0.007, 0.024, 0.006), DARK_STEEL, metal, rot=rot_z(math.atan2(a[1], a[0]) + 0.5))   # lockout lever
    Mt = lambda t: v3(M - a * t)
    dm.tube([Mt(0.112), Mt(0.02)], 0.0155, GOLD, gold, n=18)                                         # the damper body, mostly in the can
    dm.tube([Mt(0.022), Mt(0.016), Mt(0.005)], [0.0165, 0.018, 0.014], BLACK, black, n=18, caps=("flat", "flat"))
    pin(p, mount, 0.0125, -0.011, 0.011, BLACK, black, n=14)
    pin(p, mount, 0.006, -0.021, 0.021, STEEL, metal, n=8)
    d0, d1 = np.array(dt[9]), np.array(dt[10])
    dn = norm(d0 - d1)                                         # along the down tube there
    foot = d1 + dn * float(np.dot(M - d1, dn))
    for s in (-1, 1):
        plate(p, [(M[0], M[1], 0.014), (*(foot + dn * 0.02), 0.014), (*(foot + dn * 0.065), 0.014)], s * 0.012, s * 0.018, c, dust, n=12)
    # ---- the fork: crown, gold stanchions, chunky lowers with their arch over the tyre
    axle = np.array(b.front)
    crown = np.array(hb) - 0.016 * u
    leg_bot = axle - 0.014 * nfw - 0.028 * u
    along = lambda t, fwd=0.0: leg_bot + u * t + nfw * fwd
    crown_t = float(np.dot(crown - leg_bot, u))                # the crown, up the legs
    up3 = tuple(u) + (0,)
    f.tube([v3(crown + 0.030 * nfw, -0.066), v3(crown + 0.022 * nfw, -0.036), v3(crown + 0.004 * nfw, 0), v3(crown + 0.022 * nfw, 0.036),
            v3(crown + 0.030 * nfw, 0.066)], [(0.020, 0.0115), (0.022, 0.012), (0.029, 0.0125), (0.022, 0.012), (0.020, 0.0115)], BLACK,
           black, n=16, rings=19, up=up3, exp=3.0)
    f.tube([v3(crown - 0.013 * u), v3(crown + 0.013 * u)], 0.0285, BLACK, black, n=20, caps=("flat", "flat"))
    low_top = crown_t - 0.013 - 0.133                          # the lowers come up 0.122 at full travel: to just under the crown
    for s in (-1, 1):
        z = s * 0.066
        f.tube([v3(along(crown_t - 0.013), z), v3(along(crown_t + 0.013), z)], 0.0235, BLACK, black, n=20, caps=("flat", "flat"))
        f.tube([v3(along(crown_t + 0.013), z), v3(along(crown_t + 0.018), z)], 0.013, DARK_STEEL if s < 0 else GOLD, metal, n=8,
               caps=(None, "flat"))                                                                    # air cap, damper dial
        f.tube([v3(along(crown_t - 0.012), z), v3(along(0.17), z)], 0.0175, GOLD, gold, n=20)
        lw.tube([v3(along(low_top), z), v3(along(low_top - 0.007), z)], [0.0205, 0.0215], DARK_STEEL, BR["rubber"], n=20, caps=("flat", None))   # wiper
        dtube(lw, [v3(along(low_top - 0.007), z), v3(along(low_top - 0.012), z), v3(along(0.30), z), v3(along(0.2), z), v3(along(0.07), z),
                   v3(along(0.0), z)], [0.0235, 0.0245, 0.0245, 0.0225, 0.021, 0.019], BLACK, black, BR["black_dust"], n=20, caps=("flat", "round"))
        lw.tube([v3(along(-0.016), z), v3(along(-0.024), z)], 0.006, DARK_STEEL, metal, n=6, caps=(None, "flat"))                 # the foot nut
        lw.box(v3(axle, z), (0.046, 0.046, 0.022), BLACK, BR["black_dust"], rot=rot_z(math.atan2(u[1], u[0])))           # dropout
    t0 = low_top - 0.042
    arch = [v3(along(t0, 0.012), -0.066), v3(along(t0 + 0.026, 0.03), -0.058), v3(along(t0 + 0.064, 0.038), -0.03),
            v3(along(t0 + 0.068, 0.038), 0), v3(along(t0 + 0.064, 0.038), 0.03), v3(along(t0 + 0.026, 0.03), 0.058), v3(along(t0, 0.012), 0.066)]
    lw.tube(arch, [(0.019, 0.012), (0.018, 0.012), (0.015, 0.0115), (0.014, 0.0115), (0.015, 0.0115), (0.018, 0.012), (0.019, 0.012)],
            BLACK, black, n=14, rings=23, up=tuple(nfw) + (0,), exp=3.2)
    pin(lw, b.front, 0.008, -0.08, 0.08, BLACK, metal, n=8)
    # a long dropper post and the saddle
    clamp = np.array(st) + sa * ((b.saddle_top - 0.025 - st[1]) / sa[1])     # straight up the seat tube's axis to the rails
    post = lambda t: v3(lerp(st, clamp, t))
    p.tube([post(-0.006), post(0.03)], 0.0235, BLACK, black, n=18, caps=("flat", "flat"))
    p.tube([post(0.0), post(0.42)], 0.0175, BLACK, black, n=18, caps=(None, "flat"))
    p.tube([post(0.42), post(0.435)], 0.0155, BLACK, BR["rubber"], n=16, caps=(None, "flat"))          # its wiper seal
    p.tube([post(0.42), post(1.0)], 0.014, DARK_STEEL, gold, n=16)
    p.box((clamp[0] - 0.0015, clamp[1] - 0.006, 0), (0.05, 0.018, 0.05), BLACK, black)
    saddle(p, b.saddle_x, b.saddle_top)
    # headset cover, a spacer, a short stem, a wide riser bar, grips, brake levers
    f.tube([v3(H(0.0)), v3(H(0.003)), v3(H(0.006))], [0.028, 0.025, 0.0195], BLACK, black, n=20)
    f.tube([v3(H(0.006)), v3(H(0.015))], 0.0185, DARK_STEEL, metal, n=16)
    f.tube([v3(H(0.015)), v3(H(0.055))], 0.021, BLACK, black, n=18, caps=("flat", "flat"))
    f.tube([v3(H(0.055)), v3(H(0.057))], 0.009, STEEL, metal, n=8, caps=(None, "flat"))
    bx, by = b.bar
    f.tube([v3(H(0.035) + 0.01 * nfw), v3((bx - 0.004, by - 0.001))], [(0.0165, 0.019), (0.0165, 0.022)], BLACK, black, n=16, exp=3.4,
           caps=("flat", "flat"))
    f.box((bx + 0.01, by + 0.004, 0), (0.012, 0.042, 0.05), BLACK, black, rot=rot_z(math.atan2(nfw[1], nfw[0])))       # the faceplate
    gx, gy = b.grip
    ends = {}
    for s in (-1, 1):
        G, R = grip_frame(s, b)
        A = lambda a: tuple(G + R @ np.array([0.0, 0.0, s * a]))
        # a 35 mm clamp section, tapering to 22.2 mm; the rise in one bend each side, then straight through the grip
        f.tube([(bx, by, 0), (bx, by, s * 0.04), (bx, by + 0.0015, s * 0.085), A(-0.13), A(-0.10), A(0.0), A(0.056)],
               [0.0175, 0.0175, 0.0150, 0.0118, 0.0111, 0.0111, 0.0111], BLACK, carbon, n=14, rings=26, up=(0.7, 0.7, 0))
        ends[s] = mtb_cockpit(f, b, s, paint)
    for y_, z_ in ((0.014, 0.017), (0.014, -0.017), (-0.014, 0.017), (-0.014, -0.017)):                     # the faceplate's bolts
        q0 = np.array([bx + 0.01, by + 0.004]) + nfw * 0.006 + u * y_
        f.tube([v3(q0, z_), v3(q0 + nfw * 0.003, z_)], 0.0035, DARK_STEEL, metal, n=6, up=(0, 0, 1), caps=(None, "flat"))
    # brakes, drivetrain
    cal = axle - 0.014 * nfw + 0.075 * u - 0.036 * nfw
    banjo_f = caliper(lw, cal, math.atan2(u[1], u[0]), -0.052)
    banjo_r = caliper(sw, (rear[0] + 0.076, rear[1] + 0.041), math.radians(118), -0.052)                # on the chainstay
    # ---- hoses and cables. Each run belongs to one moving part, and they meet where it hardly shows: the front brake's
    # hose comes down from the right lever to run straight down behind the left stanchion, where the run on the lowers
    # slides up over it; the rear brake's, the shifter's and the dropper's go into ports in the frame behind the head
    # tube, close to the steering axis, and come out again by the main pivot to run back along the chainstays.
    back = lambda t: v3(along(t, -0.031), -0.05)             # down the back of the left leg
    hose = lambda s, k: [tuple(q) for q in ends[s][k]]       # where each leaves the bar, and a little on the way it goes
    cable(f, [*hose(1, 0), (gx + 0.10, gy - 0.035, 0.12), (gx + 0.14, gy - 0.08, 0.05), v3(along(crown_t + 0.035, 0.02), -0.035),
              back(crown_t - 0.02), back(crown_t - 0.09), back(low_top - 0.05)], 0.0026, rings=40)
    cable(lw, [back(low_top + 0.012), back(low_top - 0.05), back(0.2), tuple(np.array(banjo_f) + (0.004, 0.02, 0)), banjo_f], 0.0026, rings=26)
    lw.box(back(low_top - 0.03), (0.012, 0.008, 0.012), BLACK, black, rot=rot_z(math.atan2(u[1], u[0])))      # the hose's clip on the arch
    ports = {"rear": (0.287, 0.848, -0.0355), "drop": (0.262, 0.826, -0.0345), "gear": (0.287, 0.848, 0.0355)}
    cable(f, [*hose(-1, 0), (gx + 0.10, gy - 0.04, -0.125), (gx + 0.15, gy - 0.085, -0.095), (0.42, 0.9, -0.075), (0.34, 0.862, -0.05),
              ports["rear"]], 0.0026, rings=36)
    cable(f, [*hose(-1, 1), (gx + 0.075, gy - 0.07, -0.135), (gx + 0.115, gy - 0.1, -0.11), (0.385, 0.87, -0.075), (0.31, 0.838, -0.05),
              ports["drop"]], 0.002, rings=36)
    cable(f, [*hose(1, 1), (gx + 0.08, gy - 0.065, 0.135), (gx + 0.14, gy - 0.095, 0.10), (0.415, 0.895, 0.075), (0.34, 0.862, 0.05),
              ports["gear"]], 0.002, rings=36)
    for q in ports.values():                                   # the ports' grommets
        p.tube([(q[0] + 0.012, q[1] + 0.005, q[2] * 1.12), (q[0] - 0.004, q[1] - 0.002, q[2] * 0.9)], 0.0048, BLACK, BR["rubber"], n=8, up=(0, 1, 0),
               caps=("flat", "flat"))
    stay = lambda q, z, lift=0.016: tuple(np.array(swp(q, z)) + (0, lift, 0))
    cable(sw, [(pivot[0] + 0.004, pivot[1] - 0.004, -0.043), stay((-0.2385, 0.340), -0.05), stay((-0.35, 0.333), -0.058), stay((-0.45, 0.328), -0.062),
               tuple(np.array(banjo_r) + (0.03, 0.012, 0)), banjo_r], 0.0026, rings=30)
    kq = rear + np.array([0.022, -0.046])                      # the derailleur's knuckle
    cable(sw, [(pivot[0] + 0.004, pivot[1] - 0.004, 0.043), stay((-0.2385, 0.340), 0.05), stay((-0.35, 0.333), 0.058), stay((-0.45, 0.328), 0.066),
               stay((A0[0] + 0.07, A0[1] - 0.004), 0.076, 0.014), (rear[0] - 0.038, rear[1] + 0.012, 0.094), (rear[0] - 0.05, rear[1] - 0.03, 0.094),
               (rear[0] - 0.02, rear[1] - 0.058, 0.09), (kq[0], kq[1], b.axle_z + 0.008)], 0.002, rings=44)
    # the chainstay's ribbed guard, under the chain
    sw.tube([swp((-0.215, 0.341), 0.051), swp((-0.30, 0.336), 0.057), swp((-0.40, 0.330), 0.064), swp((-0.47, 0.327), 0.069)],
            [(0.0205, 0.0115), (0.021, 0.0115), (0.020, 0.0115), (0.0185, 0.011)], BLACK, BR["rib"], n=14, rings=14, exp=2.8)
    # a bottle in its cage on the down tube
    d0b, d1b = np.array(dt[6]), np.array(dt[3])
    db = norm(d1b - d0b)
    bottle(p, d0b, db, (-db[1], db[0]), 0.028, 0.078, colour=BOTTLE_MTB)
    cassette(sw, b)
    derailleur(sw, b)
    chain(sw, b)
    return p, f, lw, sw, ss, rk, sh, dm


def wheel(bike):
    """One wheel about its axle (Z), used at both ends: tyre, rim, hub,
    spokes and their nipples, the valve, and a brake rotor on the left."""
    mtb = bike.mtb
    p = Part("mtb_wheel" if mtb else "bike_wheel", "bike")
    n = 96
    R = bike.wheel_r
    if mtb:
        rs, rc, half = 0.029, R - 0.006 - 0.029, 125
    else:
        rs, rc, half = 0.0138, R - 0.0138, 128
    ph = np.radians(np.linspace(-half, half, 15 if mtb else 13))
    tyre = np.stack([rc + rs * np.cos(ph), rs * np.sin(ph) * (1.0 if mtb else 0.95)], axis=1)
    p.revolve(tyre, TYRE, BR["mtyre" if mtb else "tyre_road"], n=n, urep=n / 4 if mtb else n / 2, vrep=1.0)
    bead_r, bead_z = tyre[0, 0], abs(tyre[0, 1])
    if mtb:
        rim = [(bead_r + 0.004, bead_z + 0.002), (bead_r - 0.002, bead_z + 0.0032), (bead_r - 0.011, bead_z + 0.0005), (bead_r - 0.018, bead_z - 0.007),
               (bead_r - 0.022, 0.006)]
    else:
        rim = [(bead_r + 0.003, bead_z + 0.0015), (bead_r - 0.004, bead_z + 0.0022), (bead_r - 0.018, bead_z + 0.0003), (bead_r - 0.033, bead_z - 0.005),
               (bead_r - 0.042, 0.0035)]
    prof = [(r, -z) for r, z in rim] + [(r, z) for r, z in rim[::-1]]
    rim_in = rim[-1][0]
    last = len(prof) - 2

    def decal(i, a, cen):                                    # three pale blocks on each side, so the spin shows
        side = i in ((2, last - 2) if mtb else (2, last - 2))
        on = any(abs((a - m + 0.5) % 1.0 - 0.5) < 0.055 for m in (0.25, 0.5833, 0.9167))
        return WHITE if side and on else RIM
    p.revolve(prof, decal, BR["black" if mtb else "carbon"], n=n)
    # hub: a barrel between two flanges, end caps
    fz, fr, hw = (0.036, 0.026, 0.052) if mtb else (0.032, 0.021, 0.05)
    hub = [(0.0, -hw), (0.010, -hw), (0.0105, -fz - 0.006), (0.015, -fz - 0.0045), (fr, -fz - 0.002), (fr, -fz + 0.002), (0.016, -fz + 0.005),
           (0.0135, -fz + 0.012), (0.0125, 0), (0.0135, fz - 0.012), (0.016, fz - 0.005), (fr, fz - 0.002), (fr, fz + 0.002), (0.015, fz + 0.0045),
           (0.0105, fz + 0.006), (0.010, hw), (0.0, hw)]
    p.revolve(hub, HUB, BR["black"], n=20)
    # spokes, crossed: each leaves its flange a way round from where it meets the rim, where its nipple is
    spokes = 28 if mtb else 24
    w = 0.0011 if not mtb else 0.0012
    for k in range(spokes):
        a = 2 * math.pi * (k + 0.5) / spokes
        side = 1 if k % 2 else -1
        lead = (1 if (k // 2) % 2 else -1) * 1.15
        h = np.array([fr * 0.9 * math.cos(a + lead), fr * 0.9 * math.sin(a + lead), side * fz])
        r = np.array([(rim_in + 0.002) * math.cos(a), (rim_in + 0.002) * math.sin(a), side * 0.003])
        d = norm(r - h)
        e1 = norm(np.cross(d, (0, 0, 1)))
        p.tube([h, r], w, STEEL, BR["metal"], n=4, up=tuple(e1))
        p.tube([r - d * 0.014, r - d * 0.001], 0.0021, NIPPLE, BR["metal"], n=5, up=tuple(e1))
        p.tube([h - (0, 0, side * 0.0005), h + (0, 0, side * 0.0022)], 0.0021, STEEL, BR["metal"], n=5, up=(0, 1, 0), caps=(None, "flat"))   # its head
    card(p, (0, 0, -(fz + 0.011)), bike.rotor_r, STEEL, BR["mrotor" if mtb else "rotor"], double=True)
    p.revolve([(0.012, -(fz + 0.0155)), (0.019, -(fz + 0.0155)), (0.021, -(fz + 0.013)), (0.021, -(fz + 0.009))], HUB, BR["black"], n=16)   # its lock ring
    p.tube([(rim_in + 0.004, 0, 0), (rim_in - 0.006, 0, 0)], 0.0045, STEEL, BR["metal"], n=6, up=(0, 0, 1))                # the valve's nut,
    p.tube([(rim_in - 0.006, 0, 0), (rim_in - 0.026, 0, 0)], 0.003, STEEL, BR["metal"], n=6, up=(0, 0, 1))                 # stem
    p.tube([(rim_in - 0.026, 0, 0), (rim_in - 0.036, 0, 0)], 0.0038, BLACK, BR["rubber"], n=6, up=(0, 0, 1), caps=(None, "flat"))   # and cap
    if mtb:
        # The tread of a trail tyre: down the middle, pairs of ramped blocks, close together then wider apart, turn
        # about; a row of big blocks along each shoulder, long then short, set between the middle's rows.
        m = 52
        knob = BR["knob"]

        def block(a, phi, size, lift=0.0025, yaw=0.0, taper=(0.8, 0.84)):
            ca, sa = math.cos(a), math.sin(a)
            radial, tangent, zed = np.array([ca, sa, 0]), np.array([-sa, ca, 0]), np.array([0, 0, 1.0])
            out = math.cos(phi) * radial + math.sin(phi) * zed
            across = -math.sin(phi) * radial + math.cos(phi) * zed
            cy, sy = math.cos(yaw), math.sin(yaw)
            rot = np.stack([cy * tangent + sy * across, out, -sy * tangent + cy * across], axis=1)
            cen = (rc * radial) + out * (rs + lift)
            p.box(cen, size, TYRE, knob, rot=rot, taper=taper, skip=("-y",))
        for k in range(m):
            a = 2 * math.pi * k / m
            for s in (-1, 1):
                if k % 2 == 0:
                    block(a, s * 0.20, (0.021, 0.0065, 0.0105), yaw=s * 0.12)
                else:
                    block(a, s * 0.43, (0.017, 0.0065, 0.012), yaw=-s * 0.2)
                if k % 2 == 0:
                    block(a + math.pi / m, s * 1.0, (0.024, 0.0075, 0.0125), lift=0.0026, taper=(0.82, 0.7))
                else:
                    block(a + math.pi / m, s * 0.97, (0.017, 0.0075, 0.014), lift=0.0026, taper=(0.82, 0.7))
    return p


def crank(mtb=False):
    """Cranks and the chainring at the bottom bracket; the right arm (+Z)
    points down, the left up. The mountain bike's has a small single ring."""
    p = Part("mtb_crank" if mtb else "bike_crank", "bike")
    teeth = 32 if mtb else 46
    rp = 0.00635 / math.sin(math.pi / teeth)
    gear(p, (0, 0, 0.046), teeth, RING, BR["black"], thick=0.0034, r_in=rp - 0.0125, pts=6, deep=0.0038, tall=0.0036)
    card(p, (0, 0, 0.046), rp - 0.0115, RING, BR["mspider" if mtb else "spider"], gap=0.0)
    p.tube([(0, 0, -0.078), (0, 0, 0.078)], 0.013, BLACK, BR["metal"], n=14, up=(0, 1, 0))
    p.revolve([(0.0, 0.0595), (0.008, 0.0595), (0.009, 0.058), (0.02, 0.058), (0.03, 0.05), (0.03, 0.044)], BLACK, BR["black"], n=18)
    arm = BR["carbon"]
    for s in (1, -1):                       # right arm down, left arm up
        z0, z1 = s * 0.068, s * 0.084
        p.tube([(0, s * 0.02, z0), (0, 0, z0 + s * 0.003), (0, -s * 0.085, (z0 + z1) / 2 + s * 0.003), (0, -s * 0.17, z1), (0, -s * 0.184, z1)],
               [(0.017, 0.010), (0.021, 0.011), (0.016, 0.0085), (0.0145, 0.008), (0.012, 0.0075)], BLACK, arm, n=16, rings=18, exp=2.8,
               caps=("round", "round"))
        p.tube([(0, -s * 0.17, z1), (0, -s * 0.17, s * 0.1)], 0.0075, STEEL, BR["metal"], n=10, up=(0, 1, 0), caps=(None, "flat"))
        p.tube([(0, -s * 0.17, z1 - s * 0.0085), (0, -s * 0.17, z1 - s * 0.0105)], 0.006, DARK_STEEL, BR["metal"], n=6, up=(0, 1, 0), caps=("flat", "flat"))
    p.tube([(0, 0, -0.0795), (0, 0, -0.0825)], 0.0105, DARK_STEEL, BR["metal"], n=12, up=(0, 1, 0), caps=(None, "flat"))      # the left arm's bolt
    return p


def pedal(mtb):
    p = Part("mtb_pedal" if mtb else "bike_pedal", "bike")
    if mtb:
        # a flat pedal: a thin dished platform, open between its bars, round the axle's housing; pins proud of both faces
        col, reg = MTB_PEDAL, BR["metal"]
        for x in (-0.046, 0.046):                              # the front and back bars, chamfered
            p.box((x, 0, 0), (0.014, 0.0145, 0.098), col, reg, taper=(0.55, 0.94))
            p.box((x, 0, 0), (0.014, 0.0145, 0.098), col, reg, taper=(0.55, 0.94), rot=rot_x(math.pi))
        for z in (-0.046, 0.046):                              # the two ends
            p.box((0, 0, z), (0.104, 0.0125, 0.009), col, reg, taper=(0.94, 0.6))
            p.box((0, 0, z), (0.104, 0.0125, 0.009), col, reg, taper=(0.94, 0.6), rot=rot_x(math.pi))
        for s in (-1, 1):                                      # the bars slanting from the axle out to the corners
            for z in (-0.016, 0.016):
                p.box((s * 0.024, 0, z), (0.036, 0.009, 0.007), col, reg)
        p.tube([(0, 0, -0.052), (0, 0, -0.03), (0, 0, 0.03), (0, 0, 0.05)], [(0.0105, 0.0085), (0.0115, 0.0088), (0.0105, 0.0085), (0.0095, 0.008)],
               col, reg, n=12, up=(0, 1, 0), caps=("flat", "flat"))
        p.tube([(0, 0, -0.052), (0, 0, -0.058)], 0.0075, DARK_STEEL, reg, n=8, up=(0, 1, 0), caps=(None, "flat"))          # the axle, at the crank
        pins = [(x, z) for x in (-0.046, 0.046) for z in (-0.038, -0.013, 0.013, 0.038)] + [(x, z) for x in (-0.02, 0.02) for z in (-0.046, 0.046)]
        for x, z in pins:
            for s in (-1, 1):
                p.tube([(x, s * 0.006, z), (x, s * 0.0100, z), (x, s * 0.0118, z)], [0.0024, 0.0019, 0.0016], DARK_STEEL, reg, n=5, up=(0, 0, 1),
                       caps=(None, "flat"))
    else:
        # a clipless road pedal: a wedge of a body round the axle, a steel plate on top
        p.tube([(-0.036, -0.001, 0), (-0.02, 0.0, 0), (0.02, 0.0, 0), (0.046, -0.002, 0)],
               [(0.004, 0.02), (0.0075, 0.031), (0.0075, 0.033), (0.003, 0.022)], BLACK, BR["carbon"], n=16, rings=12, exp=3.0,
               caps=("round", "round"))
        p.box((0.008, 0.0071, 0), (0.04, 0.0012, 0.05), STEEL, BR["metal"])
        p.tube([(0, 0, -0.036), (0, 0, 0.036)], 0.0068, DARK_STEEL, BR["metal"], n=10, up=(0, 1, 0), caps=("flat", "flat"))
    return p


def two_bone(a, c, l1, l2, hint):
    """The middle joint of a limb from a to c with bones l1 and l2, bent
    towards hint."""
    a, c = np.array(a, float), np.array(c, float)
    d = c - a
    dist = min(np.linalg.norm(d), (l1 + l2) * 0.999)
    ax = norm(d)
    h = np.array(hint, float)
    h = norm(h - np.dot(h, ax) * ax)
    x = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    return a + ax * x + h * math.sqrt(max(l1 * l1 - x * x, 0.0))


def torso_section(th):
    """Round the trunk: th = 0 is the spine, pi the belly. A broad, flatter
    back and a rounder front."""
    c, s = np.cos(th), np.sin(th)
    cx = np.where(c > 0, np.sign(c) * np.abs(c) ** 0.9 * 0.92, c)
    return cx, np.sign(s) * np.abs(s) ** 0.8


def mtb_helmet(p, hc, Rh):
    """A trail helmet on the head at hc, tipped by Rh. Not a dome: a long,
    low wedge, highest behind the crown and falling forward into a short
    peak that carries its line on; a dark lower band that steps down over
    the temples and drops deep behind the ears to a broad squared tail; and
    a few big vents cut down to the foam liner: under the peak, along the
    top, along each side, and across the back. The shell is one smooth
    moulded skin: its stations and its section are the traced ones, drawn
    through with a spline and shaded smooth, so the outline is round where
    it was faceted."""
    shell, pad, eps = RR["mshell"], RR["pad"], RR["eps"]
    # stations from the brow to the tail: x, the crown's height, half the width, the height of the widest line, the rim
    ctl = np.array(MTB_HELMET)
    nc = 2 * len(ctl) - 1                                      # the traced stations (the vents are cut by their numbers)
    F = 3
    ns = (nc - 1) * F + 1
    st, sp = catmull(ctl, ns)                                  # one curve through the stations themselves: no flats between them
    at = np.round(sp * 2, 6)                                   # each station's place among the traced ones
    # across the shell from the middle of the crown out to the widest line: a flat top, two chamfers, a steep side
    sec0 = np.array([[0, 1.0], [0.34, 0.985], [0.62, 0.90], [0.86, 0.66], [0.97, 0.36], [1.0, 0.0]])
    sec, _ = catmull(sec0, 41)
    sec[:, 0] = np.clip(sec[:, 0], 0, 1)
    arc = np.hstack([0, np.cumsum(np.linalg.norm(np.diff(sec * (0.1, 0.085), axis=0), axis=1))])
    arc /= arc[-1]
    # columns from the middle outwards: (how far across, which vent's floor it is or None)
    half = [(0.0, None), (0.045, None), (0.09, None), (0.09, 0), (0.18, 0), (0.27, 0), (0.27, None), (0.35, None), (0.43, None), (0.50, None),
            (0.57, None), (0.64, None), (0.70, None), (0.70, 1), (0.785, 1), (0.87, 1), (0.87, None), (0.91, None), (0.95, None), (0.98, None),
            (1.0, None), ("rim", None), ("lip", None)]
    cut = [((3, 6), (9, 15), (18, 20)), ((9, 14),)]            # the stations each vent is cut at, first to last
    PORT = (21, 23)
    is_cut = lambda ch, a: any(lo <= a <= hi for lo, hi in cut[ch])
    deep = (0.013, 0.012)
    nh = len(half)
    R = np.zeros((ns, nh, 3))
    for i, (x, top, w, belt, rim) in enumerate(st):
        fan = 0.86 + 0.2 * i / (ns - 1)                        # the vents spread as they sweep back
        for j, (q, ch) in enumerate(half[:-2]):
            qq = min(q * fan, 1.0) if q < 1 else 1.0
            zn, yn = np.interp(qq, arc, sec[:, 0]), np.interp(qq, arc, sec[:, 1])
            pt = np.array([x, belt + (top - belt) * yn, w * zn])
            if ch is not None and is_cut(ch, at[i]):
                pt = pt - norm(np.array([0.0, pt[1] - 0.01, pt[2]])) * deep[ch]
            elif PORT[0] <= at[i] <= PORT[1] and j <= 5:       # the exhaust port across the tail, let in to the foam
                pt = pt + np.array([0.008, 0.0, 0.0])
            R[i, j] = pt
        tuck = float(np.interp(x, [-0.117, -0.075, -0.04, -0.03], [0.010, 0.008, 0.006, 0.0]))        # the tail tucks in under itself
        R[i, -2] = (x + tuck, rim, w * 0.955)
        R[i, -1] = (x + tuck, rim + 0.002, w * 0.84)           # and a lip under the rim
    G = np.concatenate([R[:, :0:-1] * np.array([1, 1, -1]), R], axis=1)      # (stations, right across the shell, 3)
    meta = half[:0:-1] + half
    place = lambda P: np.asarray(P) @ Rh.T + hc

    def colour(i, j):
        (qa, ca), (qb, cb) = meta[j], meta[j + 1]
        a = (at[i] + at[i + 1]) / 2
        if "lip" in (qa, qb):
            return BLACK
        if "rim" in (qa, qb):
            return SHELL_BAND                                  # the lower band
        if ca is not None and ca == cb and (is_cut(ca, at[i]) or is_cut(ca, at[i + 1])):
            return SHELL_EPS                                         # a vent's floor: the foam
        if PORT[0] - 0.4 <= a < PORT[1] + 0.4 and isinstance(qa, float) and isinstance(qb, float) and max(qa, qb) <= 0.27 and \
                (qa, qb) != (0.27, 0.27):
            return SHELL_EPS                                         # the exhaust port across the tail
        return SHELL
    p.grid(place(G), lambda i, j, c: SHELL if colour(i, j) == SHELL else None, shell, flip=False)
    p.grid(place(G), lambda i, j, c: SHELL_EPS if colour(i, j) == SHELL_EPS else None, eps, flip=False)
    p.grid(place(G), lambda i, j, c: None if colour(i, j) in (SHELL, SHELL_EPS) else colour(i, j), pad, flip=False)
    # under the port a strip of reflective tape, the one pale thing on the back of him (no maker's name on it)
    r0, r1 = int(round((PORT[1] + 0.67) * F)), int(round((PORT[1] + 1.67) * F))
    cs = [c for c in range(len(meta)) if isinstance(meta[c][0], float) and meta[c][0] <= 0.27 and meta[c][1] is None]
    tape = G[r0:r1 + 1][:, cs]
    tape = tape + norm(tape - np.array([-0.03, 0.03, 0.0])) * 0.0011
    p.grid(place(tape), HELMET_TAPE, pad, flip=False)
    for row, nx in ((0, 1.0), (ns - 1, -1.0)):                 # the brow's face and the tail's
        ring = G[row, 2:-2]
        p.fan(place(ring.mean(0)), place(ring), np.array([nx, 0, 0]) @ Rh.T, SHELL, shell)
        band = np.array([G[row, 1], G[row, 2], G[row, -3], G[row, -2]])
        p.quad(place(band), SHELL_BAND, pad, outward=np.array([nx, 0, 0]) @ Rh.T)
    # the retention cradle under the tail: a band lying on the back of the head (anatomy.head_grid: the skull is 84 mm
    # behind the head's middle there) and its dial, a low disc against it, inside the tail's outline: nothing hangs off
    p.tube(place([(-0.056, -0.030, -0.069), (-0.079, -0.045, -0.043), (-0.0885, -0.050, 0), (-0.079, -0.045, 0.043), (-0.056, -0.030, 0.069)]),
           [(0.0022, 0.007)] * 5, BLACK, pad, n=6, rings=13, up=tuple(np.array([0, 1.0, 0]) @ Rh.T))
    p.tube(place([(-0.088, -0.050, 0), (-0.0935, -0.051, 0)]), 0.0095, BLACK, pad, n=12, caps=(None, "flat"))
    # the peak: a short plate rising out of the shell's front and carrying the crown's line on down over the brow. Its
    # back edge is bedded into the shell all the way round, from temple to temple, and bolted to it at each temple; it
    # has a slot each side and a real thickness

    def surface(x, z):                                         # the shell's height at (x, z)
        top, w, belt = (np.interp(x, st[::-1, 0], st[::-1, k]) for k in (1, 2, 3))
        zn = min(abs(z) / w, 1.0)
        return belt + (top - belt) * np.interp(zn, sec[:, 0], sec[:, 1])
    outer = [(0.036, 0.098), (0.088, 0.101), (0.130, 0.095), (0.155, 0.071), (0.166, 0.036), (0.169, 0.0)]
    inner = [(0.036, 0.094), (0.060, 0.090), (0.080, 0.078), (0.090, 0.054), (0.094, 0.027), (0.095, 0.0)]
    both = lambda h: np.array([(x, -z) for x, z in h] + [(x, z) for x, z in h[-2::-1]])
    K = 4                                                      # each traced span of its outline, drawn through in K
    o, _ = catmull(both(outer), (len(outer) * 2 - 2) * K + 1)
    n_, _ = catmull(both(inner), (len(inner) * 2 - 2) * K + 1)
    cols = len(o)
    hug0 = np.interp(np.arange(cols) / K, np.arange(len(outer) * 2 - 1), [1.0, 0.55] + [0.0] * (len(outer) * 2 - 5) + [0.55, 1.0])
    rows = []
    for t in (0.0, 0.25, 0.45, 0.74, 0.9, 1.0):
        xz = n_ + (o - n_) * t
        y = 0.125 - 0.25 * (xz[:, 0] - 0.085) - 0.055 * (xz[:, 1] / 0.108) ** 2
        # its back edge sits on the shell, its underside sunk into it; from there it eases out onto its own line
        bed = np.array([surface(x, z) for x, z in n_]) + 0.003 - (0.125 - 0.25 * (n_[:, 0] - 0.085) - 0.055 * (n_[:, 1] / 0.108) ** 2)
        hug = np.maximum((1 - t) ** 2, hug0)                   # the ends lie along the shell's sides
        rows.append(np.stack([xz[:, 0], y + bed * hug, xz[:, 1]], axis=1))
    for s_ in (-1, 1):                                         # the bolt through each end into the shell's side
        e = rows[0][0 if s_ < 0 else -1]
        p.tube(place([(e[0] + 0.014, e[1] + 0.002, s_ * 0.090), (e[0] + 0.014, e[1] + 0.002, s_ * 0.0995)]), 0.006, BLACK, pad, n=12,
               up=(0, 1, 0), caps=("flat", "flat"))
    top = np.array(rows)
    # thick where it leaves the shell, thinning to a rounded front edge
    under = top - np.array([0, 1.0, 0]) * np.array([0.009, 0.0085, 0.0078, 0.0062, 0.0050, 0.0040])[:, None, None]
    nose = (top[-1] + under[-1]) / 2 + norm((top[-1] - top[-2]) * (1, 0, 1)) * 0.0022
    slots = tuple(range(2 * K, 3 * K)) + tuple(range(cols - 1 - 3 * K, cols - 1 - 2 * K))
    slot = lambda i, j, c: None if i == 2 and j in slots else SHELL
    p.grid(place(top), slot, shell, flip=True)
    p.grid(place(under), slot, shell, flip=False)
    p.grid(place([top[-1], nose, under[-1]]), SHELL, shell)                           # its outer edge
    p.grid(place([top[0], under[0]]), SHELL, shell, flat=True)                        # the edge facing the shell
    for col in (0, cols - 1):                                                          # and its two ends
        p.grid(place([top[:, col], under[:, col]]), SHELL, shell, flat=True)
    for j0 in (slots[0], slots[K]):                                                    # the slots' walls
        loop = np.array([top[2, j0 + k] for k in range(K + 1)] + [top[3, j0 + k] for k in range(K, -1, -1)])
        below = np.array([under[2, j0 + k] for k in range(K + 1)] + [under[3, j0 + k] for k in range(K, -1, -1)])
        p.grid(place([loop, below]), SHELL, shell, wrap=True, flat=True)


MTB_HELMET = [[0.130, 0.070, 0.046, 0.056, 0.046], [0.120, 0.092, 0.066, 0.058, 0.046], [0.095, 0.110, 0.084, 0.058, 0.046],
              [0.060, 0.121, 0.094, 0.055, 0.044], [0.045, 0.124, 0.096, 0.052, 0.032], [0.000, 0.131, 0.100, 0.044, 0.030],
              [-0.030, 0.132, 0.101, 0.036, 0.028]]


def _helmet_tail():
    """The back of the shell: a rounded-square bowl an even two centimetres off the back of the skull. In plan and in
    profile it holds its width and height well back, then turns in through a tight round corner to close."""
    end, yc = 0.1226, -0.012                                   # how far back it reaches, and the height it closes at
    rows = []
    for x, rim in ((0.045, -0.018), (0.070, -0.031), (0.090, -0.035), (0.104, -0.036), (0.113, -0.036), (0.1185, -0.035), (0.1215, -0.034),
                   (0.1224, -0.033)):
        f = (1 - ((x - 0.03) / (end - 0.03)) ** 2.6) ** (1 / 2.6)
        fw = (1 - (x / end) ** 3.0) ** (1 / 3.0)
        rows.append([-x, yc + (0.132 - yc) * f, 0.101 * fw / (1 - (0.03 / end) ** 3.0) ** (1 / 3.0), yc - 0.012 + 0.052 * f ** 3, rim])
    return rows


MTB_HELMET += _helmet_tail()


def facing(p, P, colour, region, toward, **kw):
    """Part.grid, with the grid's faces turned towards `toward`."""
    P = np.asarray(P, float)
    a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]
    fn = np.cross(c - a, d - b).reshape(-1, 3).sum(0)
    p.grid(P, colour, region, flip=bool(np.dot(fn, toward) < 0), **kw)


NAPE_ROW, NAPE_DEG = 44, 136          # the hair's edge at the nape: the ring it runs along, and how far round from the front


def mtb_head(p, hc, Rh):
    """The mountain biker's head and neck (anatomy.py) on part p, the head's
    middle at hc and its frame turned by Rh. Returns the grid of points in
    the head's own frame, for what is fitted to it."""
    HP, uv, zm, th = anatomy.head_grid(n=112)
    G = HP @ Rh.T + hc
    n = HP.shape[1]
    cen = (HP[:-1] + HP[1:] + np.roll(HP[:-1], -1, 1) + np.roll(HP[1:], -1, 1)) / 4
    r0, r1, r2, r3 = anatomy.LIP_ROWS

    def kind(i, j):
        x, y, z = cen[i, j]
        # the hair: under the helmet, and behind the ears down to the nape (its edge runs along a ring and down a
        # column, so it is a line and not a staircase; atlas.p_face fades the clipped hair out below it)
        # Across the nape it comes down a finger's width below the helmet's cradle.
        seam = abs(th[j] - th[(j + 1) % n]) > 1                # (the column that joins round the back)
        a = math.pi if seam else abs(th[j] + th[(j + 1) % n]) / 2
        if y > 0.046 or (a > math.radians(118) and i < (NAPE_ROW if a > math.radians(NAPE_DEG) else 25)):
            return "hair"
        if r0 <= i < r3 and max(abs(zm[j]), abs(zm[(j + 1) % n])) < anatomy.MOUTH_HALF:
            return "mouth" if i == r1 else "lip"
        return "skin"
    # (the lips are painted, atlas.p_face, so their edge is soft: the rings there run along it)
    p.grid(G, lambda i, j, c: SKIN if kind(i, j) != "hair" else None, RR["face"], wrap=True, uv=uv)
    p.grid(G, lambda i, j, c: HAIR if kind(i, j) == "hair" else None, RR["hair"], wrap=True, urep=5.0, vrep=4.0)
    for s in (-1, 1):
        x0, y0 = -0.003, 0.001
        at = np.array([x0, y0, s * (anatomy.head_width(HP, x0 - 0.004, y0) - 0.0035)])
        front, back = anatomy.ear(s)
        out = np.array([0.3, 0, s]) @ Rh.T
        facing(p, (front + at) @ Rh.T + hc, EAR, RR["skin"], out, wrap=True, urep=0.6, vrep=0.3)
        facing(p, (back + at) @ Rh.T + hc, EAR, RR["skin"], -out, wrap=True, urep=0.6, vrep=0.3)
    return HP


def mtb_glasses(p, hc, Rh, HP):
    """Riding glasses fitted to the head (anatomy.py) at hc, turned by Rh: one wrapped lens, hung from a thin frame
    along the brow, standing a finger off the eyes and the cheeks, tipped in a little at the bottom, cut away over
    the nose where two small pads carry it, and drawn in to a narrow end at each temple; slim arms back over the
    ears. The lens has a front, a back and an edge; what shows through it is painted (atlas.p_mlens)."""
    place = lambda P: np.asarray(P, float) @ Rh.T + hc
    fwd = np.array([1.0, 0, 0]) @ Rh.T
    A, n = math.radians(68), 49
    k = np.linspace(-1, 1, n)
    a = A * np.sign(k) * np.abs(k) ** 1.2                     # more columns over the nose, where its edge turns
    w = np.abs(a) / A
    y_top = 0.0315 - 0.0045 * w ** 2
    y_bot = -0.0175 + 0.0185 * np.exp(-(a / 0.15) ** 2) + 0.0235 * w ** 3
    Y0, Y1 = 0.0315, -0.0175

    def lens(t, out=0.0):
        y = y_top + (y_bot - y_top) * t
        o = out - 0.16 * (0.022 - y) - 5.0 * (y - 0.008) ** 2      # tipped in below, and bowed a little down its height
        return np.stack([0.020 + (0.083 + o) * np.cos(a), y, (0.0745 + o) * np.sin(a)], axis=1)
    L = RR["mlens"]
    glass = Region(L.u0, L.v0, L.u1, L.v0 + 0.80 * (L.v1 - L.v0), None, L.atlas)
    frame = Region(L.u0, L.v0 + 0.86 * (L.v1 - L.v0), L.u1, L.v0 + 0.98 * (L.v1 - L.v0), None, L.atlas)
    ts = (0.0, 0.10, 0.28, 0.5, 0.72, 0.90, 1.0)
    front, back = np.array([lens(t) for t in ts]), np.array([lens(t, -0.0016) for t in ts])
    uv = np.stack([np.broadcast_to(((a + A) / (2 * A))[None, :], front.shape[:2]), (Y0 - front[..., 1]) / (Y0 - Y1)], axis=-1)
    facing(p, place(front), MLENS, glass, fwd, uv=uv)
    facing(p, place(back), MLENS, glass, -fwd, uv=uv)
    facing(p, place([front[-1], back[-1]]), BLACK, frame, np.array([0, -1.0, 0]) @ Rh.T)       # its ground lower edge
    for c in (0, n - 1):
        p.grid(place([front[:, c], back[:, c]]), BLACK, frame, flat=True)
    # the frame: a bar along the brow, deepest over the nose
    bar = lens(-0.05, 0.0006)[::2]
    deep = 0.0030 + 0.0012 * np.exp(-(a[::2] / 0.22) ** 2)
    p.tube(place(bar), [(0.0021, d) for d in deep], BLACK, frame, n=6, up=tuple(np.array([0, 1.0, 0]) @ Rh.T), caps=("round", "round"))
    for s in (-1, 1):
        c = 0 if s < 0 else n - 1
        on = lambda x, y, lift: (x, y, s * (anatomy.head_width(HP, x, y) + lift))
        hinge = lens(0.22, 0.0004)[c]
        p.tube(place([hinge, on(0.022, 0.024, 0.0040), on(-0.006, 0.023, 0.0030), on(-0.030, 0.016, 0.0024),
                      on(-0.042, 0.004, 0.0022)]),
               [(0.0046, 0.0016), (0.0040, 0.0015), (0.0034, 0.0014), (0.0030, 0.0014), (0.0026, 0.0013)], BLACK, frame,
               n=6, rings=12, up=tuple(np.array([0, 0, 1.0]) @ Rh.T), caps=("round", "round"))
        # the pad that sits on the side of the nose, and its little arm to the lens
        p.blob(place((0.0952, -0.0050, s * 0.0090)), (0.0030, 0.0056, 0.0020), BLACK, frame, nu=8, nv=5, rot=Rh @ rot_y(-s * 0.35))


def mtb_arm(q, s, S, E, W, G):
    """The mountain biker's arm on part q (s: +1 the right): shoulder S, elbow
    E, wrist W, the grip's middle G. A bare arm with an elbow (the two bones'
    line rounded there, so the skin creases inside the bend and stretches
    over the point of the elbow outside it), the forearm's muscle below it
    tapering to a wrist that is flat the way the hand lies; a loose sleeve
    over the upper arm; a gloved hand with jointed fingers round the grip."""
    A = anatomy
    skin = RR["skin"]
    path, t, tj = A.bent_path(S, E, W, 0.046)
    L = t[-1]
    hinge = norm(np.cross(E - S, W - E))                       # the elbow's axis
    tw_dir = norm(W - E)
    b0 = norm(hinge - np.dot(hinge, tw_dir) * tw_dir)
    a0 = np.cross(b0, tw_dir)
    zt = np.array([0, 0, 1.0]) - tw_dir[2] * tw_dir            # the bar's line, square to the forearm
    tw = math.atan2(-np.dot(zt, a0), np.dot(zt, b0))
    tw = (tw + PI / 2) % PI - PI / 2                           # the wrist lies flat along it, the shorter way round
    k = np.clip((t - tj - 0.02) / (L - tj - 0.04), 0, 1)
    twist = tw * k * k * (3 - 2 * k)
    # (metres from the shoulder, half depth in the plane the arm bends in, half breadth along the elbow's axis)
    st = np.array([(0.0, 0.056, 0.056), (0.10, 0.0505, 0.049), (0.20, 0.0445, 0.041), (tj - 0.03, 0.0405, 0.0405), (tj, 0.0385, 0.0425),
                   (tj + 0.055, 0.0405, 0.0465), (tj + 0.115, 0.0365, 0.0415), (tj + 0.18, 0.0275, 0.0335), (L - 0.03, 0.0225, 0.0295),
                   (L, 0.0215, 0.0290)])
    r = A.pchip(st[:, 0], st[:, 1:], t)
    n = 28
    P, t, th, av, bv = A.limb_grid(path, hinge, r[:, 0], r[:, 1], n, twist=twist, exp=2.15)
    j = int(np.argmin(np.abs(t - tj)))
    a_j = np.cross(norm(hinge - np.dot(hinge, norm(path[j + 1] - path[j - 1])) * norm(path[j + 1] - path[j - 1])), norm(path[j + 1] - path[j - 1]))
    out = 0.0 if np.dot(a_j, E - (S + W) / 2) > 0 else PI      # the way round that is the outside of the bend
    tt, hh = t[:, None], th[None, :] + twist[:, None]
    d = A.bellies(tt, hh, [
        (tj + 0.004, out, 0.0075, 0.017, 0.50),                # the point of the elbow
        (tj + 0.050, out, 0.0020, 0.050, 0.30),                # the ulna's edge running down from it
        (tj - 0.105, out, 0.0045, 0.060, 0.90),                # triceps
        (tj - 0.110, out + PI, 0.0060, 0.060, 0.80),           # biceps
        (tj - 0.012, out + PI, -0.0035, 0.020, 0.60),          # the hollow inside the elbow
        (tj + 0.070, out + PI - 0.95, 0.0055, 0.060, 0.60),    # the muscle either side of the forearm's top
        (tj + 0.065, out + PI + 0.95, 0.0050, 0.055, 0.60),
        (tj + 0.150, out + PI, -0.0015, 0.050, 0.50),          # flat between the tendons above the wrist
        (L - 0.014, out + 0.9, 0.0030, 0.010, 0.35),           # the knob of the ulna at the wrist
    ])
    P = P + hero.grid_normals(P) * d[..., None]
    q.grid(P, lambda i, jj, c: SKIN if t[i] > 0.12 else None, skin, wrap=True, urep=2.0, vrep=3.5)
    # the sleeve: it lies on the top of the arm and hangs under it; where it leaves the jersey it is shaded as the jersey is
    sag = lambda f, dd: np.array(lerp(S, E, f)) + (0, -dd, 0)
    # (its cap sits a little under the joint and no bigger than the shoulder: the jersey's slope from the neck runs
    # out over it, and the hem lies close round the arm: no ball on the shoulder, no bell at the elbow)
    SL = hero.draped(sys.modules[__name__], q, [S + (0, -0.008, 0), sag(0.35, 0.004), sag(0.7, 0.006), sag(0.93, 0.006)],
                     [0.054, (0.055, 0.057), (0.0515, 0.054), (0.049, 0.051)],
                     KIT, RR["sleeve"], hero.SLEEVE_FOLDS, n=44, rings=34, up=(0, 0.2, 1), r0=0.054, seed=3 + s, hem_wave=0.0016,
                     shade=hero.shaded_into(*hero.trunk.jersey))
    hero.hem_inside(q, SL[-1], SL[-4] - SL[-1], KIT_D, RR["ripstop"], shrink=0.84)
    # ---- the glove. The hand lies over the top of the grip from behind, the knuckles above and just ahead of it
    glove, fing = RR["mglove"], RR["finger"]
    _, Rg = grip_frame(s)                                      # the grip's own frame: the bar's end sweeps back and up
    gl = lambda x, y, z: G + Rg @ np.array([x, y, z])
    rnd = lambda deg, rr, z=0.0: gl(rr * math.cos(math.radians(deg)), rr * math.sin(math.radians(deg)), z)
    H = gl(-0.014, 0.026, 0)
    Kn = rnd(60, 0.0295)
    up_arm = norm(path[-4] - path[-1])
    q.tube([W + up_arm * 0.022, W + up_arm * 0.004, W - up_arm * 0.004, (W + H) / 2, H, H + (Kn - H) * 0.6, Kn],
           [(0.0250, 0.0320), (0.0250, 0.0320), (0.0235, 0.0310), (0.0200, 0.0390), (0.0170, 0.0430), (0.0145, 0.0432), (0.0125, 0.0425)],
           BLACK, glove, n=22, rings=20, up=(0, 0, 1), theta0=math.pi, exp=2.5, caps=(None, "round"),
           uv_v=[0.0, 0.12, 0.18, 0.5, 0.78, 0.92, 1.0])
    q.tube([W + up_arm * 0.022, W + up_arm * 0.026], [(0.0250, 0.0320), (0.0222, 0.0296)], BLACK, glove, n=22, up=(0, 0, 1), theta0=math.pi,
           exp=2.5, uv_v=[0.0, 0.02])                           # the cuff's edge, turned in to the wrist
    rc = 0.0255                                                # how far out from the grip's middle a finger's middle runs
    bones = {1: (0.046, 0.029, 0.024), 2: (0.043, 0.027, 0.023), 3: (0.034, 0.020, 0.021)}
    for kf, off in enumerate((-0.031, -0.0105, 0.0105, 0.031)):
        z = s * off
        thin = (1.0, 1.0, 0.95, 0.84)[kf]
        if kf == 0:                                            # the first finger, out over the brake lever's blade, its pad on
            # the blade's face and its tip hooked under it (mtb_cockpit: the blade is 36 degrees down, 52 mm out)
            pts = [rnd(60, 0.0295, z)] + [gl(x, y, z) for x, y in ((0.0320, 0.0200), (0.0460, -0.0040), (0.0530, -0.0180), (0.0545, -0.0290),
                                                                    (0.0505, -0.0400), (0.0425, -0.0470))]
        else:                                                  # the others: three bones each, bent round the grip at their joints
            deg, pts = 60.0, [rnd(60, 0.0295, z)]
            for ln in bones[kf]:
                half = math.degrees(ln / rc) / 2
                pts += [rnd(deg - half, rc - 0.0006, z), rnd(deg - 2 * half, rc + 0.0016, z)]
                deg -= 2 * half
            pts[-1] = rnd(deg, rc - 0.001, z)
        rr = [0.0102, 0.0093, 0.0099, 0.0086, 0.0091, 0.0080, 0.0073]
        q.tube(pts, [(r_ * thin * 0.93, r_ * thin * 1.06) for r_ in rr], BLACK, fing, n=10, rings=19, up=(0, 0, 1), theta0=math.pi,
               caps=("round", "round"))
    # the thumb, from its ball at the heel of the hand, under the grip beside the first finger
    zi = -s
    q.tube([W + (H - W) * 0.25 + (0.004, -0.010, zi * 0.014), W + (H - W) * 0.7 + (0.0, -0.016, zi * 0.028), rnd(196, 0.0275, zi * 0.038)],
           [(0.0170, 0.0150), (0.0165, 0.0150), (0.0125, 0.0125)], BLACK, glove, n=12, rings=9, caps=("round", "round"), urep=0.2,
           uv_v=[0.3, 0.4, 0.5])
    q.tube([rnd(190, 0.0285, zi * 0.037), rnd(222, 0.0275, zi * 0.041), rnd(258, 0.0270, zi * 0.044), rnd(292, 0.0265, zi * 0.043),
            rnd(318, 0.0260, zi * 0.040)], [0.0122, 0.0112, 0.0116, 0.0102, 0.0088], BLACK, fing, n=10, rings=13, theta0=math.pi,
           caps=("round", "round"))


HEAD_PIVOT = tuple(hero.NECK)            # rider.cpp's kMtb.neck: what the mountain biker's head turns about
ROAD_HEAD_PIVOT = (0.250, 1.425)         # rider.cpp's kRoad.neck: the road rider's, at his collar


def body(bike):
    mtb = bike.mtb
    p = Part("mtb_body" if mtb else "rider_body", "rider")
    lycra, skin = RR["lycra"], RR["skin"]
    # ---- the trunk, from the seat up a curved back to the neck: (x, y), (depth, half width)
    if mtb:
        spine = [(-0.312, 1.0), (-0.288, 1.014), (-0.255, 1.048), (-0.215, 1.095), (-0.17, 1.16), (-0.115, 1.235), (-0.055, 1.31),
                 (0.0, 1.372), (0.05, 1.42), (0.09, 1.452), (0.118, 1.475)]
        spine = [(x + bike.body[0], y + bike.body[1]) for x, y in spine]
        loose = 1.09
    else:
        spine = [(-0.305, 1.0), (-0.28, 1.012), (-0.245, 1.043), (-0.195, 1.085), (-0.13, 1.14), (-0.05, 1.205), (0.03, 1.268),
                 (0.105, 1.325), (0.165, 1.368), (0.21, 1.398), (0.24, 1.418)]
        loose = 1.0
    if mtb:
        top, back = hero.trunk(sys.modules[__name__], p, bike)
    else:
        rad = [(0.048, 0.138), (0.082, 0.164), (0.100, 0.166), (0.104, 0.160), (0.104, 0.152), (0.108, 0.158), (0.112, 0.168),
               (0.112, 0.180), (0.100, 0.188), (0.076, 0.135), (0.054, 0.068)]
        shorts_c = BAGGY if mtb else SHORTS
        p.tube([v3(q) for q in spine[:5]], [(a * (1.06 if mtb else 1), b * (1.05 if mtb else 1)) for a, b in rad[:5]], shorts_c,
               RR["ripstop"] if mtb else lycra, n=32, rings=16, section=torso_section, theta0=math.pi, caps=("round", None))
        jr = [(a * loose + 0.004, b * loose + 0.004) for a, b in rad[3:]]
        jr[-2] = rad[-2]
        jr[-1] = rad[-1]
        n = 40
        panels = ((0.2, 0.3), (0.7, 0.8)) if mtb else ((0.125, 0.25), (0.75, 0.875))

        def jersey(s, a, cen):
            back = 0.25 < a < 0.75
            if s < 0.42:                                           # the hem
                return TRIM if back else TRIM_D
            if s > 6.55:                                           # the collar
                return TRIM_D
            if 3.2 < s < 3.55 and not mtb:                         # a band round the chest and back
                return TRIM if back else TRIM_D
            if any(lo < a < hi for lo, hi in panels):                # panels down the sides
                return KIT_D
            return KIT
        if mtb:
            jr[0] = (jr[0][0] + 0.006, jr[0][1] + 0.006)           # the hem hangs clear of the shorts
        J = p.tube([v3(q) for q in spine[3:]], jr, jersey, RR["mjersey" if mtb else "torso"], n=n, rings=36, section=torso_section, theta0=math.pi,
                   uv_v=[0.985, 0.9, 0.72, 0.52, 0.33, 0.17, 0.06, 0.012])
        if mtb:                                                    # and shows its inside round the hem
            mid = J[0].mean(0)
            inner = mid + (J[0] - mid) * 0.9 + (J[2] - J[0]) * 0.8
            for fl in (False, True):
                p.grid(np.array([J[0], inner]), KIT_D, RR["ripstop"], wrap=True, flip=fl)
        top = np.array(spine[-1])
        back = norm(np.array(spine[-1]) - np.array(spine[-2]))
    # ---- neck and head
    tilt = math.radians(8 if mtb else 14)
    Rh = rot_z(-tilt)
    hc = np.array([top[0] + (0.085 if mtb else 0.105), top[1] + (0.135 if mtb else 0.115), 0.0])
    loc = lambda q: hc + Rh @ np.array(q, float)
    hr = (0.097, 0.118, 0.079)
    # (The head, with the neck and all worn on it, is a part of its own, so the game can turn it to look into a bend:
    # rider.cpp's head pivots. The road rider's is split off as it was, unchanged, only moved to hang from its pivot.)
    hp = Part("mtb_head" if mtb else "rider_head", "rider")
    if mtb:
        HP = mtb_head(hp, hc, Rh)
    else:
        hp.tube([v3(top - back * 0.03), v3(top + back * 0.02), loc((-0.022, -0.065, 0)), loc((-0.012, -0.03, 0))],
               [(0.063, 0.064), (0.060, 0.061), (0.057, 0.058), (0.056, 0.058)] if mtb else [(0.056, 0.058), (0.052, 0.054), (0.05, 0.05), (0.05, 0.05)],
               SKIN, skin, n=28 if mtb else 22, rings=11)

        def head_shape(U):
            U = U.copy()
            x, y, z = U[..., 0], U[..., 1], U[..., 2]
            t = np.clip(-y, 0, 1)
            z *= 1 - 0.30 * t ** 1.5                                       # the jaw narrows to the chin
            front = np.clip(x, 0, 1)
            x += 0.10 * np.exp(-((t - 0.78) / 0.22) ** 2) * front          # the chin comes forward
            x -= 0.06 * front * np.exp(-((y - 0.0) / 0.25) ** 2)           # the face is flatter than a ball
            x *= np.where(x < 0, 1 - 0.28 * t, 1.0)                        # the skull draws in to the neck
            U[..., 0], U[..., 2] = x, z
            return U

        def face_uv(U):
            R, C = U.shape[:2]
            return np.stack(np.broadcast_arrays((np.arange(C) / (C - 1))[None, :], (np.arange(R) / (R - 1))[:, None]), axis=-1)
        hairy = lambda q: q[1] > 0.3 or (q[0] < -0.25 and q[1] > -0.3)
        hp.blob(hc, hr, lambda q, cen: None if hairy(q) else SKIN, RR["face"], nu=36, nv=24, rot=Rh, deform=head_shape, uvfn=face_uv,
               theta0=-math.pi)
        hp.blob(hc, hr, lambda q, cen: HAIR if hairy(q) else None, RR["hair"], nu=36, nv=24, rot=Rh, deform=head_shape, theta0=-math.pi)
        hp.tube([loc((0.078, 0.022, 0)), loc((0.098, -0.008, 0)), loc((0.094, -0.024, 0))], [(0.008, 0.009), (0.011, 0.014), (0.008, 0.012)],
               SKIN, skin, n=12, rings=9, caps=("round", "round"))                                        # nose
        for s in (-1, 1):
            hp.blob(loc((-0.008, -0.004, s * 0.078)), (0.014, 0.03, 0.008), SKIN, skin, nu=14, nv=8, rot=Rh @ rot_z(0.25))   # ears
        # the mouth, closed: two lips a shade darker than the skin, the upper one thinner and dipped in the middle,
        # the lower one fuller, with the dark line where they meet set back between them
        up_y = tuple(Rh @ np.array([0, 1.0, 0]))
        lip_x = lambda z: 0.0885 - 0.0105 * (z / 0.026) ** 2                # the face's curve across the mouth
        zs = (-0.026, -0.017, -0.007, 0.0, 0.007, 0.017, 0.026)
        hp.tube([loc((lip_x(z) - 0.0005, -0.0495 + (0.0012 if abs(z) == 0.007 else -0.0012 * (abs(z) > 0.02)), z)) for z in zs],
               [(0.0012, 0.002), (0.0027, 0.0036), (0.0034, 0.0044), (0.0028, 0.004), (0.0034, 0.0044), (0.0027, 0.0036), (0.0012, 0.002)],
               LIP, skin, n=8, rings=19, up=up_y, caps=("round", "round"))
        zl = (-0.022, -0.012, 0.0, 0.012, 0.022)
        hp.tube([loc((lip_x(z) - 0.0015, -0.0575 + 0.0018 * (z / 0.022) ** 2, z)) for z in zl],
               [(0.0014, 0.002), (0.0038, 0.0042), (0.0045, 0.0048), (0.0038, 0.0042), (0.0014, 0.002)], LIP, skin, n=8, rings=15, up=up_y,
               caps=("round", "round"))
        hp.tube([loc((lip_x(z) - 0.0025, -0.0533 - 0.0008 * (abs(z) > 0.02), z)) for z in zs], [(0.0016, 0.002)] * 7, MOUTH, skin, n=4, rings=7,
               up=up_y, caps=("round", "round"))
    # ---- helmet: a shell from the crown down to a rim, lower at the back, with a dark lip under it
    if mtb:
        mtb_helmet(hp, hc, Rh)
    else:
        hm_c = np.array([-0.012, 0.016, 0.0])
        hm_r = np.array([0.132, 0.114, 0.101])
        nu, nv = 48, 16
        th = -math.pi + 2 * math.pi * np.arange(nu) / nu
        rim = np.radians(95 - 14 * np.cos(th))       # how far down the shell comes, round the head
        rows = []
        uvs = []
        for i in range(nv + 1):
            t = i / nv
            ph = rim * t
            x, y, z = np.sin(ph) * np.cos(th), np.cos(ph), np.sin(ph) * np.sin(th)
            x = np.where(x < 0, x * (1.14 + 0.1 * np.clip(-y + 0.3, 0, 1)), x * 1.03)           # a longer tail
            y = y * (1 - 0.06 * np.abs(z))
            z = z * (1 - 0.2 * np.clip(-x, 0, 1) ** 2)                                          # drawn in towards the tail
            rows.append(np.stack([x, y, z], axis=1) * hm_r + hm_c)
            r = ph / np.radians(112)
            thw = np.hstack([th, th[:1] + 2 * math.pi])
            rw = np.hstack([r, r[:1]])
            uvs.append(np.stack([0.5 + 0.47 * rw * np.sin(thw), 0.5 - 0.47 * rw * np.cos(thw)], axis=1))
        lip = rows[-1].copy()
        lip = (lip - hm_c) * np.array([0.9, 1.0, 0.88]) + hm_c + np.array([0, -0.004, 0])
        shell = np.array(rows) @ Rh.T + hc
        accent = KIT
        hp.grid(shell, lambda i, j, cen: accent if i >= nv - 2 else HELMET, RR["helmet"], wrap=True, uv=np.array(uvs))
        hp.grid(np.array([rows[-1], lip]) @ Rh.T + hc, BLACK, RR["pad"], wrap=True)
    # ---- sunglasses: a wrapped lens, arms back to the ears
    if mtb:
        mtb_glasses(hp, hc, Rh, HP)
    else:
        ga = np.radians(np.linspace(-78, 78, 25))
        gl = []
        for yy, k in ((0.040, 1.0), (0.014, 1.045), (-0.012, 1.02)):
            notch = 0.012 * np.exp(-(ga / 0.16) ** 2) if yy < 0 else 0.0
            e = math.sqrt(max(1 - (yy / hr[1]) ** 2, 0))
            gl.append(np.stack([(hr[0] * 1.0 * e * k + 0.006) * np.cos(ga) - 0.004, yy + notch + 0 * ga, (hr[2] * e * k + 0.008) * np.sin(ga)],
                               axis=1))
        hp.grid(np.array(gl) @ Rh.T + hc, LENS, RR["lens"])
    for s in (-1, 1):
        if not mtb:
            q = [loc((0.02, 0.036, s * 0.088)), loc((-0.03, 0.03, s * 0.086)), loc((-0.03, 0.022, s * 0.086)), loc((0.02, 0.024, s * 0.088))]
            hp.quad(q, BLACK, RR["pad"], outward=(0, 0, s))
        if mtb:
            # the straps, lying on the head: one from the temple down the cheek and round under the chin to the buckle,
            # one from behind the ear to join it below the ear
            on = lambda x, y, lift=0.0022: loc((x, y, s * (anatomy.head_width(HP, x, y) + lift)))
            hp.tube([loc((0.004, 0.022, s * 0.086)), on(0.010, -0.020), on(0.016, -0.060), on(0.026, -0.100), loc((0.034, -0.1200, s * 0.034)),
                    loc((0.036, -0.1250, s * 0.012)), loc((0.036, -0.1255, 0))], [(0.0013, 0.0065)] * 7, BLACK, RR["strap"], n=4, rings=22, up=(0, 0, 1))
            hp.tube([loc((-0.060, 0.004, s * 0.082)), on(-0.030, -0.036, 0.004), on(0.014, -0.052)], [(0.0013, 0.0065)] * 3, BLACK, RR["strap"], n=4,
                   rings=9, up=(0, 0, 1))
            if s > 0:                                          # the buckle, under the jaw on the left... one only
                hp.box(loc((0.034, -0.1210, 0.030)), (0.016, 0.006, 0.020), BLACK, RR["pad"], rot=Rh @ rot_x(0.35))
            continue
        hp.tube([loc((-0.005, 0.01, s * 0.083)), loc((0.012, -0.06, s * 0.07)), loc((0.035, -0.112, s * 0.03)), loc((0.04, -0.118, 0))],
               [(0.0015, 0.006)] * 4, BLACK, RR["strap"], n=4, rings=12, up=(0, 0, 1))                 # strap
        if mtb:                                                # and the one from behind the ear to the buckle
            hp.tube([loc((-0.062, 0.0, s * 0.08)), loc((-0.02, -0.04, s * 0.076)), loc((0.012, -0.06, s * 0.071))], [(0.0015, 0.006)] * 3, BLACK,
                   RR["strap"], n=4, rings=8, up=(0, 0, 1))
    # ---- arms: sleeve, cuff, forearm, a hand on the bar
    sh = np.array(spine[-3]) + (np.array([-0.004, -0.012]) if not mtb else np.array([0.0, -0.014]))
    half = 0.166
    arms = {}
    for s in (-1, 1):
        # each arm its own part, so it can follow the bars as they turn
        q = arms[s] = Part(("mtb" if mtb else "rider") + ("_arm_r" if s > 0 else "_arm_l"), "rider")
        S = np.array([sh[0], sh[1], s * half])
        if mtb:
            G = np.array([bike.grip[0], bike.grip[1], s * bike.hand_z])
            H = G + (-0.014, 0.026, 0)
            W = H + (-0.066, 0.03, s * 0.004)
            hint = (-0.35, -0.45, s * 1.0)
        else:
            G = np.array([bike.hood[0], bike.hood[1], s * bike.hand_z])
            H = G + (-0.008, 0.03, 0)
            W = H + (-0.07, 0.034, s * 0.004)
            f1, f2 = G + (0.03, 0.024, 0), G + (0.05, -0.015, 0)
            hint = (-0.5, -0.6, s * 0.6)
        E = two_bone(S, W, 0.285, 0.255, hint)
        arm_r = [0.06, 0.053, 0.045, 0.039, 0.043, 0.035, 0.0285]
        path = [S, lerp(S, E, 0.35), lerp(S, E, 0.7), E, lerp(E, W, 0.3), lerp(E, W, 0.7), W]
        if mtb:
            mtb_arm(q, s, S, E, W, G)
        else:
            @zones(["lycra", "skin"])
            def arm(t, a, cen):
                if t < 1.75:
                    return (KIT, "lycra")
                if t < 2.1:
                    return (TRIM if 0.0 < a < 0.5 else TRIM_D, "lycra")
                return (SKIN, "skin")
            rr = [r + (0.004 if i <= 2 else 0) for i, r in enumerate(arm_r)]
            zoned(q.tube, arm, RR, path=path, radii=rr, n=20, rings=32, up=(0, 0.2, 1), caps=("round", None))
            # the hand: the flat of it on the hood, the fingers curled over and round
            q.tube([W, lerp(W, H, 0.55), H, f1, f2], [(0.024, 0.03), (0.019, 0.04), (0.018, 0.043), (0.016, 0.042), (0.012, 0.038)],
                   lambda t, a, cen: BLACK if t < 2.3 else SKIN, RR["glove"], n=18, rings=14, up=(0, 0, 1), caps=(None, "round"),
                   uv_v=[0.1, 0.3, 0.5, 0.75, 1.0])
            q.tube([H + (-0.02, -0.004, -s * 0.032), H + (0.008, -0.03, -s * 0.045), H + (0.036, -0.042, -s * 0.036)], [0.012, 0.011, 0.009],
                   SKIN, skin, n=10, rings=8, caps=("round", "round"))      # thumb
    # the head hangs from its pivot, the middle of the neck where it leaves the collar
    pv = HEAD_PIVOT if mtb else ROAD_HEAD_PIVOT
    for d in hp.prims.values():
        for P in d[0]:
            P -= np.array([pv[0], pv[1], 0.0])
    return p, arms[1], arms[-1], hp


def KNEE_PAD(t, th):
    """How far the knee pad stands off the sleeve: t metres below the knee's joint, th round from the front. A
    moulded cover over the kneecap, the size atlas.p_kneepad paints it."""
    dth = (th + PI) % (2 * PI) - PI
    return 0.0075 * np.exp(-(np.abs(t + 0.008) / 0.058) ** 3 - (np.abs(dth) / 1.05) ** 3)


def thigh(mtb):
    """From the hip (the origin) down -Y to the knee, 0.44 m. The front is +X."""
    p = Part("mtb_thigh" if mtb else "rider_thigh", "rider")
    path = [(0, 0.0, 0), (0.012, -0.08, 0), (0.017, -0.2, 0), (0.012, -0.32, 0), (0.004, -0.40, 0), (0, -0.44, 0)]
    rad = [(0.083, 0.080), (0.087, 0.082), (0.077, 0.071), (0.064, 0.059), (0.054, 0.052), (0.050, 0.050)]
    if mtb:
        # the leg in its knee sleeve, from inside the shorts down; over it the baggy shorts' leg, open at its hem
        leg = [(a + (0.004 if i >= 3 else 0), b + (0.004 if i >= 3 else 0)) for i, (a, b) in enumerate(rad)]
        pad_v = [(k - 3.25) / (5 - 3.25) * 0.5 for k in range(6)]         # the sleeve's top half is on the thigh
        # (what shows of it is the knee: the pad's thickness over the kneecap, and behind the knee the two cords of
        # the hamstrings with the hollow between them)
        n = 24
        P = Part("probe", p.atlas).tube(path[:4] + [(0.007, -0.40, 0), (0.002, -0.44, 0)], leg, BLACK, RR["kneepad"], n=n, rings=28,
                                        up=(0, 0, 1), caps=("round", "round"))
        t = -P[..., 1].mean(1)
        tt, hh = t[:, None], (2 * PI * np.arange(n) / n)[None, :]
        round_ = np.clip(np.linalg.norm(P - P.mean(1, keepdims=True), axis=2).mean(1) / 0.03, 0, 1)[:, None]      # nothing at its poles
        d = KNEE_PAD(tt - 0.44, hh) + anatomy.bellies(tt, hh, [(0.405, PI - 0.80, 0.0045, 0.045, 0.24), (0.405, PI + 0.80, 0.0045, 0.045, 0.24),
                                                               (0.425, PI, -0.0040, 0.040, 0.36)])
        P = P + hero.grid_normals(P) * (d * round_)[..., None]
        uv = np.stack(np.broadcast_arrays((np.arange(n + 1) / n)[None, :], np.clip((t - 0.34) / 0.10 * 0.5, 0.0, 0.74)[:, None]), axis=-1)
        p.grid(P, lambda i, j, c: BLACK if (t[i] + t[i + 1]) / 2 > 0.34 else None, RR["kneepad"], wrap=True, uv=uv)
        # baggy shorts: wide at the hip, creased where the leg bends there; down the thigh they lie on the muscle in
        # front and hang clear of it behind, open just above the knee
        SH = hero.draped(sys.modules[__name__], p, [path[0], path[1], (0.019, -0.2, 0), (0.011, -0.32, 0), (0.001, -0.385, 0)],
                         [(0.090, 0.085), (0.098, 0.091), (0.091, 0.085), (0.080, 0.076), (0.073, 0.071)], BAGGY, RR["mshorts"],
                         hero.SHORTS_FOLDS, n=52, rings=44, up=(0, 0, 1), r0=0.088, seed=11, hem_wave=0.0035, hem_from=0.7)
        hero.hem_inside(p, SH[-1], SH[-4] - SH[-1], shade(BAGGY, 0.7), RR["ripstop"], shrink=0.86)
    else:
        rad = [(a + (0.002 if i < 3 else 0), b + (0.002 if i < 3 else 0)) for i, (a, b) in enumerate(rad)]

        @zones(["lycra", "skin"])
        def zone(s, a, cen):
            if s < 2.45:
                return (SHORTS, "lycra")
            if s < 2.75:
                return (GRIPPER, "lycra")
            return (SKIN, "skin")
        zoned(p.tube, zone, RR, path=path, radii=rad, n=24, rings=28, up=(0, 0, 1), caps=("round", "round"))
    return p


def shin(mtb):
    """From the knee (the origin) down -Y to the ankle, 0.45 m: the calf behind (-X)."""
    p = Part("mtb_shin" if mtb else "rider_shin", "rider")
    path = [(0, 0.0, 0), (-0.005, -0.06, 0), (-0.014, -0.14, 0), (-0.011, -0.25, 0), (-0.003, -0.36, 0), (0, -0.4575, 0)]
    rad = [(0.050, 0.050), (0.052, 0.048), (0.057, 0.047), (0.046, 0.040), (0.034, 0.032), (0.032, 0.031)]
    kw = dict(path=path, n=20, rings=26, up=(0, 0, 1), caps=("round", None))
    if mtb:
        # a leg, not a tube: the shin bone's straight edge in front, the calf's two heads behind, widest a hand below
        # the knee and gone by half way down, the tendon standing out behind the ankle and the ankle's two knobs
        A = anatomy
        # (metres below the knee, the front, the back, the half width)
        st = np.array([(-0.045, 0.0005, -0.0005, 0.0005), (-0.036, 0.034, -0.034, 0.034), (-0.018, 0.049, -0.049, 0.049), (0.0, 0.054, -0.054, 0.054),
                       (0.035, 0.050, -0.055, 0.0535), (0.075, 0.043, -0.059, 0.052), (0.125, 0.038, -0.067, 0.0545), (0.180, 0.0355, -0.063, 0.050),
                       (0.240, 0.0335, -0.050, 0.041), (0.300, 0.032, -0.040, 0.034), (0.370, 0.031, -0.035, 0.0305),
                       (0.420, 0.032, -0.037, 0.0315), (0.4575, 0.031, -0.033, 0.031)])
        t = np.hstack([st[0, 0], st[1, 0], st[2, 0], np.linspace(0, 0.4575, 44)])
        q = A.pchip(st[:, 0], st[:, 1:], t)
        n = 24
        cen = np.stack([(q[:, 0] + q[:, 1]) / 2, -t, 0 * t], axis=1)
        P, _, th, _, _ = A.limb_grid(cen, (0, 0, 1), (q[:, 0] - q[:, 1]) / 2, q[:, 2], n, exp=2.1)
        P[:, :, 1] = -t[:, None]                               # each ring level (the middle line wanders with the calf)
        tt, hh = t[:, None], th[None, :]
        d = A.bellies(tt, hh, [
            (0.110, PI - 0.55, 0.0050, 0.065, 0.42), (0.110, PI + 0.55, 0.0050, 0.065, 0.42),      # the calf's two heads
            (0.100, PI, -0.0015, 0.070, 0.16),                                                      # and the parting between them
            (0.235, PI - 1.05, 0.0025, 0.060, 0.45), (0.235, PI + 1.05, 0.0025, 0.060, 0.45),      # soleus, showing either side lower down
            (0.200, 0.0, 0.0022, 0.140, 0.28),                                                      # the shin's edge
            (0.200, 0.75, -0.0015, 0.120, 0.30), (0.200, -0.75, -0.0015, 0.120, 0.30),             # flat either side of it
            (0.400, PI, 0.0035, 0.050, 0.20),                                                       # the tendon
            (0.405, PI - 0.62, -0.0035, 0.035, 0.30), (0.405, PI + 0.62, -0.0035, 0.035, 0.30),    # hollow either side of it
            (0.446, PI / 2 - 0.1, 0.0050, 0.013, 0.34), (0.446, -PI / 2 + 0.1, 0.0050, 0.013, 0.34),   # the ankle's knobs
        ]) * np.clip(tt / 0.03, 0, 1)
        P = P + hero.grid_normals(P) * d[..., None]
        pad_end, sock_top = 0.068, 0.262
        uv = np.stack(np.broadcast_arrays((np.arange(n + 1) / n)[None, :], np.clip(0.5 + t / pad_end * 0.5, 0.26, 1.0)[:, None]), axis=-1)
        mid = lambda i: (t[i] + t[i + 1]) / 2
        N = hero.grid_normals(P)
        round_ = np.clip(np.linalg.norm(P - P.mean(1, keepdims=True), axis=2).mean(1) / 0.03, 0, 1)[:, None]
        cords = A.bellies(tt, hh, [(-0.005, PI - 0.80, 0.0035, 0.03, 0.24), (-0.005, PI + 0.80, 0.0035, 0.03, 0.24), (0.0, PI, -0.0035, 0.035, 0.36)])
        sleeve = P + N * (0.003 + (KNEE_PAD(tt, hh) + cords) * round_)[..., None]
        p.grid(sleeve, lambda i, j, c: BLACK if mid(i) < pad_end else None, RR["kneepad"], wrap=True, uv=uv)   # the knee sleeve's bottom half
        # the strap that holds it, round the top of the calf
        ks = [k for k in range(len(t)) if 0.040 < t[k] < 0.066]
        band = np.array([sleeve[ks[0]]] + [sleeve[k] + N[k] * 0.0028 for k in ks] + [sleeve[ks[-1]]])
        p.grid(band, KNEE_STRAP, RR["strap"], wrap=True, urep=14.0, flip=False)
        # and its buckle, behind the calf where the strap's end comes round
        kb = ks[len(ks) // 2]
        p.box(sleeve[kb, n // 2] + N[kb, n // 2] * 0.0035, (0.006, 0.019, 0.026), BLACK, RR["pad"])
        p.grid(P, lambda i, j, c: SKIN if pad_end - 0.01 < mid(i) < sock_top + 0.008 else None, RR["skin"], wrap=True, urep=2.0, vrep=3.0)
        sock = P + hero.grid_normals(P) * 0.0018               # a sock has a thickness, and a cuff
        p.grid(sock, lambda i, j, c: (SOCK_BAND if 0.012 < mid(i) - sock_top < 0.027 else MTB_SOCK) if mid(i) > sock_top else None, RR["sock"],
               wrap=True, urep=6.0, vrep=8.0)
        k = int(np.argmax(t > sock_top))
        p.grid(np.array([P[k], sock[k]]), MTB_SOCK, RR["sock"], wrap=True, urep=6.0, flip=False)
        return p
    else:
        @zones(["skin", "sock"])
        def zone(s, a, cen):
            return (SKIN, "skin") if s < 3.55 else (WHITE, "sock")
    zoned(p.tube, zone, RR, radii=rad, **kw)
    return p


def foot(mtb):
    """A shoe from the ankle (the origin), level. The sole comes down to
    the pedal's top, 0.075 m below less the pedal's own height."""
    p = Part("mtb_foot" if mtb else "rider_foot", "rider")
    sock = MTB_SOCK if mtb else WHITE
    if mtb:
        # the sock goes straight down into the shoe's padded collar, which stands up round the ankle, higher behind
        p.tube([(0, 0.04, 0), (0, 0.012, 0), (0.004, -0.025, 0)], [0.031, 0.0325, 0.032], sock, RR["sock"], n=18)
        ring = 2 * math.pi * np.arange(20) / 20
        rise = 0.008 + 0.007 * np.cos(ring)                    # (the angle is from the heel)
        rim = np.stack([-0.001 - 0.039 * np.cos(ring), 0.0 * ring, 0.037 * np.sin(ring)], axis=1)
        rows = [rim + (0, 1, 0) * (rise[:, None] - 0.022), rim + (0, 1, 0) * (rise[:, None] - 0.004),
                rim * (0.93, 0, 0.93) + (0, 1, 0) * rise[:, None], rim * (0.80, 0, 0.80) + (0, 1, 0) * (rise[:, None] - 0.006)]
        p.grid(np.array(rows), HEEL, RR["ripstop"], wrap=True, urep=3.0)
        p.box((-0.0955, -0.012, 0), (0.004, 0.030, 0.011), HEEL_TAB, RR["pad"], rot=rot_z(-0.20))      # the heel's tab
    else:
        p.tube([(0, 0.04, 0), (0, 0.012, 0), (0.004, -0.025, 0)], [0.031, 0.0355, 0.036], sock, RR["sock"], n=18)
    sole_y = -0.0585 if mtb else -0.0575
    xs = [-0.074, -0.05, -0.005, 0.045, 0.095, 0.145, 0.178]
    ra = [0.021, 0.031, 0.034, 0.029, 0.022, 0.017, 0.011] if not mtb else [0.022, 0.032, 0.034, 0.029, 0.024, 0.02, 0.013]
    rb = [0.026, 0.035, 0.039, 0.043, 0.045, 0.041, 0.028] if not mtb else [0.03, 0.039, 0.042, 0.046, 0.048, 0.045, 0.032]
    lift = [0.006, 0.001, 0, 0, 0, 0.002, 0.006]
    path = [(x, sole_y + 0.78 * a + l, 0) for x, a, l in zip(xs, ra, lift)]

    def section(th):
        c, s = np.cos(th), np.sin(th)            # c > 0 is up; the sole is flat
        return np.where(c > 0, c, np.sign(c) * np.abs(c) ** 0.45 * 0.78), np.sign(s) * np.abs(s) ** 0.7
    upper = MTB_SHOE if mtb else WHITE
    under = GUM if mtb else SOLE

    @zones(["mshoe" if mtb else "shoe", "msole" if mtb else "sole"])
    def zone(s, a, cen):
        if abs(a - 0.5) < 0.2:
            return (under, zone.names[1])
        return (FOXING if mtb and abs(a - 0.5) < 0.245 else upper, zone.names[0])       # the cupsole's wall round the upper

    def side_uv(P):
        Pw = np.concatenate([P, P[:, :1]], axis=1)
        return np.stack([(Pw[..., 0] + 0.1) / 0.3, np.clip((0.03 - Pw[..., 1]) / 0.1, 0, 1)], axis=-1)

    def upper_uv(P):                             # along the shoe, and round it from one edge of the sole over the top to the other
        R, n = P.shape[:2]
        a = np.arange(n + 1) / n
        a = np.where(a > 0.5, a - 1.0, a)
        a[-1] = 0.0 if n % 2 else a[-1]
        u = (P[:, :, 0].mean(1) + 0.097) / 0.29
        return np.stack(np.broadcast_arrays(u[:, None], (0.5 + a / 0.6)[None, :]), axis=-1)

    def under_uv(P):                             # the sole from below
        Pw = np.concatenate([P, P[:, :1]], axis=1)
        return np.stack([(Pw[..., 0] + 0.097) / 0.29, (Pw[..., 2] + 0.052) / 0.104], axis=-1)
    uvs = {"shoe": side_uv, "mshoe": upper_uv, "msole": under_uv, "sole": None}
    for name in zone.names:
        tube_uv(p, path, list(zip(ra, rb)), lambda *a, _n=name: (zone(*a)[0] if zone(*a)[1] == _n else None), RR[name],
                uvfn=uvs[name], n=24, rings=26, section=section)
    if mtb:
        # a thick flat sole right along it
        tube_uv(p, [(-0.07, sole_y + 0.006, 0), (0.0, sole_y + 0.006, 0), (0.1, sole_y + 0.006, 0), (0.172, sole_y + 0.008, 0)],
                [(0.006, 0.031), (0.006, 0.042), (0.006, 0.048), (0.006, 0.034)], lambda *a: GUM, RR["msole"], uvfn=under_uv, n=16, rings=16, exp=4.0)
    else:
        p.box((0.066, -0.0625, 0), (0.055, 0.007, 0.05), CLEAT, RR["sole"], taper=(1.0, 1.0))
        p.box((-0.052, -0.059, 0), (0.03, 0.006, 0.036), SOLE, RR["sole"])                 # the heel's pad
    return p


def tube_uv(p, path, radii, colour, region, uvfn=None, **kw):
    """Part.tube with round ends, textured by uvfn(points) if given."""
    if uvfn is None:
        return p.tube(path, radii, colour, region, caps=("round", "round"), **kw)
    # loft once to get the points, then lay them as a grid with their own uv
    probe = Part("probe", p.atlas)
    P = probe.tube(path, radii, (0, 0, 0), region, caps=("round", "round"), **kw)
    R, n = P.shape[:2]
    cen = P.mean(axis=1)

    def col(i, j, c):
        return colour((i + 0.5) / (R - 1) * (len(path) - 1), (j + 0.5) / n, c)
    p.grid(P, col, region, wrap=True, uv=uvfn(P))


# ================================================================ build, check, report
SETS = {
    "road": dict(frame="bike_frame", front="bike_front", arms=("rider_arm_r", "rider_arm_l"), wheel="bike_wheel", crank="bike_crank", pedal="bike_pedal", body="rider_body", thigh="rider_thigh",
                 shin="rider_shin", foot="rider_foot", head="rider_head", pivot=ROAD_HEAD_PIVOT, bike=ROAD, pedal_top=0.0125, bars=0.62, body_top=1.8),
    "mtb": dict(frame="mtb_frame", front="mtb_front", arms=("mtb_arm_r", "mtb_arm_l"), wheel="mtb_wheel", crank="mtb_crank", pedal="mtb_pedal", body="mtb_body", thigh="mtb_thigh",
                shin="mtb_shin", foot="mtb_foot", head="mtb_head", pivot=HEAD_PIVOT, bike=MTB, pedal_top=0.0165, bars=0.72, body_top=1.85, budget=160000,
                moving=("mtb_lowers", "mtb_swing", "mtb_stays", "mtb_rocker", "mtb_shock", "mtb_damper")),
}


# The mountain biker's body carries its jersey's folds as geometry (hero.py), and his pack and its straps (4000 of it): the
# one part allowed more than 20000.
PART_BUDGET = {"mtb_body": 64000, "mtb_head": 30000}


def build_parts():
    parts = [*road_frame(), wheel(ROAD), crank(), pedal(False), *body(ROAD), thigh(False), shin(False), foot(False),
             *mtb_frame(), crank(True), wheel(MTB), pedal(True), *body(MTB), thigh(True), shin(True), foot(True)]
    return {p.name: p for p in parts}


def check(parts):
    """The checks of game/tests/models_test.cpp's testRiderParts."""
    bad = []

    def want(ok, msg):
        if not ok:
            bad.append(msg)
    B = {n: p.bounds() for n, p in parts.items()}
    T = {n: p.triangles() for n, p in parts.items()}
    for name, s in SETS.items():
        b = s["bike"]
        lo, hi = B[s["wheel"]]
        r = b.wheel_r
        want(abs(hi[0] - r) < 0.006 and abs(lo[0] + r) < 0.006 and abs(hi[1] - r) < 0.006 and abs(lo[1] + r) < 0.006, name + " wheel radius")
        lo, hi = B[s["crank"]]
        want(-0.21 < lo[1] < -0.17 and 0.17 < hi[1] < 0.21, "crank arms")
        held = [s["frame"], s["front"], *s.get("moving", ())]
        lo, hi = np.min([B[n][0] for n in held], 0), np.max([B[n][1] for n in held], 0)
        want(lo[0] < b.rear[0] and hi[0] > b.front[0], name + " frame and front span the axles")
        want(lo[1] > 0.1, name + " frame above the road")
        want(hi[0] < s["bars"], name + " bars reach")
        lo, hi = B[s["thigh"]]
        want(hi[1] < 0.12 and -0.53 < lo[1] < -0.44, name + " thigh")
        lo, hi = B[s["shin"]]
        want(hi[1] < 0.08 and -0.48 < lo[1] < -0.44, name + " shin")
        ptop = B[s["pedal"]][1][1]
        want(ptop < s["pedal_top"], name + " pedal top")
        flo = B[s["foot"]][0][1]
        want(flo >= -0.075 + ptop - 0.002 and flo < -0.055, name + " sole %.4f, pedal top %.4f" % (flo, ptop))
        lo, hi = B[s["body"]]
        # the head is a part of its own, hung from the neck's pivot, its neck reaching down into the collar
        hlo, hhi = B[s["head"]]
        want(lo[1] > 0.8 and 1.4 < hi[1] < 1.6, name + " body height %.3f" % hi[1])
        want(-0.12 < hlo[1] < -0.02 and 1.55 < hhi[1] + s["pivot"][1] < s["body_top"], name + " head height")
        cols = parts[s["body"]].colours()
        for c in (KIT, TRIM, KIT_D, TRIM_D):
            want(c in cols, name + " body lacks kit colour %s" % (c,))
        total = T[s["frame"]] + T[s["front"]] + T[s["arms"][0]] + T[s["arms"][1]] + 2 * T[s["wheel"]] + T[s["crank"]] + 2 * T[s["pedal"]] + T[s["body"]] + 2 * T[s["thigh"]] + \
            2 * T[s["shin"]] + 2 * T[s["foot"]] + sum(T[n] for n in s.get("moving", ())) + T[s["head"]]
        want(total <= s.get("budget", 80000), name + " set is %d triangles" % total)
        s["total"] = total
    for n, p in parts.items():
        want(T[n] <= PART_BUDGET.get(n, 20000), n + " over %d triangles" % PART_BUDGET.get(n, 20000))
        for d in p.prims.values():
            uv = np.vstack(d[2]).reshape(-1, 2)
            want(uv.min() >= 0 and uv.max() <= 1, n + " uv out of range")
    return bad


def report(parts):
    print("\npart            triangles  bounds new (lo .. hi)                                   bounds old")
    for n, p in parts.items():
        lo, hi = p.bounds()
        old = ""
        path = os.path.join(ORIGINALS, n + ".glb")
        if os.path.exists(path):
            olo, ohi, otris, _, _ = read_glb(path)
            old = "(%.3f %.3f %.3f) .. (%.3f %.3f %.3f)  %d tris" % (*olo, *ohi, otris)
        print("%-14s %6d     (%.3f %.3f %.3f) .. (%.3f %.3f %.3f)   %s" % (n, p.triangles(), *lo, *hi, old))
    for name, s in SETS.items():
        print("%s set: %d triangles (frame + 2 wheels + crank + 2 pedals + body + 2 x (thigh, shin, foot))" % (name, s["total"]))
    print("\nbase colours (sRGB) per part:")
    for n, p in parts.items():
        print("  %-12s %s" % (n, " ".join("#%02x%02x%02x" % c for c in p.colours())))


def main():
    args = sys.argv[1:]
    if "--previews-only" not in args:
        for a in atlas.ATLASES:
            atlas.build(a, TEX)
        parts = build_parts()
        bad = check(parts)
        report(parts)
        if bad:
            print("\nFAILED:\n  " + "\n  ".join(bad))
            if "--force" not in args:
                sys.exit(1)
        os.makedirs(MODELS, exist_ok=True)
        for n, p in parts.items():
            p.write(os.path.join(MODELS, n + ".glb"))
        print("\nwrote %d models to %s" % (len(parts), MODELS))
    if "--no-previews" not in args:
        import preview
        close = args[args.index("--close") + 1] if "--close" in args else None      # a folder for close-ups, to look the models over
        game = args[args.index("--game-views") + 1] if "--game-views" in args else None  # a folder for the game's own camera angles
        sets = {k: v for k, v in SETS.items() if k in args} or SETS                      # "mtb" or "road" alone: just that set
        preview.render_all(sets, MODELS, TEX, PREVIEWS, quick="--quick" in args, extra=close, game=game)


if __name__ == "__main__":
    main()
