"""Build the rider and bike the game assembles (game/core/rider.cpp): the
21 part models in game/assets/models, their two detail atlases in
game/assets/rider/textures, and Cycles previews in game/assets/rider/previews.

    python3 -I tools/rider/build_rider.py              # models, textures, previews
    python3 -I tools/rider/build_rider.py --no-previews
    python3 -I tools/rider/build_rider.py --previews-only

Everything is made from code (meshkit.py for the geometry, atlas.py for the
textures); Blender (the bpy module) renders the previews. Game axes: X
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

import atlas  # noqa: E402
from meshkit import Part, Region, catmull, norm, read_glb, rgb, rot_z, shade  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
MODELS = os.path.join(ROOT, "game", "assets", "models")
RIDER = os.path.join(ROOT, "game", "assets", "rider")
TEX = os.path.join(RIDER, "textures")
PREVIEWS = os.path.join(RIDER, "previews")
ORIGINALS = "/tmp/rider_orig"        # copies of the models this replaces, for the bounds report

RR = atlas.regions("rider")
BR = atlas.regions("bike")

# ---------------------------------------------------------------- colours (sRGB)
KIT = (31, 143, 214)                 # kJerseys[0].colour: the game swaps these four for the player's kit
TRIM = (255, 210, 63)                # kJerseys[0].trim
KIT_D, TRIM_D = shade(KIT, 0.86), shade(TRIM, 0.86)
SKIN = rgb("#dcaa88")
HAIR = rgb("#4a3628")
LIP = rgb("#a86b5a")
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
MTB_SOCK = rgb("#2e3036")
PEAK = rgb("#2c2d33")

ROAD_PAINT = rgb("#e8472f")
MTB_PAINT = rgb("#2e9e5b")
CARBON = rgb("#232327")
TYRE = rgb("#232326")
RIM = rgb("#1f2024")
STEEL = rgb("#c3c7cc")
DARK_STEEL = rgb("#74777d")
CHAIN = rgb("#8f9197")
CASSETTE = rgb("#a4a7ad")
HUB = rgb("#34363c")
BOTTLE = rgb("#f4f4f2")
GOLD = rgb("#c9962a")
MTB_PEDAL = rgb("#d9a520")
RING = rgb("#2d2e33")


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
ROAD.ring_r = 0.095                  # the chainring on the shared crank
ROAD.cog_r, ROAD.cogs = 0.043, [(0.060, 0.022), (0.053, 0.028), (0.046, 0.034), (0.040, 0.040), (0.033, 0.046), (0.027, 0.052)]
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
MTB.hand_z = 0.335
MTB.saddle_top = 0.987
MTB.saddle_x = -0.31
MTB.body = (-0.020, 0.042)           # where the rider sits, from where body()'s numbers put him
MTB.paint = MTB_PAINT
MTB.ring_r = 0.066                   # a small single ring
MTB.cog_r, MTB.cogs = 0.062, [(0.100, 0.020), (0.086, 0.027), (0.072, 0.034), (0.058, 0.041), (0.044, 0.048), (0.030, 0.055)]
MTB.pulleys = ((0.03, -0.112), (0.072, -0.19))
MTB.rotor_r = 0.09
MTB.axle_z = 0.078
# The rear suspension's pivots (rider.cpp's kMtbLinks): the swingarm's main
# pivot, the rocker's on the seat tube, the seatstays' top and the shock's
# eye on the rocker, and its mount on the down tube.
MTB.pivot, MTB.rock, MTB.stay_top, MTB.eye, MTB.mount = (-0.153, 0.372), (-0.153, 0.539), (-0.2292, 0.5826), (-0.1028, 0.5937), (-0.052, 0.413)
MTB.top_out = 0.04                   # how far the rear axle drops from sag to topped out, where the frame was traced
MTB.stay_top_out = (-0.238, 0.561)   # where the seatstays meet the rocker then


def saddle(p, x0, top, colour=BLACK):
    """A saddle with its nose forward, its middle at x0, and its rails."""
    yc = top - 0.014

    def section(th):
        c, s = np.cos(th), np.sin(th)       # c > 0 is up: a flat top, a shallower underside
        return np.where(c > 0, np.sign(c) * np.abs(c) ** 0.7, c * 0.8), np.sign(s) * np.abs(s) ** 0.75
    p.tube([(x0 - 0.135, yc + 0.012, 0), (x0 - 0.11, yc + 0.006, 0), (x0 - 0.05, yc, 0), (x0 + 0.03, yc - 0.002, 0),
            (x0 + 0.095, yc - 0.002, 0), (x0 + 0.132, yc - 0.006, 0)],
           [(0.008, 0.038), (0.014, 0.066), (0.014, 0.062), (0.012, 0.034), (0.011, 0.021), (0.007, 0.014)],
           colour, BR["rubber"], n=12, rings=14, section=section, caps=("round", "round"))
    for s in (-1, 1):
        p.tube([(x0 - 0.1, yc - 0.008, s * 0.03), (x0 - 0.06, yc - 0.03, s * 0.024), (x0 + 0.03, yc - 0.03, s * 0.02),
                (x0 + 0.09, yc - 0.012, s * 0.012)], 0.0035, STEEL, BR["metal"], n=4, rings=8, up=(0, 1, 0.3))


def chain_path(bike):
    """The chain's run in the bike's plane: over the ring, back along the
    bottom, through the derailleur's two pulleys, round a cog and forward
    along the top. Points about half an inch apart, with z."""
    bb, rear = np.array(bike.bb), np.array(bike.rear)
    r1, rc, rp = bike.ring_r + 0.002, bike.cog_r, 0.021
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
    z = np.interp(xy[:, 0], [rear[0] - 0.05, rear[0] + 0.08, bb[0] - 0.05], [bike.cogs[3][1], bike.cogs[3][1], 0.046])
    return np.hstack([xy, z[:, None]])


def chain(p, bike):
    path = chain_path(bike)
    n = len(path)
    tan = norm(np.roll(path, -1, 0) - np.roll(path, 1, 0))
    up = np.stack([-tan[:, 1], tan[:, 0], 0 * tan[:, 0]], axis=1)
    hh, hw = 0.0045, 0.0032
    zv = np.array([0, 0, 1.0])
    corners = [path + up * hh + zv * hw, path - up * hh + zv * hw, path - up * hh - zv * hw, path + up * hh - zv * hw]
    side = BR["chain"]
    mid = side.v0 + (side.v1 - side.v0) * 0.4, side.v0 + (side.v1 - side.v0) * 0.6
    edge = Region(side.u0, mid[0], side.u1, mid[1], side.tile)
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        P = np.stack([a, b], axis=0)                       # two rows, the run across the columns
        want = (zv, -up[0], -zv, up[0])[k]                   # which way this face looks
        fn = np.cross(P[1, 1] - P[0, 0], P[1, 0] - P[0, 1])
        p.grid(P, CHAIN, side if k % 2 == 0 else edge, wrap=True, urep=n / 2.0, flat=True, flip=bool(np.dot(fn, want) < 0))


def cassette(p, bike):
    rear = bike.rear
    for r, z in bike.cogs:
        card(p, (rear[0], rear[1], z), r, CASSETTE, BR["cog"], double=True)
    r0, z0 = bike.cogs[0]
    r1, z1 = bike.cogs[-1]
    p.revolve([(r0 * 0.45, z0 - 0.004), (r0 * 0.8, z0 - 0.002), (r1 * 0.8, z1), (0.012, z1 + 0.006)], DARK_STEEL, BR["metal"], n=16,
              centre=(rear[0], rear[1], 0))


def card(p, centre, r, colour, region, double=False, spin=0.0, gap=0.0012):
    """A flat cut-out disc facing along Z (a rotor, a ring, a cog)."""
    c = np.array(centre, float)
    ca, sa = math.cos(spin), math.sin(spin)
    ex, ey = np.array([ca, sa, 0]) * r, np.array([-sa, ca, 0]) * r
    for s in ((1, -1) if double else (1,)):
        o = c + np.array([0, 0, s * gap])
        q = [o - ex + ey, o + ex + ey, o + ex - ey, o - ex - ey]
        p.quad(q, colour, region, outward=(0, 0, s), uv=[(0, 0), (1, 0), (1, 1), (0, 1)])


def derailleur(p, bike):
    rear = np.array(bike.rear)
    j1, j2 = rear + bike.pulleys[0], rear + bike.pulleys[1]
    z = bike.cogs[3][1]
    for j in (j1, j2):
        card(p, (j[0], j[1], z), 0.024, BLACK, BR["cog"], double=True, gap=0.002)
    d = j2 - j1
    ang = math.atan2(d[1], d[0])
    mid = (j1 + j2) / 2
    for dz in (-0.007, 0.007):                                # the cage's two plates
        p.box((mid[0], mid[1], z + dz), (np.linalg.norm(d) + 0.03, 0.02, 0.002), BLACK, BR["carbon"], rot=rot_z(ang))
    # the body: a knuckle under the axle, the parallelogram, the hanger
    k = rear + (0.012, -0.03)
    zo = bike.axle_z + 0.004
    p.tube([(rear[0], rear[1] - 0.004, zo), (k[0], k[1], zo + 0.004), (j1[0] + 0.004, j1[1] + 0.014, z + 0.02)],
           [(0.011, 0.007), (0.016, 0.011), (0.013, 0.012)], BLACK, BR["carbon"], n=8, rings=7, exp=3, caps=("round", "round"))
    p.box((j1[0], j1[1], z + 0.014), (0.03, 0.03, 0.012), DARK_STEEL, BR["metal"], rot=rot_z(ang))


def caliper(p, centre, ang, z):
    """A disc brake's caliper, over the rotor's edge."""
    p.box((centre[0], centre[1], z), (0.055, 0.03, 0.03), BLACK, BR["carbon"], rot=rot_z(ang), taper=(0.8, 0.85))
    p.box((centre[0], centre[1], z), (0.02, 0.034, 0.034), DARK_STEEL, BR["metal"], rot=rot_z(ang))


def bottle(p, bb, d, out, start, off):
    """A bottle in its cage on a tube running along d from bb."""
    base = np.array([bb[0], bb[1]]) + np.array(d) * start + np.array(out) * off
    pt = lambda t: (base[0] + d[0] * t, base[1] + d[1] * t, 0)
    p.tube([pt(0), pt(0.004), pt(0.02), pt(0.13), pt(0.148), pt(0.16), pt(0.185)], [0.02, 0.031, 0.036, 0.036, 0.029, 0.018, 0.016],
           BOTTLE, BR["paint"], n=12, caps=("flat", None))
    p.tube([pt(0.185), pt(0.195), pt(0.212)], [0.019, 0.019, 0.011], BLACK, BR["rubber"], n=10, caps=(None, "flat"))
    # the cage: a rail up the back, two arms round the sides, a foot
    inn = lambda t, k, z: (base[0] + d[0] * t - out[0] * k, base[1] + d[1] * t - out[1] * k, z)
    p.tube([inn(-0.006, 0.034, 0), inn(0.12, 0.034, 0)], (0.004, 0.009), CARBON, BR["carbon"], n=4)
    for s in (-1, 1):
        p.tube([inn(0.11, 0.034, s * 0.008), inn(0.1, 0.012, s * 0.036), inn(0.07, -0.02, s * 0.033), inn(0.03, -0.004, s * 0.038),
                inn(0.0, 0.02, s * 0.026), inn(-0.008, 0.03, 0)], 0.0035, CARBON, BR["carbon"], n=4, rings=12, up=(0.3, 0.2, 1))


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
    paint, carbon, metal = BR["paint"], BR["carbon"], BR["metal"]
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
    p.tube([v3(q) for q in dt], dt_r, panel, paint, n=12, rings=34, exp=3.6)
    p.tube([v3(q) for q in ((-0.19, 0.612), (-0.10, 0.668), (0.0, 0.733), (0.10, 0.802), (0.20, 0.861), (0.27, 0.893), (0.318, 0.908))],
           [(0.017, 0.019), (0.0165, 0.020), (0.018, 0.022), (0.019, 0.024), (0.019, 0.026), (0.026, 0.029), (0.030, 0.031)], c, paint,
           n=12, rings=13, exp=3.0)
    p.tube([v3(B(0.012)), v3(B(0.04)), v3(H(-0.03)), v3(H(0.0))], [0.0335, 0.0325, 0.0285, 0.028], c, paint, n=14, caps=("flat", "flat"))
    p.tube([v3(B(-0.003)), v3(B(0.012))], 0.0345, BLACK, metal, n=14, caps=("flat", None))                # the lower headset cup
    pivot, rock, eye, stay_top, mount = b.pivot, b.rock, b.eye, b.stay_top, b.mount
    sa = np.array(b.seat_axis)
    seat = lambda t: v3(np.array(st) + sa * t)                # along the seat tube's axis, and the post's: one straight line
    p.tube([seat(0), seat(-0.175), v3((-0.130, 0.402))], [0.0185, (0.0185, 0.021), (0.030, 0.026)], c, paint, n=12, rings=10)
    p.tube([v3((rock[0] - 0.02, rock[1])), v3(rock)], [(0.013, 0.02), (0.012, 0.02)], c, paint, n=8)         # the rocker's boss on it
    p.tube([v3((pivot[0] + 0.002, pivot[1] + 0.02)), v3((pivot[0] - 0.006, pivot[1] - 0.03)), v3(bb)], [(0.024, 0.03), (0.027, 0.034), (0.03, 0.036)],
           c, paint, n=10, rings=6, exp=3.0)                   # the web from the pivot down to the shell
    pin(p, bb, 0.037, -0.046, 0.046, c, paint, n=14)
    # ---- the back end: chainstays on a main pivot just above the bottom bracket, seatstays from the axle up to a rocker
    # on the seat tube, which drives a shock standing in front of the seat tube down onto a tab on the down tube
    rear = b.rear
    pin(p, pivot, 0.022, -0.026, 0.026, c, paint, n=12)
    pin(p, rock, 0.0145, -0.027, 0.027, c, paint, n=12)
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
                [(0.019, 0.007), (0.018, 0.009), (0.019, 0.009), (0.017, 0.009), (0.014, 0.008)], c, paint, n=8, rings=12, exp=2.8, caps=("round", "round"))
        pin(sw, pivot, 0.0195, s * 0.027, s * 0.040, c, paint, n=12)
        pin(sw, pivot, 0.009, s * 0.040, s * 0.042, STEEL, metal, n=8)
        plate(sw, [(rear[0], rear[1], 0.023), (rear[0] + 0.05, rear[1] + 0.001, 0.012)], s * 0.069, s * 0.079, c, paint)        # dropout
        ss.tube([ssp((A0[0] + 0.012, A0[1] + 0.014), s * 0.084), ssp((-0.585, 0.368), s * 0.081), ssp((-0.478, 0.438), s * 0.067),
                 ssp((-0.377, 0.494), s * 0.056), (stay_top[0], stay_top[1], s * 0.044)],
                [(0.013, 0.008), (0.0135, 0.009), (0.014, 0.009), (0.013, 0.009), (0.012, 0.008)], c, paint, n=8, rings=11, exp=2.6, caps=("round", "round"))
        pin(ss, rear, 0.021, s * 0.079, s * 0.089, c, paint, n=12)                                    # the pivot about the axle
        pin(ss, stay_top, 0.0135, s * 0.0355, s * 0.052, c, paint, n=10)
        pin(sw, rear, 0.011, s * 0.089, s * 0.095, BLACK, metal, n=8)                                # the axle's ends
        for end, r in ((stay_top, 0.0125), (eye, 0.0135)):                                           # the rocker's two arms
            plate(rk, [(rock[0], rock[1], 0.0185), (end[0], end[1], r)], s * 0.0275, s * 0.0345, BLACK, metal)
        plate(rk, [(stay_top[0], stay_top[1], 0.008), (eye[0], eye[1], 0.008)], s * 0.0275, s * 0.0335, BLACK, metal)   # and the web across them
        for pt, r in ((rock, 0.009), (stay_top, 0.007), (eye, 0.007)):
            pin(rk, pt, r, s * 0.0345, s * (0.038 if pt is not stay_top else 0.055), STEEL, metal, n=8)
    sw.tube([(pivot[0] - 0.05, pivot[1] - 0.008, -0.042), (pivot[0] - 0.05, pivot[1] - 0.008, 0.042)], (0.012, 0.010), c, paint, n=8,
            up=(1, 0, 0))                                                                              # the chainstay bridge
    pin(sw, rear, 0.007, -0.089, 0.089, BLACK, metal, n=6)
    pin(rk, eye, 0.006, -0.0275, 0.0275, STEEL, metal, n=6)
    # the shock: its eyelet and air can hang from the rocker; the damper body stands on the mount
    E, M = np.array(eye), np.array(mount)
    L = float(np.linalg.norm(M - E))
    a = (M - E) / L
    S = lambda t: v3(E + a * t)
    pin(sh, eye, 0.0125, -0.011, 0.011, BLACK, metal)
    sh.tube([S(0.004), S(0.014), S(0.028)], [0.014, 0.020, 0.0215], BLACK, metal, n=12, caps=("flat", None))
    sh.tube([S(0.028), S(0.033), S(0.068), S(0.073), S(0.108), S(0.113)], [0.0235, 0.0265, 0.0265, 0.025, 0.025, 0.021], BLACK, carbon,
            n=14, caps=("flat", "flat"))
    sh.tube([S(0.113), S(0.118)], 0.0185, DARK_STEEL, metal, n=12, caps=(None, "flat"))                # the seal head
    sh.tube([S(0.016)[:2] + (0.018,), S(0.016)[:2] + (0.03,)], 0.008, GOLD, metal, n=8, up=(0, 1, 0), caps=(None, "flat"))   # rebound dial
    sh.box(S(0.022)[:2] + (-0.024,), (0.007, 0.024, 0.006), DARK_STEEL, metal, rot=rot_z(math.atan2(a[1], a[0]) + 0.5))   # lockout lever
    Mt = lambda t: v3(M - a * t)
    dm.tube([Mt(0.112), Mt(0.02)], 0.0155, GOLD, metal, n=12)                                         # the damper body, mostly in the can
    dm.tube([Mt(0.022), Mt(0.016), Mt(0.005)], [0.0165, 0.018, 0.014], BLACK, metal, n=12, caps=("flat", "flat"))
    pin(p, mount, 0.0125, -0.011, 0.011, BLACK, metal)
    pin(p, mount, 0.006, -0.021, 0.021, STEEL, metal, n=8)
    d0, d1 = np.array(dt[9]), np.array(dt[10])
    dn = norm(d0 - d1)                                         # along the down tube there
    foot = d1 + dn * float(np.dot(M - d1, dn))
    for s in (-1, 1):
        plate(p, [(M[0], M[1], 0.014), (*(foot + dn * 0.02), 0.014), (*(foot + dn * 0.065), 0.014)], s * 0.012, s * 0.018, c, paint, n=12)
    # ---- the fork: crown, gold stanchions, chunky lowers with their arch over the tyre
    axle = np.array(b.front)
    crown = np.array(hb) - 0.016 * u
    leg_bot = axle - 0.014 * nfw - 0.028 * u
    along = lambda t, fwd=0.0: leg_bot + u * t + nfw * fwd
    crown_t = float(np.dot(crown - leg_bot, u))                # the crown, up the legs
    up3 = tuple(u) + (0,)
    f.tube([v3(crown + 0.030 * nfw, -0.066), v3(crown + 0.022 * nfw, -0.036), v3(crown + 0.004 * nfw, 0), v3(crown + 0.022 * nfw, 0.036),
            v3(crown + 0.030 * nfw, 0.066)], [(0.020, 0.0115), (0.022, 0.012), (0.029, 0.0125), (0.022, 0.012), (0.020, 0.0115)], BLACK,
           carbon, n=10, rings=11, up=up3, exp=3.0)
    f.tube([v3(crown - 0.013 * u), v3(crown + 0.013 * u)], 0.0285, BLACK, carbon, n=12, caps=("flat", "flat"))
    low_top = crown_t - 0.013 - 0.133                          # the lowers come up 0.122 at full travel: to just under the crown
    for s in (-1, 1):
        z = s * 0.066
        f.tube([v3(along(crown_t - 0.013), z), v3(along(crown_t + 0.013), z)], 0.0235, BLACK, carbon, n=12, caps=("flat", "flat"))
        f.tube([v3(along(crown_t + 0.013), z), v3(along(crown_t + 0.018), z)], 0.013, DARK_STEEL if s < 0 else GOLD, metal, n=8,
               caps=(None, "flat"))                                                                    # air cap, damper dial
        f.tube([v3(along(crown_t - 0.012), z), v3(along(0.17), z)], 0.0175, GOLD, metal, n=12)
        lw.tube([v3(along(low_top), z), v3(along(low_top - 0.007), z)], [0.0205, 0.0215], DARK_STEEL, metal, n=12, caps=("flat", None))   # wiper
        lw.tube([v3(along(low_top - 0.007), z), v3(along(low_top - 0.012), z), v3(along(0.30), z), v3(along(0.2), z), v3(along(0.07), z),
                 v3(along(0.0), z)], [0.0235, 0.0245, 0.0245, 0.0225, 0.021, 0.019], BLACK, carbon, n=12, caps=("flat", "round"))
        lw.box(v3(axle, z), (0.046, 0.046, 0.022), BLACK, carbon, rot=rot_z(math.atan2(u[1], u[0])))           # dropout
    t0 = low_top - 0.042
    arch = [v3(along(t0, 0.012), -0.066), v3(along(t0 + 0.026, 0.03), -0.058), v3(along(t0 + 0.064, 0.038), -0.03),
            v3(along(t0 + 0.068, 0.038), 0), v3(along(t0 + 0.064, 0.038), 0.03), v3(along(t0 + 0.026, 0.03), 0.058), v3(along(t0, 0.012), 0.066)]
    lw.tube(arch, [(0.019, 0.012), (0.018, 0.012), (0.015, 0.0115), (0.014, 0.0115), (0.015, 0.0115), (0.018, 0.012), (0.019, 0.012)],
            BLACK, carbon, n=8, rings=15, up=tuple(nfw) + (0,), exp=3.2)
    pin(lw, b.front, 0.008, -0.08, 0.08, BLACK, metal, n=8)
    # a long dropper post and the saddle
    clamp = np.array(st) + sa * ((b.saddle_top - 0.025 - st[1]) / sa[1])     # straight up the seat tube's axis to the rails
    post = lambda t: v3(lerp(st, clamp, t))
    p.tube([post(-0.006), post(0.03)], 0.0235, BLACK, carbon, n=10, caps=("flat", "flat"))
    p.tube([post(0.0), post(0.42)], 0.0175, BLACK, carbon, n=10, caps=(None, "flat"))
    p.tube([post(0.42), post(1.0)], 0.014, DARK_STEEL, metal, n=10)
    p.box((clamp[0] - 0.0015, clamp[1] - 0.006, 0), (0.05, 0.018, 0.05), BLACK, carbon)
    saddle(p, b.saddle_x, b.saddle_top)
    # headset cover, a spacer, a short stem, a wide riser bar, grips, brake levers
    f.tube([v3(H(0.0)), v3(H(0.003)), v3(H(0.006))], [0.028, 0.025, 0.0195], BLACK, metal, n=12)
    f.tube([v3(H(0.006)), v3(H(0.015))], 0.0185, DARK_STEEL, metal, n=10)
    f.tube([v3(H(0.015)), v3(H(0.055))], 0.021, BLACK, carbon, n=12, caps=("flat", "flat"))
    f.tube([v3(H(0.055)), v3(H(0.057))], 0.009, STEEL, metal, n=8, caps=(None, "flat"))
    bx, by = b.bar
    f.tube([v3(H(0.035) + 0.01 * nfw), v3((bx - 0.004, by - 0.001))], [(0.0165, 0.019), (0.0165, 0.022)], BLACK, carbon, n=10, exp=3.4,
           caps=("flat", "flat"))
    f.box((bx + 0.01, by + 0.004, 0), (0.012, 0.042, 0.05), BLACK, carbon, rot=rot_z(math.atan2(nfw[1], nfw[0])))       # the faceplate
    gx, gy = b.grip
    for s in (-1, 1):
        f.tube([(bx, by, 0), (bx, by, s * 0.05), (bx - 0.004, by + 0.012, s * 0.11), (gx + 0.006, gy - 0.004, s * 0.19),
                (gx + 0.002, gy, s * 0.26), (gx - 0.003, gy, s * 0.285)], [0.0159, 0.0159, 0.013, 0.0115, 0.0115, 0.0115], BLACK, carbon,
               n=8, rings=14, up=(0.7, 0.7, 0))
        f.tube([(gx - 0.002, gy, s * 0.275), (gx - 0.008, gy, s * 0.39)], 0.0165, BLACK, BR["grip"], n=10, up=(0.7, 0.7, 0),
               caps=("flat", "flat"))
        f.tube([(gx - 0.008, gy, s * 0.388), (gx - 0.008, gy, s * 0.393)], 0.0175, c, paint, n=10, up=(0.7, 0.7, 0), caps=(None, "flat"))
        f.box((gx + 0.012, gy - 0.008, s * 0.245), (0.03, 0.03, 0.016), BLACK, carbon)                     # lever clamp, reservoir
        f.tube([(gx + 0.02, gy - 0.012, s * 0.245), (gx + 0.058, gy - 0.02, s * 0.262), (gx + 0.066, gy - 0.024, s * 0.3),
                (gx + 0.064, gy - 0.026, s * 0.35)], [(0.006, 0.005), (0.006, 0.005), (0.005, 0.0045), (0.005, 0.0045)], DARK_STEEL, metal,
               n=6, rings=8, up=(0, 1, 0), caps=("round", "round"))
    f.box((gx + 0.004, gy - 0.026, 0.225), (0.03, 0.02, 0.03), BLACK, carbon)                              # the shifter, on the right
    # brakes, drivetrain
    cal = axle - 0.014 * nfw + 0.075 * u - 0.036 * nfw
    caliper(lw, cal, math.atan2(u[1], u[0]), -0.052)
    caliper(sw, (rear[0] + 0.076, rear[1] + 0.041), math.radians(118), -0.052)                          # on the chainstay
    cassette(sw, b)
    derailleur(sw, b)
    chain(sw, b)
    return p, f, lw, sw, ss, rk, sh, dm


def wheel(bike):
    """One wheel about its axle (Z), used at both ends: tyre, rim, hub,
    spokes, and a brake rotor on the left."""
    mtb = bike.mtb
    p = Part("mtb_wheel" if mtb else "bike_wheel", "bike")
    n = 48
    R = bike.wheel_r
    if mtb:
        rs, rc, half = 0.029, R - 0.006 - 0.029, 125
    else:
        rs, rc, half = 0.0138, R - 0.0138, 128
    ph = np.radians(np.linspace(-half, half, 13))
    tyre = np.stack([rc + rs * np.cos(ph), rs * np.sin(ph) * (1.0 if mtb else 0.95)], axis=1)
    p.revolve(tyre, TYRE, BR["tyre_mtb" if mtb else "tyre_road"], n=n, urep=n, vrep=1.0)
    bead_r, bead_z = tyre[0, 0], abs(tyre[0, 1])
    if mtb:
        rim = [(bead_r + 0.004, bead_z + 0.002), (bead_r - 0.004, bead_z + 0.003), (bead_r - 0.016, bead_z - 0.004), (bead_r - 0.022, 0.006)]
    else:
        rim = [(bead_r + 0.003, bead_z + 0.0015), (bead_r - 0.006, bead_z + 0.002), (bead_r - 0.026, bead_z - 0.002),
               (bead_r - 0.042, 0.0045)]
    prof = [(r, -z) for r, z in rim] + [(r, z) for r, z in rim[::-1]]
    rim_in = rim[-1][0]

    def decal(i, a, cen):                                    # three pale blocks on each side, so the spin shows
        side = i in ((1, 5) if not mtb else (1, 5))
        on = any(abs((a - m + 0.5) % 1.0 - 0.5) < 0.055 for m in (0.25, 0.5833, 0.9167))
        return WHITE if side and on else RIM
    p.revolve(prof, decal, BR["carbon"], n=n)
    # hub: a barrel between two flanges, end caps
    fz, fr, hw = (0.036, 0.026, 0.052) if mtb else (0.032, 0.021, 0.05)
    hub = [(0.0, -hw), (0.010, -hw), (0.010, -fz - 0.004), (fr, -fz - 0.002), (fr, -fz + 0.002), (0.013, -fz + 0.008), (0.012, 0),
           (0.013, fz - 0.008), (fr, fz - 0.002), (fr, fz + 0.002), (0.010, fz + 0.004), (0.010, hw), (0.0, hw)]
    p.revolve(hub, HUB, BR["metal"], n=14)
    # spokes, crossed: each leaves its flange a way round from where it meets the rim
    spokes = 28 if mtb else 24
    w = 0.0013 if not mtb else 0.0014
    for k in range(spokes):
        a = 2 * math.pi * (k + 0.5) / spokes
        side = 1 if k % 2 else -1
        lead = (1 if (k // 2) % 2 else -1) * 1.15
        h = np.array([fr * 0.9 * math.cos(a + lead), fr * 0.9 * math.sin(a + lead), side * fz])
        r = np.array([(rim_in + 0.002) * math.cos(a), (rim_in + 0.002) * math.sin(a), side * 0.003])
        d = norm(r - h)
        e1 = norm(np.cross(d, (0, 0, 1)))
        e2 = np.cross(d, e1)
        for e in (e1, e2):
            p.quad([h - e * w, h + e * w, r + e * w, r - e * w], STEEL, BR["metal"], outward=np.cross(d, e),
                   uv=[(0.4, 0), (0.6, 0), (0.6, 1), (0.4, 1)], double=True)
    card(p, (0, 0, -(fz + 0.011)), bike.rotor_r, STEEL, BR["rotor"], double=True)
    p.tube([(rim_in + 0.004, 0, 0), (rim_in - 0.03, 0, 0)], 0.003, STEEL, BR["metal"], n=5, up=(0, 0, 1), caps=(None, "flat"))   # valve
    if mtb:
        # knobs: pairs and singles down the middle, a row on each shoulder
        m = 36
        knob = BR["rubber"]

        def block(a, phi, size, lift=0.0025):
            ca, sa = math.cos(a), math.sin(a)
            radial, tangent, zed = np.array([ca, sa, 0]), np.array([-sa, ca, 0]), np.array([0, 0, 1.0])
            out = math.cos(phi) * radial + math.sin(phi) * zed
            across = -math.sin(phi) * radial + math.cos(phi) * zed
            rot = np.stack([tangent, out, across], axis=1)
            cen = (rc * radial) + out * (rs + lift)
            p.box(cen, size, TYRE, knob, rot=rot, taper=(0.82, 0.82), skip=("-y",))
        for k in range(m):
            a = 2 * math.pi * k / m
            if k % 2 == 0:
                block(a, 0.0, (0.02, 0.0065, 0.022))
            else:
                for s in (-1, 1):
                    block(a, s * 0.36, (0.018, 0.0065, 0.011))
            block(a + math.pi / m, 1.02, (0.02, 0.007, 0.012))
            block(a + math.pi / m, -1.02, (0.02, 0.007, 0.012))
    return p


def crank(mtb=False):
    """Cranks and the chainring at the bottom bracket; the right arm (+Z)
    points down, the left up. The mountain bike's has a small single ring."""
    p = Part("mtb_crank" if mtb else "bike_crank", "bike")
    card(p, (0, 0, 0.046), 0.068 if mtb else 0.097, RING, BR["chainring"], double=True)
    p.tube([(0, 0, -0.078), (0, 0, 0.078)], 0.013, BLACK, BR["metal"], n=10, up=(0, 1, 0))
    p.revolve([(0.0, 0.058), (0.02, 0.058), (0.03, 0.05), (0.03, 0.044)], BLACK, BR["carbon"], n=12)
    for s in (1, -1):                       # right arm down, left arm up
        z0, z1 = s * 0.068, s * 0.084
        p.tube([(0, s * 0.02, z0), (0, 0, z0 + s * 0.003), (0, -s * 0.085, (z0 + z1) / 2 + s * 0.003), (0, -s * 0.17, z1)],
               [(0.017, 0.010), (0.021, 0.011), (0.016, 0.0085), (0.0135, 0.008)], BLACK, BR["carbon"], n=10, rings=10, exp=2.8,
               caps=("round", "round"))
        p.tube([(0, -s * 0.17, z1), (0, -s * 0.17, s * 0.1)], 0.0075, STEEL, BR["metal"], n=8, up=(0, 1, 0), caps=(None, "flat"))
    return p


def pedal(mtb):
    p = Part("mtb_pedal" if mtb else "bike_pedal", "bike")
    if mtb:
        # a flat pedal: a frame round the axle, pins proud of it
        for x in (-0.042, 0.042):
            p.box((x, 0, 0), (0.016, 0.016, 0.1), MTB_PEDAL, BR["metal"], taper=(0.8, 0.96))
        for z in (-0.045, 0.045):
            p.box((0, 0, z), (0.1, 0.014, 0.01), MTB_PEDAL, BR["metal"])
        p.tube([(0, 0, -0.05), (0, 0, 0.05)], [(0.014, 0.0085)] * 2, BLACK, BR["metal"], n=8, up=(0, 1, 0), caps=("flat", "flat"))
        for x in (-0.042, 0.042):
            for z in (-0.036, 0.0, 0.036):
                for s in (-1, 1):
                    p.tube([(x, s * 0.007, z), (x, s * 0.0155, z)], [0.003, 0.0018], STEEL, BR["metal"], n=4, up=(0, 0, 1),
                           caps=(None, "flat"))
    else:
        # a clipless road pedal: a wedge of a body round the axle, a steel plate on top
        p.tube([(-0.036, -0.001, 0), (-0.02, 0.0, 0), (0.02, 0.0, 0), (0.046, -0.002, 0)],
               [(0.004, 0.02), (0.0075, 0.031), (0.0075, 0.033), (0.003, 0.022)], BLACK, BR["carbon"], n=10, rings=8, exp=3.0,
               caps=("round", "round"))
        p.box((0.008, 0.0071, 0), (0.04, 0.0012, 0.05), STEEL, BR["metal"])
        p.tube([(0, 0, -0.036), (0, 0, 0.036)], 0.0068, DARK_STEEL, BR["metal"], n=8, up=(0, 1, 0), caps=("flat", "flat"))
    return p


# ================================================================ the riders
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
    low wedge of flat planes and hard creases, highest behind the crown and
    falling forward into a long peak that carries its line on; a dark lower
    band that steps down over the temples and drops deep behind the ears to
    a broad squared tail; and a few big sharp-edged vents cut down to the
    dark liner: under the peak, along the top, along each side, and across
    the back."""
    shell, pad = RR["shell"], RR["pad"]
    # stations from the brow to the tail: x, the crown's height, half the width, the height of the widest line, the rim
    ctl = np.array(MTB_HELMET)
    ns = 2 * len(ctl) - 1
    st = np.stack([np.interp(np.linspace(0, len(ctl) - 1, ns), np.arange(len(ctl)), ctl[:, k]) for k in range(5)], axis=1)
    # across the shell from the middle of the crown out to the widest line: a flat top, two chamfers, a steep side
    sec = np.array([[0, 1.0], [0.34, 0.985], [0.62, 0.90], [0.86, 0.66], [0.97, 0.36], [1.0, 0.0]])
    arc = np.hstack([0, np.cumsum(np.linalg.norm(np.diff(sec * (0.1, 0.085), axis=0), axis=1))])
    arc /= arc[-1]
    # columns from the middle outwards: (how far across, which vent's floor it is or None)
    half = [(0.0, None), (0.09, None), (0.09, 0), (0.27, 0), (0.27, None), (0.50, None), (0.70, None), (0.70, 1), (0.87, 1), (0.87, None),
            (1.0, None), ("rim", None), ("lip", None)]
    cut = [set(range(3, 7)) | set(range(9, 16)) | set(range(18, 21)), set(range(9, 15))]     # the stations each vent is cut at
    deep = (0.013, 0.012)
    nh = len(half)
    R = np.zeros((ns, nh, 3))
    for i, (x, top, w, belt, rim) in enumerate(st):
        fan = 0.86 + 0.2 * i / (ns - 1)                        # the vents spread as they sweep back
        for j, (q, ch) in enumerate(half[:-2]):
            qq = min(q * fan, 1.0) if q < 1 else 1.0
            zn, yn = np.interp(qq, arc, sec[:, 0]), np.interp(qq, arc, sec[:, 1])
            pt = np.array([x, belt + (top - belt) * yn, w * zn])
            if ch is not None and i in cut[ch]:
                pt = pt - norm(np.array([0.0, pt[1] - 0.01, pt[2]])) * deep[ch]
            R[i, j] = pt
        tuck = float(np.interp(x, [-0.117, -0.075, -0.04, -0.03], [0.010, 0.008, 0.006, 0.0]))        # the tail tucks in under itself
        R[i, -2] = (x + tuck, rim, w * 0.955)
        R[i, -1] = (x + tuck, rim + 0.002, w * 0.84)           # and a lip under the rim
    G = np.concatenate([R[:, :0:-1] * np.array([1, 1, -1]), R], axis=1)      # (stations, right across the shell, 3)
    meta = half[:0:-1] + half
    place = lambda P: np.asarray(P) @ Rh.T + hc

    def colour(i, j):
        (qa, ca), (qb, cb) = meta[j], meta[j + 1]
        if "lip" in (qa, qb):
            return BLACK
        if "rim" in (qa, qb):
            return PEAK                                        # the lower band
        if ca is not None and ca == cb and (i in cut[ca] or i + 1 in cut[ca]):
            return BLACK                                       # a vent's floor
        if i in (21, 22) and isinstance(qa, float) and isinstance(qb, float) and max(qa, qb) <= 0.27:
            return BLACK                                       # the exhaust port across the tail
        return HELMET
    p.grid(place(G), lambda i, j, c: HELMET if colour(i, j) == HELMET else None, shell, flip=False, flat=True)
    p.grid(place(G), lambda i, j, c: None if colour(i, j) == HELMET else colour(i, j), pad, flip=False, flat=True)
    for row, nx in ((0, 1.0), (ns - 1, -1.0)):                 # the brow's face and the tail's
        ring = G[row, 2:-2]
        p.fan(place(ring.mean(0)), place(ring), np.array([nx, 0, 0]) @ Rh.T, HELMET, shell)
        band = np.array([G[row, 1], G[row, 2], G[row, -3], G[row, -2]])
        p.quad(place(band), PEAK, pad, outward=np.array([nx, 0, 0]) @ Rh.T)
    # the retention cradle under the tail: a band round the back of the head and its dial
    p.tube(place([(-0.062, -0.030, -0.070), (-0.090, -0.050, -0.040), (-0.099, -0.054, 0), (-0.090, -0.050, 0.040), (-0.062, -0.030, 0.070)]),
           [(0.0025, 0.007)] * 5, BLACK, pad, n=4, rings=9, up=tuple(np.array([0, 1.0, 0]) @ Rh.T))
    p.tube(place([(-0.098, -0.054, 0), (-0.108, -0.056, 0)]), 0.011, BLACK, pad, n=8, caps=(None, "flat"))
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
    o, n_ = both(outer), both(inner)
    rows = []
    for t in (0.0, 0.45, 0.74, 1.0):
        xz = n_ + (o - n_) * t
        y = 0.125 - 0.25 * (xz[:, 0] - 0.085) - 0.055 * (xz[:, 1] / 0.108) ** 2
        # its back edge sits on the shell, its underside sunk into it; from there it eases out onto its own line
        bed = np.array([surface(x, z) for x, z in n_]) + 0.003 - (0.125 - 0.25 * (n_[:, 0] - 0.085) - 0.055 * (n_[:, 1] / 0.108) ** 2)
        hug = np.maximum((1 - t) ** 2, np.array([1.0, 0.55] + [0.0] * (len(xz) - 4) + [0.55, 1.0]))     # the ends lie along the shell's sides
        rows.append(np.stack([xz[:, 0], y + bed * hug, xz[:, 1]], axis=1))
    for s_ in (-1, 1):                                         # the bolt through each end into the shell's side
        e = rows[0][0 if s_ < 0 else -1]
        p.tube(place([(e[0] + 0.014, e[1] + 0.002, s_ * 0.090), (e[0] + 0.014, e[1] + 0.002, s_ * 0.0995)]), 0.006, BLACK, pad, n=8,
               up=(0, 1, 0), caps=("flat", "flat"))
    top = np.array(rows)
    thick = np.array([0, 0.009, 0])
    under = top - thick
    slots = (2, 7)
    slot = lambda i, j, c: None if i == 1 and j in slots else HELMET
    p.grid(place(top), slot, shell, flip=True, flat=True)
    p.grid(place(under), slot, shell, flip=False, flat=True)
    p.grid(place([top[-1], under[-1]]), HELMET, shell, flat=True)                      # its outer edge
    p.grid(place([top[0], under[0]]), HELMET, shell, flat=True)                        # the edge facing the shell
    for col in (0, top.shape[1] - 1):                                                  # and its two ends
        p.grid(place([top[:, col], under[:, col]]), HELMET, shell, flat=True)
    for j in slots:                                                                    # the slots' walls
        loop = np.array([top[1, j], top[1, j + 1], top[2, j + 1], top[2, j]])
        p.grid(place([loop, loop - thick]), HELMET, shell, wrap=True, flat=True)


# The trail helmet's stations from brow to tail: x, the crown's height, half the width, the height of the widest line, the rim
# (metres from the middle of the head).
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
    rad = [(0.048, 0.138), (0.082, 0.164), (0.100, 0.166), (0.104, 0.160), (0.104, 0.152), (0.108, 0.158), (0.112, 0.168),
           (0.112, 0.180), (0.100, 0.188), (0.076, 0.135), (0.054, 0.068)]
    shorts_c = BAGGY if mtb else SHORTS
    p.tube([v3(q) for q in spine[:5]], [(a * (1.06 if mtb else 1), b * (1.05 if mtb else 1)) for a, b in rad[:5]], shorts_c,
           RR["baggy"] if mtb else lycra, n=20, rings=9, section=torso_section, theta0=math.pi, caps=("round", None))
    jr = [(a * loose + 0.004, b * loose + 0.004) for a, b in rad[3:]]
    jr[-2] = rad[-2]
    jr[-1] = rad[-1]
    n = 24

    def jersey(s, a, cen):
        j = int(a * n)
        back = 0.25 < a < 0.75
        if s < 0.42:                                           # the hem
            return TRIM if back else TRIM_D
        if s > 6.55:                                           # the collar
            return TRIM_D
        if 3.2 < s < 3.55 and not mtb:                         # a band round the chest and back
            return TRIM if back else TRIM_D
        if j in (3, 4, 5, 18, 19, 20):                         # panels down the sides
            return KIT_D
        return KIT
    if mtb:
        p.tube([v3(q) for q in spine[3:]], jr, jersey, RR["baggy"], n=n, rings=20, section=torso_section, theta0=math.pi)
    else:
        p.tube([v3(q) for q in spine[3:]], jr, jersey, RR["torso"], n=n, rings=20, section=torso_section, theta0=math.pi,
               uv_v=[0.985, 0.9, 0.72, 0.52, 0.33, 0.17, 0.06, 0.012])
    # ---- neck and head
    tilt = math.radians(8 if mtb else 14)
    Rh = rot_z(-tilt)
    top = np.array(spine[-1])
    back = norm(np.array(spine[-1]) - np.array(spine[-2]))
    hc = np.array([top[0] + (0.085 if mtb else 0.105), top[1] + (0.135 if mtb else 0.115), 0.0])
    loc = lambda q: hc + Rh @ np.array(q, float)
    hr = (0.097, 0.118, 0.079)
    p.tube([v3(top - back * 0.03), v3(top + back * 0.02), loc((-0.022, -0.065, 0)), loc((-0.012, -0.03, 0))],
           [(0.056, 0.058), (0.052, 0.054), (0.05, 0.05), (0.05, 0.05)], SKIN, skin, n=12, rings=7)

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
    p.blob(hc, hr, lambda q, cen: None if hairy(q) else SKIN, RR["face"], nu=18, nv=13, rot=Rh, deform=head_shape, uvfn=face_uv,
           theta0=-math.pi)
    p.blob(hc, hr, lambda q, cen: HAIR if hairy(q) else None, RR["hair"], nu=18, nv=13, rot=Rh, deform=head_shape, theta0=-math.pi)
    p.tube([loc((0.078, 0.022, 0)), loc((0.098, -0.008, 0)), loc((0.094, -0.024, 0))], [(0.008, 0.009), (0.011, 0.014), (0.008, 0.012)],
           SKIN, skin, n=6, rings=5, caps=("round", "round"))                                         # nose
    for s in (-1, 1):
        p.blob(loc((-0.008, -0.004, s * 0.078)), (0.014, 0.03, 0.008), SKIN, skin, nu=8, nv=5, rot=Rh @ rot_z(0.25))   # ears
    # the mouth, closed: two lips a shade darker than the skin, the upper one thinner and dipped in the middle,
    # the lower one fuller, with the dark line where they meet set back between them
    up_y = tuple(Rh @ np.array([0, 1.0, 0]))
    lip_x = lambda z: 0.0885 - 0.0105 * (z / 0.026) ** 2                # the face's curve across the mouth
    zs = (-0.026, -0.017, -0.007, 0.0, 0.007, 0.017, 0.026)
    p.tube([loc((lip_x(z) - 0.0005, -0.0495 + (0.0012 if abs(z) == 0.007 else -0.0012 * (abs(z) > 0.02)), z)) for z in zs],
           [(0.0012, 0.002), (0.0027, 0.0036), (0.0034, 0.0044), (0.0028, 0.004), (0.0034, 0.0044), (0.0027, 0.0036), (0.0012, 0.002)],
           LIP, skin, n=6, rings=13, up=up_y, caps=("round", "round"))
    zl = (-0.022, -0.012, 0.0, 0.012, 0.022)
    p.tube([loc((lip_x(z) - 0.0015, -0.0575 + 0.0018 * (z / 0.022) ** 2, z)) for z in zl],
           [(0.0014, 0.002), (0.0038, 0.0042), (0.0045, 0.0048), (0.0038, 0.0042), (0.0014, 0.002)], LIP, skin, n=6, rings=9, up=up_y,
           caps=("round", "round"))
    p.tube([loc((lip_x(z) - 0.0025, -0.0533 - 0.0008 * (abs(z) > 0.02), z)) for z in zs], [(0.0016, 0.002)] * 7, MOUTH, skin, n=4, rings=7,
           up=up_y, caps=("round", "round"))
    # ---- helmet: a shell from the crown down to a rim, lower at the back, with a dark lip under it
    if mtb:
        mtb_helmet(p, hc, Rh)
    else:
        hm_c = np.array([-0.012, 0.016, 0.0])
        hm_r = np.array([0.132, 0.114, 0.101])
        nu, nv = 24, 9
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
        p.grid(shell, lambda i, j, cen: accent if i >= nv - 2 else HELMET, RR["helmet"], wrap=True, uv=np.array(uvs))
        p.grid(np.array([rows[-1], lip]) @ Rh.T + hc, BLACK, RR["pad"], wrap=True)
    # ---- sunglasses: a wrapped lens, arms back to the ears
    if mtb:
        # a shield: one thin lens wrapped close round the face from temple to temple, its top edge just under the brow,
        # cut away over the nose and tapering to a point at each end; a thin bar along its brow
        amax = np.radians(70)
        ga = np.radians(np.linspace(-70, 70, 15))
        w = np.abs(ga) / amax
        y_top = 0.038 - 0.007 * w ** 2
        y_bot = -0.012 + 0.017 * np.exp(-(ga / 0.15) ** 2) + 0.030 * w ** 2.6

        def lens_row(t, out=0.0):
            yy = y_top + (y_bot - y_top) * t
            e = np.sqrt(np.maximum(1 - (yy / hr[1]) ** 2, 0))
            k = 1.0 + 0.045 * np.sin(math.pi * min(t, 1.0)) + 0.02 * t          # bowed out a little down its middle
            return np.stack([(hr[0] * e * k + 0.006 + out) * np.cos(ga) - 0.004, yy, (hr[2] * e * k + 0.008 + out) * np.sin(ga)], axis=1)
        gl = [lens_row(t) for t in (0.0, 0.3, 0.65, 1.0)]
        p.grid(np.array(gl) @ Rh.T + hc, lambda i, j, cen: LENS_EDGE if i == 2 else LENS, RR["lens"])
        brow = [lens_row(-0.07, 0.0015), lens_row(0.05, 0.0015)]
        p.grid(np.array(brow) @ Rh.T + hc, BLACK, RR["pad"], flip=False)
        for s in (-1, 1):                                      # slim arms back over the ears, under the straps
            tip = gl[0][0 if s < 0 else -1]
            p.tube([loc(tuple(tip + (0.002, -0.002, 0))), loc((0.0, 0.026, s * 0.084)), loc((-0.022, 0.020, s * 0.083))],
                   [(0.0035, 0.0012), (0.003, 0.0012), (0.0025, 0.0012)], BLACK, RR["pad"], n=4, rings=5, up=(0, 0, 1))
    else:
        ga = np.radians(np.linspace(-78, 78, 13))
        gl = []
        for yy, k in ((0.040, 1.0), (0.014, 1.045), (-0.012, 1.02)):
            notch = 0.012 * np.exp(-(ga / 0.16) ** 2) if yy < 0 else 0.0
            e = math.sqrt(max(1 - (yy / hr[1]) ** 2, 0))
            gl.append(np.stack([(hr[0] * 1.0 * e * k + 0.006) * np.cos(ga) - 0.004, yy + notch + 0 * ga, (hr[2] * e * k + 0.008) * np.sin(ga)],
                               axis=1))
        p.grid(np.array(gl) @ Rh.T + hc, LENS, RR["lens"])
    for s in (-1, 1):
        if not mtb:
            q = [loc((0.02, 0.036, s * 0.088)), loc((-0.03, 0.03, s * 0.086)), loc((-0.03, 0.022, s * 0.086)), loc((0.02, 0.024, s * 0.088))]
            p.quad(q, BLACK, RR["pad"], outward=(0, 0, s))
        p.tube([loc((-0.005, 0.01, s * 0.083)), loc((0.012, -0.06, s * 0.07)), loc((0.035, -0.112, s * 0.03)), loc((0.04, -0.118, 0))],
               [(0.0015, 0.006)] * 4, BLACK, RR["pad"], n=4, rings=6, up=(0, 0, 1))                    # strap
        if mtb:                                                # and the one from behind the ear to the buckle
            p.tube([loc((-0.062, 0.0, s * 0.08)), loc((-0.02, -0.04, s * 0.076)), loc((0.012, -0.06, s * 0.071))], [(0.0015, 0.006)] * 3, BLACK,
                   RR["pad"], n=4, rings=5, up=(0, 0, 1))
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
            f1, f2 = G + (0.021, 0.02, 0), G + (0.03, -0.012, 0)
            hint = (-0.35, -0.45, s * 1.0)
        else:
            G = np.array([bike.hood[0], bike.hood[1], s * bike.hand_z])
            H = G + (-0.008, 0.03, 0)
            W = H + (-0.07, 0.034, s * 0.004)
            f1, f2 = G + (0.03, 0.024, 0), G + (0.05, -0.015, 0)
            hint = (-0.5, -0.6, s * 0.6)
        E = two_bone(S, W, 0.285, 0.255, hint)
        cuff0, cuff1 = (2.55, 2.9) if mtb else (1.75, 2.1)

        @zones(["baggy" if mtb else "lycra", "skin"])
        def arm(t, a, cen):
            if t < cuff0:
                return (KIT, "baggy" if mtb else "lycra")
            if t < cuff1:
                return (TRIM if 0.0 < a < 0.5 else TRIM_D, "baggy" if mtb else "lycra")
            return (SKIN, "skin")
        slv = 0.004 if not mtb else 0.012
        arm_r = [0.06, 0.053, 0.045, 0.039, 0.043, 0.035, 0.0285]
        arm_r = [r + (slv if i <= (2 if not mtb else 3) else 0) for i, r in enumerate(arm_r)]
        zoned(q.tube, arm, RR, path=[S, lerp(S, E, 0.35), lerp(S, E, 0.7), E, lerp(E, W, 0.3), lerp(E, W, 0.7), W], radii=arm_r,
              n=12, rings=20, up=(0, 0.2, 1), caps=("round", None))
        # the hand: the flat of it on the bar, the fingers curled over and round
        glove = BLACK

        def hand(t, a, cen):
            if mtb:
                return glove
            return glove if t < 2.3 else SKIN
        q.tube([W, lerp(W, H, 0.55), H, f1, f2], [(0.024, 0.03), (0.019, 0.04), (0.018, 0.043), (0.016, 0.042), (0.012, 0.038)], hand,
               RR["glove"], n=12, rings=10, up=(0, 0, 1), caps=(None, "round"), uv_v=[0.1, 0.3, 0.5, 0.75, 1.0])
        q.tube([H + (-0.02, -0.004, -s * 0.032), H + (0.008, -0.03, -s * 0.045), H + (0.036, -0.042, -s * 0.036)], [0.012, 0.011, 0.009],
               glove if mtb else SKIN, RR["glove"] if mtb else skin, n=6, rings=5, caps=("round", "round"))      # thumb
    return p, arms[1], arms[-1]


def thigh(mtb):
    """From the hip (the origin) down -Y to the knee, 0.44 m. The front is +X."""
    p = Part("mtb_thigh" if mtb else "rider_thigh", "rider")
    path = [(0, 0.0, 0), (0.012, -0.08, 0), (0.017, -0.2, 0), (0.012, -0.32, 0), (0.004, -0.40, 0), (0, -0.44, 0)]
    rad = [(0.083, 0.080), (0.087, 0.082), (0.077, 0.071), (0.064, 0.059), (0.054, 0.052), (0.050, 0.050)]
    if mtb:
        rad = [(a + (0.01 if i < 4 else 0.004), b + (0.01 if i < 4 else 0.004)) for i, (a, b) in enumerate(rad)]

        @zones(["baggy", "pad"])
        def zone(s, a, cen):
            return (BAGGY, "baggy") if s < 3.45 else (BLACK, "pad")
    else:
        rad = [(a + (0.002 if i < 3 else 0), b + (0.002 if i < 3 else 0)) for i, (a, b) in enumerate(rad)]

        @zones(["lycra", "skin"])
        def zone(s, a, cen):
            if s < 2.45:
                return (SHORTS, "lycra")
            if s < 2.75:
                return (GRIPPER, "lycra")
            return (SKIN, "skin")
    zoned(p.tube, zone, RR, path=path, radii=rad, n=14, rings=18, up=(0, 0, 1), caps=("round", "round"))
    return p


def shin(mtb):
    """From the knee (the origin) down -Y to the ankle, 0.45 m: the calf behind (-X)."""
    p = Part("mtb_shin" if mtb else "rider_shin", "rider")
    path = [(0, 0.0, 0), (-0.005, -0.06, 0), (-0.014, -0.14, 0), (-0.011, -0.25, 0), (-0.003, -0.36, 0), (0, -0.4575, 0)]
    rad = [(0.050, 0.050), (0.052, 0.048), (0.057, 0.047), (0.046, 0.040), (0.034, 0.032), (0.032, 0.031)]
    if mtb:
        rad[0], rad[1] = (0.054, 0.054), (0.055, 0.052)

        @zones(["pad", "skin", "sock"])
        def zone(s, a, cen):
            if s < 1.05:
                return (BLACK, "pad")
            return (SKIN, "skin") if s < 2.9 else (MTB_SOCK, "sock")
    else:
        @zones(["skin", "sock"])
        def zone(s, a, cen):
            return (SKIN, "skin") if s < 3.55 else (WHITE, "sock")
    zoned(p.tube, zone, RR, path=path, radii=rad, n=12, rings=16, up=(0, 0, 1), caps=("round", None))
    return p


def foot(mtb):
    """A shoe from the ankle (the origin), level. The sole comes down to
    the pedal's top, 0.075 m below less the pedal's own height."""
    p = Part("mtb_foot" if mtb else "rider_foot", "rider")
    sock = MTB_SOCK if mtb else WHITE
    p.tube([(0, 0.04, 0), (0, 0.012, 0), (0.004, -0.025, 0)], [0.031, 0.0355, 0.036], sock, RR["sock"], n=10)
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

    @zones(["shoe", "sole"])
    def zone(s, a, cen):
        low = abs(a - 0.5) < 0.2
        return (under, "sole") if low else (upper, "shoe")

    def side_uv(P):
        Pw = np.concatenate([P, P[:, :1]], axis=1)
        return np.stack([(Pw[..., 0] + 0.1) / 0.3, np.clip((0.03 - Pw[..., 1]) / 0.1, 0, 1)], axis=-1)
    for name in zone.names:
        tube_uv(p, path, list(zip(ra, rb)), lambda *a, _n=name: (zone(*a)[0] if zone(*a)[1] == _n else None), RR[name],
                uvfn=side_uv if name == "shoe" else None, n=14, rings=14, section=section)
    if mtb:
        # a thick flat sole right along it
        p.tube([(-0.07, sole_y + 0.006, 0), (0.0, sole_y + 0.006, 0), (0.1, sole_y + 0.006, 0), (0.172, sole_y + 0.008, 0)],
               [(0.006, 0.031), (0.006, 0.042), (0.006, 0.048), (0.006, 0.034)], GUM, RR["sole"], n=10, rings=9, exp=4.0,
               caps=("round", "round"))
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
                 shin="rider_shin", foot="rider_foot", bike=ROAD, pedal_top=0.0125, bars=0.62, body_top=1.8),
    "mtb": dict(frame="mtb_frame", front="mtb_front", arms=("mtb_arm_r", "mtb_arm_l"), wheel="mtb_wheel", crank="mtb_crank", pedal="mtb_pedal", body="mtb_body", thigh="mtb_thigh",
                shin="mtb_shin", foot="mtb_foot", bike=MTB, pedal_top=0.0165, bars=0.72, body_top=1.85,
                moving=("mtb_lowers", "mtb_swing", "mtb_stays", "mtb_rocker", "mtb_shock", "mtb_damper")),
}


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
        want(lo[1] > 0.8 and 1.55 < hi[1] < s["body_top"], name + " body height")
        cols = parts[s["body"]].colours()
        for c in (KIT, TRIM, KIT_D, TRIM_D):
            want(c in cols, name + " body lacks kit colour %s" % (c,))
        total = T[s["frame"]] + T[s["front"]] + T[s["arms"][0]] + T[s["arms"][1]] + 2 * T[s["wheel"]] + T[s["crank"]] + 2 * T[s["pedal"]] + T[s["body"]] + 2 * T[s["thigh"]] + \
            2 * T[s["shin"]] + 2 * T[s["foot"]] + sum(T[n] for n in s.get("moving", ()))
        want(total <= 28000, name + " set is %d triangles" % total)
        s["total"] = total
    for n, p in parts.items():
        want(T[n] <= 12000, n + " over 12000 triangles")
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
        for a in ("rider", "bike"):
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
        preview.render_all(SETS, MODELS, TEX, PREVIEWS, quick="--quick" in args, extra=close)


if __name__ == "__main__":
    main()
