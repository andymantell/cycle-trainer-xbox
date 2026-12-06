"""The Cornish coast's working boats (the South West Coast Path's coves and harbours).

    python3 blender/coast.py -- assets/models                # with the bpy wheel
    python3 blender/coast.py -- assets/models fishingboat_1  # only the models whose names start so

    fishingboat_0   a half-decked crabber of 6.4 m, as they lie in Cadgwith, Porthleven and Newlyn: a deep wooden
                    hull with a straight stem and a transom, blue with a white top strake, a small white
                    wheelhouse aft, pots and fish boxes on deck, buoys hung along the rail
    fishingboat_1   an open clinker punt of 5.2 m, red with a white top strake: thwarts, bottom boards, an
                    outboard on the transom, oars along the thwarts, a pot, a box and a coil of rope aboard

Same conventions as biomes.py's sailing dinghies (boat_0, boat_1), which these stand in for at a harbour:
metres, Blender axes, Z up, the bow towards +X; they float, the waterline at z = 0 (the game's y = 0), the
keel about 0.45 m under it. No sails. Everything is made with the kit (kit.py): each face carries its own
painted-in light and shade.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0] if sys.argv[0].endswith(".py") else __file__)))
import bpy  # noqa: E402,F401
from mathutils import Vector  # noqa: E402
import kit as K  # noqa: E402
from biomes import save  # noqa: E402
from common import reset_scene  # noqa: E402
from kit import lit, tone  # noqa: E402

WHITE = "#eeece4"
WOOD = "#b08a5c"
DARK_WOOD = "#6e5236"
DECK = "#7d8a86"          # grey-green deck paint, worn
ANTIFOUL = "#7c342a"
ORANGE = "#f0762a"
PINK = "#ee5f8c"
NET = "#2c3a40"           # tarred netting on a pot
GLASS = "#34424e"
RUST = "#7a4a32"
IRON = "#3a3d42"


def shell(colour, rings):
    """A skin through open rings of points (K.loft closes each ring on itself: a lid from gunwale to gunwale)."""
    n = len(rings[0])
    for a, b in zip(rings, rings[1:]):
        K.add(colour, list(a) + list(b), [[k, k + 1, n + k + 1, n + k] for k in range(n - 1)])


class Hull:
    """A round-bilged wooden hull from its stations: (x, half beam, sheer height, draught), stern to bow. Each
    station's section is gunwale, the foot of the top strake, the waterline's paint line, the turn of the bilge, the
    garboard and the keel; the bow closes on the stem."""

    def __init__(self, stations, stem, strake=0.17):
        self.st, self.stem, self.strake = stations, stem, strake

    def at(self, x, k):
        """Station value k (1: half beam, 2: sheer, 3: draught) at x, between stations."""
        st = self.st
        if x <= st[0][0]:
            return st[0][k]
        for a, b in zip(st, st[1:]):
            if x <= b[0]:
                t = (x - a[0]) / (b[0] - a[0])
                return a[k] + (b[k] - a[k]) * t
        return st[-1][k]

    def section(self, s, inset=0.0, lift=0.0):
        x, b, sheer, d = s
        b = max(b - inset, 0.01)
        half = [(b, sheer), (b * 0.985, sheer - self.strake), (b * 0.93, 0.07), (b * 0.76, -0.18 * d / 0.45), (b * 0.34, -d * 0.8 + lift), (0.0, -d + lift)]
        if inset:  # the inside: no deeper than the bottom boards, which lie above the water (it would show in the boat)
            half = [(y, max(z, lift)) for y, z in half]
        return [Vector((x, -y, z)) for y, z in half] + [Vector((x, y, z)) for y, z in half[-2::-1]]

    def skin(self, paint):
        rings = [self.section(s) for s in self.st]
        x, top, foot = self.stem
        n = len(rings[0])
        zs = [top, top - self.strake, 0.07, -0.1, foot * 0.8, foot]
        rings.append([Vector((x, -0.02 if i < n // 2 else (0.02 if i > n // 2 else 0.0), zs[min(i, n - 1 - i)])) for i in range(n)])  # the stem
        shell(paint, rings)
        K.add(paint, rings[0], [list(range(n))[::-1]])  # the transom

    def lining(self, colour, inset=0.05, lift=0.03):
        """The inside of an open boat's planking, from the first station to the last."""
        rings = [self.section(s, inset, lift)[::-1] for s in self.st]
        shell(colour, rings)

    def rail(self, colour, r=0.04, out=0.0, dz=0.0):
        """A rubbing strake along each gunwale, round the bow."""
        for sg in (-1, 1):
            path = [(s[0], sg * (s[1] + out), s[2] + dz) for s in self.st] + [(self.stem[0] + 0.02, 0, self.stem[1] + dz)]
            K.tube(colour, path, r, n=3, caps=(True, False), up=(0, 0, 1))

    def deck(self, colour, x0, x1, drop, inset=0.06):
        """A deck from x0 to x1, `drop` below the gunwale."""
        xs = [x0] + [s[0] for s in self.st if x0 < s[0] < x1] + [x1]
        for a, b in zip(xs, xs[1:]):
            pa, pb = self.at(a, 1) - inset, self.at(b, 1) - inset
            za, zb = self.at(a, 2) - drop, self.at(b, 2) - drop
            K.add(colour, [(a, -pa, za), (b, -pb, zb), (b, pb, zb), (a, pa, za)], [[0, 1, 2, 3]])


def hull_paint(hull, colour, strake, under, plank=0.115):
    """The hull's paint: the top strake's colour, the hull's own below it (each plank a shade apart, as a clinker
    hull's laps catch the light), antifouling under the waterline."""
    body = lit(colour, top=1.0, side=0.97, under=0.8)
    top = lit(strake, top=1.0, side=0.98, under=0.85)
    low = lit(under, top=1.0, side=0.92, under=0.72)

    def fn(centre, normal):
        if abs(normal.x) > 0.95 and centre.x < hull.st[0][0] + 0.01:  # the transom
            return tone(colour, 0.9) if centre.z > 0.07 else tone(under, 0.85)
        sheer = hull.at(centre.x, 2) if centre.x < hull.st[-1][0] else hull.st[-1][2] + (hull.stem[1] - hull.st[-1][2]) * 0.5
        if centre.z > sheer - hull.strake:
            return top(centre, normal)
        if centre.z < 0.0:
            return low(centre, normal)
        k = int((sheer - centre.z) / plank)
        return tone(body(centre, normal), 1.0 if k % 2 else 0.94)
    return fn


def pot(x, y, z, yaw=0.0, length=0.62, w=0.46, h=0.34):
    """An inkwell-and-parlour crab pot: a D of netting on a weighted base, its hoops showing."""
    with K.group((x, y, z), (0, 0, yaw)):
        outline = [(-w / 2, 0), (w / 2, 0)] + [(w / 2 * math.cos(math.pi * k / 4), h * math.sin(math.pi * k / 4)) for k in range(1, 4)]
        K.prism(lit(NET, top=1.35, side=1.0, under=0.8), outline, length, rot=(0, 0, math.pi / 2))
        for dx in (-length / 2 + 0.015, length / 2 - 0.015):  # the base's ends, bound in orange rope
            K.prism(tone(ORANGE, 0.82), [(-w / 2 - 0.012, 0), (w / 2 + 0.012, 0), (w / 2 + 0.012, 0.04), (-w / 2 - 0.012, 0.04)], 0.035, loc=(dx, 0, 0),
                    rot=(0, 0, math.pi / 2), caps=(dx < 0, dx > 0))


def fish_box(x, y, z, colour, yaw=0.0, n=1):
    with K.group((x, y, z), (0, 0, yaw)):
        for k in range(n):
            K.box(lit(colour, top=0.72, side=1.0, under=0.8), (0.72, 0.42, 0.19), (0.02 * k, 0.015 * (k % 2), 0.095 + 0.2 * k), skip="z")


def buoy(x, y, z, colour, r=0.17):
    K.lathe(lit(colour, top=1.08, side=0.96, under=0.76), [(0.0, -r * 1.1), (r * 0.8, -r * 0.55), (r, 0.1 * r), (r * 0.62, r * 0.85), (0.0, r * 1.15)], n=6, loc=(x, y, z))


def coil(x, y, z, colour="#c9b98a", r=0.2):
    K.lathe(lit(colour, top=1.05, side=0.9, under=0.7), [(r + 0.04, 0.0), (r + 0.03, 0.08), (r - 0.07, 0.09), (r - 0.08, 0.0)], n=7, loc=(x, y, z), caps=(False, False))


def crabber():
    """fishingboat_0: the half-decked crabber with its wheelhouse aft."""
    blue = "#2d5f93"
    st = [(-3.05, 0.80, 0.66, 0.40), (-2.4, 0.97, 0.62, 0.45), (-1.3, 1.08, 0.58, 0.47), (0.0, 1.10, 0.58, 0.46), (1.2, 1.0, 0.64, 0.43), (2.2, 0.72, 0.76, 0.37),
          (2.9, 0.36, 0.88, 0.29)]
    h = Hull(st, (3.32, 1.0, -0.12))
    h.skin(hull_paint(h, blue, WHITE, ANTIFOUL))
    h.rail(lit(WOOD, top=1.05, side=0.92, under=0.72), 0.045, 0.01, 0.0)
    drop = 0.2
    h.deck(lit(DECK, top=1.0, side=0.9, under=0.7), -3.05, 2.9, drop)
    zd = lambda x: h.at(x, 2) - drop  # noqa: E731
    wood = lit(WOOD, top=1.05, side=0.93, under=0.72)
    white = lit(WHITE, top=1.02, side=0.95, under=0.78)
    # The stem's head and the samson post; the rudder's head over the transom.
    K.tube(wood, [(3.28, 0, 0.6), (3.33, 0, 1.12)], 0.045, n=4)
    K.box(wood, (0.11, 0.11, 0.42), (2.55, 0, zd(2.55) + 0.21))
    K.box(tone(blue, 0.85), (0.05, 0.3, 0.75), (-3.09, 0, 0.05))
    K.tube(wood, [(-3.08, 0, 0.42), (-2.62, 0, 0.84)], 0.022, n=3)  # a tiller, lashed
    # The wheelhouse: white, a blue roof, windows on three sides, a door aft.
    x0, x1, hw, z0, z1 = -2.35, -1.2, 0.56, zd(-1.8), zd(-1.8) + 1.62
    K.box(white, (x1 - x0, 2 * hw, z1 - z0), ((x0 + x1) / 2, 0, (z0 + z1) / 2), taper=(0.94, 0.92), skip="z")
    K.box(lit(blue, top=1.0, side=0.9, under=0.7), (x1 - x0 + 0.22, 2 * hw + 0.12, 0.06), ((x0 + x1) / 2 + 0.04, 0, z1 + 0.03))
    wz = z0 + 1.2
    for y in (-0.27, 0.27):  # the forward windows
        K.box(GLASS, (0.02, 0.4, 0.36), (x1 - 0.012, y, wz), skip="x")
    for sg in (-1, 1):
        K.box(GLASS, (0.52, 0.02, 0.34), ((x0 + x1) / 2 + 0.08, sg * (hw - 0.022), wz), skip="y" if sg > 0 else "Y")
    K.box(tone(blue, 0.9), (0.02, 0.5, 1.3), (x0 + 0.012, 0.0, z0 + 0.68), skip="X")  # the door
    K.box(GLASS, (0.02, 0.26, 0.26), (x0 + 0.005, 0.0, wz), skip="X")
    K.tube(IRON, [(x0 + 0.2, -0.3, z1), (x0 + 0.2, -0.3, z1 + 0.5)], 0.035, n=4)  # the exhaust
    K.tube(lit(WHITE), [(x1 - 0.25, 0.0, z1), (x1 - 0.25, 0.0, z1 + 1.05)], [0.03, 0.018], n=4)  # a mast for the lights
    K.tube(lit(WHITE), [(x1 - 0.25, -0.3, z1 + 0.7), (x1 - 0.25, 0.3, z1 + 0.7)], 0.014, n=3)
    K.box(lit("#d8433b"), (0.07, 0.07, 0.09), (x1 - 0.25, 0.0, z1 + 1.08))
    # Amidships: the fish hold's hatch, the pot hauler at the rail.
    K.box(wood, (0.95, 0.85, 0.2), (-0.35, 0, zd(-0.35) + 0.1), skip="z")
    K.box(lit(DARK_WOOD, top=1.1), (0.99, 0.89, 0.03), (-0.35, 0, zd(-0.35) + 0.215))
    K.tube(lit(IRON, top=1.5, side=1.15), [(0.5, -0.92, zd(0.5)), (0.5, -0.92, zd(0.5) + 0.85), (0.5, -1.2, zd(0.5) + 1.02)], 0.035, n=4)
    K.lathe(lit(RUST, top=1.2), [(0.1, -0.03), (0.13, 0.0), (0.1, 0.03)], n=6, loc=(0.5, -1.05, zd(0.5) + 0.9), rot=(math.pi / 2, 0, 0))
    # Pots stacked forward, fish boxes by the hatch, a coil of rope on the foredeck.
    zf = zd(1.6)
    pot(1.75, 0.22, zf, 0.2)
    pot(1.7, -0.3, zf, -0.12)
    pot(1.72, -0.04, zf + 0.34, 0.06)
    pot(1.05, 0.5, zd(1.05), 1.45)
    fish_box(0.55, 0.45, zd(0.55), "#3f79c2", 0.1, 2)
    fish_box(-0.85, -0.62, zd(-0.85), "#e3c341", 1.5, 1)
    coil(2.25, 0.0, zd(2.25) + 0.0)
    # Buoys hung along the rail, as fenders; a dahn buoy's flag pole lashed to the wheelhouse.
    for x, sg, c in ((-0.6, 1, ORANGE), (0.6, 1, PINK), (-1.0, -1, ORANGE), (1.5, -1, ORANGE)):
        buoy(x, sg * (h.at(x, 1) + 0.12), h.at(x, 2) - 0.3, c, 0.16)
    K.tube(lit(WOOD), [(x0 + 0.05, hw + 0.04, z0 + 0.1), (x0 + 0.25, hw + 0.04, z1 + 1.0)], 0.016, n=3)
    K.add("#1d1f22", [(x0 + 0.25, hw + 0.04, z1 + 1.0), (x0 + 0.21, hw + 0.04, z1 + 0.72), (x0 - 0.12, hw + 0.06, z1 + 0.88)], [[0, 1, 2]])
    save("fishingboat_0")


def punt():
    """fishingboat_1: the open clinker punt."""
    red = "#b9382e"
    FLOOR = 0.045  # the bottom boards: above the waterline
    st = [(-2.5, 0.66, 0.5, 0.26), (-1.8, 0.82, 0.47, 0.32), (-0.7, 0.9, 0.45, 0.34), (0.5, 0.88, 0.47, 0.33), (1.5, 0.66, 0.55, 0.3), (2.2, 0.32, 0.64, 0.24)]
    h = Hull(st, (2.62, 0.74, -0.08), strake=0.14)
    h.skin(hull_paint(h, red, WHITE, "#23272c", plank=0.1))
    cream = lit("#d9d2bd", top=1.0, side=0.9, under=0.8)
    h.lining(cream, 0.045, FLOOR - 0.01)
    h.rail(lit(WOOD, top=1.05, side=0.92, under=0.72), 0.04, 0.005, 0.0)
    for sg in (-1, 1):  # the gunwale's top, covering the planking's edge
        K.add(lit(WOOD, top=1.05), [p for s in st for p in ((s[0], sg * s[1], s[2] + 0.012), (s[0], sg * (s[1] - 0.075), s[2] + 0.012))],
              [[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] if sg > 0 else [2 * i + 1, 2 * i + 3, 2 * i + 2, 2 * i] for i in range(len(st) - 1)])
    wood = lit(WOOD, top=1.05, side=0.93, under=0.72)
    # The transom's inside, bottom boards, thwarts, the breasthook.
    K.add(tone("#d9d2bd", 0.88), [(-2.455, -0.6, 0.5), (-2.455, 0.6, 0.5), (-2.455, 0.5, FLOOR), (-2.455, -0.5, FLOOR)], [[0, 1, 2, 3]])
    xs = [-2.45, -1.8, -0.7, 0.5, 1.5, 2.1]
    for a, b in zip(xs, xs[1:]):
        wa, wb = h.at(a, 1) * 0.74, h.at(b, 1) * 0.74
        K.add(lit(DARK_WOOD, top=1.15), [(a, -wa, FLOOR), (b, -wb, FLOOR), (b, wb, FLOOR), (a, wa, FLOOR)], [[0, 1, 2, 3]])
    for x, w in ((-1.95, 0.5), (-0.55, 0.26), (0.85, 0.26)):
        b = h.at(x, 1) - 0.05
        K.box(wood, (w, 2 * b, 0.035), (x, 0, h.at(x, 2) - 0.2))
    K.add(lit(WOOD, top=1.05), [(1.9, -h.at(1.9, 1) + 0.05, 0.6), (2.5, 0, 0.71), (1.9, h.at(1.9, 1) - 0.05, 0.6)], [[0, 1, 2]])
    K.tube(wood, [(2.58, 0, 0.5), (2.63, 0, 0.84)], 0.035, n=4)  # the stem's head
    # The outboard on the transom, tilted up out of the water.
    with K.group((-2.52, 0.0, 0.5), (0, -0.5, 0)):
        K.box(lit("#2b2e33", top=1.6, side=1.15), (0.3, 0.26, 0.36), (-0.1, 0, 0.3), taper=(0.8, 0.85))
        K.box(lit("#c8ccd0"), (0.1, 0.1, 0.62), (-0.1, 0, -0.16))
        K.box(IRON, (0.05, 0.3, 0.05), (-0.1, 0, -0.5))
        K.tube(IRON, [(0.02, 0, 0.3), (0.42, 0.05, 0.36)], 0.018, n=3)  # its tiller
    # Oars along the thwarts, a pot and a box amidships, rope in the bows, a buoy and a bucket.
    for sg in (-1, 1):
        K.tube(lit("#d8c69a"), [(-1.6, sg * 0.42, 0.31), (1.0, sg * 0.5, 0.33)], 0.022, n=4)
        K.box(lit("#d8c69a"), (0.62, 0.11, 0.02), (1.3, sg * 0.5, 0.33))
    pot(0.15, -0.1, FLOOR, 0.15)
    fish_box(-1.2, 0.12, FLOOR, "#3f79c2", 0.06, 1)
    coil(1.45, 0.0, FLOOR, r=0.15)
    buoy(-1.2, 0.1, FLOOR + 0.36, ORANGE, 0.15)
    buoy(0.2, h.at(0.2, 1) + 0.11, 0.2, PINK, 0.14)
    K.lathe(lit("#22262a", top=1.6, side=1.2), [(0.1, 0.0), (0.13, 0.24)], n=6, loc=(-0.2, 0.42, FLOOR), caps=(True, False))
    save("fishingboat_1")


def main():
    reset_scene()
    for build in (crabber, punt):
        build()


if __name__ == "__main__":
    main()
