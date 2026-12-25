# build_oak.py - big spreading pedunculate oaks (Quercus robur) at their real size for the English woods: oak_0 (broad
# and low-domed), oak_1 (a forked bole) and oak_2 (taller, irregular), 16-20 m tall with rounded crowns 15-20 m across,
# about as wide as they are tall: a stout bole clear to about 4 m, so that a rider passes beneath, then heavy sinuous
# limbs that spread wide at low angles, the lowest long and nearly level. Each has two lighter twins of the same
# skeleton: oak_N_mid (no twigs, fewer and bigger cards) and oak_N_far (trunk, limb stubs and a card for each bough).
#
# The skeleton is grown level by level (trunk, limbs, branches, twigs), each branch a chain of sections that is
# kinked ("gnarliness"), twisted and bent by a growth force, tapering, with children placed round and along it and a
# terminal branch growing on from its end. That branching model is a Python port of EZ-Tree's
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js: generateBranch, generateChildBranches, generateLeaves),
# worked in metres, with additions of our own that a big oak needs (marked "ours" in grow()): a clear bole with a
# root flare, limbs that shorten and steepen up the trunk, named limbs for a habit, a lean, an upward bias for side
# branches and a floor under the crown. Only the algorithm is taken: none of EZ-Tree's images or presets is used.
#
#     EZ-Tree is MIT licensed:
#
#     MIT License
#
#     Copyright (c) 2024 Daniel Greenheck
#
#     Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#     documentation files (the "Software"), to deal in the Software without restriction, including without limitation
#     the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
#     to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
#     The above copyright notice and this permission notice shall be included in all copies or substantial portions of
#     the Software.
#
#     THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
#     THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#     AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
#     CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
#     IN THE SOFTWARE.
#
# The leaves are our own, painted in the atlas "oak" from reference photographs (not shipped; listed in
# game/assets/plants/CREDITS.md): pedunculate oak's leaf, widest past the middle, four or five rounded lobes a side,
# two small ears (auricles) at the base of the blade and hardly any stalk, bunched in rosettes at the shoot tips with
# bare twig between them, in late April / May colour (build_spring.py's oak palette: yellow-green, the youngest
# bronze), lit and shaded rosettes side by side, a few catkins under the youngest. The leaves are painted about half
# as big again as life so that their lobes still read at the trail's distance (as the other woods' are).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_oak.py              # textures + models + check + previews
#     python3 -I tools/plants/build_oak.py textures     # only the atlas
#     python3 -I tools/plants/build_oak.py models       # only the .glb files (needs the atlas), full, _mid and _far
#     python3 -I tools/plants/build_oak.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_oak.py previews     # Cycles previews (slow: the trees are big)
#     python3 -I tools/plants/build_oak.py colours      # the leaves' mean colour (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_oak.py models oak_1 # a name narrows models/previews
#     python3 -I tools/plants/build_oak.py autumn [...] # the same steps for the autumn oaks (oakau_N, atlas "oakau":
#                                                       # the same skeletons, the leaves turning, some fallen; see Autumn)
#
# Output (relative to the repo root):
#     game/assets/models/oak_{0,1,2}.glb, oak_{0,1,2}_mid.glb, oak_{0,1,2}_far.glb   (autumn: oakau_...)
#     game/assets/plants/textures/oak_{albedo.jpg,normal.png,rough.jpg,mask.png}    (autumn: oakau_...)
#     game/assets/plants/previews/oak_*.png
#
# Conventions as build_plants.py / build_utah.py (whose helpers this imports): Y up, metres, origin at the base, one
# mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:oak", no images embedded, baseColorFactor =
# mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside [0,1], card normals bent outward
# and up from the crown's heart. Nothing but the trunk below 2.2 m (CLEAR), no card or branch below 3.4 m (FLOOR), no
# limb leaves the trunk below 3.5 m.
# Fixed seeds: deterministic. These models are at their real height: the game must not stretch them.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_spring as bs  # noqa: E402  (its oak palette and, for the previews, today's spring_0)
from build_plants import Canvas, MeshBuilder, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, card, finish_plant, paint_bark, tube  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "oak"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
BARK = (0, 0, 96, 1024)  # the bark strip: wraps once round a limb (u), VPER metres of a 0.36 m trunk up it (v)
# Leaf cells, the twig's foot at the bottom centre of each:
BOUGHS = [(96, 0, 560, 400), (560, 0, 1024, 400)]  # a bough end: a dozen rosettes on forking twigs (cards 1.8-3 m)
SPRAYS = [(96, 400, 405, 720), (405, 400, 714, 720), (714, 400, 1024, 720)]  # a spray: four to seven rosettes (1.1-1.5 m)
TIPS = [(96, 720, 400, 1024), (400, 720, 704, 1024)]  # one shoot: a rosette, a few leaves below it, catkins (0.6-0.9 m)
CANOPY = (704, 720, 1024, 1024)  # a whole bough from far off, for the _mid and _far twins' big cards (3-6 m)
LEAF_CELLS = BOUGHS + SPRAYS + TIPS + [CANOPY]
VPER = 4.0  # metres of trunk one strip height stands for
CLEAR = 2.2  # nothing but the trunk below this
FLOOR = 3.4  # no card or branch reaches lower than this (a spray may hang this low; the limbs leave above 3.5 m)


# ----------------------------------------------------------------------------------------------
# painting: the leaf, the rosette, the sprays
# ----------------------------------------------------------------------------------------------
def oak_leaf(cv, rng, p, ang, ln, col, hbase=0.0, curl=0.0, rough=0.56, stalk=None):
    """One pedunculate oak leaf from its foot p along ang (0 = up, clockwise positive), ln long: a blade widest at
    six tenths of its length, 4-5 rounded lobes a side that point forward, narrow sinuses to about half way in,
    the two ears at the base, on a very short stalk."""
    dx, dy = math.sin(ang), -math.cos(ang)
    p = np.asarray(p, float)
    b = p + 0.06 * ln * np.array([dx, dy])
    if stalk is not None:
        cv.capsule(p, b, 0.9, 0.8, stalk, stalk, hamp=0.5, rough=0.7, shade=0.1, hbase=hbase)
    L = ln * 0.94
    hwmax = L * rng.uniform(0.24, 0.29)  # (a blade 7-12 cm by 4-7 cm)
    tip = b + L * np.array([dx, dy])
    r = hwmax * 1.3 + abs(curl) * L * 0.3
    win = cv.window(min(b[0], tip[0]) - r, min(b[1], tip[1]) - r, max(b[0], tip[0]) + r, max(b[1], tip[1]) + r)
    if win is None:
        return
    sub, x, y = win
    u = ((x - b[0]) * dx + (y - b[1]) * dy) / L
    ac = (x - b[0]) * dy - (y - b[1]) * dx
    uc = np.clip(u, 0, 1)
    ac = ac - curl * L * uc * (1 - uc)  # the midrib bows a little
    v = np.abs(ac) / L
    # The lobes sweep forward (and the ears back): the outline is a width profile along t, sheared by the distance out.
    k = 0.42 * smoothstep(0.08, 0.35, u) - 0.55 * (1 - smoothstep(0.0, 0.14, u))
    t = u - k * v
    tc = np.clip(t, 0, 1)
    env = np.sin(np.pi * tc ** 1.4) ** 1.05  # (narrow at the foot, widest at 0.6, a rounded tip)
    ear = 0.17 * np.exp(-((tc - 0.05) / 0.04) ** 2)
    n = float(rng.choice([3.5, 4.0, 4.5]))
    ph = 0.5 - 0.95 * n  # (a lobe at the tip)
    phl, phr = ph + rng.normal(0, 0.1), ph + rng.normal(0, 0.1) + rng.choice([0.0, 0.5]) * 0.4
    m = np.abs(np.sin(np.pi * (n * tc + np.where(ac > 0, phl, phr)))) ** 0.6
    depth = rng.uniform(0.52, 0.7) * smoothstep(0.02, 0.16, tc) * (1 - 0.5 * smoothstep(0.86, 1.0, tc))
    hw = hwmax / L * (env * (1 - depth * (1 - m)) + ear)
    sd = np.maximum((v - hw) * L, np.maximum(-t, t - 1) * L)
    cov = np.clip(0.5 - sd * cv.pxs, 0, 1)
    if not cov.any():
        return
    q = np.clip(ac / L / np.maximum(hw, 1e-9), -1, 1)
    lum = 1 + 0.13 * q + 0.22 * (1 - np.abs(q)) ** 8 * (u < 0.94) - 0.09 * (1 - uc) + 0.07 * (m - 0.5) * np.abs(q)
    if callable(col):  # (an autumn leaf: its colour changes across the blade, see Autumn)
        col = col(sub, uc, q)
    cv.put(sub, cov, col * lum[..., None], hbase + 1.0 * (1 - 0.6 * q * q) + 0.15 * m, rough)


BRONZE = (rgb(188, 152, 70), rgb(172, 124, 62))  # the youngest leaves (build_spring.py's oak_col's odd ones)
TWIG = (rgb(66, 58, 50), rgb(98, 88, 74))        # grey-brown wood (as the Autumn woods' oak)
SHOOT = rgb(112, 118, 60)                        # this year's green shoot and the leaf stalks
CATKIN = rgb(196, 190, 92)


# ----------------------------------------------------------------------------------------------
# autumn: the same leaves, turning (the atlases "oakau" here and "<species>au" in build_woodtrees.py)
# ----------------------------------------------------------------------------------------------
# An autumn atlas is its spring one painted again from the same random numbers, so every twig and leaf is where it
# was, with each leaf given a colour along its species' "ramp" by how far it has turned (0 green .. 1 turned and
# browning), the turning uneven over the blade (the margin and the tip go first), a brown rim, spots, and some of
# the leaves fallen (the more turned the likelier). The cells of one kind are painted at different stages
# (TONES): the first bough, spray and tip cell well turned ("A"), the last hardly ("B"), the middle spray and the
# canopy cell between ("M"); a tree takes its cards from them by how far it has turned itself (Oak.tone).
TONES = dict(A=0.8, M=0.52, B=0.24)
CELL_TONES = dict(boughs="AB", sprays="AMB", tips="AB", canopy="M")
SEASONS = ("", "au")  # a season's suffix to the atlas's name and the models' first word: oak_0, oakau_0


def au_name(name, season="au"):
    """oak_0 -> oakau_0 (and oak -> oakau)."""
    a, _, b = name.partition("_")
    return a + season + ("_" + b if b else "")


class Ghost:
    """A canvas that takes no paint: a fallen leaf is drawn on it, so that the leaves after it are as they were."""

    def __init__(self, cv):
        self.cv, self.pxs = cv, cv.pxs

    def window(self, *a):
        return self.cv.window(*a)

    def put(self, *a, **k):
        pass

    def capsule(self, *a, **k):
        pass


class Autumn:
    """A species' autumn colours for the painter. ramp: [(turned 0..1, colour)]; fall: the share of the leaves gone
    from a half-turned spray; edge: how much further turned the margin and tip are than the midrib; rim: a brown edge
    on the turned leaves; spots: dark specks; patch: how unevenly the shoots of one spray turn."""

    def __init__(self, seed, ramp, fall, edge=0.4, rim=0.5, spots=0.25, patch=0.16, brown=(120, 74, 40), speck=(74, 50, 32), wood=None):
        self.rng = np.random.default_rng(seed)
        n = SIZE * SS
        self.patchy = bp.fbm(self.rng, n, n, 2.2, 4)    # shoots that turn together
        self.blot = bp.fbm(self.rng, n, n, 1.4, 30)     # blotches within a blade
        self.speck_n = bp.fbm(self.rng, n, n, 0.5, 90)  # specks
        self.ts = np.array([t for t, _ in ramp])
        self.cs = np.array([c for _, c in ramp])
        self.fall, self.edge, self.rim, self.spots, self.patch = fall, edge, rim, spots, patch
        self.brown, self.speck, self.wood = rgb(*brown), rgb(*speck), wood
        self.mu = TONES["M"]

    def tone(self, letter):
        self.mu = TONES[letter]

    def colour(self, t):
        t = np.clip(t, 0, 1)
        return np.stack([np.interp(t, self.ts, self.cs[:, k]) for k in range(3)], -1).astype(np.float32)

    def leaf(self, cv, p, tier):
        """For the leaf whose foot is at p: (the canvas, or a Ghost if it has fallen; its colour, as a function of
        the place in the blade; its stalk's colour)."""
        n = SIZE * SS
        i, j = min(max(int(p[1] * SS), 0), n - 1), min(max(int(p[0] * SS), 0), n - 1)
        t = float(np.clip(self.mu + self.patch * self.patchy[i, j] + self.rng.normal(0, 0.07), 0.0, 1.0))
        gone = self.rng.random() < self.fall * (0.3 + 1.4 * t)
        tier = 1 - 0.75 * (1 - tier)  # (a turned leaf is thin and lets the light through: the shaded ones are less dark)
        g = 0.35 + 2.6 * t * (1 - t)  # (a half-turned leaf is the most uneven)

        def col(sub, u, q):
            aq = np.abs(q)
            c = self.colour(t + self.edge * g * (0.8 * aq * aq + 0.45 * u - 0.5) + 0.07 * g * self.blot[sub])
            r = (self.rim * smoothstep(0.2, 0.7, t) * smoothstep(0.7, 1.0, np.maximum(aq, u * 0.98) + 0.08 * self.blot[sub]))[..., None]
            c = c * (1 - r) + self.brown * r
            s = (self.spots * smoothstep(1.5, 2.3, self.speck_n[sub] + 0.5 * t))[..., None]
            return (c * (1 - s) + self.speck * s) * tier
        return (Ghost(cv) if gone else cv), col, self.colour(min(t + 0.15, 1.0)) * tier * 0.9


# The oak turns late and in patches: dull dark green, then yellow-olive from the margins, ochre, russet, brown.
OAK_RAMP = [(0.0, rgb(70, 104, 40)), (0.28, rgb(106, 130, 44)), (0.5, rgb(164, 160, 46)), (0.72, rgb(206, 164, 50)), (0.9, rgb(180, 110, 42)),
            (1.0, rgb(130, 82, 42))]
OAK_FALL = 0.07  # (of the leaves in a cell; the cards dropped from a crown: AUTUMN below)


def oak_autumn():
    return Autumn(7391, OAK_RAMP, OAK_FALL, edge=0.5, rim=0.6, spots=0.45, patch=0.2)


def leaf_col(rng, tier, young=0.0):
    """build_spring.py's oak green, in sun (tier 1) or in the shade of the leaves above (down to 0.6), `young`
    of the way to bronze."""
    c = bs.oak_col(rng, False)
    if young > 0:
        c = _mix(c, BRONZE[int(rng.integers(2))] * rng.uniform(0.9, 1.05), young)
    return c * tier


def rosette(rng, out, c, a, L, n, tier, young=0.0, spread=2.5):
    """The leaves bunched at a shoot's tip (centre c, the shoot heading a). Seen from the side: n leaves alternate
    up the last of the shoot, crowding and closing towards its tip; or seen end on: fanned all round it, those
    that point back over the twig shorter. Appends (z, foot, heading, length, tier, young, curl) to `out`."""
    c = np.asarray(c, float)
    d = np.array([math.sin(a), -math.cos(a)])
    side_on = rng.random() < 0.55
    s0 = 1 if rng.random() < 0.5 else -1
    for k in range(n):
        if side_on:
            f = k / max(n - 1, 1)
            foot = c - d * (1 - f) ** 1.5 * 0.6 * L + rng.normal(0, 0.03 * L, 2)
            da = (s0 if k % 2 else -s0) * (1.45 - 1.1 * f) * rng.uniform(0.75, 1.2) if k < n - 1 else rng.normal(0, 0.2)
            ln = L * (0.8 + 0.25 * f) * rng.uniform(0.85, 1.12)
            z = 0.1 * f
        else:
            da = ((k + 0.5) / n - 0.5) * 2 * spread + rng.normal(0, 0.28)
            fore = math.cos(da)
            ln = L * (0.74 + 0.28 * max(fore, -0.4)) * rng.uniform(0.8, 1.15)
            foot = c + rng.normal(0, 0.07 * L, 2)
            z = 0.1 * fore
        out.append((tier + z + rng.uniform(0, 0.05), foot, a + da, ln, tier * rng.uniform(0.9, 1.06), young * (z > 0.02),
                    rng.normal(0, 0.08)))


def catkins(cv, rng, c, n, L):
    """Male catkins: thin beaded threads hanging (down the cell) from the foot of the new shoot."""
    for _ in range(n):
        p = np.asarray(c, float) + np.array([rng.normal(0, 0.18 * L), rng.uniform(0, 0.1 * L)])
        ln, sway = rng.uniform(0.45, 0.75) * L, rng.normal(0, 0.12)
        k = max(4, int(ln / 3.0))
        for i in range(k):
            f = i / (k - 1)
            q = p + np.array([sway * ln * f * f, ln * f])
            cv.capsule(q, q, 1.25, 1.25, CATKIN * rng.uniform(0.85, 1.1), CATKIN, hamp=0.5, rough=0.7, shade=0.0, hbase=0.6)


def outline(rect, margin, lump, ph):
    cx, cy = (rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5
    rx, ry = (rect[2] - rect[0]) * 0.5 - margin, (rect[3] - rect[1]) * 0.5 - margin

    def inside(q):
        dx, dy = (q[0] - cx) / rx, (q[1] - cy) / ry
        th = math.atan2(dy, dx)
        rr = 1 - lump * (0.5 + 0.5 * math.sin(3 * th + ph[0])) - 0.5 * lump * (0.5 + 0.5 * math.sin(5 * th + ph[1]))
        return math.hypot(dx, dy) < rr
    return inside


def plan_spray(rng, rect, L, sep, lump=0.3, nholes=4, tries=5000):
    """Where a spray's rosettes sit and the twigs that carry them: shoot tips scattered no nearer each other than
    `sep` inside a lumpy outline, then joined back towards the foot (bottom centre), each to the nearest tip already
    joined that keeps the twig running outward. Returns nodes: dict(p, parent, kids, tips) with node 0 the foot."""
    inside = outline(rect, L * 0.8, lump, rng.uniform(0, 2 * math.pi, 2))
    # (sky shows through a spray: a few holes where no shoot ends)
    holes = [(np.array([rng.uniform(rect[0], rect[2]), rng.uniform(rect[1], rect[3])]), rng.uniform(1.0, 1.7) * L) for _ in range(nholes)]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 2.0])
    pts = []
    for _ in range(tries):
        q = np.array([rng.uniform(rect[0], rect[2]), rng.uniform(rect[1], rect[3])])
        if not inside(q) or np.linalg.norm(q - foot) < 1.6 * L or any(np.linalg.norm(q - hc) < hr for hc, hr in holes):
            continue
        s = sep * rng.uniform(0.9, 1.2)
        if all(np.linalg.norm(q - o) > s for o in pts):
            pts.append(q)
    pts.sort(key=lambda q: float(np.linalg.norm(q - foot)))
    nodes = [dict(p=foot, parent=-1, kids=[], tips=0, d=np.array([0.0, -1.0]))]
    for q in pts:
        best, bj = 1e18, 0
        for j, nd in enumerate(nodes):
            w = q - nd["p"]
            dist = float(np.linalg.norm(w))
            turn = 1 - float(np.dot(w / max(dist, 1e-6), nd["d"]))
            cost = dist * (1 + 0.7 * turn) + (1e6 if j == 0 and len(nd["kids"]) >= 2 else 0.0)
            if cost < best:
                best, bj = cost, j
        nodes.append(dict(p=q, parent=bj, kids=[], tips=0, d=unit(q - nodes[bj]["p"])))
        nodes[bj]["kids"].append(len(nodes) - 1)
    for i in range(len(nodes) - 1, 0, -1):
        nodes[i]["tips"] += 1
        nodes[nodes[i]["parent"]]["tips"] += nodes[i]["tips"]
    return nodes


def paint_spray(cv, rng, rect, L, sep, w_tip=1.5, lump=0.3, nleaf=(6, 8), ncat=0, spur=0.5, shade_share=0.4, nholes=4, au=None):
    """A spray of oak: rosettes at the shoot tips, bare zigzag twig between them, some rosettes in the shade of
    the others (drawn first, darker), some of the lit ones young and bronze."""
    nodes = plan_spray(rng, rect, L, sep, lump, nholes)
    leaves, twigs, cats = [], [], []
    for i, nd in enumerate(nodes[1:], 1):
        par = nodes[nd["parent"]]
        a, b = par["p"], nd["p"]
        mid = (a + b) * 0.5 + np.array([-(b - a)[1], (b - a)[0]]) * rng.normal(0, 0.09)
        wa, wb = w_tip * math.sqrt(par["tips"] if nd["parent"] else nodes[0]["tips"]), w_tip * math.sqrt(nd["tips"])
        if nd["parent"]:
            wa = min(wa, w_tip * math.sqrt(nd["tips"]) * 1.5)
        twigs.append((a, mid, wa, (wa + wb) * 0.5, False))
        twigs.append((mid, b, (wa + wb) * 0.5, wb, not nd["kids"]))
        head = math.atan2((b - mid)[0], -(b - mid)[1])
        tier = rng.uniform(0.6, 0.72) if rng.random() < shade_share else rng.uniform(0.9, 1.06)
        young = rng.uniform(0.3, 0.65) if tier > 0.85 and rng.random() < 0.1 else 0.0
        if not nd["kids"]:
            rosette(rng, leaves, b, head, L * rng.uniform(0.92, 1.08), int(rng.integers(nleaf[0], nleaf[1] + 1)), tier, young)
            if ncat and rng.random() < 0.6:
                cats.append((b, int(rng.integers(1, ncat + 1))))
        elif rng.random() < spur:  # a short side shoot off the older wood, with a smaller bunch
            side = 1 if rng.random() < 0.5 else -1
            dirn = np.array([math.sin(head + side * 1.2), -math.cos(head + side * 1.2)])
            e = b + dirn * L * rng.uniform(0.35, 0.6)
            twigs.append((b, e, w_tip, w_tip * 0.8, True))
            rosette(rng, leaves, e, head + side * 1.2, L * rng.uniform(0.8, 0.95), int(rng.integers(4, 6)), tier, young, spread=2.0)
    leaves.sort(key=lambda t: t[0])
    cut = next((i for i, t in enumerate(leaves) if t[0] > 0.82), len(leaves))

    def draw(items):
        for z, foot, a, ln, tier, young, curl in items:
            c, col, stalk = cv, leaf_col(rng, tier, young), SHOOT * tier
            if au:
                c, col, stalk = au.leaf(cv, foot, tier)
            oak_leaf(c, rng, foot, a, ln, col, hbase=0.0 if tier < 0.82 else 1.0, curl=curl, rough=rng.uniform(0.5, 0.62), stalk=stalk)
    draw(leaves[:cut])
    for a, b, wa, wb, green in twigs:
        ca, cb = (TWIG[0] * rng.uniform(0.9, 1.1), TWIG[1])
        if green and not au:  # (by autumn the year's shoot is wood)
            cb = SHOOT
        cv.capsule(a, b, max(wa, 1.1) * 0.5, max(wb, 1.1) * 0.5, ca, cb, hamp=1.2, rough=0.85, shade=0.25, hbase=0.5)
    for c, n in cats:
        catkins(Ghost(cv) if au else cv, rng, c, n, L)
    draw(leaves[cut:])


def paint_tip(cv, rng, rect, au=None):
    """One shoot seen close: a big rosette on a twig from the foot, two or three leaves alternate below it, catkins."""
    cx, h = (rect[0] + rect[2]) * 0.5, rect[3] - rect[1]
    L = h * 0.3
    foot = np.array([cx, rect[3] - 2.0])
    lean = rng.normal(0, 0.12)
    top = foot + np.array([math.sin(lean), -math.cos(lean)]) * h * 0.5
    mid = (foot + top) * 0.5 + np.array([rng.normal(0, 0.03 * h), 0])
    leaves = []
    rosette(rng, leaves, top, lean, L, 8, 1.0, young=rng.uniform(0.3, 0.6) if rng.random() < 0.5 else 0.0, spread=2.7)
    rosette(rng, leaves, top + np.array([0, 0.03 * h]), lean + rng.normal(0, 0.3), L * 0.8, 4, 0.68, spread=2.4)
    for f, s in ((0.45, -1), (0.68, 1), (0.85, -1)):
        p = _mix(foot, top, f) + np.array([rng.normal(0, 2.0), 0])
        if rng.random() < 0.85:
            leaves.append((0.8 if s < 0 else 0.95, p, lean + s * rng.uniform(0.8, 1.2), L * rng.uniform(0.8, 0.98), rng.uniform(0.74, 1.0), 0.0,
                           rng.normal(0, 0.1)))
    # a second, smaller shoot forking off low down, half hidden
    side = 1 if rng.random() < 0.5 else -1
    e = mid + np.array([side * 0.24 * (rect[2] - rect[0]), -0.1 * h])
    rosette(rng, leaves, e, side * 0.9, L * 0.82, 6, rng.uniform(0.62, 0.74), spread=2.4)
    leaves.sort(key=lambda t: t[0])
    cut = next((i for i, t in enumerate(leaves) if t[0] > 0.82), len(leaves))

    def draw(items):
        for z, p, a, ln, tier, young, curl in items:
            c, col, stalk = cv, leaf_col(rng, tier, young), SHOOT * tier
            if au:
                c, col, stalk = au.leaf(cv, p, tier)
            oak_leaf(c, rng, p, a, ln, col, hbase=0.0 if tier < 0.82 else 1.0, curl=curl, rough=rng.uniform(0.5, 0.62), stalk=stalk)
    draw(leaves[:cut])
    shoot = TWIG[1] if au else SHOOT
    cv.capsule(foot, mid, 3.4, 2.8, TWIG[0], TWIG[1], hamp=1.3, rough=0.85, shade=0.25, hbase=0.5)
    cv.capsule(mid, top, 2.8, 1.8, TWIG[1], shoot, hamp=1.3, rough=0.8, shade=0.25, hbase=0.5)
    cv.capsule(mid, e, 2.2, 1.5, TWIG[1], shoot, hamp=1.2, rough=0.8, shade=0.25, hbase=0.4)
    catkins(Ghost(cv) if au else cv, rng, top + np.array([0, 0.05 * h]), 3, L * 0.8)
    draw(leaves[cut:])


def build_oak_textures(season=""):
    """The atlas "oak", or with season "au" the same in autumn colour, "oakau"."""
    rng = np.random.default_rng(7301)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    au = oak_autumn() if season else None
    tone = (lambda kind, i: au.tone(CELL_TONES[kind][i])) if au else (lambda kind, i: None)
    # The bark as the Autumn and Spring woods' oak: painted (its mean colour kept), then the Poly Haven scan
    # (jolcham_oak_bark_01, CC0) laid over it for a trunk of 0.36 m radius.
    paint_bark(cv, rng, BARK, rgb(46, 40, 34), rgb(96, 86, 72), rgb(136, 126, 108), 9.0, 0, 0.6, warm=rgb(104, 108, 78), plates=0.35)
    bu.scan_bark(cv, BARK, "jolcham_oak_bark_01", VPER, 2 * math.pi * 0.36)
    for i, rect in enumerate(BOUGHS):  # (leaf length in pixels, least distance between rosettes)
        tone("boughs", i)
        paint_spray(cv, rng, rect, 33.0, 25.0, w_tip=1.25, lump=0.3, nleaf=(7, 9), spur=0.35, au=au)
    for i, rect in enumerate(SPRAYS):
        tone("sprays", i)
        paint_spray(cv, rng, rect, 42.0, 31.0, w_tip=1.6, lump=0.26, nleaf=(7, 9), ncat=2, spur=0.5, nholes=1, au=au)
    for i, rect in enumerate(TIPS):
        tone("tips", i)
        paint_tip(cv, rng, rect, au=au)
    tone("canopy", 0)
    paint_spray(cv, rng, CANOPY, 17.0, 11.5, w_tip=0.75, lump=0.34, nleaf=(5, 7), spur=0.2, shade_share=0.45, au=au)
    finish_cards(cv, ATLAS + season, 1.1)


# ----------------------------------------------------------------------------------------------
# geometry: the skeleton (EZ-Tree's branching model, see the header)
# ----------------------------------------------------------------------------------------------
def rot(axis, ang):
    """Rotation matrix about a unit axis (Rodrigues)."""
    x, y, z = axis
    c, s = math.cos(ang), math.sin(ang)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


RX = lambda a: rot((1.0, 0.0, 0.0), a)
RY = lambda a: rot((0.0, 1.0, 0.0), a)
RZ = lambda a: rot((0.0, 0.0, 1.0), a)


def ortho(R):
    """The nearest proper frame to R keeping its Y (a branch's axis is its local Y, as in EZ-Tree)."""
    y = unit(R[:, 1])
    x = R[:, 0] - y * np.dot(R[:, 0], y)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(y, [0.0, 0.0, 1.0])
    x = unit(x)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def toward(R, d, step):
    """Turn the frame R so that its Y goes `step` radians towards the unit vector d (away if negative), never past it."""
    y = R[:, 1]
    ax = np.cross(y, d)
    n = float(np.linalg.norm(ax))
    if n < 1e-6:
        return R
    ang = math.atan2(n, float(np.dot(y, d)))
    return rot(ax / n, max(min(step, ang), -(math.pi - ang) * 0.9)) @ R


# EZ-Tree's lengths are in its own units; its Oak presets' trunk radius of 1.41 stands for about 0.34 m here.
EZ_UNIT = 0.34 / 1.41

# One oak's habit. Lists are per level: 0 trunk, 1 limbs, 2 branches, 3 twigs (EZ-Tree's `branch` options, in
# metres and degrees; radius[1..] is the share of the parent's radius where the child leaves it).
BASE = dict(
    levels=3,
    length=[12.5, 4.7, 2.3, 1.2], radius=[0.34, 0.74, 0.6, 0.55], sections=[7, 6, 3, 1], segments=[8, 5, 3, 3],
    children=[7, 4, 3], angle=[0, 56, 52, 42], start=[0, 0.48, 0.22, 0.2], taper=[0.6, 0.6, 0.62, 0.8],
    gnarl=[0.085, 0.22, 0.22, 0.15], twist=[0.1, 0.25, 0.0, 0.0],
    force=dict(direction=(0.0, 1.0, 0.0), strength=-0.004),
    leaves=dict(count=6, start=0.45, angle=44, size=(1.5, 2.0)),
    # ours:
    fscale=[-1.5, -2.2, 0.4, 1.0],  # the force by level (x strength): the trunk and limbs rise, the twigs spread
    limb_len=(1.08, 0.78), limb_ang=(64, 34),  # the limbs from the lowest to the highest: length factor, angle off the trunk
    up_bias=[0, 0.0, 0.45, 0.3],  # side branches are turned this much towards the light
    lean=(0.0, 0.0),  # the trunk's lean at the foot: (radians, azimuth)
    flare=0.42, vary=0.14, wide=1.0)


def grow(P):
    """The skeleton: a list of branches dict(level, secs=[(origin, frame, radius)], parent, kids, leaves=[(origin,
    frame)]). A port of EZ-Tree's Tree.generate()/generateBranch(); what is ours is marked."""
    rng = np.random.default_rng(P["seed"])
    L = P["levels"]
    F = unit(np.array(P["force"]["direction"], float))
    R0 = np.eye(3)
    if P["lean"][0]:  # ours: the trunk leaves the ground leaning
        az = P["lean"][1]
        R0 = rot((math.sin(az), 0.0, -math.cos(az)), -P["lean"][0]) @ R0
    out = []
    queue = [dict(origin=np.zeros(3), R=R0, length=P["length"][0], radius=P["radius"][0], level=0, sections=P["sections"][0], parent=-1)]
    while queue:
        b = queue.pop(0)
        lv, n = b["level"], b["sections"]
        R, o = b["R"].copy(), b["origin"].copy()
        seclen = b["length"] / n
        secs = []
        for i in range(n + 1):
            r = b["radius"]
            if i == n and lv == L:
                r = 0.006
            else:
                r *= 1 - P["taper"][lv] * (i / n)
            r = max(r, 0.006)
            secs.append((o.copy(), R.copy(), r))
            o = o + R[:, 1] * seclen
            if lv:  # ours: and no branch dips under the crown's floor
                o[1] = max(o[1], P.get("floor", FLOOR) + 0.12)
            ru = r / EZ_UNIT
            g = max(1.0, 1.0 / math.sqrt(ru)) * P["gnarl"][lv]  # (gnarliness grows as the branch thins)
            R = R @ RX(rng.uniform(-g, g)) @ RZ(rng.uniform(-g, g))
            R = R @ RY(P["twist"][lv])
            R = toward(R, F, P["force"]["strength"] * P["fscale"][lv] / ru)
            if lv and o[1] < P.get("floor", FLOOR) + 0.8 and R[1, 1] < 0.15:  # ours: nothing grows down to the trail
                R = toward(R, UP, 0.5)
            R = ortho(R)
        me = len(out)
        rec = dict(level=lv, secs=secs, parent=b["parent"], kids=[], leaves=[], length=b["length"])
        out.append(rec)
        if b["parent"] >= 0:
            out[b["parent"]]["kids"].append(me)
        last = secs[-1]
        if lv < L:  # the terminal branch that grows on from the end (EZ-Tree's deciduous trees)
            k = P.get("leader", 1.0) if lv == 0 else 1.0
            tR = last[1]
            if lv == 0 and P.get("leader_tilt"):  # ours: at a fork the stem that grows on is one limb among the others
                tR = ortho(tR @ RY(math.radians(P["leader_tilt"][1])) @ RX(math.radians(P["leader_tilt"][0])))
            queue.append(dict(origin=last[0], R=tR, length=P["length"][lv + 1] * k * rng.uniform(0.85, 1.05), radius=last[2], level=lv + 1,
                              sections=P["sections"][lv + 1], parent=me))
        else:
            rec["leaves"].append((last[0], last[1], True))

        def at(start):
            i = min(int(start * n), n - 1)
            a = start * n - i
            A, B = secs[i], secs[i + 1]
            return _mix(A[0], B[0], a), ortho((1 - a) * A[1] + a * B[1]), _mix(A[2], B[2], a)

        if lv == L:  # leaves (here: the spots where spray cards go), EZ-Tree's generateLeaves()
            lf = P["leaves"]
            off = rng.random()
            for i in range(lf["count"]):
                po, pR, _ = at(rng.uniform(lf["start"], 1.0))
                rec["leaves"].append((po, pR @ RY(2 * math.pi * (off + i / lf["count"])) @ RX(math.radians(lf["angle"])), False))
            continue
        # child branches, EZ-Tree's generateChildBranches()
        named = P.get("limbs") if lv == 0 else None
        count = len(named) if named else P["children"][lv]
        off = rng.random()
        for i in range(count):
            s0 = P["start"][lv + 1]
            if named:  # ours: a habit's limbs given by hand: (place up the trunk, angle, azimuth, length x, radius x)
                start, ang, az, klen, krad = named[i]
                radial = math.radians(az)
            else:
                # (EZ-Tree draws the place at random from the start to the end; ours: one in each of `count` steps, so
                # that the limbs do not bunch)
                start = s0 + (1 - s0) * (i + rng.uniform(0.15, 0.85)) / count
                radial = 2 * math.pi * (off + i / count) + (rng.normal(0, 0.25) if lv == 0 else 0.0)
                ang, klen, krad = P["angle"][lv + 1], 1.0, 1.0
                if lv == 0:  # ours: the lower limbs are the longer and the more level
                    u = (start - s0) / max(1 - s0, 1e-6)
                    ang = _mix(P["limb_ang"][0], P["limb_ang"][1], u)
                    klen = _mix(P["limb_len"][0], P["limb_len"][1], u)
                ang += rng.normal(0, 5.0)
                klen *= rng.uniform(1 - P["vary"], 1 + P["vary"])
            po, pR, pr = at(start)
            cR = pR @ RY(radial) @ RX(math.radians(ang))
            if P["up_bias"][lv + 1]:
                cR = ortho(np.stack([cR[:, 0], unit(cR[:, 1] + UP * P["up_bias"][lv + 1]), cR[:, 2]], axis=1))
            if lv == 0 and P["wide"] != 1.0:  # ours: a crown one-sided towards +x (the light), drawn in on the other
                klen *= _mix(1.0, P["wide"], 0.5 + 0.5 * cR[0, 1])
            queue.append(dict(origin=po, R=cR, length=P["length"][lv + 1] * klen, radius=max(P["radius"][lv + 1] * pr * krad, 0.012),
                              level=lv + 1, sections=P["sections"][lv + 1], parent=me))
    return out


# ----------------------------------------------------------------------------------------------
# geometry: the mesh, at three weights
# ----------------------------------------------------------------------------------------------
def _aspect(rect):
    return (rect[2] - rect[0]) / (rect[3] - rect[1])


STOUT = 0.12  # (m) a limb this thick at its foot or more gets its bark laid ring by ring (Oak.wood)


def fold_on_rings(vs):
    """The strip ping-pongs (V runs up it, then back down): where a fold falls between two rings, the segment
    between them squeezes the scan into a sliver. So V is bent a little to put each fold on its nearest ring."""
    anchors = [(0, vs[0])]
    for k in range(math.floor(vs[0]) + 1, math.ceil(vs[-1])):
        i = min(range(len(vs)), key=lambda j: abs(vs[j] - k))
        if anchors[-1][0] < i < len(vs) - 1 and anchors[-1][1] < k:
            anchors.append((i, float(k)))
    anchors.append((len(vs) - 1, vs[-1]))
    out = list(vs)
    for (i0, a0), (i1, a1) in zip(anchors, anchors[1:]):
        b0, b1 = vs[i0], vs[i1]
        for j in range(i0, i1 + 1):
            out[j] = a0 + (a1 - a0) * ((vs[j] - b0) / (b1 - b0) if b1 > b0 else 0.0)
    return out


class Oak:
    """One oak's mesh from its skeleton. lod: "full", "mid" (no twigs; a big card or two for each twig's sprays)
    or "far" (the trunk, the limbs as stubs, one big card for each branch)."""

    def __init__(self, P, lod="full", kit=None):
        self.P, self.lod = P, lod
        self.K = kit or KIT  # the atlas's layout and the budgets: the oak's own, or another species' (build_woodtrees.py)
        self.sk = self.skeleton(P)
        self.rng = np.random.default_rng(P["seed"] * 7 + {"full": 0, "mid": 1, "far": 2}[lod])
        self.mb = MeshBuilder()
        spots = np.array([lf[0] for b in self.sk for lf in b["leaves"]])
        lo, hi = spots.min(0), spots.max(0)
        heart = np.array([(lo[0] + hi[0]) * 0.5, lo[1] + (hi[1] - lo[1]) * 0.4, (lo[2] + hi[2]) * 0.5])
        self.cn = lambda p: unit(unit(np.asarray(p) - heart) * 0.8 + UP * 0.45)
        self.heart = heart
        # Autumn (a kit with "turn": how far the tree has turned, 0..1, and "fall": the share of its cards gone): its
        # own random numbers, so that the cards that stay are where the spring tree's are.
        self.autumn = self.K.get("turn") is not None
        self.arng = np.random.default_rng(P["seed"] * 13 + 5)
        self.span = (lo, hi)

    def tone(self, p):
        """Autumn: how far the leaves at p have turned (about 0..1): the tree's own stage, further on at the top and
        the outside of the crown than low down and within, and uneven from bough to bough."""
        lo, hi = self.span
        up = (p[1] - lo[1]) / max(hi[1] - lo[1], 1e-6)
        out = min(1.0, math.hypot(p[0] - self.heart[0], p[2] - self.heart[2]) / max(0.5 * max(hi[0] - lo[0], hi[2] - lo[2]), 1e-6))
        return self.K["turn"] + 0.2 * (up - 0.5) + 0.2 * (out - 0.5) + self.arng.normal(0, 0.13)

    @staticmethod
    def cell(rects, v):
        """Autumn: the cell of `rects` (the most turned first) for leaves turned v."""
        if len(rects) == 2:
            return rects[0 if v > 0.5 else 1]
        return rects[0 if v > 0.62 else 2 if v < 0.38 else 1]

    def fallen(self, v, k=1.0):
        """Autumn: whether the card for leaves turned v has gone (its leaves are down)."""
        return self.arng.random() < self.K["fall"] * k * (0.5 + min(max(v, 0.0), 1.0))

    def au_card(self, v, k, *a, **kw):
        """leaf_card(), unless the leaves have fallen: then it is laid on a mesh that is thrown away, so that the
        cards after it get the random numbers they had."""
        mb = self.mb
        if self.fallen(v, k):
            self.mb = MeshBuilder()
        self.leaf_card(*a, **kw)
        self.mb = mb

    def skeleton(self, P):
        return grow(P)

    def wood(self, b, sides, keep=None, v0=None):
        pts, rad = [s[0] for s in b["secs"]], [s[2] for s in b["secs"]]
        if keep is not None:
            pts, rad = [pts[i] for i in keep], [rad[i] for i in keep]
        if b["level"] == 0:  # the root flare: two more rings low on the bole, swelling to the ground
            p0, p1, r0, r1 = pts[0], pts[1], rad[0], rad[1]
            hs = [0.0, 0.3, 0.8, 1.5] if self.lod == "full" else [0.0, 0.6] if self.lod == "mid" else [0.0]
            ln = float(np.linalg.norm(p1 - p0))
            hs = [h for h in hs if h < ln - 0.05]  # (a stem that bends sooner: rings past its bend would stand up as a sleeve)
            fl = self.P["flare"]
            lowp = [_mix(p0, p1, h / ln) for h in hs]
            lowr = [_mix(r0, r1, h / ln) * (1 + fl * math.exp(-h / 0.4) + 0.06 * math.exp(-h / 1.5)) for h in hs]
            vrad = [_mix(r0, r1, h / ln) for h in hs] + rad[1:]  # (the flare's rings take the bole's, unswollen)
            pts, rad = lowp + pts[1:], lowr + rad[1:]
        else:
            vrad = rad
        r_mean = max(rad[0], 0.02)
        vper = max(self.K["vper"] * r_mean / 0.36, 0.5)
        start = self.rng.uniform(0, 1)  # (drawn always, so that the rest of the tree is as it was)
        if b["level"] and rad[0] < STOUT:  # a thin limb: one V rate for the whole limb, set by its foot
            self.bark(b, pts, rad, sides, vper, start if v0 is None else v0)
            return
        # The bole and the stout limbs: V climbs by the strip heights each ring's own girth asks for (the strip is
        # laid VPER m up a 0.36 m trunk and wraps once round any limb), so that the scan keeps its shape as the limb
        # tapers. With one V rate for the whole limb, set by its flared foot, the bark ran into long streaks up the
        # bole. A limb that grows on from its parent's end (the leader) carries on its V and its turn, with no seam.
        par = self.sk[b["parent"]] if b["parent"] >= 0 else None
        carry = par.get("bark_end") if par is not None and np.allclose(par["secs"][-1][0], pts[0], atol=1e-4) else None
        vs = [carry[0] if carry else start / vper if v0 is None else v0 / vper]
        for i in range(1, len(pts)):
            r = 0.5 * (vrad[i - 1] + vrad[i])
            vs.append(vs[-1] + float(np.linalg.norm(pts[i] - pts[i - 1])) / max(self.K["vper"] * r / 0.36, 0.5))
        vs = fold_on_rings(vs)
        end = self.bark(b, pts, rad, sides, vper, start if v0 is None else v0, vs=vs, e1=carry[1] if carry else None,
                        a0=carry[2] if carry else 0.0)
        if end is not None:
            b["bark_end"] = (vs[-1], end[0], end[1])

    def bark(self, b, pts, rad, sides, vper, v0, vs=None, e1=None, a0=0.0):
        """The tube of one branch (a species may lay its bark another way: build_woodtrees.py)."""
        return tube(self.mb, pts, rad, sides, self.K["bark"], vper, twist=0.15 if b["level"] == 0 else 0.0, ground=b["level"] == 0, v0=v0,
                    vs=vs, e1=e1, a0=a0)

    def ribbon(self, b):
        """A twig as one flat strip of bark (the material is two-sided): two triangles where a tube takes six,
        which buys the crown its leaves. Its face is turned up, so that it shows from the trail below and from the side."""
        (p0, R, r0), (p1, _, r1) = b["secs"][0], b["secs"][-1]
        ax = unit(p1 - p0)
        side = np.cross(ax, unit(UP + self.rng.normal(0, 0.5, 3)))
        side = unit(side) if np.linalg.norm(side) > 0.2 else R[:, 0]
        n = unit(np.cross(side, ax))
        w0, w1 = max(r0, 0.02) * 1.3, max(r0 * 0.35, 0.012)
        BARK, VPER = self.K.get("twig", self.K["bark"]), self.K["vper"]
        u0, u1 = bp.cell_uv(BARK, 0.3, 0.2), bp.cell_uv(BARK, 0.7, 0.2 + min(0.6, float(np.linalg.norm(p1 - p0)) / VPER))
        self.mb.quad([p0 - side * w0, p0 + side * w0, p1 + side * w1, p1 - side * w1],
                     [u0, (u1[0], u0[1]), u1, (u0[0], u1[1])], [n] * 4)

    def leaf_card(self, base, axis, side, h, rect, bend=0.0, flat=0.6, hang=0.0):
        # A spray is held out and up from the crown, flat to the light (its width level): seen from the ground,
        # near or far, such a card is never edge on. The rest keep the roll they grew with.
        out = np.array([base[0] - self.heart[0], 0.0, base[2] - self.heart[2]])
        hung = self.rng.random() < hang
        if hung:  # or hangs from its twig like a curtain, its face out of the crown
            axis = unit(unit(out) * 0.25 - UP * 0.9 + self.rng.normal(0, 0.2, 3))
            side = np.cross(axis, unit(out) + self.rng.normal(0, 0.35, 3))
            base = base - axis * 0.25 * h
        elif flat:
            lift = self.P.get("card_lift", (0.4, 0.3))  # how far a spray is turned up, and out of the crown
            axis = unit(unit(axis) + UP * lift[0] + unit(out) * lift[1] * min(1.0, float(np.linalg.norm(out)) / 2.0))
        if not hung and self.rng.random() < flat:
            lev = np.cross(axis, unit(UP + self.rng.normal(0, 0.3, 3)))
            if np.linalg.norm(lev) > 0.25:
                side = lev
        side = unit(side - axis * np.dot(side, axis))
        w = h * _aspect(rect)
        nrm = unit(np.cross(side, axis))
        if nrm[1] > 0:
            nrm = -nrm  # a bent card droops
        tipy = base[1] + axis[1] * h
        lo = min(base[1], tipy) - abs(side[1]) * w * 0.5 - (h * 0.5 * math.sin(bend) if bend else 0.0)
        floor = self.P.get("floor", FLOOR)
        if lo < floor:
            base = base + UP * (floor - lo)
        card(self.mb, self.rng, base, axis, side, h, w, rect, self.cn, bend, nrm)

    def build(self):
        P, rng, sk = self.P, self.rng, self.sk
        BOUGHS, SPRAYS, TIPS, CANOPY, LIMITS = (self.K[k] for k in ("boughs", "sprays", "tips", "canopy", "limits"))
        segs = P["segments"]
        if self.lod == "full":
            for b in sk:
                if b["level"] == P["levels"]:
                    self.ribbon(b)
                else:
                    self.wood(b, segs[b["level"]])
            lf = P["leaves"]
            for b in sk:
                for o, R, end in b["leaves"]:
                    s = rng.uniform(*lf["size"])
                    u = rng.random()
                    if end:  # the bough's end: the big cell, along the twig
                        rect, s = BOUGHS[int(rng.integers(len(BOUGHS)))], s * 1.45
                        R = R @ RY(rng.uniform(0, 2 * math.pi))
                    elif u < lf.get("tips", 0.1):
                        rect, s = TIPS[int(rng.integers(len(TIPS)))], s * 0.62
                    elif u < lf.get("tips", 0.1) + lf.get("boughs", 0.4):  # a mass of leaf: the crown's body
                        rect, s = BOUGHS[int(rng.integers(len(BOUGHS)))], s * 1.25
                    else:
                        rect = SPRAYS[int(rng.integers(len(SPRAYS)))]
                    bend = rng.uniform(0.2, 0.5) if rng.random() < lf.get("bent", 0.12) else 0.0
                    if self.autumn:
                        v = self.tone(o)
                        rect = self.cell(BOUGHS if rect in BOUGHS else TIPS if rect in TIPS else SPRAYS, v)
                        self.au_card(v, 1.0, o - R[:, 1] * 0.04 * s, R[:, 1], R[:, 0], s, rect, bend, flat=P.get("flat", 0.6),
                                     hang=0.0 if end else P.get("hang", 0.36))
                        continue
                    self.leaf_card(o - R[:, 1] * 0.04 * s, R[:, 1], R[:, 0], s, rect, bend, flat=P.get("flat", 0.6),
                                   hang=0.0 if end else P.get("hang", 0.36))
        elif self.lod == "mid":
            for b in sk:
                lv, n = b["level"], len(b["secs"]) - 1
                if lv == 0:
                    self.wood(b, 6)
                elif lv == 1:
                    self.wood(b, 3 if b["secs"][0][2] < 0.12 else 4, keep=sorted({0, n // 3, (2 * n) // 3, n}))
                elif lv == 2 and lv < P["levels"]:
                    self.wood(b, 3, keep=[0, n])
            twigs_left = sum(1 for b in sk if b["level"] == P["levels"])
            for b in sk:
                if b["level"] != P["levels"]:
                    continue
                twigs_left -= 1
                o, R = b["secs"][0][0], b["secs"][0][1]
                h = (b["length"] + P.get("mid_card", 1.35)) * rng.uniform(0.95, 1.15)
                rect = BOUGHS[int(rng.integers(len(BOUGHS)))] if rng.random() < 0.7 else CANOPY
                roll = rng.uniform(0, 2 * math.pi)
                R1 = R @ RY(roll)
                bend = rng.uniform(0.15, 0.4) if rng.random() < 0.3 else 0.0
                if self.autumn:  # (the canopy cell is the half-turned one of the three big cells)
                    v = self.tone(o)
                    self.au_card(v, 0.6, o - R[:, 1] * 0.08 * h, R1[:, 1], R1[:, 0], h, self.cell([BOUGHS[0], CANOPY, BOUGHS[1]], v), bend, flat=0.5,
                                 hang=P.get("mid_hang", 0.0))
                else:
                    self.leaf_card(o - R[:, 1] * 0.08 * h, R1[:, 1], R1[:, 0], h, rect, bend, flat=0.5, hang=P.get("mid_hang", 0.0))
                # a second across it, so that it has body from every side (while the budget lasts)
                if rng.random() < P.get("mid_second", 0.6) and len(self.mb.tris) + 2 * (twigs_left + 2) <= LIMITS["_mid"]:
                    R2 = R @ RY(roll + math.pi / 2 + rng.normal(0, 0.2)) @ RX(rng.normal(0, 0.25))
                    rect2 = BOUGHS[int(rng.integers(len(BOUGHS)))]
                    if self.autumn:
                        v = self.tone(o)
                        self.au_card(v, 1.6, o - R[:, 1] * 0.08 * h, R2[:, 1], R2[:, 0], h * 0.9, self.cell(BOUGHS, v), flat=0.0)
                    else:
                        self.leaf_card(o - R[:, 1] * 0.08 * h, R2[:, 1], R2[:, 0], h * 0.9, rect2, flat=0.0)
        else:
            for b in sk:  # the trunk (a tree of several stems has as many)
                if b["level"] == 0:
                    n = len(b["secs"]) - 1
                    self.wood(b, 4, keep=sorted({0, n // 2, n}))
            ncards = sum(1 for k, b in enumerate(sk) if b["level"] == 2 and not k % P.get("far_every", 1))
            for b in sorted((b for b in sk if b["level"] == 1), key=lambda b: -b["secs"][0][2]):  # the stoutest limbs, while the budget lasts
                if len(self.mb.tris) + 6 + 2 * ncards <= LIMITS["_far"]:
                    self.wood(b, 3, keep=[0, len(b["secs"]) - 1])
            for k, b in enumerate(sk):
                if b["level"] != 2 or k % P.get("far_every", 1):  # (a tree of many light branches: a card for every few)
                    continue
                o, R = b["secs"][0][0], b["secs"][0][1]
                e = b["secs"][-1][0]
                ax = unit(e - o)
                h = (float(np.linalg.norm(e - o)) + (P["length"][3] if P["levels"] > 2 else 0.0) + P.get("far_card", 1.8)) * rng.uniform(0.9, 1.05)
                # faces the way out of the crown, more or less: a far tree is seen from the side
                out = unit(np.array([o[0] - self.heart[0], 0.25, o[2] - self.heart[2]]) + rng.normal(0, 0.45, 3))
                side = np.cross(ax, out)
                if np.linalg.norm(side) < 0.2:
                    side = np.cross(ax, UP + rng.normal(0, 0.3, 3))
                if self.autumn:
                    v = self.tone(o)
                    self.au_card(v, 0.5, o - ax * 0.1 * h, ax, side, h, self.cell([BOUGHS[0], CANOPY, BOUGHS[1]], v), flat=0.0)  # (its cards are few: half as many go)
                else:
                    self.leaf_card(o - ax * 0.1 * h, ax, side, h, CANOPY, flat=0.0)
        return self.mb


# ----------------------------------------------------------------------------------------------
# the three oaks
# ----------------------------------------------------------------------------------------------
def habit(**kw):
    P = dict(BASE)
    P.update(kw)
    return P


OAKS = {
    # Broad: a short stout bole to 4 m, then heavy limbs nearly level, the lowest the longest; a low wide dome,
    # wider than it is tall.
    "oak_0": habit(seed=5101, length=[7.5, 5.4, 2.9, 1.7], radius=[0.56, 0.7, 0.62, 0.55], taper=[0.5, 0.62, 0.62, 0.8],
                   start=[0, 0.52, 0.3, 0.15], children=[7, 4, 3], limb_ang=(84, 38), limb_len=(1.05, 0.8), leader=0.8, leader_tilt=(14, 40),
                   fscale=[-1.0, -7.0, -1.0, 1.0], up_bias=[0, 0.0, 0.3, 0.2]),
    # Forked: the bole divides at 4.5 m into three great stems that rise and arch out, each a tree's worth of
    # boughs; a low limb below the fork.
    "oak_1": habit(seed=5212, length=[5.7, 7.2, 2.7, 1.6], radius=[0.6, 0.74, 0.55, 0.55], taper=[0.16, 0.7, 0.62, 0.8],
                   sections=[4, 8, 3, 1], start=[0, 0.5, 0.42, 0.15], children=[4, 7, 3], leader=1.0, leader_tilt=(26, 20),
                   limbs=[(0.78, 74, 205, 0.62, 0.5), (0.93, 38, 140, 1.0, 0.95), (0.97, 42, 265, 0.95, 0.9), (0.86, 70, 330, 0.6, 0.5)],
                   fscale=[-1.0, 5.0, -1.0, 1.0], up_bias=[0, 0.0, 0.45, 0.2], gnarl=[0.05, 0.2, 0.22, 0.15]),
    # Tall: the trunk carries on up through the crown, the limbs irregular, the crown fuller to one side with one
    # long low limb.
    "oak_2": habit(seed=5323, length=[9.6, 5.1, 3.0, 1.7], radius=[0.5, 0.72, 0.62, 0.55], taper=[0.6, 0.62, 0.62, 0.8],
                   start=[0, 0.42, 0.28, 0.15], children=[7, 4, 3], limb_ang=(80, 36), limb_len=(1.25, 0.7), leader=0.75, leader_tilt=(18, 160),
                   lean=(0.05, 2.0), wide=0.8, vary=0.25, fscale=[-3.0, -7.0, -1.0, 1.0], up_bias=[0, 0.0, 0.3, 0.2]),
}
LIMITS = {"": 4500, "_mid": 1200, "_far": 150}
LOD = {"": "full", "_mid": "mid", "_far": "far"}
# What Oak needs to know of an atlas: its bark strip and leaf cells, the metres of trunk the strip stands for, and the
# triangle budgets. Another species passes its own (build_woodtrees.py), with optionally "twig" (the strip the twig
# ribbons take, if not the bark's).
KIT = dict(atlas=ATLAS, bark=BARK, boughs=BOUGHS, sprays=SPRAYS, tips=TIPS, canopy=CANOPY, vper=VPER, limits=LIMITS)
# Autumn (oakau_0..2: the same skeletons with the atlas "oakau"): how far each oak has turned (Oak.tone; an oak
# turns late, so even the furthest on keeps green boughs low and within), and the share of the cards that have gone
# from a half-turned crown (an oak holds its leaves the longest of the woods' trees).
AUTUMN = dict(fall=0.10, turn={"oak_0": 0.5, "oak_1": 0.7, "oak_2": 0.3})


def oak(name, suf="", season=""):
    """The builder of oak_N (or with season "au" of oakau_N) at the weight `suf`."""
    k = dict(KIT, atlas=ATLAS + season, turn=AUTUMN["turn"][name], fall=AUTUMN["fall"]) if season else KIT
    return Oak(OAKS[name], LOD[suf], k)


ATLASES = {ATLAS + season: (lambda season=season: build_oak_textures(season)) for season in SEASONS}
# For bu.check() and bu.load_model(): name -> (atlas, builder, triangle limit).
PLANTS = {au_name(name, season) + suf: (ATLAS + season, (lambda name=name, suf=suf, season=season: oak(name, suf, season).build()), LIMITS[suf])
          for season in SEASONS for name in OAKS for suf in LOD}
HEIGHT, SPREAD, FIRST_LIMB = (15.5, 20.5), (15.0, 20.5), 3.5


def measure(P):
    """(height, crown spread in x and z, height of the lowest limb's foot) of the full model."""
    mb = Oak(P, "full").build()
    v = np.array(mb.verts)
    sk = grow(P)
    first = min(b["secs"][0][0][1] for b in sk if b["level"] == 1 and sk[b["parent"]]["level"] == 0)
    return float(v[:, 1].max()), float(v[:, 0].max() - v[:, 0].min()), float(v[:, 2].max() - v[:, 2].min()), first


def _lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def model_colour(name, atlas, cells, cache={}):
    """(the mean colour of the leaves of the model `name` as it is seen, sRGB 0..1 averaged in linear light: each
    leaf cell's own mean, weighed by the area of the model's cards that show it and by how much of the cell is leaf;
    the area of leaf, m2)."""
    from PIL import Image
    if atlas not in cache:
        alb = _lin(np.asarray(Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB"), np.float64) / 255)
        mask = np.asarray(Image.open(os.path.join(TEX, atlas + "_mask.png")).convert("L")) >= 128
        cache[atlas] = [(mask[r[1]:r[3], r[0]:r[2]].mean(), alb[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]].mean(0)) for r in cells]
    j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
    pr = j["meshes"][0]["primitives"][0]
    pos, uv = bu.accessor(j, b, pr["attributes"]["POSITION"]).astype(np.float64), bu.accessor(j, b, pr["attributes"]["TEXCOORD_0"]).astype(np.float64)
    idx = bu.accessor(j, b, pr["indices"]).reshape(-1, 3)
    t = pos[idx]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    c = uv[idx].mean(1) * SIZE
    tot, w = np.zeros(3), 0.0
    for r, (share, mean) in zip(cells, cache[atlas]):
        a = area[(c[:, 0] > r[0]) & (c[:, 0] < r[2]) & (c[:, 1] > r[1]) & (c[:, 1] < r[3])].sum() * share
        tot, w = tot + a * mean, w + a
    return _srgb(tot / max(w, 1e-9)), w


def check_weights(name, atlas, cells, tol=0.05):
    """Autumn: the three weights of a tree are one colour (a tree's cards are of several stages of turning)."""
    cols = [model_colour(name + suf, atlas, cells)[0] for suf in LOD]
    d = max(float(np.abs(c - cols[0]).max()) for c in cols[1:])
    print("%-18s leaves sRGB %s  _mid %s  _far %s%s" % (name, *((c * 255).round().astype(int) for c in cols),
                                                       "" if d < tol else "   FAIL: the weights differ in colour"))
    return d < tol


def check(season=""):
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = [ATLAS + season], {k: v for k, v in PLANTS.items() if v[0] == ATLAS + season}, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name, P in OAKS.items():
        name = au_name(name, season)
        for suf in LOD:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + suf + ".glb"))
            pos = bu.accessor(j, b, j["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
            low = pos[pos[:, 1] < CLEAR]
            reach = float(np.hypot(low[:, 0], low[:, 2]).max())
            h, sx, sz = float(pos[:, 1].max()), float(np.ptp(pos[:, 0])), float(np.ptp(pos[:, 2]))
            good = reach < 1.0 and HEIGHT[0] <= h <= HEIGHT[1] and SPREAD[0] <= max(sx, sz) <= SPREAD[1] and min(sx, sz) >= SPREAD[0] * 0.85
            print("%-10s height %.1f m  crown %.1f x %.1f m  below %.1f m nothing beyond %.2f m of the foot%s" % (
                name + suf, h, sx, sz, CLEAR, reach, "" if good else "   FAIL: size or clear bole"))
            ok = ok and good
        first = measure(P)[3]
        print("%-10s lowest limb leaves the trunk at %.1f m" % (name, first))
        if first < FIRST_LIMB:
            print("   FAIL: a limb below %.1f m" % FIRST_LIMB)
            ok = False
    # The leaves are the Spring woods' oak green (within a little of build_spring.py's oak cell, in sRGB).
    from PIL import Image

    def leaf_mean(atlas, rects):
        alb = np.asarray(Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB"), np.float64)
        mask = np.asarray(Image.open(os.path.join(TEX, atlas + "_mask.png")).convert("L")) >= 128
        return np.concatenate([alb[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects]).mean(0)
    mine = leaf_mean(ATLAS + season, LEAF_CELLS)
    print("oak leaf mean sRGB %s" % mine.round().astype(int), end="")
    if season:
        print()
        for name in OAKS:
            ok = check_weights(au_name(name, season), ATLAS + season, LEAF_CELLS) and ok
    elif os.path.exists(os.path.join(TEX, "spring_albedo.jpg")):
        theirs = leaf_mean("spring", bs.CELLS["oak"])
        near = np.abs(mine - theirs).max() < 28
        print("  (the Spring woods' oak: %s)%s" % (theirs.round().astype(int), "" if near else "   FAIL: not the Spring woods' green"))
        ok = ok and near
    else:
        print()
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + season + "_mask.png")).convert("L")) >= 128
    for nm, rects in (("boughs", BOUGHS), ("sprays", SPRAYS), ("tips", TIPS), ("canopy", [CANOPY])):
        share = np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in rects])
        gaps = (0.15 if season else 0.18) < share < 0.6  # (an autumn spray has lost some leaves)
        print("%-7s %.0f%% leaf%s" % (nm, 100 * share, "" if gaps else "   FAIL: a mat, or too thin"))
        ok = ok and gaps
    print("oak checks passed" if ok else "oak checks FAILED")
    return ok


def colours(season=""):
    """The mean colour (sRGB, averaged in linear light) of the leaves, for core/meshes.cpp's leafColour: in autumn
    each tree's own, since its cards are of the stage it has turned to."""
    from PIL import Image
    if season:
        for name in OAKS:
            c = model_colour(au_name(name, season), ATLAS + season, LEAF_CELLS)[0]
            print('{"%s", 0x%02x%02x%02x},' % (au_name(name, season), *(int(round(v * 255)) for v in c)))
        return
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64) / 255
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
    px = np.concatenate([lin[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in LEAF_CELLS])
    m = px.mean(0)
    s = np.where(m <= 0.0031308, m * 12.92, 1.055 * m ** (1 / 2.4) - 0.055)
    for name in OAKS:
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in s)))


# ----------------------------------------------------------------------------------------------
# previews (Cycles): an English wood's floor instead of build_utah's red sand
# ----------------------------------------------------------------------------------------------
def woodland(sc, sun=2.8):
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.13, 0.05, 1)
    bpy.data.objects["sun"].data.energy = sun
    return sc


def _both():
    """bu.PLANTS for load_model: these and the Spring woods' (for spring_0)."""
    d = dict(bs.PLANTS)
    d.update(PLANTS)
    return d


def _extent(name):
    j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
    acc = j["accessors"][j["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    return acc["min"], acc["max"]


def render_row(names, out, res=(2400, 1150), gap=1.5, spring=True, samples=40, az=-90):
    """The models in a row beside a 1.8 m figure; with `spring`, today's spring_0 first, as the woods place it
    (x1.9, then x1.85 taller)."""
    import bpy
    bp.reset_scene()
    saved, bu.PLANTS = bu.PLANTS, _both()
    try:
        x, obs = 0.0, []
        bu.human(x, -1.0)
        x += 1.5
        if spring:
            lo, hi = _extent("spring_0")
            x += -lo[0] * 1.9
            a = bu.load_model("spring_0", x=x)
            for o in a:
                o.scale = (o.scale[0] * 1.9, o.scale[1] * 1.9, o.scale[2] * 1.9 * 1.85)
            obs += a
            x += hi[0] * 1.9
        for name in names:
            lo, hi = _extent(name)
            x += -lo[0] + gap
            obs += bu.load_model(name, x=x)
            x += hi[0]
        bpy.context.view_layer.update()
        sc = woodland(bu.stage(res, samples=samples))
        lo, hi = bu.bounds(obs)
        bu.aim(sc, [-1.5, -1.0, 0.0], [x + 0.5, 1.0, hi[2]], az, 3.0, lens=85, fill=1.0)
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    finally:
        bu.PLANTS = saved


def render_trail(name, out, off=8.0, res=(1000, 1000), samples=40, lens=20):
    """What a rider sees: eye height 1.7 m, `off` metres from the foot, looking up into the crown."""
    import bpy
    from mathutils import Vector
    bp.reset_scene()
    saved, bu.PLANTS = bu.PLANTS, _both()
    try:
        obs = bu.load_model(name)
        bu.human(1.6, -0.6)
        sc = woodland(bu.stage(res, samples=samples))
        lo, hi = bu.bounds(obs)
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.data.lens = lens
        cam.location = Vector((-off * 0.45, -off * 0.893, 1.7))
        cam.rotation_euler = (Vector((0.0, 0.0, hi[2] * 0.5)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(cam)
        sc.camera = cam
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    finally:
        bu.PLANTS = saved


def render_spray(out, res=(1500, 820), samples=48):
    """The spray cards themselves, upright at their real sizes beside the 1.8 m figure: a shoot tip, a spray,
    a bough end and the far canopy cell as the _mid twin uses it."""
    import bpy
    rng = np.random.default_rng(1)
    mb = MeshBuilder()
    x = 0.9
    for rect, h in ((TIPS[0], 0.85), (TIPS[1], 0.85), (SPRAYS[0], 1.4), (SPRAYS[1], 1.4), (BOUGHS[0], 2.3), (CANOPY, 3.2)):
        w = h * _aspect(rect)
        x += w * 0.5
        card(mb, rng, np.array([x, 0.02, 0.0]), UP, np.array([1.0, 0.0, 0.0]), h, w, rect, lambda p: unit(np.array([0.0, 0.3, 1.0])))
        x += w * 0.5 + 0.12
    mb.quad([(0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.05, 0.0, 0.05), (0.0, 0.0, 0.05)], [bp.cell_uv(BARK, 0.4, 0.5)] * 4, [UP] * 4)  # (stands at y = 0)
    tmp = "oak_cards_tmp"
    bp.export_model(tmp, ATLAS, mb)
    bp.reset_scene()
    saved, bu.PLANTS = bu.PLANTS, dict(_both(), **{tmp: (ATLAS, None, 0)})
    try:
        obs = bu.load_model(tmp)
        bu.human(0.25, 0.0)
        sc = woodland(bu.stage(res, samples=samples))
        bpy.data.objects["sun"].rotation_euler = (math.radians(55), 0, math.radians(25))
        bu.aim(sc, [-0.3, -0.2, 0.0], [x, 0.2, 3.3], -90, 2.0, lens=85, fill=1.0)
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    finally:
        bu.PLANTS = saved
        os.remove(os.path.join(MODEL_DIR, tmp + ".glb"))


def main():
    args = sys.argv[1:]
    season = "au" if "autumn" in args else ""  # (the word "autumn" turns every step to the autumn oaks, oakau_N)
    names = [a for a in args if a in OAKS]
    what = {a for a in args if a not in names and a != "autumn"} or ({"textures", "models", "check"} if season else {"textures", "models", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names
    if "textures" in what:
        build_oak_textures(season)
        print("wrote textures to", TEX)
    if "models" in what:
        for name, P in OAKS.items():
            if not sel(name):
                continue
            for suf in LOD:
                mb = finish_plant(oak(name, suf, season).build())
                assert len(mb.tris) <= LIMITS[suf], (name + suf, len(mb.tris), "over the triangle budget")
                bp.export_model(au_name(name, season) + suf, ATLAS + season, mb)
            print("%s: height %.1f m, crown %.1f x %.1f m, lowest limb at %.1f m" % ((au_name(name, season),) + measure(P)))
    if "check" in what and not check(season):
        sys.exit(1)
    if "colours" in what:
        colours(season)
    if "previews" in what and season:  # (the autumn trees' previews are build_woodtrees.py's: all five species in one row)
        print("previews: python3 -I tools/plants/build_woodtrees.py autumn previews")
    elif "previews" in what:
        render_row([n for n in OAKS if sel(n)], os.path.join(PREV, "oak_lineup.png"))
        for name in OAKS:
            if sel(name):
                render_trail(name, os.path.join(PREV, name + "_trail.png"))
                render_row([name, name + "_mid", name + "_far"], os.path.join(PREV, name + "_lods.png"), res=(1800, 950), spring=False, samples=32)
        render_spray(os.path.join(PREV, "oak_spray.png"))


if __name__ == "__main__":
    main()
