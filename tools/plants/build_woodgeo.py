# build_woodgeo.py - the Spring woods' floor plants as real geometry, for where the rider is close enough to see
# that tools/plants/build_spring.py's bluebells, ramsons and cow parsley and build_woodfloor.py's male fern are
# pictures on cards. After photographs of each (bells, umbels, leaves and fronds close up):
#   bluebellgeo_0/1    English bluebell (Hyacinthoides non-scripta): a clump of arching, nodding stems, each hung down
#                      ONE side with tubular violet-blue bells: six tepals each, their tips curled back, the throat
#                      dark with cream anthers, buds at the tip; strap-shaped, channelled, glossy dark leaves lying outwards.
#   ramsonsgeo_0/1     ramsons (Allium ursinum): a clump of broad elliptical bright leaves on short stalks, each a
#                      curved surface folded along its midrib; bare three-sided stalks carrying a loose half-round
#                      umbel of white six-tepalled stars, a green ovary at the middle of each.
#   cowparsleygeo_0/1  cow parsley (Anthriscus sylvestris): thin ridged branching stems (some flushed purple), every
#                      branch ending in a compound umbel: rays, and an umbellet of tiny white flowers on each; ferny
#                      leaves, cut two or three times, from the foot and the lower joints.
#   maleferngeo_0/1    male fern (Dryopteris filix-mas): a shuttlecock of arching fronds on a scaly brown crown; every
#                      pinna modelled (a tapering blade, toothed into pinnules, curling down at its tip).
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump:
#   <name>.glb       1,000 - 3,000 triangles: within about 10 m of the camera
#   <name>_mid.glb     200 -   500 triangles: about 10 to 22 m (fewer bells, flowers and stem sides; a frond, an
#                    umbel or a ferny leaf is one bent, cut-out surface)
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "woodgeo", holds their surfaces: tepal, leaf and stem skins that the geometry is wrapped in (opaque:
# the shape is the mesh's, not a cut-out's), and four kinds of cut-out cell where the detail is finer than
# triangles can afford: a fern pinna's teeth, a cow parsley umbellet and leaflet, and (for the mid and far levels
# only) a whole frond, a whole umbel and a whole ferny leaf. The cut-out pieces are cut close to their outline.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_woodgeo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_woodgeo.py textures     # only the atlas
#     python3 -I tools/plants/build_woodgeo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_woodgeo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_woodgeo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_woodgeo.py lineup       # only the line-up
#     python3 -I tools/plants/build_woodgeo.py models previews bluebellgeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{bluebellgeo,ramsonsgeo,cowparsleygeo,maleferngeo}_{0,1}{,_mid,_far}.glb
#     game/assets/plants/textures/woodgeo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, woodgeo_lineup.png (the line-up also to LINEUP_COPY, if that folder is there)
#
# Conventions as build_spring.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL,
# TEXCOORD_0, material "plant:woodgeo", no images embedded, baseColorFactor = mean linear colour of the atlas's
# opaque texels, DirectX normal maps, UVs inside [0,1]. Normals are smooth over every stem, petal and leaf (the
# game lights a model that has UVs by its own normals). A small part's UVs keep to the middle of its cell, and the
# mid and far levels' to a smaller middle still, so that a low mip does not reach the next cell. Fixed seeds:
# deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
from build_plants import Canvas, MeshBuilder, fbm, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "woodgeo"
LINEUP_COPY = "/mnt/project-files/"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LODS = ("", "_mid", "_far")
BUDGET = {"": (1000, 3000), "_mid": (200, 500), "_far": (30, 80)}

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Skins (opaque; a cell's bottom is the part's base). Bluebell: one tepal (its midvein up the middle), the throat
# looked into (anthers), the stem (pale at the foot, green, violet-flushed where the bells hang), a strap leaf.
BB_TEPAL = (0, 0, 96, 192)
BB_THROAT = (0, 192, 96, 288)
BB_STEM = (96, 0, 136, 288)
BB_LEAF = (136, 0, 232, 448)
# Ramsons: a leaf (midrib up the middle, the veins beside it), the stalk, a tepal, the ovary's green.
RS_LEAF = (232, 0, 424, 448)
RS_STALK = (424, 0, 464, 288)
RS_TEPAL = (464, 0, 512, 128)
RS_OVARY = (464, 128, 512, 176)
# Cow parsley: a ridged green stem, one flushed purple. Male fern: the stipe (brown and scaly below, green above).
CP_STEM = (0, 288, 48, 448)
CP_STEMP = (48, 288, 96, 448)
MF_STIPE = (96, 288, 136, 448)
# Cut-outs. A fern pinna lying along X (its base on the left), unrolled to the cell's full height: the mesh tapers it.
MF_PINNA = [(512, 0, 1024, 80), (512, 80, 1024, 160)]
# A cow parsley umbellet looked down on; one division of its leaf (the base at the bottom).
CP_UMBELLET = [(512, 160, 640, 288), (640, 160, 768, 288)]
CP_LEAFLET = [(768, 160, 896, 352), (896, 160, 1024, 352)]
# For the mid and far levels: a whole frond's blade (base at the bottom), a whole umbel looked down on, a whole leaf.
MF_FROND = [(0, 448, 176, 1024), (176, 448, 352, 1024)]
CP_UMBEL = (352, 448, 608, 704)
CP_LEAF = (608, 448, 832, 768)
PAD = 4.0  # a cell's UVs keep this far inside it


def cuv(rect, fx, fy, pad=PAD):
    """UV of (fx right, fy up from the bottom) in a cell."""
    x0, y0, x1, y1 = rect[0] + pad, rect[1] + pad, rect[2] - pad, rect[3] - pad
    return ((x0 + (x1 - x0) * fx) / SIZE, (y1 - (y1 - y0) * fy) / SIZE)


def mid_of(rect, k, fy=0.5):
    """The middle `k` of a cell (about `fy` of its height): what the lower levels' small parts are mapped to."""
    w, h = (rect[2] - rect[0]) * k * 0.5, (rect[3] - rect[1]) * k * 0.5
    cx, cy = (rect[0] + rect[2]) * 0.5, rect[3] - (rect[3] - rect[1]) * fy
    cy = min(max(cy, rect[1] + h + PAD), rect[3] - h - PAD)
    return (cx - w, cy - h, cx + w, cy + h)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def fill(cv, rect, fn):
    """Paint a cell from fn(u, v) -> (colour, height, roughness[, alpha]); u right, v up, both 0..1."""
    x0, y0, x1, y1 = (int(round(c * SS)) for c in rect)
    h, w = y1 - y0, x1 - x0
    u = np.broadcast_to(((np.arange(w) + 0.5) / w)[None, :], (h, w)).astype(np.float32)
    v = np.broadcast_to(1 - ((np.arange(h) + 0.5) / h)[:, None], (h, w)).astype(np.float32)
    out = fn(u, v)
    a = np.clip(out[3], 0, 1).astype(np.float32) if len(out) > 3 else np.ones((h, w), np.float32)
    cv.rgb[y0:y1, x0:x1] = np.clip(out[0], 0, 1) * a[..., None]  # (the canvas is premultiplied)
    cv.a[y0:y1, x0:x1] = a
    cv.hgt[y0:y1, x0:x1] = np.broadcast_to(out[1], (h, w)) * a
    cv.rough[y0:y1, x0:x1] = np.broadcast_to(out[2], (h, w)) * a


def cell_canvas(rect):
    """A canvas of one cell's size (so that nothing painted in it spills into the next): local pixels, row 0 on top."""
    return Canvas(int((rect[2] - rect[0]) * SS), int((rect[3] - rect[1]) * SS), SS, SS)


def blit(cv, sub, rect):
    x0, y0 = int(rect[0] * SS), int(rect[1] * SS)
    for k in ("rgb", "a", "hgt", "rough"):
        getattr(cv, k)[y0:y0 + sub.h, x0:x0 + sub.w] = getattr(sub, k)


def ramp(v, stops):
    """Colour along v through stops = [(v, colour), ...]."""
    out = np.zeros(v.shape + (3,), np.float32)
    for i in range(3):
        out[..., i] = np.interp(v, [s[0] for s in stops], [s[1][i] for s in stops])
    return out


def gauss(x, s):
    return np.exp(-0.5 * (x / s) ** 2)


def paint_bluebell(cv, rng):
    h, w = (BB_TEPAL[3] - BB_TEPAL[1]) * SS, (BB_TEPAL[2] - BB_TEPAL[0]) * SS
    n1 = fbm(rng, h, w, 2.2, 2.0)

    def tepal(u, v):  # violet-blue: deeper at the base and along the midvein, paler at the curled tip and the edges
        c = ramp(v, [(0.0, rgb(70, 66, 164)), (0.3, rgb(80, 80, 194)), (0.75, rgb(94, 90, 206)), (1.0, rgb(118, 112, 222))])
        vein = gauss(u - 0.5, 0.07)
        edge = smoothstep(0.3, 0.5, np.abs(u - 0.5))
        lum = 1 - 0.2 * vein + 0.07 * edge + 0.035 * n1 + 0.03 * np.sin(u * 2 * math.pi * 7)
        return c * lum[..., None], 1.6 * vein + 0.25 * np.sin(u * 2 * math.pi * 7), 0.42
    fill(cv, BB_TEPAL, tepal)

    def throat(u, v):  # looking into the bell: dark, six cream anthers round the style
        x, y = u - 0.5, v - 0.5
        r = np.hypot(x, y)
        c = _mix(rgb(34, 30, 92), rgb(58, 54, 140), np.clip(r / 0.5, 0, 1))[...] if False else None
        t = np.clip(r / 0.5, 0, 1)[..., None]
        c = rgb(34, 30, 92) * (1 - t) + rgb(60, 56, 146) * t
        hg = np.zeros_like(r)
        for k in range(6):
            a = k * math.pi / 3 + 0.3
            d = np.hypot(x - 0.2 * math.cos(a), y - 0.2 * math.sin(a))
            m = np.clip((0.07 - d) * (BB_THROAT[2] - BB_THROAT[0]) * SS * 0.5 + 0.5, 0, 1)
            c = c * (1 - m[..., None]) + rgb(232, 222, 176) * m[..., None]
            hg = hg + m
        return c, hg, 0.6
    fill(cv, BB_THROAT, throat)

    def stem(u, v):
        c = ramp(v, [(0.0, rgb(196, 204, 160)), (0.07, rgb(120, 150, 76)), (0.2, rgb(84, 124, 52)), (0.52, rgb(80, 116, 58)),
                     (0.74, rgb(76, 78, 118)), (1.0, rgb(84, 76, 150))])
        return c * (1 + 0.05 * np.sin(u * 2 * math.pi * 3))[..., None], 0.0, 0.45
    fill(cv, BB_STEM, stem)
    h, w = (BB_LEAF[3] - BB_LEAF[1]) * SS, (BB_LEAF[2] - BB_LEAF[0]) * SS
    n2, n3 = fbm(rng, h, w, 2.4, 1.0, sx=3.0), fbm(rng, h, w, 1.6, 4.0, sx=6.0)

    def leaf(u, v):  # dark, glossy, channelled; fine lines along it; pale where it comes out of the ground
        t = np.clip(0.5 + 0.3 * n2 + 0.25 * (v - 0.5), 0, 1)[..., None]
        c = rgb(34, 84, 34) * (1 - t) + rgb(58, 116, 44) * t
        lines = np.sin(u * 2 * math.pi * 11)
        chan = gauss(u - 0.5, 0.035)
        lum = 1 + 0.04 * lines - 0.2 * chan + 0.03 * n3
        c = c * lum[..., None]
        foot = smoothstep(0.1, 0.0, v)[..., None]
        c = c * (1 - foot) + rgb(188, 200, 150) * foot
        tip = smoothstep(0.94, 1.0, v)[..., None] * 0.5
        c = c * (1 - tip) + rgb(132, 136, 60) * tip
        return c, 0.5 * lines - 2.5 * chan + 4.0 * np.abs(u - 0.5), 0.3
    fill(cv, BB_LEAF, leaf)


def paint_ramsons(cv, rng):
    h, w = (RS_LEAF[3] - RS_LEAF[1]) * SS, (RS_LEAF[2] - RS_LEAF[0]) * SS
    n1, n2 = fbm(rng, h, w, 2.4, 1.0), fbm(rng, h, w, 1.5, 6.0, sx=5.0)

    def leaf(u, v):  # bright and glossy; a pale midrib, sunk; the veins running beside it from stalk to tip
        t = np.clip(0.5 + 0.28 * n1, 0, 1)[..., None]
        c = rgb(58, 134, 40) * (1 - t) + rgb(96, 172, 56) * t
        veins = np.sin((u - 0.5) * 2 * math.pi * 12.5) ** 2
        rib = gauss(u - 0.5, 0.016)
        lum = 1 + 0.07 * (veins - 0.5) + 0.03 * n2 - 0.07 * smoothstep(0.3, 0.5, np.abs(u - 0.5))
        c = c * lum[..., None]
        c = c * (1 - 0.8 * rib[..., None]) + rgb(172, 208, 112) * 0.8 * rib[..., None]
        foot = smoothstep(0.06, 0.0, v)[..., None]
        c = c * (1 - foot) + rgb(170, 204, 120) * foot
        return c, 0.9 * veins - 3.0 * rib + 0.5 * n1, 0.27
    fill(cv, RS_LEAF, leaf)

    def stalk(u, v):
        c = ramp(v, [(0.0, rgb(222, 228, 200)), (0.12, rgb(168, 200, 122)), (0.5, rgb(136, 182, 92)), (1.0, rgb(150, 190, 104))])
        return c * (1 + 0.04 * np.sin(u * 2 * math.pi * 3))[..., None], 0.0, 0.4
    fill(cv, RS_STALK, stalk)

    def tepal(u, v):  # white, a faint green keel, greenish where it joins
        c = np.broadcast_to(rgb(246, 247, 240), u.shape + (3,)).copy()
        keel = (gauss(u - 0.5, 0.06) * (0.35 + 0.65 * smoothstep(0.6, 0.0, v)))[..., None] * 0.55
        c = c * (1 - keel) + rgb(196, 222, 160) * keel
        base = smoothstep(0.16, 0.0, v)[..., None] * 0.7
        c = c * (1 - base) + rgb(176, 210, 130) * base
        return c, 1.2 * gauss(u - 0.5, 0.1), 0.55
    fill(cv, RS_TEPAL, tepal)
    fill(cv, RS_OVARY, lambda u, v: (np.broadcast_to(rgb(122, 172, 62), u.shape + (3,)) * (0.92 + 0.16 * v)[..., None], 0.0, 0.45))


def cp_green(rng):
    return _mix(rgb(82, 132, 42), rgb(128, 172, 64), rng.random()) * rng.uniform(0.93, 1.06)


def _d(a):  # canvas direction of angle a (0 = up the image, clockwise positive)
    return np.array([math.sin(a), -math.cos(a)])


def cp_seg(cv, rng, p, ang, ln, depth):
    """One division of a cow parsley leaf, and its own divisions: `depth` levels of them, the last toothed leaflets."""
    p = np.asarray(p, float)
    if depth == 0 or ln < 7:
        col = cp_green(rng)
        for s, k in ((-1, 0.58), (1, 0.58), (0, 1.0)):  # a leaflet: a point and a tooth each side
            cv.leaf(p + _d(ang) * ln * (0.18 if s else 0.0), ang + s * math.radians(34), ln * k, ln * k * 0.36, col, hamp=0.8, rough=0.55, rib=0.1)
        return
    cv.capsule(p, p + _d(ang) * ln * 0.8, max(0.5, ln * 0.011), 0.4, rgb(112, 150, 64), rgb(120, 160, 70), hamp=0.5, rough=0.5)
    n = 4 if depth > 1 else 3
    for i in range(n):
        t = 0.14 + 0.56 * i / (n - 1)
        for s in (-1, 1):
            cp_seg(cv, rng, p + _d(ang) * ln * (t + 0.03 * s), ang + s * math.radians(rng.uniform(50, 62)), ln * 0.5 * (1 - 0.66 * t) * rng.uniform(0.92, 1.05), depth - 1)
    cp_seg(cv, rng, p + _d(ang) * ln * 0.74, ang + rng.normal(0, 0.05), ln * 0.3, depth - 1)


def cp_flower(cv, rng, c, fr, out=None):
    """A cow parsley flower looked down on: five white notched petals, the ones facing out of the umbellet longer."""
    a0 = rng.uniform(0, 6.28)
    for k in range(5):
        e = np.array([math.cos(a0 + k * 1.2566), math.sin(a0 + k * 1.2566)])
        big = 1.35 if out is not None and float(np.dot(e, out)) > 0.3 else 1.0
        cv.capsule(c + e * fr * 0.22, c + e * fr * 0.62 * big, fr * 0.26, fr * 0.36 * big, rgb(232, 234, 222), rgb(250, 250, 244), hamp=0.6, rough=0.6, shade=0.0)
    cv.capsule(c, c, fr * 0.2, fr * 0.2, rgb(196, 206, 132), rgb(196, 206, 132), hamp=0.8, rough=0.6, shade=0.0)


def paint_umbellet(cv, rng, rect, n):
    sub = cell_canvas(rect)
    w = rect[2] - rect[0]
    c0 = np.array([w / 2, w / 2])
    pts = []
    for k in range(n):
        r = 0.335 * w * math.sqrt((k + 0.35) / n)
        a = k * GA + rng.normal(0, 0.12)
        pts.append(c0 + np.array([math.cos(a), math.sin(a)]) * r)
    for p in pts:  # the pedicels
        sub.capsule(c0, p, 0.9, 0.7, rgb(120, 158, 70), rgb(138, 172, 84), hamp=0.3, rough=0.5)
    for p in pts[::-1]:
        o = p - c0
        cp_flower(sub, rng, p, 0.105 * w * rng.uniform(0.9, 1.08), unit(np.append(o, 0))[:2] if np.linalg.norm(o) > 0.12 * w else None)
    blit(cv, sub, rect)


def umbel_layout(rng, n):
    """Where an umbel's rays end, looked down on: (radius 0..1, azimuth), the middle ones shorter."""
    return [(math.sqrt((k + 0.6) / n), k * GA + rng.normal(0, 0.1)) for k in range(n)]


def paint_umbel(cv, rng, rect):
    """A whole compound umbel looked down on (for the mid and far levels): rays, an umbellet of dots on each."""
    sub = cell_canvas(rect)
    w = rect[2] - rect[0]
    c0 = np.array([w / 2, w / 2])
    for r, a in umbel_layout(rng, 12):
        p = c0 + np.array([math.cos(a), math.sin(a)]) * r * 0.37 * w
        sub.capsule(c0, p, 1.3, 1.0, rgb(116, 154, 66), rgb(136, 170, 82), hamp=0.3, rough=0.5)
    for r, a in umbel_layout(rng, 12)[::-1]:
        p = c0 + np.array([math.cos(a), math.sin(a)]) * r * 0.37 * w
        ru = 0.085 * w * rng.uniform(0.85, 1.05)
        for k in range(9):
            q = p + np.array([math.cos(k * GA), math.sin(k * GA)]) * ru * math.sqrt((k + 0.3) / 9)
            cp_flower(sub, rng, q, ru * 0.42)
    blit(cv, sub, rect)


def paint_cowparsley(cv, rng):
    for rect, purple in ((CP_STEM, False), (CP_STEMP, True)):
        h, w = (rect[3] - rect[1]) * SS, (rect[2] - rect[0]) * SS
        n1 = fbm(rng, h, w, 2.2, 1.0, sy=0.5)

        def stem(u, v, purple=purple, n1=n1):  # ridged and furrowed; the flushed one purple from the foot up, in streaks
            ridge = np.sin(u * 2 * math.pi * 6)
            c = ramp(v, [(0.0, rgb(86, 116, 50)), (0.5, rgb(102, 138, 58)), (1.0, rgb(124, 158, 72))])
            if purple:
                t = np.clip(0.95 - 0.75 * v + 0.3 * n1 + 0.15 * ridge, 0, 1)[..., None]
                c = c * (1 - t) + rgb(104, 58, 84) * t
            return c * (1 + 0.1 * ridge + 0.03 * n1)[..., None], 1.4 * ridge, 0.5
        fill(cv, rect, stem)
    paint_umbellet(cv, rng, CP_UMBELLET[0], 10)
    paint_umbellet(cv, rng, CP_UMBELLET[1], 8)
    for rect in CP_LEAFLET:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        cp_seg(sub, rng, (w / 2, h - PAD), 0.0, (h - 2 * PAD) * 0.98, 2)
        blit(cv, sub, rect)
    paint_umbel(cv, rng, CP_UMBEL)
    sub = cell_canvas(CP_LEAF)
    w, h = CP_LEAF[2] - CP_LEAF[0], CP_LEAF[3] - CP_LEAF[1]
    cp_seg(sub, rng, (w / 2, h - PAD), 0.0, (h - 2 * PAD) * 0.98, 3)
    blit(cv, sub, CP_LEAF)


def fern_env(sb):
    """How long a male fern's pinnae are along its blade (0 = the lowest pair, 1 = the tip), as a share of the longest."""
    sb = np.clip(sb, 0, 1)
    return (0.4 + 0.6 * smoothstep(0.0, 0.42, sb)) * (1 - sb ** 2.6) ** 0.85 / 0.93


def fern_green(rng):
    return _mix(rgb(62, 118, 36), rgb(108, 160, 54), rng.random()) * rng.uniform(0.94, 1.05)


def paint_pinna_tex(cv, rng, rect, nl):
    """A pinna unrolled: `nl` pinnules a side, rounded, leaning towards the tip, joined along the costa."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    tone = rng.random((nl + 3, 2)).astype(np.float32)
    n1 = fbm(rng, h, w, 2.0, 2.0)

    def fn(u, v):
        d = np.abs(v - 0.5) * 2
        x = u * nl - 0.5 * d
        k = np.floor(x)
        a = x - k
        hw = np.where(d < 0.5, 0.455, 0.455 * np.sqrt(np.clip(1 - ((d - 0.5) / 0.48) ** 2, 0, 1)))
        lobe = (hw - np.abs(a - 0.5)) * (w / nl) + 0.5
        solid = (0.2 - d) * (h / 2) + 0.5
        tip = (np.clip((1 - u) / 0.1, 0, 1) * 1.02 - d) * (h / 2) + 0.5
        alpha = np.clip(np.maximum(lobe, solid), 0, 1) * np.clip(tip, 0, 1)
        t = tone[np.clip(k.astype(int) + 1, 0, nl + 2), (v > 0.5).astype(int)][..., None]
        c = rgb(64, 120, 36) * (1 - t) + rgb(104, 158, 52) * t
        dome = np.sqrt(np.clip(1 - ((a - 0.5) / np.maximum(hw, 1e-3)) ** 2, 0, 1))
        lum = 0.86 + 0.16 * dome + 0.04 * n1 - 0.08 * gauss(a - 0.5, 0.05) * (d > 0.2)
        c = c * lum[..., None]
        costa = gauss(d, 0.07)[..., None] * 0.8
        c = c * (1 - costa) + rgb(150, 180, 86) * costa
        return c, 1.6 * dome * (d > 0.15) + 1.2 * gauss(d, 0.08), 0.5, alpha
    fill(cv, rect, fn)


def paint_pinna(cv, rng, p, ang, ln, wd):
    """A pinna painted small (in a whole frond): a comb of pinnules along a costa."""
    p = np.asarray(p, float)
    m = max(3, int(ln / max(wd * 0.36, 1.0)))
    col = fern_green(rng)
    for i in range(m):
        g = (i + 0.5) / m
        q = p + _d(ang) * g * ln
        ll = wd * 0.56 * (1 - 0.8 * g ** 1.6)
        for s in (-1, 1):
            cv.leaf(q, ang + s * math.radians(64), ll, ln / m * 1.3, col * rng.uniform(0.9, 1.08), hamp=0.8, rough=0.5, rib=0.04)
    cv.leaf(p + _d(ang) * ln * 0.86, ang, ln * 0.16, wd * 0.3, col, hamp=0.8, rough=0.5)
    cv.capsule(p, p + _d(ang) * ln * 0.9, 0.8, 0.4, rgb(140, 172, 80), rgb(128, 164, 70), hamp=1.0, rough=0.5)


FROND_PAIRS = 26


def paint_frond(cv, rng, rect):
    """A whole blade for the mid and far levels: pinnae in pairs up a rachis, their lengths by fern_env."""
    sub = cell_canvas(rect)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    cx, yb, hh, hw = w / 2, h - PAD, h - 2 * PAD, w / 2 - PAD
    sp = hh / FROND_PAIRS
    for k in range(FROND_PAIRS):
        sb = (k + 0.5) / FROND_PAIRS
        ln = hw * float(fern_env(sb)) * rng.uniform(0.94, 1.0)
        fwd = math.radians(8 + 30 * sb * sb)
        for s in (-1, 1):
            paint_pinna(sub, rng, (cx, yb - sb * hh - s * 0.2 * sp), s * (math.pi / 2 - fwd), ln, sp * 1.08)
    sub.leaf((cx, yb - 0.955 * hh), 0.0, 0.045 * hh, sp * 0.8, fern_green(rng), hamp=0.8, rough=0.5)
    sub.capsule((cx, yb), (cx, yb - 0.97 * hh), 2.2, 0.6, rgb(138, 160, 76), rgb(126, 160, 66), hamp=1.4, rough=0.5)
    blit(cv, sub, rect)


def paint_fern(cv, rng):
    h, w = (MF_STIPE[3] - MF_STIPE[1]) * SS, (MF_STIPE[2] - MF_STIPE[0]) * SS
    n1 = fbm(rng, h, w, 2.0, 2.0)

    def stipe(u, v):  # brown below, green up the rachis
        c = ramp(v, [(0.0, rgb(96, 70, 40)), (0.2, rgb(132, 100, 56)), (0.3, rgb(128, 132, 62)), (0.42, rgb(118, 150, 60)), (1.0, rgb(112, 152, 58))])
        return c * (1 + 0.08 * n1)[..., None], 0.6 * n1, 0.65
    fill(cv, MF_STIPE, stipe)
    x0, y0, x1, y1 = MF_STIPE
    for _ in range(150):  # its chaffy scales: pale tan, pointing up, thick at the foot and thinning out
        fy = rng.random() ** 2.2 * 0.5
        x, y = rng.uniform(x0 + 2, x1 - 2), y1 - 2 - fy * (y1 - y0 - 4)
        ln = rng.uniform(4, 9)
        cv.capsule((x, y), (x + rng.normal(0, 1.0), y - ln), rng.uniform(0.9, 1.6), 0.3, _mix(rgb(150, 112, 62), rgb(206, 170, 112), rng.random()),
                   rgb(214, 184, 130), hamp=1.6, rough=0.8)
    paint_pinna_tex(cv, rng, MF_PINNA[0], 13)
    paint_pinna_tex(cv, rng, MF_PINNA[1], 11)
    for rect in MF_FROND:
        paint_frond(cv, rng, rect)


def build_woodgeo_textures():
    rng = np.random.default_rng(9931)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_bluebell(cv, rng)
    paint_ramsons(cv, rng)
    paint_cowparsley(cv, rng)
    paint_fern(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: surfaces with smooth normals
# ----------------------------------------------------------------------------------------------
def dirh(a):
    return np.array([math.cos(a), 0.0, math.sin(a)])


def surf(mb, P, UV, hint=UP, wrap=False, N=None):
    """A grid of points P[row][col] as triangles with smooth normals (N, or the grid's own: each vertex the sum of
    the faces round it, the whole turned to agree with `hint`: a vector, or one per point). `wrap` joins the last
    column to the first (UV then has one column more). A row or an edge drawn to a point gives single triangles."""
    P, UV = np.asarray(P, float), np.asarray(UV, float)
    nr, nc = P.shape[:2]
    cols = nc if wrap else nc - 1
    if N is None:
        N = np.zeros_like(P)
        for i in range(nr - 1):
            for j in range(cols):
                k = (j + 1) % nc
                n = np.cross(P[i + 1, k] - P[i, j], P[i + 1, j] - P[i, k])
                for r, q in ((i, j), (i, k), (i + 1, k), (i + 1, j)):
                    N[r, q] += n
        for i in range(nr):
            if np.ptp(P[i], axis=0).max() < 1e-7:  # a row drawn to a point: one normal
                N[i] = N[i].sum(0)
        if wrap is False:
            for i in range(nr):
                for j in range(nc - 1):
                    if np.abs(P[i, j] - P[i, j + 1]).max() < 1e-7:
                        N[i, j] = N[i, j + 1] = N[i, j] + N[i, j + 1]
        h = np.broadcast_to(np.asarray(hint, float), P.shape)
        if float((N * h).sum()) < 0:
            N = -N
        ln = np.linalg.norm(N, axis=-1, keepdims=True)
        N = np.where(ln > 1e-12, N / np.maximum(ln, 1e-12), h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-12))
    else:
        N = np.asarray(N, float)
    for i in range(nr - 1):
        for j in range(cols):
            k = (j + 1) % nc
            c = [(i, j, j), (i, k, j + 1), (i + 1, k, j + 1), (i + 1, j, j)]
            for tri in ((c[0], c[1], c[2]), (c[0], c[2], c[3])):
                p = [P[r, q] for r, q, _ in tri]
                g = np.cross(p[1] - p[0], p[2] - p[0])
                if np.linalg.norm(g) < 1e-11:
                    continue
                if np.dot(g, sum(N[r, q] for r, q, _ in tri)) < 0:
                    tri = tri[::-1]
                mb.tri([mb.vert(P[r, q]) for r, q, _ in tri], [tuple(UV[r, u]) for r, _, u in tri], [N[r, q] for r, q, _ in tri])


def gtube(mb, pts, radii, sides, rect, v0=0.0, v1=1.0, close=False):
    """A stem along a polyline: `sides` round, U once round the cell, V from v0 to v1 along it. `close` draws the
    far end to a point."""
    pts = [np.asarray(p, float) for p in pts]
    n = len(pts)
    seg = [0.0] + [float(np.linalg.norm(pts[i] - pts[i - 1])) for i in range(1, n)]
    s = np.cumsum(seg) / max(sum(seg), 1e-9)
    P, N, UV, e1 = [], [], [], None
    for i in range(n):
        t = unit(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)])
        if e1 is None:
            h = np.array([1.0, 0, 0]) if abs(t[0]) < 0.8 else np.array([0, 0, 1.0])
            e1 = h
        e1 = unit(e1 - t * np.dot(e1, t))
        e2 = np.cross(t, e1)
        ds = [e1 * math.cos(2 * math.pi * j / sides) + e2 * math.sin(2 * math.pi * j / sides) for j in range(sides)]
        r = radii[i] if not (close and i == n - 1) else 0.0
        P.append([pts[i] + d * r for d in ds])
        N.append([unit(d + t * 0.6) if (close and i == n - 1) else d for d in ds])
        UV.append([cuv(rect, j / sides, v0 + (v1 - v0) * s[i]) for j in range(sides + 1)])
    surf(mb, P, UV, wrap=True, N=N)


def strip(mb, a, b, w, face, rect, fy0=0.0, fy1=1.0, fx=(0.3, 0.7)):
    """A flat thread from a to b, `w` wide, turned towards `face`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    side = unit(np.cross(b - a, face)) * w * 0.5
    n = unit(np.cross(side, b - a))
    if np.dot(n, face) < 0:
        n = -n
    surf(mb, [[a - side, a + side], [b - side, b + side]], [[cuv(rect, fx[0], fy0), cuv(rect, fx[1], fy0)], [cuv(rect, fx[0], fy1), cuv(rect, fx[1], fy1)]],
         N=[[unit(n - unit(side) * 0.5), unit(n + unit(side) * 0.5)]] * 2)


def cubic(P, ts):
    """Points and unit tangents of a cubic Bezier curve at ts."""
    P = [np.asarray(p, float) for p in P]
    pts, tan = [], []
    for t in ts:
        u = 1 - t
        pts.append(u * u * u * P[0] + 3 * u * u * t * P[1] + 3 * u * t * t * P[2] + t * t * t * P[3])
        tan.append(unit(3 * u * u * (P[1] - P[0]) + 6 * u * t * (P[2] - P[1]) + 3 * t * t * (P[3] - P[2])))
    return pts, tan


def leaf_frame(t, out):
    """Across and upper-side directions of a leaf heading along `t` that grew outwards along `out`."""
    s0 = np.array([-out[2], 0.0, out[0]])
    s = unit(s0 - t * np.dot(t, s0))
    return s, np.cross(s, t)


def blade(mb, pts, tan, out, widths, rect, cols=3, fold=0.3, droop=0.0, roll=None, wave=None, fy=None, fx=(0.0, 1.0)):
    """A leaf along a curve: `cols` points across each row, folded up along its midrib (`fold`), its edges
    curving down (`droop`), rolled about its length by roll[i] radians, its edge waving by wave[i] metres."""
    n = len(pts)
    P, UV = [], []
    for i in range(n):
        s, nr = leaf_frame(tan[i], out)
        if roll is not None:
            c, sn = math.cos(roll[i]), math.sin(roll[i])
            s, nr = s * c + nr * sn, nr * c - s * sn
        row, uv = [], []
        f = i / (n - 1) if fy is None else fy[i]
        for j in range(cols):
            q = -1 + 2 * j / (cols - 1)
            lift = (fold * abs(q) - droop * q * q) * widths[i] * 0.5 + (wave[i] * q * abs(q) if wave is not None else 0.0)
            row.append(pts[i] + s * q * widths[i] * 0.5 + nr * lift)
            uv.append(cuv(rect, fx[0] + (fx[1] - fx[0]) * (q + 1) / 2, f))
        P.append(row)
        UV.append(uv)
    hint = [[leaf_frame(tan[i], out)[1]] * cols for i in range(n)]
    surf(mb, P, UV, hint=hint)


def piece(mb, base, d, nr, length, width, rect, droop=0.12, rows=3, flip=False, w0=1.0, fyr=(0.0, 1.0), fxr=(0.0, 1.0)):
    """A cut-out cell on a bent quad: from `base` along `d`, its face towards `nr`, curling down towards its tip."""
    side = unit(np.cross(d, nr))
    P, UV = [], []
    for i in range(rows):
        f = i / (rows - 1)
        c = np.asarray(base, float) + d * f * length - nr * droop * length * f * f
        w = width * (w0 + (1 - w0) * min(1.0, f * 2))
        a, b = (fxr[1], fxr[0]) if flip else fxr
        fy = fyr[0] + (fyr[1] - fyr[0]) * f
        mdl = 0.5 * (a + b)
        P.append([c - side * w * 0.5, c + side * w * 0.5])
        UV.append([cuv(rect, mdl + (a - mdl) * (w0 + (1 - w0) * min(1.0, f * 2)), fy), cuv(rect, mdl + (b - mdl) * (w0 + (1 - w0) * min(1.0, f * 2)), fy)])
    surf(mb, P, UV, hint=nr)


def ring(c, e1, e2, r, n, a0=0.0):
    return [c + (e1 * math.cos(a0 + 2 * math.pi * j / n) + e2 * math.sin(a0 + 2 * math.pi * j / n)) * r for j in range(n)]


def perp(a, hint):
    e1 = hint - a * np.dot(hint, a)
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.array([1.0, 0, 0]) - a * a[0]
    e1 = unit(e1)
    return e1, np.cross(a, e1)


def disc(mb, c, nrm, r, rect, sides=6, dome=0.0, a0=0.0, hint=None, uvr=0.5):
    """A cell on a small many-sided dome facing `nrm` (its middle raised by `dome`)."""
    e1, e2 = perp(nrm, hint if hint is not None else np.array([1.0, 0.0, 0.0]))
    P = [[c + nrm * dome] * sides, ring(c, e1, e2, r, sides, a0)]
    UV = [[cuv(rect, 0.5, 0.5)] * (sides + 1),
          [cuv(rect, 0.5 + uvr * math.cos(2 * math.pi * j / sides), 0.5 + uvr * math.sin(2 * math.pi * j / sides)) for j in range(sides + 1)]]
    surf(mb, P, UV, hint=nrm, wrap=True)


def spindle(mb, a, b, r, sides, rect, fat=0.45):
    """A closed, pointed lump from a to b (the far level's stand-in for a row of bells or an umbel)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = unit(b - a)
    e1, e2 = perp(ax, UP)
    m = a + (b - a) * fat
    P = [[a] * sides, ring(m, e1, e2, r, sides), [b] * sides]
    UV = [[cuv(rect, j / sides, f) for j in range(sides + 1)] for f in (0.0, 0.5, 1.0)]
    surf(mb, P, UV, hint=[[-ax] * sides, [p - m for p in P[1]], [ax] * sides], wrap=True)


# ----------------------------------------------------------------------------------------------
# bluebell
# ----------------------------------------------------------------------------------------------
def bluebell_skel(seed, H, nstem, nleaf, nbell):
    rng = np.random.default_rng(seed)
    k = H / 0.36
    a0 = rng.uniform(0, 6.28)
    stems = []
    for i in range(nstem):
        az = a0 + i * GA + rng.normal(0, 0.2)
        base = dirh(az) * 0.055 * k * math.sqrt((i + 0.4) / nstem)
        oz = az + rng.normal(0, 0.5)
        out = dirh(oz)
        h = H / 0.868 * (1.0 if i == 0 else rng.uniform(0.72, 0.97))
        nod = rng.uniform(0.4, 0.54)
        ctl = [base, base + UP * 0.5 * h + out * 0.02 * h, base + UP * 1.15 * h + out * 0.1 * h, base + UP * (1.08 - nod * 0.8) * h + out * nod * h]
        nb = int(np.clip(round(nbell * (h * 0.868 / H) ** 1.5 + rng.uniform(-1.5, 1.5)), 5, 12))
        bells = []
        for b in range(nb):
            rel = b / (nb - 1)
            bells.append(dict(t=0.56 + 0.42 * (b + 0.5) / nb + rng.normal(0, 0.006), rel=rel, bud=b >= nb - (2 if nb > 6 else 1),
                              L=0.0255 * k ** 0.5 * (1 - 0.32 * rel) * rng.uniform(0.93, 1.08), az=oz + rng.normal(0, 0.45),
                              tilt=rng.uniform(0.15, 0.5), spin=rng.uniform(0, 1.0)))
        stems.append(dict(ctl=ctl, out=out, bells=bells, r0=0.0024 * k ** 0.5))
    leaves = []
    a1 = rng.uniform(0, 6.28)
    for i in range(nleaf):
        az = a1 + i * GA + rng.normal(0, 0.25)
        out = dirh(az)
        L = H * rng.uniform(0.8, 1.15)
        e0 = math.radians(rng.uniform(52, 78))
        base = out * 0.02 * k
        end = base + out * L * rng.uniform(0.62, 0.8) + UP * L * rng.uniform(0.06, 0.3)
        ctl = [base, base + (out * math.cos(e0) + UP * math.sin(e0)) * L * 0.45, end - out * L * 0.3 + UP * L * rng.uniform(0.1, 0.2), end]
        leaves.append(dict(ctl=ctl, out=out, w=0.017 * k ** 0.5 * rng.uniform(0.85, 1.15), roll=rng.normal(0, 0.25)))
    return dict(stems=stems, leaves=leaves)


def bell(mb, q, a, e1, L, spin):
    """An open bell hanging from q along a: six tepals pressed into a tube, their tips flared and curled back, the
    throat a dark disc with the anthers on it."""
    e2 = np.cross(a, e1)
    r = L * 0.21
    rad = lambda th: e1 * math.cos(th) + e2 * math.sin(th)
    th = [spin + j * math.pi / 3 for j in range(6)]
    P = [[q] * 6, [q + a * 0.13 * L + rad(t) * r * 0.9 for t in th], [q + a * 0.45 * L + rad(t) * r * 0.96 for t in th], [q + a * 0.76 * L + rad(t) * r for t in th]]
    UV = [[cuv(BB_TEPAL, j % 2, f) for j in range(7)] for f in (0.0, 0.13, 0.45, 0.76)]
    Nn = [[-a] * 6] + [[unit(rad(t) - a * k) for t in th] for k in (0.25, 0.0, -0.15)]
    surf(mb, P, UV, wrap=True, N=Nn)
    for j in range(6):  # each tepal's free tip: out, and back up the bell
        tc = th[j] + math.pi / 6
        fa, fb = q + a * 0.97 * L + rad(tc - 0.2) * r * 1.42, q + a * 0.97 * L + rad(tc + 0.2) * r * 1.42
        tip = q + a * 0.8 * L + rad(tc) * r * 1.95
        k = (j + 1) % 6
        u0, u1 = j % 2, (j + 1) % 2
        surf(mb, [[P[3][j], P[3][k]], [fa, fb], [tip, tip]],
             [[cuv(BB_TEPAL, u0, 0.76), cuv(BB_TEPAL, u1, 0.76)], [cuv(BB_TEPAL, 0.3, 0.9), cuv(BB_TEPAL, 0.7, 0.9)], [cuv(BB_TEPAL, 0.5, 1.0)] * 2],
             N=[[unit(rad(th[j]) - a * 0.15), unit(rad(th[k]) - a * 0.15)], [unit(rad(tc - 0.2) * 0.5 + a), unit(rad(tc + 0.2) * 0.5 + a)], [unit(a * 0.6 - rad(tc) * 0.3)] * 2])
    disc(mb, q + a * 0.6 * L, a, r * 0.95, BB_THROAT, 6, a0=spin, hint=e1, uvr=0.46)


def bud(mb, q, a, e1, L):
    e2 = np.cross(a, e1)
    r = L * 0.17
    P = [[q] * 6, ring(q + a * 0.3 * L, e1, e2, r, 6), ring(q + a * 0.72 * L, e1, e2, r * 0.8, 6), [q + a * L] * 6]
    UV = [[cuv(BB_TEPAL, j % 2, f) for j in range(7)] for f in (0.0, 0.2, 0.45, 0.62)]
    surf(mb, P, UV, hint=[[-a] * 6, [p - q - a * 0.3 * L for p in P[1]], [p - q - a * 0.72 * L for p in P[2]], [a] * 6], wrap=True)


def bluebell(sk, lod):
    mb = MeshBuilder()
    for si, st in enumerate(sk["stems"]):
        n = {"": 7, "_mid": 4, "_far": 3}[lod]
        ts = [0.0, 0.4, 0.7, 1.0] if lod == "_mid" else ([0.0, 0.62, 1.0] if lod == "_far" else list(np.linspace(0, 1, n) ** 0.8))
        pts, tan = cubic(st["ctl"], ts)
        r0 = st["r0"]
        if lod == "_far":  # a thread of a stem, and the bells in one lump along where they hang
            p6, _ = cubic(st["ctl"], [0.56, 1.0])
            face = unit(np.cross(st["out"], UP))
            strip(mb, pts[0], p6[0], r0 * 2.4, face, mid_of(BB_STEM, 0.3, 0.5))
            a, b = p6[0] - UP * 0.004, p6[1] - UP * 0.02 + st["out"] * 0.004
            spindle(mb, a, b, 0.5 * st["bells"][0]["L"], 3, mid_of(BB_TEPAL, 0.25), fat=0.4)
            continue
        gtube(mb, pts, [r0 * (1.0 - 0.55 * t) * (1.0 if lod == "" else 1.35) for t in ts], 3, BB_STEM if lod == "" else mid_of(BB_STEM, 0.5), 0.0, 0.92, close=True)
        bells = st["bells"] if lod == "" else st["bells"][(si % 2)::2]
        for b in bells:
            (p,), (t,) = cubic(st["ctl"], [min(b["t"], 0.985)])
            o = dirh(b["az"])
            down = -UP
            if b["bud"]:  # the buds at the tip still point along the stem, turning over
                a = unit(t * (0.4 + 0.6 * b["rel"]) + down * (1.1 - b["rel"]) + o * 0.2)
                q = p + unit(o * 0.4 + down * 0.6 + t * 0.5) * 0.004
            else:
                a = unit(down + o * b["tilt"] + t * 0.15)
                q = p + o * 0.0075 + down * 0.006 + t * 0.003
            e1, _ = perp(a, o)
            if lod == "":
                strip(mb, p, q, 0.0012, unit(np.cross(q - p, np.cross(o, UP)) + o * 0.01), BB_STEM, 0.86, 0.98)
                if b["bud"]:
                    bud(mb, q, a, e1, b["L"] * 0.8)
                else:
                    bell(mb, q, a, e1, b["L"], b["spin"])
            else:  # a three-sided bell, flared at the mouth, a little bigger for the ones left out
                L = b["L"] * (1.0 if b["bud"] else 1.15)
                e2 = np.cross(a, e1)
                P = [[q - a * 0.004] * 3, ring(q + a * 0.3 * L, e1, e2, L * 0.3, 3), ring(q + a * L, e1, e2, L * (0.2 if b["bud"] else 0.5), 3)]
                cell = mid_of(BB_TEPAL, 0.4)
                surf(mb, P, [[cuv(cell, j / 3, f) for j in range(4)] for f in (0.0, 0.4, 1.0)],
                     hint=[[-a] * 3, [x - q - a * 0.3 * L for x in P[1]], [x - q - a * L for x in P[2]]], wrap=True)
    for li, lf in enumerate(sk["leaves"]):
        if lod == "_far" and li >= 4:
            continue
        n = {"": 8, "_mid": 4, "_far": 3}[lod]
        ts = np.linspace(0, 1, n)
        pts, tan = cubic(lf["ctl"], ts)
        wd = [lf["w"] * (1.3 if lod == "_far" else 1.0) * (0.55 + 0.45 * smoothstep(0, 0.2, t)) * (1 - t ** 3.5) ** 0.8 for t in ts]
        wd[-1] = 0.0
        cell = BB_LEAF if lod == "" else (mid_of(BB_LEAF, 0.6) if lod == "_mid" else mid_of(BB_LEAF, 0.3))
        blade(mb, pts, tan, lf["out"], wd, cell, cols=2 if lod == "_far" else 3, fold=0.42 if lod != "_far" else 0.0, roll=[lf["roll"] * t for t in ts])
    return mb


# ----------------------------------------------------------------------------------------------
# ramsons
# ----------------------------------------------------------------------------------------------
def ramsons_skel(seed, H, nleaf, nscape, nflower):
    rng = np.random.default_rng(seed)
    k = H / 0.36
    a0 = rng.uniform(0, 6.28)
    leaves = []
    for i in range(nleaf):
        az = a0 + i * GA + rng.normal(0, 0.2)
        out = dirh(az)
        inner = i < nleaf // 3  # the youngest stand more upright in the middle
        lp, lb = rng.uniform(0.05, 0.09) * k, rng.uniform(0.17, 0.23) * k
        L = lp + lb
        e0 = math.radians(rng.uniform(70, 84) if inner else rng.uniform(52, 72))
        base = out * rng.uniform(0.008, 0.03) * k
        reach, rise = (rng.uniform(0.34, 0.5), rng.uniform(0.66, 0.8)) if inner else (rng.uniform(0.6, 0.76), rng.uniform(0.3, 0.52))
        end = base + out * L * reach + UP * L * rise
        tipdir = out * 1.0 - UP * rng.uniform(-0.2, 0.7)
        ctl = [base, base + (out * math.cos(e0) + UP * math.sin(e0)) * L * 0.42, end - unit(tipdir) * L * 0.3, end]
        leaves.append(dict(ctl=ctl, out=out, sp=lp / L, w=rng.uniform(0.052, 0.072) * k, roll=rng.normal(0, 0.35), ph=rng.uniform(0, 6.28),
                           fold=rng.uniform(0.22, 0.42)))
    scapes = []
    for i in range(nscape):
        az = a0 + 1.0 + i * 2 * math.pi / nscape + rng.normal(0, 0.3)
        out = dirh(az)
        base = out * 0.012 * k
        h = H * (0.97 if i == 0 else rng.uniform(0.8, 0.95))
        lean = rng.uniform(0.08, 0.26)
        ctl = [base, base + UP * h * 0.4 + out * h * lean * 0.2, base + UP * h * 0.75 + out * h * lean * 0.6, base + UP * h + out * h * lean]
        nf = int(np.clip(nflower + rng.integers(-3, 4), 8, 20))
        flowers = []
        for f in range(nf):
            pol = math.radians(100) * math.sqrt((f + 0.5) / nf)
            flowers.append(dict(pol=pol, az=f * GA + rng.normal(0, 0.15), lp=rng.uniform(0.014, 0.02) * k ** 0.5, spin=rng.uniform(0, 1.0),
                                lt=rng.uniform(0.0095, 0.0115) * k ** 0.5))
        scapes.append(dict(ctl=ctl, out=out, flowers=flowers))
    return dict(leaves=leaves, scapes=scapes, k=k)


def star(mb, f, nrm, e1, lt, spin):
    """A ramsons flower: six narrow pointed tepals in a star, keeled, lifting a little; a green ovary."""
    e2 = np.cross(nrm, e1)
    for j in range(6):
        th = spin + j * math.pi / 3
        e = e1 * math.cos(th) + e2 * math.sin(th)
        sd = np.cross(nrm, e)
        ln = lt * (1.0 if j % 2 == 0 else 0.92)
        b = f + e * lt * 0.08
        m = f + e * ln * 0.42 + nrm * ln * 0.1
        tip = f + e * ln + nrm * ln * 0.2
        w = ln * 0.19
        surf(mb, [[b] * 3, [m - sd * w + nrm * w * 0.3, m - nrm * w * 0.12, m + sd * w + nrm * w * 0.3], [tip] * 3],
             [[cuv(RS_TEPAL, 0.5, 0.0)] * 3, [cuv(RS_TEPAL, 0.0, 0.45), cuv(RS_TEPAL, 0.5, 0.45), cuv(RS_TEPAL, 1.0, 0.45)], [cuv(RS_TEPAL, 0.5, 1.0)] * 3], hint=nrm)
    r = lt * 0.14
    P = [[f + nrm * lt * 0.2] * 3, ring(f + nrm * lt * 0.02, e1, e2, r, 3, spin)]
    surf(mb, P, [[cuv(RS_OVARY, 0.5, 0.8)] * 4, [cuv(RS_OVARY, j / 3, 0.2) for j in range(4)]], hint=[[nrm] * 3, [p - f for p in P[1]]], wrap=True)


def ramsons(sk, lod):
    mb = MeshBuilder()
    k = sk["k"]
    for lf in sk["leaves"]:
        sp = lf["sp"]
        if lod == "":  # the stalk: three-sided, pale; then the blade
            pts, tan = cubic(lf["ctl"], [0.0, sp * 0.5, sp * 1.05])
            gtube(mb, pts, [0.0032 * k, 0.0026 * k, 0.0022 * k], 3, RS_STALK, 0.0, 0.6)
        fs = {"": [0.0, 0.06, 0.16, 0.3, 0.45, 0.6, 0.74, 0.87, 0.96, 1.0], "_mid": [0.0, 0.14, 0.4, 0.68, 0.9, 1.0], "_far": [0.3, 0.75, 1.0]}[lod]
        ts = [sp + (1 - sp) * f for f in fs]
        wf = lambda f: lf["w"] * max(0.07, (4 * f * (1 - f)) ** 0.62 * (1.12 - 0.3 * f))
        wd = [wf(f) for f in fs]
        fy = list(fs)
        if lod != "":  # (the lower levels' blade starts at the ground, as a stalk's width)
            ts, wd, fy = [0.0] + ts, [0.006 * k * (1.0 if lod == "_mid" else 1.6)] + wd, [0.0] + [0.02 + 0.98 * f for f in fs]
        wd[-1] = 0.0
        pts, tan = cubic(lf["ctl"], ts)
        cell = RS_LEAF if lod == "" else mid_of(RS_LEAF, 0.6 if lod == "_mid" else 0.3)
        blade(mb, pts, tan, lf["out"], wd, cell, cols={"": 5, "_mid": 3, "_far": 2}[lod], fold=lf["fold"] if lod != "_far" else 0.0, droop=0.2 if lod == "" else 0.0,
              roll=[lf["roll"] * (t - sp) for t in ts], wave=[0.004 * k * math.sin(lf["ph"] + 9 * f) for f in fy] if lod == "" else None, fy=fy)
    for sc in sk["scapes"]:
        ts = {"": np.linspace(0, 1, 5), "_mid": [0.0, 0.5, 1.0], "_far": [0.0, 1.0]}[lod]
        pts, tan = cubic(sc["ctl"], ts)
        c, ax = pts[-1], tan[-1]
        e1, e2 = perp(ax, sc["out"])
        if lod == "_far":
            strip(mb, pts[0], c, 0.009 * k, unit(np.cross(sc["out"], UP)), mid_of(RS_STALK, 0.3))
            lp = float(np.mean([f["lp"] + f["lt"] for f in sc["flowers"]]))
            spindle(mb, c - ax * lp * 0.25, c + ax * lp * 1.0, lp * 0.95, 3, mid_of(RS_TEPAL, 0.3, 0.7), fat=0.3)
            continue
        gtube(mb, pts, [(0.0034 if lod == "" else 0.0044) * k ** 0.5 * (1 - 0.3 * t) for t in ts], 3, RS_STALK if lod == "" else mid_of(RS_STALK, 0.5), 0.1, 1.0)
        fl = sc["flowers"] if lod == "" else sc["flowers"][::2]
        for f in fl:
            rad = e1 * math.cos(f["az"]) + e2 * math.sin(f["az"])
            d = unit(ax * math.cos(f["pol"]) + rad * math.sin(f["pol"]))
            p = c + d * f["lp"]
            nrm = unit(d + ax * 0.35)
            a1, _ = perp(nrm, ax + rad * 0.01)
            if lod == "":
                strip(mb, c, p, 0.001, unit(np.cross(d, np.cross(d, ax + rad * 0.01)) * -1 + d * 0.01), RS_STALK, 0.5, 0.9)
                star(mb, p, nrm, a1, f["lt"], f["spin"])
            else:  # two triangles across each other: a six-pointed star, a little bigger for the ones left out
                a2 = np.cross(nrm, a1)
                cell = mid_of(RS_TEPAL, 0.4, 0.7)
                R = f["lt"] * 1.25
                for o in (0.0, math.pi / 3):
                    tri = ring(p + nrm * (0.0005 if o else 0.0), a1, a2, R, 3, f["spin"] + o)
                    surf(mb, [[tri[0], tri[1]], [tri[2], tri[2]]], [[cuv(cell, 0, 0), cuv(cell, 1, 0)], [cuv(cell, 0.5, 1)] * 2], N=[[nrm, nrm], [nrm, nrm]])
        if lod == "_mid":  # (the pedicels and what is behind the stars, as one small white-green core)
            lp = float(np.mean([f["lp"] for f in sc["flowers"]]))
            spindle(mb, c - ax * lp * 0.1, c + ax * lp * 0.8, lp * 0.6, 3, mid_of(RS_TEPAL, 0.3, 0.25), fat=0.35)
    return mb


# ----------------------------------------------------------------------------------------------
# cow parsley
# ----------------------------------------------------------------------------------------------
def cowparsley_skel(seed, H, nstem, nnode, nray):
    rng = np.random.default_rng(seed)
    k = H / 0.95
    a0 = rng.uniform(0, 6.28)
    stems, branches, umbels, leaves = [], [], [], []

    def umbel(c, ax, size):
        n = int(round(nray * (0.75 + 0.25 * size) + rng.uniform(-1, 1)))
        umbels.append(dict(c=c, ax=unit(ax), R=0.043 * k ** 0.5 * size * rng.uniform(0.9, 1.1), rays=umbel_layout(rng, n), spin=rng.uniform(0, 6.28),
                           ru=rng.uniform(0.0135, 0.0155) * k ** 0.5 * (0.8 + 0.2 * size)))

    def leaf(base, az, lp, lb, e0, size):
        out = dirh(az)
        L = lp + lb
        end = base + out * L * rng.uniform(0.7, 0.82) + UP * L * rng.uniform(0.18, 0.42)
        ctl = [base, base + (out * math.cos(e0) + UP * math.sin(e0)) * L * 0.4, end - out * L * 0.3 + UP * L * rng.uniform(0.02, 0.12), end]
        if min(c[1] for c in ctl) < 0.03:
            ctl = [c + UP * (0.03 - min(c[1], 0.03)) * (i > 0) for i, c in enumerate(ctl)]
        leaves.append(dict(ctl=ctl, out=out, sp=lp / L, lb=lb, size=size, roll=rng.normal(0, 0.2), var=int(rng.integers(2))))

    for i in range(nstem):
        az0 = a0 + i * 2 * math.pi / nstem + rng.normal(0, 0.3)
        base = dirh(az0) * 0.03 * k * (i > 0)
        lean = math.radians(rng.uniform(3, 9) if i == 0 else rng.uniform(8, 17))
        h = H * (0.93 if i == 0 else rng.uniform(0.68, 0.88))
        axis = unit(UP * math.cos(lean) + dirh(az0) * math.sin(lean))
        fr = [0.0] + [0.26 + 0.6 * (j + rng.uniform(-0.15, 0.15)) / nnode for j in range(nnode)] + [1.0]
        zig = rng.uniform(0, 6.28)
        pts = [base + axis * h * f + dirh(zig + j * 2.5) * 0.012 * k * (0 < j < len(fr) - 1) for j, f in enumerate(fr)]
        purple = rng.random() < 0.5
        stems.append(dict(pts=pts, radii=[0.0048 * k ** 0.5 * (1 - 0.62 * f) for f in fr], purple=purple))
        umbel(pts[-1] , axis + UP * 0.6, 1.0)
        for j in range(1, nnode + 1):
            bz = zig + j * 2.5 + rng.normal(0, 0.25)
            bo = dirh(bz)
            bl = h * (0.36 - 0.045 * j) * rng.uniform(0.85, 1.1)
            el = math.radians(rng.uniform(40, 56))
            b0 = pts[j]
            b3 = b0 + (bo * math.cos(el) + UP * math.sin(el)) * bl
            ctl = [b0, b0 + (bo * math.cos(el - 0.35) + UP * math.sin(el - 0.35)) * bl * 0.35, b3 - (bo * math.cos(el + 0.3) + UP * math.sin(el + 0.3)) * bl * 0.35, b3]
            branches.append(dict(ctl=ctl, r=0.0027 * k ** 0.5 * (1 - 0.1 * j), purple=purple))
            umbel(b3, unit(b3 - ctl[2]) + UP * 0.9, rng.uniform(0.78, 1.0))
            if j <= max(1, nnode - 2) and rng.random() < 0.8:  # a side branch off this one, shorter
                (m,), _ = cubic(ctl, [0.45])
                so = dirh(bz + rng.choice([-1, 1]) * rng.uniform(0.9, 1.5))
                sl = bl * rng.uniform(0.5, 0.65)
                se = math.radians(rng.uniform(48, 62))
                s3 = m + (so * math.cos(se) + UP * math.sin(se)) * sl
                branches.append(dict(ctl=[m, m + (so * math.cos(se - 0.3) + UP * math.sin(se - 0.3)) * sl * 0.4, s3 - UP * sl * 0.3, s3], r=0.0019 * k ** 0.5, purple=purple))
                umbel(s3, UP, rng.uniform(0.62, 0.8))
            if j <= 2:  # a leaf at the joint, under the branch
                leaf(b0, bz + rng.normal(0, 0.5), 0.03 * k, rng.uniform(0.15, 0.2) * k * (1.0 - 0.15 * j), math.radians(rng.uniform(25, 45)), 0.75)
        for j in range(2 if i == 0 else 1):  # the leaves at the foot
            leaf(base + dirh(az0 + j * 2.2) * 0.01, az0 + rng.uniform(-1.2, 1.2) + j * 2.6, rng.uniform(0.1, 0.17) * k, rng.uniform(0.2, 0.26) * k, math.radians(rng.uniform(42, 62)), 1.0)
    return dict(stems=stems, branches=branches, umbels=umbels, leaves=leaves, k=k)


def cp_leaf(mb, lf, lod):
    """A ferny leaf: a stalk; a rachis with pairs of divisions, the lowest pair the biggest, each a bent cut-out of
    its own; a division at the end. The mid level's is the whole leaf on one bent surface, the far level's flatter."""
    sp, lb = lf["sp"], lf["lb"]
    stemcell = CP_STEM if lod == "" else mid_of(CP_STEM, 0.4, 0.8)
    if lod != "":
        (p0, p1, p2), (t0, t1, t2) = cubic(lf["ctl"], [0.0, sp, 1.0])
        s, nr = leaf_frame(t1, lf["out"])
        if lod == "_mid":
            strip(mb, p0, p1, 0.004, nr, stemcell)
        d = unit(p2 - p1)
        w = lb * 0.7 * (1.0 if lod == "_mid" else 1.1)
        piece(mb, p1 - d * lb * 0.03, d, unit(nr - d * np.dot(nr, d)), float(np.linalg.norm(p2 - p1)) * 1.03, w, CP_LEAF, droop=0.1, rows=3 if lod == "_mid" else 2, w0=1.0)
        return
    pts, tan = cubic(lf["ctl"], [0.0, sp * 0.5, sp])
    gtube(mb, pts, [0.0022, 0.0017, 0.0014], 3, stemcell, 0.3, 0.9)
    fs = [0.0, 0.3, 0.56, 0.78]
    pts, tan = cubic(lf["ctl"], [sp + (1 - sp) * f for f in fs])
    for i in range(len(fs)):
        s, nr = leaf_frame(tan[i], lf["out"])
        if i + 1 < len(fs):
            strip(mb, pts[i], pts[i + 1], 0.0022, nr, stemcell, 0.6, 0.95)
        ln = lb * (0.62 * (1 - 0.72 * fs[i]) if i else 0.6)
        for sg in (-1, 1):
            ang = math.radians(56 - 8 * i)
            d = unit(tan[i] * math.cos(ang) + s * sg * math.sin(ang) + nr * 0.12)
            cell = CP_LEAFLET[(lf["var"] + i + (sg > 0)) % 2]
            piece(mb, pts[i] + tan[i] * 0.004 * sg, d, unit(nr - d * np.dot(nr, d)), ln, ln * 0.66, cell, droop=0.14, flip=sg < 0)
    s, nr = leaf_frame(tan[-1], lf["out"])
    ln = lb * 0.34
    piece(mb, pts[-1], tan[-1], nr, ln, ln * 0.66, CP_LEAFLET[lf["var"]], droop=0.2)


def cowparsley(sk, lod):
    mb = MeshBuilder()
    for st in sk["stems"]:
        cell = CP_STEMP if st["purple"] else CP_STEM
        if lod == "":
            gtube(mb, st["pts"], st["radii"], 4, cell, 0.0, 1.0)
        elif lod == "_mid":
            pp = st["pts"][::2] if len(st["pts"]) % 2 else st["pts"][:-1:2] + [st["pts"][-1]]
            rr = st["radii"][::2] if len(st["pts"]) % 2 else st["radii"][:-1:2] + [st["radii"][-1]]
            gtube(mb, pp, [r * 1.3 for r in rr], 3, mid_of(cell, 0.5), 0.0, 1.0)
        else:
            strip(mb, st["pts"][0], st["pts"][-1], st["radii"][0] * 2.0, unit(np.cross(st["pts"][-1] - st["pts"][0], dirh(0.7))), mid_of(cell, 0.3))
    for bi, br in enumerate(sk["branches"]):
        cell = CP_STEMP if br["purple"] else CP_STEM
        if lod == "":
            pts, _ = cubic(br["ctl"], np.linspace(0, 1, 4))
            gtube(mb, pts, [br["r"] * (1 - 0.35 * t) for t in np.linspace(0, 1, 4)], 3, cell, 0.5, 1.0)
        elif lod == "_mid":
            pts, _ = cubic(br["ctl"], [0.0, 0.5, 1.0])
            strip(mb, pts[0], pts[1], br["r"] * 3.0, unit(np.cross(pts[2] - pts[0], UP)), mid_of(cell, 0.4, 0.75))
            strip(mb, pts[1], pts[2], br["r"] * 3.0, unit(np.cross(pts[2] - pts[0], UP)), mid_of(cell, 0.4, 0.75))
        elif bi % 3 == 0:
            strip(mb, br["ctl"][0], br["ctl"][3], br["r"] * 4.5, unit(np.cross(br["ctl"][3] - br["ctl"][0], UP)), mid_of(cell, 0.3, 0.75))
    for ui, um in enumerate(sk["umbels"]):
        c, ax, R = um["c"], um["ax"], um["R"]
        e1, e2 = perp(ax, np.array([1.0, 0.0, 0.0]))
        if lod != "":  # the whole umbel on one shallow dome (the far level: every other one, bigger, on a square)
            if lod == "_far" and ui % 2:
                continue
            Rt = (R + um["ru"]) / 0.94 * (1.0 if lod == "_mid" else 1.45)
            disc(mb, c + ax * R * 0.62, ax, Rt, CP_UMBEL, 6 if lod == "_mid" else 4, dome=R * 0.16, a0=um["spin"], hint=e1)
            if lod == "_mid":
                strip(mb, c, c + ax * R * 0.75, 0.006, e1, mid_of(CP_STEM, 0.4, 0.8))
            continue
        for ri, (r, a) in enumerate(um["rays"]):
            rad = e1 * math.cos(a + um["spin"]) + e2 * math.sin(a + um["spin"])
            end = c + ax * R * (0.72 - 0.14 * r * r) + rad * R * r
            d = unit(end - c)
            strip(mb, c, end, 0.0011, unit(np.cross(d, np.cross(ax, rad)) * 1.0 + ax * 0.01), CP_STEM, 0.75, 0.98)
            nrm = unit(ax + rad * 0.45 * r)
            disc(mb, end, nrm, um["ru"] * (1.0 - 0.12 * (1 - r)), CP_UMBELLET[(ui + ri) % 2], 6, dome=um["ru"] * 0.28, a0=ri * 0.7, hint=rad + e1 * 0.01)
    for li, lf in enumerate(sk["leaves"]):
        if lod == "_far" and li % 2:
            continue
        cp_leaf(mb, lf, lod)
    return mb


# ----------------------------------------------------------------------------------------------
# male fern
# ----------------------------------------------------------------------------------------------
STIPE = 0.17  # the bare stalk's share of a frond's length


def malefern_skel(seed, H, nfrond, npair):
    rng = np.random.default_rng(seed)
    k = H / 0.9
    a0 = rng.uniform(0, 6.28)
    fronds = []
    for i in range(nfrond):
        az = a0 + i * GA + rng.normal(0, 0.18)
        out = dirh(az)
        L = H * 1.22 * (1.0 if i == 0 else rng.uniform(0.78, 1.0))
        e0 = math.radians(rng.uniform(64, 78))
        base = out * 0.03 * k + UP * 0.03 * k
        end = base + out * L * rng.uniform(0.4, 0.52) + UP * L * rng.uniform(0.68, 0.78)
        tip = unit(out * 1.0 - UP * rng.uniform(0.0, 0.5))
        ctl = [base, base + (out * math.cos(e0) + UP * math.sin(e0)) * L * 0.45, end - tip * L * 0.28, end]
        fronds.append(dict(ctl=ctl, out=out, L=L, hw=L * rng.uniform(0.105, 0.125), roll=rng.normal(0, 0.22), np=npair,
                           jit=rng.uniform(0.9, 1.05, (npair, 2)), dr=rng.uniform(0.1, 0.3, (npair, 2)), var=int(rng.integers(2))))
    return dict(fronds=fronds, k=k)


def malefern(sk, lod):
    mb = MeshBuilder()
    k = sk["k"]
    # the crown: a scaly brown stump the fronds stand in
    if lod != "_far":
        e1, e2 = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        sides = 6 if lod == "" else 3
        P = [ring(np.zeros(3), e1, e2, 0.05 * k, sides), ring(UP * 0.045 * k, e1, e2, 0.04 * k, sides), [UP * 0.07 * k] * sides]
        cell = MF_STIPE if lod == "" else mid_of(MF_STIPE, 0.5, 0.15)
        surf(mb, P, [[cuv(cell, j / sides, f) for j in range(sides + 1)] for f in (0.0, 0.14, 0.26)],
             hint=[[p * [1, 0, 1] for p in P[0]], [p * [1, 0, 1] + UP * 0.02 for p in P[1]], [UP] * sides], wrap=True)
    for fi, fr in enumerate(sk["fronds"]):
        L, hw = fr["L"], fr["hw"]
        sat = lambda sb: STIPE + (1 - STIPE) * sb  # where along the frond a share of its blade is
        frame = lambda t, tn: [v for v in _rolled(tn, fr["out"], fr["roll"] * t)]
        if lod == "":
            ts = np.linspace(0, 1, 10) ** 0.9
            pts, tan = cubic(fr["ctl"], ts)
            gtube(mb, pts, [0.0042 * k ** 0.5 * (1 - 0.8 * t) + 0.0005 for t in ts], 3, MF_STIPE, 0.0, 1.0, close=True)
            n = fr["np"]
            sp = (1 - STIPE) * L / n * 0.93
            for j in range(n):
                sb = (j + 0.5) / n * 0.95
                for si, sg in enumerate((-1, 1)):
                    (p,), (t,) = cubic(fr["ctl"], [sat(sb + sg * 0.012)])
                    s, nr = frame(sat(sb), t)
                    fwd = math.radians(8 + 30 * sb * sb)
                    d = unit(s * sg * math.cos(fwd) + t * math.sin(fwd) + nr * 0.1)
                    ln = hw * float(fern_env(sb)) * fr["jit"][j, si]
                    wb = sp * 1.16 * (0.75 + 0.25 * float(fern_env(sb)))
                    dr = fr["dr"][j, si]
                    nn = unit(nr - d * np.dot(nr, d))
                    # base, shoulder and point: drooping more towards the point, its edges a little down
                    qs = (-1, 0, 1) if float(fern_env(sb)) > 0.8 else (-1, 1)  # (the long ones keeled; the short ones flat)
                    P = [[p + d * ln * f - nn * dr * ln * f * f + t * q * wb * 0.5 * wf - nn * abs(q) * wb * 0.1 * wf for q in qs]
                         for f, wf in ((0.0, 1.0), (0.5, 0.74), (1.0, 0.0))]
                    cell = MF_PINNA[(fr["var"] + j) % 2]
                    fa = [0.5 + 0.5 * q * sg for q in qs]
                    UV = [[cuv(cell, f, a) for a in fa] for f in (0.0, 0.5, 1.0)]
                    surf(mb, P, UV, hint=nn)
            (p,), (t,) = cubic(fr["ctl"], [sat(0.95)])
            s, nr = frame(1.0, t)
            ln = (1 - sat(0.95)) * L * 1.05
            P = [[p + t * ln * f + s * q * sp * 1.1 * wf - nr * 0.1 * ln * f * f for q in (-1, 0, 1)] for f, wf in ((0.0, 1.0), (0.5, 0.7), (1.0, 0.0))]
            surf(mb, P, [[cuv(MF_PINNA[fr["var"]], f, a) for a in (0.0, 0.5, 1.0)] for f in (0.0, 0.5, 1.0)], hint=nr)
            continue
        # the mid and far levels: the blade as one surface cut out by a whole frond's picture, a shallow V along
        # its rachis; no wider than the picture is at each row
        cell = MF_FROND[fr["var"]]
        if lod == "_mid":
            pts, tan = cubic(fr["ctl"], [0.0, STIPE * 0.55, STIPE * 1.05])
            gtube(mb, pts, [0.0055 * k ** 0.5, 0.0045 * k ** 0.5, 0.004 * k ** 0.5], 3, mid_of(MF_STIPE, 0.5, 0.3), 0.0, 1.0)
            sbs = [0.0, 0.14, 0.32, 0.52, 0.72, 0.88, 1.0]
        else:
            sbs = [-0.6, 0.15, 0.6, 1.0]
        P, UV, hint = [], [], []
        for sb in sbs:
            (p,), (t,) = cubic(fr["ctl"], [sat(sb) if sb >= 0 else STIPE * 0.4])
            s, nr = frame(sat(max(sb, 0.0)), t)
            e = 0.0 if (sb >= 1.0 or sb < 0) else min(1.0, float(fern_env(sb)) + 0.09)
            w = hw * 1.02 * e
            P.append([p + s * q * w + nr * abs(q) * w * 0.14 for q in (-1, 0, 1)])
            UV.append([cuv(cell, 0.5 + 0.5 * q * e, max(sb, 0.0)) for q in (-1, 0, 1)])
            hint.append([nr] * 3)
        surf(mb, P, UV, hint=hint)
    return mb


def _rolled(t, out, roll):
    s, nr = leaf_frame(t, out)
    c, sn = math.cos(roll), math.sin(roll)
    return s * c + nr * sn, nr * c - s * sn


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "bluebellgeo_0": (bluebell_skel, bluebell, 6101, dict(H=0.36, nstem=8, nleaf=7, nbell=7)),
    "bluebellgeo_1": (bluebell_skel, bluebell, 6112, dict(H=0.31, nstem=7, nleaf=6, nbell=7)),
    "ramsonsgeo_0": (ramsons_skel, ramsons, 6201, dict(H=0.38, nleaf=9, nscape=3, nflower=14)),
    "ramsonsgeo_1": (ramsons_skel, ramsons, 6212, dict(H=0.32, nleaf=7, nscape=2, nflower=13)),
    "cowparsleygeo_0": (cowparsley_skel, cowparsley, 6301, dict(H=0.98, nstem=3, nnode=4, nray=9)),
    "cowparsleygeo_1": (cowparsley_skel, cowparsley, 6312, dict(H=0.78, nstem=3, nnode=3, nray=9)),
    "maleferngeo_0": (malefern_skel, malefern, 6401, dict(H=0.95, nfrond=8, npair=26)),
    "maleferngeo_1": (malefern_skel, malefern, 6412, dict(H=0.72, nfrond=7, npair=24)),
}
_FULL = {}


def _box(mb):
    v = np.array(mb.verts, float)
    return v.min(0), v.max(0)


def build(name, lod=""):
    """The model at one level. The full one stands as it was grown; the others are set into its bounding box
    (they are the same skeleton, so by a few per cent at most), so that all three have one origin and one size."""
    skel, emit, seed, par = KINDS[name]
    sk = skel(seed, **par)
    if name not in _FULL:
        _FULL[name] = _box(finish_plant(emit(sk, "")))
    mb = emit(sk, lod)
    if lod == "":
        return finish_plant(mb)
    lo, hi = _box(mb)
    flo, fhi = _FULL[name]
    k = (fhi - flo) / np.maximum(hi - lo, 1e-9)
    assert 0.6 < k.min() and k.max() < 1.6, (name + lod, "does not fill the full model's box", k)
    mb.verts = [tuple(float(c) for c in (np.array(v) - lo) * k + flo) for v in mb.verts]
    return finish_plant(mb)


ATLASES = {ATLAS: build_woodgeo_textures}
# For bu.check() and bu.load_model(): name -> (atlas, builder, triangle limit).
PLANTS = {name + lod: (ATLAS, (lambda name=name, lod=lod: build(name, lod)), BUDGET[lod][1]) for name in KINDS for lod in LODS}


def cell_mean(rect, alb, mask):
    r = [int(c) for c in rect]
    return alb[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4][mask[r[1] + 4:r[3] - 4, r[0] + 4:r[2] - 4]].mean(0)


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    # Each level inside its budget from below as well; the three levels of a plant in one box.
    for name in KINDS:
        box = {}
        for lod in LODS:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + lod + ".glb"))
            pr = j["meshes"][0]["primitives"][0]
            tris = j["accessors"][pr["indices"]]["count"] // 3
            acc = j["accessors"][pr["attributes"]["POSITION"]]
            box[lod] = np.array(acc["min"] + acc["max"])
            lo, hi = BUDGET[lod]
            if not lo <= tris <= hi:
                ok = False
                print("   FAIL: %s%s has %d triangles, outside %d..%d" % (name, lod, tris, lo, hi))
            if np.abs(box[lod] - box[""]).max() > 2e-3:
                ok = False
                print("   FAIL: %s%s is not in the full model's box: %s vs %s" % (name, lod, box[lod].round(3).tolist(), box[""].round(3).tolist()))
        s = box[""][3:] - box[""][:3]
        print("%-16s %.2f x %.2f x %.2f m (x, y, z), all three levels" % (name, *s))
    # What the plants are for: the bells violet-blue (not lavender, not navy), the ramsons' tepals white, their leaves
    # a brighter green than the bluebells'.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    m = cell_mean(BB_TEPAL, alb, mask)
    good = m[2] > 170 and 0.36 < m[0] / m[2] < 0.56 and m[1] < m[0] * 1.12 and m[1] < 115
    print("bluebell tepal mean sRGB %s (#%02x%02x%02x)" % (m.round().astype(int), *m.round().astype(int)))
    if not good:
        print("   FAIL: the bells are not violet-blue")
    w = cell_mean(RS_TEPAL, alb, mask)
    white = w.min() > 205
    print("ramsons tepal mean sRGB %s" % w.round().astype(int))
    if not white:
        print("   FAIL: the ramsons' flowers are not white")
    rl, bl = cell_mean(RS_LEAF, alb, mask), cell_mean(BB_LEAF, alb, mask)
    bright = rl[1] > bl[1] * 1.2 and rl[1] > rl[0] * 1.5
    print("ramsons leaf mean sRGB %s, bluebell leaf %s" % (rl.round().astype(int), bl.round().astype(int)))
    if not bright:
        print("   FAIL: the ramsons' leaves are not the brighter green")
    return ok and good and white and bright


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def woodland(sc):
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.075, 0.04, 1)
    return sc


def render_one(name, res=(800, 800), az=-58, el=22, out=None, samples=40, fill=0.8):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    sc = woodland(bu.stage(res, samples=samples))
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, az, el, fill=fill)
    sc.render.filepath = out or os.path.join(PREV, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def ruler(x, h):
    """A pole banded every 10 cm."""
    import bpy
    for k in range(int(round(h / 0.1))):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 0.0, 0.1 * k + 0.05))
        ob = bpy.context.object
        ob.scale = (0.012, 0.012, 0.1)
        m = bpy.data.materials.new("r")
        m.use_nodes = True
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = ((0.8, 0.05, 0.03, 1) if k % 2 == 0 else (0.9, 0.9, 0.9, 1))
        ob.data.materials.append(m)


def render_row(names, out, width, el, gap):
    """The models side by side, left to right, beside a pole banded every 10 cm; returns each one's x in the picture (0..1)."""
    import bpy
    bp.reset_scene()
    x, all_obs, xs = 0.0, [], []
    for name in names:
        j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        acc = j["accessors"][j["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
        x += -acc["min"][0] + gap
        all_obs += bu.load_model(name, x=x)
        xs.append(x)
        x += acc["max"][0]
    lo, hi = bu.bounds(all_obs)
    top = hi[2]
    ruler(-0.02, math.ceil(top * 10) / 10)
    x0, x1 = -0.08, x + gap * 0.5
    depth = max(hi[1] - lo[1], 0.3)
    res = (width, int(width * (top * 1.25 + depth * math.sin(math.radians(el)) + 0.06) / (x1 - x0)) // 2 * 2)
    sc = woodland(bu.stage(res, samples=36))
    # an orthographic camera, so that every model in the row is at one scale
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = x1 - x0
    e = math.radians(el)
    ctr = np.array([(x0 + x1) / 2, 0.0, top * 0.5])
    cam.location = tuple(ctr + np.array([0.0, -math.cos(e), math.sin(e)]) * 20.0)
    cam.rotation_euler = (math.pi / 2 - e, 0.0, 0.0)
    cam.data.clip_end = 100
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)
    return [(v - x0) / (x1 - x0) for v in xs]


def render_lineup(out):
    """Four rows, a species each: both plants at the full, mid and far levels, all close up and at one scale within
    a row; under each its triangle count. Then the same rows small, about as big as the mid and far levels are seen."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:
        font = ImageFont.load_default()
    rows = []
    W = 2000
    for sp, el, gap in (("bluebellgeo", 14, 0.07), ("ramsonsgeo", 16, 0.08), ("cowparsleygeo", 10, 0.12), ("maleferngeo", 14, 0.1)):
        names = [sp + "_%d%s" % (i, lod) for i in range(2) for lod in LODS]
        path = "/tmp/woodgeo_row_%s.png" % sp
        xs = render_row(names, path, W, el, gap)
        im = Image.open(path).convert("RGB")
        dr = ImageDraw.Draw(im)
        for name, x in zip(names, xs):
            j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
            tris = j["accessors"][j["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            label = "%s  %d tris" % (name, tris)
            tw = dr.textlength(label, font=font)
            dr.text((x * W - tw / 2, im.height - 28), label, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        rows.append(im)
    small = [r.resize((r.width // 5, r.height // 5), Image.LANCZOS) for r in rows]
    sh = max(s.height for s in small)
    im = Image.new("RGB", (W, sum(r.height for r in rows) + sh + 34), (24, 22, 18))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    dr = ImageDraw.Draw(im)
    dr.text((8, y + 4), "the rows above at a fifth of the size (about what the mid and far levels are seen at):", fill=(230, 230, 230), font=font)
    x = 0
    for s in small:
        im.paste(s, (x, y + 34))
        x += s.width
    im.save(out)
    print("wrote", out)
    if os.path.isdir(LINEUP_COPY):
        im.save(os.path.join(LINEUP_COPY, "woodgeo-lineup.png"))
        print("wrote", os.path.join(LINEUP_COPY, "woodgeo-lineup.png"))


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS or a in KINDS]
    what = {a for a in args if a not in names and a not in ATLASES and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names or any(n == k + lod for k in names for lod in LODS)
    if "textures" in what:
        build_woodgeo_textures()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name):
                mb = fn()
                lod = "_" + name.rsplit("_", 1)[1] if name.endswith(("_mid", "_far")) else ""
                lo, hi = BUDGET[lod]
                assert lo <= len(mb.tris) <= hi, (name, len(mb.tris), "outside the triangle budget %d..%d" % (lo, hi))
                bp.export_model(name, atlas, mb)
    if "check" in what and not check():
        sys.exit(1)
    if "previews" in what:
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        try:
            if "lineup" not in args:
                for name in PLANTS:
                    if sel(name) and (names or not name.endswith(("_mid", "_far"))):
                        render_one(name)
            if not names or "lineup" in args:
                render_lineup(os.path.join(PREV, ATLAS + "_lineup.png"))
        finally:
            bu.PLANTS = saved


if __name__ == "__main__":
    main()
