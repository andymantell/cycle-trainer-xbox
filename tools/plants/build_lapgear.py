# build_lapgear.py - what people have put up along the Winter stage's fat-bike trails (Finnish Lapland in late
# winter: Ylläs and Levi, routes groomed by snowmobile through spruce forest, over open bog and low fells), textured.
#
#   laavu_0          a lean-to (laavu), 4 m wide, 3 m deep, 2.4 m at the front eave: three walls of round logs
#                    lying saddle-notched, the side walls stepping up under a single-pitch roof that falls to the
#                    back, a thick slab of snow on it; a plank floor to sit on behind a two-log sill. In front
#                    of it a ring of stones round dark ash and charred logs, a bench each side, the snow trodden;
#                    a small open woodshed full of split birch beside it; the winter's drift against its back and
#                    its windward wall. The open front looks along +X; the fire is 3.5 m out along +X.
#   trailpole_0      a route marker: a square stake 1.6 m out of the snow, its top painted blue with a white band
#                    and a small blue plate with a white cyclist on it (facing +X and -X); snow on its top, a
#                    heap at its foot.
#   trailsign_0      a junction signpost: a round wooden post 2.35 m high with three blue arrow plates, a white
#                    cyclist, a name and a distance on each (both faces; they point along +Z, -Z, +Z and are read
#                    from +X and -X); snow along the plates' top edges and on the post.
#   woodpile_0       a stack of split birch firewood 1.5 m long (along Z) between stakes, the logs' ends to +X and
#                    -X, under a cap of snow; drifted up on its -X side, trodden on +X.
#
# The pole and the woodpile stand in numbers and have far twins (the pole two crossed cards, the stack a box under
# a lid). All share one atlas, "lapgear": opaque wood, snow, paint, with three cut-out pieces (the trodden snow's
# and the fire's ragged edges). Geometry wearing pieces of an atlas, as build_savanna.py's termite mounds.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_lapgear.py              # textures + models + check + previews
#     python3 -I tools/plants/build_lapgear.py textures     # only the atlas
#     python3 -I tools/plants/build_lapgear.py models       # only the .glb files, far twins too (needs the atlas)
#     python3 -I tools/plants/build_lapgear.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_lapgear.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_lapgear.py models previews laavu_0     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{laavu_0,trailpole_0,trailsign_0,woodpile_0}.glb
#     game/assets/plants/textures/lapgear_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, lapgear_lineup.png
#
# Conventions as build_savanna.py and build_woodfloor.py (whose helpers this imports): Y up, metres, origin at the
# base (the snow's surface), one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:lapgear",
# no images embedded, baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs
# inside [0,1]. Everything is drawn two-sided by the game, so no two faces lie back to back in one plane.
# Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_more as bm  # noqa: E402
from build_plants import Canvas, MeshBuilder, fbm, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, finish_plant  # noqa: E402
from build_woodfloor import huv, weld  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "lapgear"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
LOG = (0, 0, 1024, 112)  # a wall log's side, its length along U; top of the cell the log's top, the bottom its underside (it joins its mirror image)
PLANK = (0, 112, 448, 304)  # sawn boards lying along U, six of them: the roof's underside, the floor, the benches, the shed
SNOW = (448, 112, 704, 304)  # snow that has lain all winter, from above
TROD = (704, 112, 896, 304)  # a patch of trodden snow, cut out ragged
TAR = (896, 112, 1024, 208)  # the roof's edge: a dark board under roofing felt
BLUE = (896, 208, 960, 304)  # the signs' blue, plain (their edges)
NOTICE = (960, 208, 1024, 304)  # the notice pinned to the lean-to
FIRE = (0, 304, 256, 560)  # the fireplace from above, 2.2 m square: ash, soot, dirty snow, cut out ragged
ENDS = (256, 304, 768, 560)  # a stack of split birch seen end-on, 1.5 m by 0.92 m
BARK = (768, 304, 1024, 388)  # birch bark, the log's length along U
SPLIT = (768, 388, 1024, 472)  # a split face, the log's length along U
CHAR = (768, 472, 1024, 560)  # a charred log, unburnt at its left end
PAD = (0, 560, 384, 944)  # the trodden snow before the lean-to, from above (PAD_X by PAD_Z metres), cut out ragged
PLATES = [[(384 + 256 * c, 560 + 80 * r, 640 + 256 * c, 640 + 80 * r) for c in (0, 1)] for r in range(3)]  # the arrow plates: [which][pointing right, left]
LOG_ENDS = [(384, 800, 496, 912), (496, 800, 608, 912)]  # a wall log's sawn end
STONE = (608, 800, 768, 912)  # a fireplace stone: granite, sooted
ENDG = (768, 800, 896, 912)  # one split log's end: the pith at the bottom centre, the bark along the top
LEN = (384, 912, 768, 1024)  # the stack from its end: the logs' sides, their length along V, side by side along U
PICTO = (768, 912, 880, 1024)  # the pole's small plate: a white cyclist on blue
POLE = (896, 560, 960, 1024)  # the marker stake, its top at the top: blue paint, a white band, bare wood below
POST = (960, 560, 1024, 1024)  # the signpost: round weathered timber

PAD_X, PAD_Z = (1.0, 6.4), (-2.7, 4.0)  # the trodden patch's place before the lean-to, metres
FIRE_AT, FIRE_HALF = (3.5, 0.0), 1.1  # the fire's place and half the side of its square of ground
STACK = (1.44, 0.92)  # the size of the stack painted in ENDS, metres
SIGN_BLUE = rgb(22, 88, 164)
PLATE_TEXT = [("Kotamaja", "3,5 km"), ("Kesänki", "2,2 km"), ("Laavu", "0,4 km")]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


# ----------------------------------------------------------------------------------------------
# painting: helpers
# ----------------------------------------------------------------------------------------------
def _s(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def _dims(rect):
    return (rect[3] - rect[1]) * SS, (rect[2] - rect[0]) * SS


def _grid(rect):
    """X (0 left to 1 right) and Y (0 top to 1 bottom) over a cell."""
    h, w = _dims(rect)
    return ((np.arange(w) + 0.5) / w)[None, :] * np.ones((h, 1)), ((np.arange(h) + 0.5) / h)[:, None] * np.ones((1, w))


def put(cv, rect, col, hgt=0.0, rough=0.8):
    s = _s(rect)
    cv.rgb[s], cv.a[s], cv.hgt[s], cv.rough[s] = col, 1.0, hgt, rough


def cut(cv, rect, a):
    """Cut an opaque cell out by `a` (the canvas's colour and roughness are premultiplied)."""
    s = _s(rect)
    a = a.astype(np.float32)
    cv.rgb[s] *= a[..., None]
    cv.rough[s] *= a
    cv.a[s] = a


def mix3(t, c0, c1, c2):
    t = np.clip(t, 0, 1)[..., None]
    return np.where(t < 0.5, c0 + (c1 - c0) * (t * 2), c1 + (c2 - c1) * (t * 2 - 1))


def lerp(a, b, t):
    return a + (b - a) * (t[..., None] if isinstance(t, np.ndarray) else t)


def line(cv, a, b, r, col, hamp=0.0, rough=0.8, hbase=0.0):
    cv.capsule(a, b, r, r, col, col, hamp=hamp, rough=rough, shade=0.0, hbase=hbase)


def stamp(cv, rect, img, hgt=0.0, rough=0.6):
    """A Pillow picture (drawn at any size) into a cell."""
    from PIL import Image
    h, w = _dims(rect)
    a = np.asarray(img.convert("RGB").resize((w, h), Image.LANCZOS), np.float32) / 255
    put(cv, rect, a, hgt, rough)


SNOW_LIT, SNOW_SHADE, SNOW_PACKED = rgb(238, 242, 248), rgb(206, 217, 235), rgb(214, 223, 237)


def snow_field(rng, h, w):
    """Lain snow: all but white, a little bluer in its hollows; its height (soft swells, a fine crust)."""
    big, fine = fbm(rng, h, w, 2.8, 1), fbm(rng, h, w, 1.6, 12)
    col = lerp(SNOW_LIT, SNOW_SHADE, np.clip(-0.22 * big + 0.04 * fine, 0, 0.5))
    return col, 2.4 * big + 0.5 * fine, np.clip(0.62 + 0.05 * fine, 0, 1)


# ----------------------------------------------------------------------------------------------
# painting: wood
# ----------------------------------------------------------------------------------------------
def paint_log(cv, rng, rect):
    """A peeled pine log oiled brown and weathered: grain and long checks along it, a knot here and there, greyer
    where the weather gets at it; darker towards the cell's top and bottom, where it lies on its neighbours."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    streak, fine, big = fbm(rng, h, w, 2.2, 2, sx=9.0), fbm(rng, h, w, 1.3, 10, sx=7.0), fbm(rng, h, w, 2.4, 1)
    col = mix3(0.5 + 0.17 * streak + 0.1 * fine + 0.12 * big, rgb(92, 60, 36), rgb(150, 102, 62), rgb(192, 148, 98))
    col = lerp(col, rgb(142, 134, 122), 0.4 * smoothstep(0.2, 1.4, fbm(rng, h, w, 2.4, 1)))
    lie = np.sin(np.pi * Y) ** 0.55
    put(cv, rect, col * (0.42 + 0.58 * lie)[..., None], 1.6 * streak + 0.9 * fine + 5.0 * lie, 0.78)
    x0, y0, x1, y1 = rect
    for _ in range(46):  # checks
        p = np.array([rng.uniform(x0 + 4, x1 - 60), rng.uniform(y0 + 14, y1 - 14)])
        q = p + (rng.uniform(18, 90), rng.normal(0, 1.2))
        line(cv, p, q, rng.uniform(0.4, 0.9), rgb(44, 28, 18), hamp=-2.5, rough=0.9, hbase=3.0)
    for _ in range(22):  # knots
        p = np.array([rng.uniform(x0 + 8, x1 - 8), rng.uniform(y0 + 18, y1 - 18)])
        r = rng.uniform(2.0, 4.4)
        cv.capsule(p - (r * 0.6, 0), p + (r * 0.6, 0), r * 1.5, r * 1.5, rgb(120, 78, 44), rgb(120, 78, 44), hamp=0.6, rough=0.8, shade=0.0, hbase=5.0)
        cv.capsule(p - (r * 0.3, 0), p + (r * 0.3, 0), r * 0.8, r * 0.8, rgb(58, 34, 20), rgb(58, 34, 20), hamp=0.8, rough=0.7, shade=0.0, hbase=5.4)


def paint_log_end(cv, rng, rect):
    """A log's sawn end: growth rings about a pith a little off centre, grey at the rim, checked from the heart."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    c = 0.5 + rng.normal(0, 0.04, 2)
    r = np.hypot(X - c[0], Y - c[1]) * 2
    wob = fbm(rng, h, w, 2.6, 1)
    ring = np.sin(r * 34 + 1.6 * wob)
    col = lerp(rgb(170, 126, 76), rgb(214, 174, 118), 0.5 + 0.5 * ring)
    col = lerp(col, rgb(150, 138, 122), 0.55 * smoothstep(0.55, 0.95, r + 0.1 * wob))
    col = lerp(col, rgb(96, 62, 38), 0.6 * smoothstep(0.86, 1.0, r))
    put(cv, rect, col * (0.9 + 0.1 * smoothstep(1.0, 0.2, r))[..., None], 0.8 * ring, 0.85)
    x0, y0, x1, y1 = rect
    ctr = np.array([x0 + c[0] * (x1 - x0), y0 + c[1] * (y1 - y0)])
    for _ in range(4):
        a = rng.uniform(0, 6.28)
        d = np.array([math.cos(a), math.sin(a)])
        line(cv, ctr + d * 2, ctr + d * rng.uniform(0.25, 0.46) * (x1 - x0), 0.7, rgb(60, 40, 26), hamp=-2.0, rough=0.9)


def paint_planks(cv, rng, rect, n=6):
    """Sawn spruce boards gone brown-grey, lying along U: each its own tone, its grain, a dark joint between them."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    streak, fine = fbm(rng, h, w, 2.0, 3, sx=10.0), fbm(rng, h, w, 1.2, 12, sx=8.0)
    k = np.minimum((Y * n).astype(int), n - 1)
    tone = rng.uniform(-0.16, 0.16, n)[k]
    grey = rng.uniform(0.1, 0.55, n)[k]
    col = mix3(0.5 + tone + 0.13 * streak + 0.08 * fine, rgb(84, 58, 38), rgb(140, 100, 66), rgb(180, 142, 100))
    col = lerp(col, rgb(138, 132, 122), grey * 0.6)
    f = Y * n - k
    joint = smoothstep(0.0, 0.05, f) * smoothstep(1.0, 0.95, f)
    put(cv, rect, col * (0.3 + 0.7 * joint)[..., None], 1.2 * streak + 0.8 * fine + 3.0 * joint, 0.82)
    x0, y0, x1, y1 = rect
    bh = (y1 - y0) / n
    for i in range(n):
        for _ in range(3):  # knots
            p = np.array([rng.uniform(x0 + 6, x1 - 6), y0 + (i + rng.uniform(0.25, 0.75)) * bh])
            r = rng.uniform(1.6, 3.2)
            cv.capsule(p - (r * 0.5, 0), p + (r * 0.5, 0), r, r, rgb(62, 38, 24), rgb(62, 38, 24), hamp=0.5, rough=0.7, shade=0.0, hbase=3.0)


def paint_timber(cv, rng, rect, dark, mid, light, paint=None):
    """An upright timber, its top at the cell's top: grain and checks running up it; `paint` = (share of its
    height painted from the top, the colour, a white band's (from, to) shares)."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    streak, fine, big = fbm(rng, h, w, 2.0, 2, sy=9.0), fbm(rng, h, w, 1.2, 8, sy=6.0), fbm(rng, h, w, 2.4, 1)
    col = mix3(0.5 + 0.18 * streak + 0.1 * fine + 0.1 * big, dark, mid, light)
    hgt, rough = 1.4 * streak + 0.7 * fine, np.full((h, w), 0.8, np.float32)
    if paint:
        share, pc, (b0, b1) = paint
        worn = smoothstep(0.9, 1.7, streak + 0.8 * fine + 2.0 * smoothstep(share * 0.75, share, Y))  # flaked where it meets the bare wood
        on = (Y < share + 0.006 * fine) * (1 - 0.85 * worn)
        pcol = lerp(np.broadcast_to(pc * (1 + 0.06 * fine[..., None]), col.shape), np.array([0.93, 0.94, 0.95], np.float32), ((Y > b0) & (Y < b1)).astype(np.float32))
        col = lerp(col, pcol, on.astype(np.float32))
        rough = np.where(on > 0.5, 0.5, rough)
    col = lerp(col, SNOW_LIT, 0.8 * smoothstep(0.972, 0.992, Y + 0.008 * fine))  # snow stuck to its foot
    put(cv, rect, col, hgt, rough)
    x0, y0, x1, y1 = rect
    for _ in range(10):
        p = np.array([rng.uniform(x0 + 6, x1 - 6), rng.uniform(y0 + (y1 - y0) * (paint[0] if paint else 0.0) + 6, y1 - 50)])
        line(cv, p, p + (rng.normal(0, 0.8), rng.uniform(16, 60)), rng.uniform(0.4, 0.8), dark * 0.5, hamp=-2.0, rough=0.9)


def paint_birch_bark(cv, rng, rect):
    """Birch bark, the log lying along U: chalk white going cream and pink, the dark dashes of its lenticels
    across it, a black scar or two."""
    h, w = _dims(rect)
    big, fine = fbm(rng, h, w, 2.4, 1), fbm(rng, h, w, 1.2, 10, sy=5.0)
    col = lerp(rgb(232, 228, 218), rgb(208, 190, 170), np.clip(0.3 + 0.3 * big + 0.1 * fine, 0, 1))
    put(cv, rect, col, 0.8 * fine + 0.6 * big, 0.6)
    x0, y0, x1, y1 = rect
    for _ in range(170):
        p = np.array([rng.uniform(x0 + 2, x1 - 2), rng.uniform(y0 + 2, y1 - 14)])
        line(cv, p, p + (rng.normal(0, 0.4), rng.uniform(3, 12)), rng.uniform(0.35, 0.8), rgb(70, 60, 52), hamp=-0.6, rough=0.8)
    for _ in range(7):
        p = np.array([rng.uniform(x0 + 8, x1 - 8), rng.uniform(y0 + 10, y1 - 10)])
        r = rng.uniform(2.0, 4.0)
        for sgn in (-1, 1):
            cv.capsule(p, p + (r * 0.4, sgn * r * 2.6), r, 0.4, rgb(34, 30, 28), rgb(50, 44, 40), hamp=0.8, rough=0.9, shade=0.0, hbase=0.6)


def paint_split(cv, rng, rect):
    """A split face of birch: pale cream wood torn along its grain, a browner streak of heart."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    streak, fine = fbm(rng, h, w, 2.0, 2, sx=10.0), fbm(rng, h, w, 1.2, 10, sx=8.0)
    col = mix3(0.55 + 0.16 * streak + 0.08 * fine, rgb(186, 150, 98), rgb(222, 192, 140), rgb(240, 218, 172))
    col = lerp(col, rgb(170, 120, 80), 0.45 * smoothstep(0.5, 1.6, fbm(rng, h, w, 2.2, 1, sx=6.0)))
    put(cv, rect, col, 2.2 * streak + 1.2 * fine, 0.75)


def paint_endgrain(cv, rng, rect):
    """One split log's end: the pith at the bottom centre, rings round it, the white bark along the top."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    r = np.hypot((X - 0.5) * 1.1, 0.97 - Y)
    wob = fbm(rng, h, w, 2.4, 1)
    ring = np.sin(r * 46 + 1.4 * wob)
    col = lerp(rgb(200, 164, 110), rgb(236, 208, 158), 0.5 + 0.5 * ring)
    col = lerp(col, rgb(160, 112, 72), 0.5 * smoothstep(0.22, 0.0, r))
    col = lerp(col, rgb(228, 224, 214), smoothstep(0.1, 0.06, Y + 0.012 * wob))
    put(cv, rect, col, 0.6 * ring, 0.8)


def sector(rng, span, turn, n=9):
    """A split log's end as a sector of a circle about its pith: the outline and its arc (unit radius)."""
    arc = [(math.cos(turn + span * i / n), math.sin(turn + span * i / n)) for i in range(n + 1)]
    return (arc if span > 6.2 else [(0.0, 0.0)] + arc), arc


def paint_stack_ends(cv, rng, rect, size):
    """A stack of split birch from the side its ends show: halves, thirds and quarters of logs fitted row on
    row, each a pale sector of rings with its white bark round the curve, black between them."""
    from PIL import Image, ImageDraw
    K = 2
    h, w = _dims(rect)
    W, H = w * K, h * K
    img, hm = Image.new("RGB", (W, H), (22, 17, 14)), Image.new("L", (W, H), 0)
    d, dh = ImageDraw.Draw(img), ImageDraw.Draw(hm)
    ppx, ppy = W / size[0], H / size[1]
    rows = int(round(size[1] / 0.1))
    rh = H / rows
    for r in range(rows):
        x = -rng.uniform(0.0, 0.07) * ppx
        while x < W:
            wd = rng.uniform(0.085, 0.14) * ppx
            span = [math.pi, math.pi, 2.1, 1.57, 1.57, 6.2832][int(rng.integers(6))]
            if span > 6.2:
                wd = rng.uniform(0.07, 0.095) * ppx
            turn = rng.integers(8) * math.pi / 4 + rng.normal(0, 0.2)
            poly, arc = sector(rng, span, turn)
            lo, hi = np.min(poly, 0), np.max(poly, 0)
            g = 1.5 * K * SS / 2
            sx, sy = (wd - 2 * g) / (hi[0] - lo[0]), (rh - 2 * g) / (hi[1] - lo[1]) * rng.uniform(0.92, 1.0)
            ox, oy = x + g - lo[0] * sx, H - (r + 1) * rh + g - lo[1] * sy + rng.uniform(0, 1) * (rh - 2 * g) * 0.06
            T = lambda pts, k=1.0: [(ox + px * k * sx, oy + py * k * sy) for px, py in pts]
            tone = rng.uniform(0.78, 1.04)
            wood = np.array([228, 198, 146]) * tone
            if rng.random() < 0.25:  # a greyer, older log
                wood = wood * 0.55 + np.array([170, 164, 152]) * 0.45 * tone
            d.polygon(T(poly), fill=tuple(int(v) for v in wood))
            dh.polygon(T(poly), fill=int(rng.uniform(110, 255)))
            for k in np.arange(0.16, 0.95, rng.uniform(0.1, 0.16)):  # rings
                d.line(T(arc, k), fill=tuple(int(v * 0.86) for v in wood), width=K)
            if span < 6.2:  # the split faces' edges
                d.line(T([arc[0], (0, 0), arc[-1]]), fill=tuple(int(v * 0.74) for v in wood), width=K)
            d.line(T(arc, 0.97), fill=tuple(int(v * tone) for v in (232, 228, 218)), width=int(2.6 * K), joint="curve")
            for i in range(0, len(arc) - 1, 3):  # the bark's dark flecks
                if rng.random() < 0.5:
                    d.line(T(arc[i:i + 2], 0.97), fill=(86, 76, 66), width=int(2.6 * K))
            x += wd
    col = np.asarray(img.resize((w, h), Image.LANCZOS), np.float32) / 255
    hg = np.asarray(hm.resize((w, h), Image.LANCZOS), np.float32) / 255
    X, Y = _grid(rect)
    fine = fbm(rng, h, w, 1.4, 6)
    col = lerp(col, np.array(SNOW_LIT), 0.85 * smoothstep(0.55, 1.0, 0.5 * fine + 2.6 * (Y - 0.86)) * (hg > 0.3))  # snow blown on to the lowest rows
    put(cv, rect, col * (0.9 + 0.1 * hg)[..., None], 7.0 * hg, 0.8)


def paint_stack_side(cv, rng, rect, n=9):
    """The stack from its end: the end logs' sides, each lying along V, side by side along U; bark or split face,
    round, dark between."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    k = np.minimum((X * n).astype(int), n - 1)
    f = X * n - k
    bark = (rng.random(n) < 0.55)[k]
    tone = rng.uniform(0.82, 1.04, n)[k]
    fine, streak = fbm(rng, h, w, 1.2, 10, sx=5.0), fbm(rng, h, w, 2.0, 3, sy=9.0)
    cb = lerp(rgb(230, 226, 216), rgb(204, 188, 168), np.clip(0.3 + 0.25 * fine, 0, 1))
    cb = lerp(cb, rgb(70, 60, 52), 0.8 * smoothstep(1.3, 1.9, fbm(rng, h, w, 0.8, 14, sx=6.0)))  # lenticels, across the log
    cs = mix3(0.55 + 0.2 * streak, rgb(186, 150, 98), rgb(222, 192, 140), rgb(240, 218, 172))
    col = np.where(bark[..., None], cb, cs) * tone[..., None]
    rnd = np.sin(np.pi * np.clip(f, 0, 1)) ** 0.6
    put(cv, rect, col * (0.16 + 0.84 * rnd)[..., None], 6.0 * rnd + 0.8 * streak, 0.75)


def paint_char(cv, rng, rect):
    """A log from the fire: charcoal cracked into scales, grey ash in the cracks' lee; its left end unburnt birch."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    cells, fine, big = np.abs(fbm(rng, h, w, 1.0, 9)), fbm(rng, h, w, 1.2, 12), fbm(rng, h, w, 2.4, 1)
    crack = smoothstep(0.16, 0.02, cells)
    col = lerp(np.broadcast_to(rgb(30, 28, 27), (h, w, 3)), rgb(66, 64, 62), np.clip(0.4 + 0.4 * fine, 0, 1))
    col = lerp(col, rgb(8, 8, 8), crack)
    col = lerp(col, rgb(168, 164, 158), 0.7 * smoothstep(0.6, 1.5, big + 0.4 * fine))
    burnt = smoothstep(0.1, 0.3, X + 0.05 * fine)
    wood = lerp(rgb(226, 220, 208), rgb(120, 84, 52), smoothstep(0.02, 0.24, X + 0.04 * big))
    put(cv, rect, lerp(wood, col, burnt), -3.0 * crack * burnt + 0.6 * fine, 0.9)


# ----------------------------------------------------------------------------------------------
# painting: snow, the fire, stone
# ----------------------------------------------------------------------------------------------
def paint_snow(cv, rng, rect):
    h, w = _dims(rect)
    put(cv, rect, *snow_field(rng, h, w))


def footprints(cv, rng, rect, where, n, ln, r):
    """Boot prints pressed into a cell's snow wherever `where` (a field over the cell) is high."""
    x0, y0, x1, y1 = rect
    h, w = where.shape
    done = 0
    for _ in range(n * 30):
        if done >= n:
            break
        fx, fy = rng.random(), rng.random()
        if where[int(fy * h), int(fx * w)] < rng.uniform(0.35, 1.0):
            continue
        p = np.array([x0 + 4 + fx * (x1 - x0 - 8), y0 + 4 + fy * (y1 - y0 - 8)])
        a = rng.uniform(0, 6.28)
        e = np.array([math.cos(a), math.sin(a)]) * ln * rng.uniform(0.8, 1.15) * 0.5
        c = lerp(rgb(196, 207, 227), rgb(214, 223, 237), rng.random())
        cv.capsule(p - e, p + e, r, r * 0.8, c, c, hamp=-1.1, rough=0.55, shade=0.0, hbase=-0.5)
        done += 1


def paint_trod(cv, rng, rect):
    """A patch of snow trodden flat and pocked with boot prints, its edge ragged."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    col, hgt, rough = snow_field(rng, h, w)
    n1 = fbm(rng, h, w, 2.2, 2)
    f = 1.0 - np.hypot((X - 0.5) * 2, (Y - 0.5) * 2) + 0.14 * n1
    trod = smoothstep(0.16, 0.42, f)
    put(cv, rect, lerp(col, SNOW_PACKED, trod), hgt * (1 - 0.7 * trod) - 0.8 * trod, rough)
    footprints(cv, rng, rect, trod, 44, 17.0, 4.0)
    cut(cv, rect, smoothstep(0.07, 0.11, f))


def paint_pad(cv, rng, rect):
    """The snow before the lean-to, from above (the lean-to's sill along the cell's left edge, +X to the right,
    +Z down): packed where people stand along the sill, round the fire and its benches, before the woodshed;
    a path off to the trail, a fat bike's track up it; grubby near the fire; the edge ragged."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    x, z = PAD_X[0] + X * (PAD_X[1] - PAD_X[0]), PAD_Z[0] + Y * (PAD_Z[1] - PAD_Z[0])
    n1, n2 = fbm(rng, h, w, 2.2, 2), fbm(rng, h, w, 1.6, 6)
    rf = np.hypot(x - FIRE_AT[0], z - FIRE_AT[1])
    front = smoothstep(2.9, 2.0, x) * smoothstep(2.3, 1.6, np.abs(z))
    fire = smoothstep(2.5, 1.5, rf)
    path = smoothstep(0.85, 0.4, np.abs(z - 0.3 * np.sin(1.1 * x))) * smoothstep(3.0, 3.8, x)
    shed = smoothstep(0.9, 0.3, np.maximum(np.abs(x - 1.7) - 0.45, np.abs(z - 2.75) - 0.75))
    f = np.maximum(np.maximum(front, fire), np.maximum(path, shed)) + 0.16 * n1 + 0.05 * n2
    f = f * smoothstep(0.0, 0.04, np.minimum(np.minimum(X, 1 - X), np.minimum(Y, 1 - Y)) - 0.012)
    trod = smoothstep(0.42, 0.8, f)
    col, hgt, rough = snow_field(rng, h, w)
    col = lerp(col, SNOW_PACKED, trod)
    col = lerp(col, rgb(176, 174, 172), 0.5 * smoothstep(1.5, 0.7, rf + 0.25 * n1))  # ash and soot trodden about
    put(cv, rect, col, hgt * (1 - 0.7 * trod) - 0.8 * trod, rough)
    footprints(cv, rng, rect, trod, 520, 15.0, 3.0)
    x0, y0, x1, y1 = rect
    tx = lambda wx, wz: np.array([x0 + (wx - PAD_X[0]) / (PAD_X[1] - PAD_X[0]) * (x1 - x0), y0 + (wz - PAD_Z[0]) / (PAD_Z[1] - PAD_Z[0]) * (y1 - y0)])
    prev = None
    for i in range(60):  # the bike's tyre track in from the trail, to where it was leant on the bench
        wx = 6.4 - 1.9 * i / 59
        p = tx(wx, 0.3 * math.sin(1.1 * wx) + 0.5 * smoothstep(5.4, 4.5, wx))
        if prev is not None:
            line(cv, prev, p, 3.4, rgb(192, 204, 226), hamp=-1.6, rough=0.5, hbase=-1.6)
            if i % 2:
                line(cv, p - (0, 2.6), p + (0, 2.6), 0.8, rgb(170, 184, 210), hamp=-1.0, rough=0.5, hbase=-2.6)
        prev = p
    cut(cv, rect, smoothstep(0.27, 0.31, f))


def paint_fire(cv, rng, rect):
    """The fireplace from above, 2.2 m square: grey ash and black charcoal in the middle, sooty wet ground where
    the stones stand, then snow melted, refrozen and grubby with soot, bark and chips; cut out ragged."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    n1, n2, n3 = fbm(rng, h, w, 2.2, 2), fbm(rng, h, w, 1.4, 8), fbm(rng, h, w, 1.0, 20)
    r = np.hypot(X - 0.5, Y - 0.5) * 2 * FIRE_HALF + 0.05 * n1  # metres from the fire's middle
    ash = mix3(0.5 + 0.22 * n2 + 0.14 * n3, rgb(46, 44, 43), rgb(112, 108, 104), rgb(176, 172, 166))
    ash = lerp(ash, rgb(18, 17, 17), smoothstep(0.9, 1.6, n3 + 0.6 * n1))  # charcoal
    earth = lerp(np.broadcast_to(rgb(44, 37, 32), (h, w, 3)), rgb(74, 64, 54), np.clip(0.5 + 0.4 * n2, 0, 1))
    snow = lerp(np.broadcast_to(rgb(132, 126, 120), (h, w, 3)), SNOW_PACKED, smoothstep(0.62, 1.0, r + 0.07 * n2))
    snow = lerp(snow, rgb(60, 54, 50), 0.8 * smoothstep(1.5, 2.1, n3 + 0.5 * n2))  # soot and bits of bark
    col = lerp(lerp(ash, earth, smoothstep(0.36, 0.46, r)), snow, smoothstep(0.6, 0.72, r))
    put(cv, rect, col, 1.2 * n3 + 1.0 * n2 - 3.0 * smoothstep(0.7, 0.3, r), np.clip(0.9 - 0.3 * smoothstep(0.6, 0.9, r), 0, 1))
    x0, y0, x1, y1 = rect
    ppm = (x1 - x0) / (2 * FIRE_HALF)
    for _ in range(70):  # chips from the splitting
        a, d = rng.uniform(0, 6.28), rng.uniform(0.66, 0.98) * ppm
        p = np.array([(x0 + x1) / 2 + math.cos(a) * d, (y0 + y1) / 2 + math.sin(a) * d])
        b = rng.uniform(0, 6.28)
        e = np.array([math.cos(b), math.sin(b)]) * rng.uniform(1.0, 3.2)
        line(cv, p - e, p + e, rng.uniform(0.6, 1.1), lerp(rgb(206, 176, 122), rgb(232, 210, 164), rng.random()), hamp=0.6, rough=0.8, hbase=0.5)
    cut(cv, rect, smoothstep(1.0, 0.96, r + 0.06 * n2))


def paint_stone(cv, rng, rect):
    """A fireplace stone: grey granite speckled dark and pale, blackened by the fire (most towards its foot)."""
    h, w = _dims(rect)
    X, Y = _grid(rect)
    big, mid, speck = fbm(rng, h, w, 2.4, 1), fbm(rng, h, w, 1.8, 4), fbm(rng, h, w, 0.5, 20)
    col = mix3(0.5 + 0.12 * big + 0.1 * mid + 0.16 * speck, rgb(84, 82, 82), rgb(132, 128, 124), rgb(180, 174, 166))
    col = lerp(col, rgb(150, 118, 104), 0.25 * smoothstep(0.3, 1.4, fbm(rng, h, w, 2.0, 2)))
    col = lerp(col, rgb(26, 24, 23), 0.75 * smoothstep(0.1, 1.3, mid + 2.0 * (Y - 0.45)))
    put(cv, rect, col, 2.2 * mid + 1.0 * speck + 1.5 * big, 0.85)


# ----------------------------------------------------------------------------------------------
# painting: the signs
# ----------------------------------------------------------------------------------------------
def draw_cyclist(d, x, y, s, col, lw):
    """The white cyclist of a route sign, s high and 1.25 s wide, its top left corner at (x, y)."""
    P = lambda u, v: (x + u * s, y + v * s)
    for cx in (0.24, 1.0):
        r = 0.21 * s
        d.ellipse([x + cx * s - r, y + 0.76 * s - r, x + cx * s + r, y + 0.76 * s + r], outline=col, width=lw)
    R, B, S, Hd, F = (0.24, 0.76), (0.58, 0.76), (0.46, 0.44), (0.86, 0.42), (1.0, 0.76)
    for a, b in ((R, B), (B, S), (S, R), (S, Hd), (B, Hd), (Hd, F), (Hd, (0.83, 0.31)), ((0.83, 0.31), (0.93, 0.29))):
        d.line([P(*a), P(*b)], fill=col, width=lw)
    hip, sh = (0.45, 0.38), (0.68, 0.15)
    d.line([P(*hip), P(*sh)], fill=col, width=int(lw * 2.1))
    d.line([P(*sh), P(0.9, 0.29)], fill=col, width=int(lw * 1.2))
    d.line([P(*hip), P(0.66, 0.5), P(0.58, 0.76)], fill=col, width=int(lw * 1.5), joint="curve")
    hr = 0.085 * s
    d.ellipse([x + 0.79 * s - hr, y + 0.06 * s - hr, x + 0.79 * s + hr, y + 0.06 * s + hr], fill=col)


def _font(px):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(FONT, px)
    except OSError:
        return ImageFont.load_default()


def weather(rng, img, k=0.06):
    a = np.asarray(img, np.float32) / 255
    n = fbm(rng, a.shape[0], a.shape[1], 2.0, 2)
    return a * (1 + k * n[..., None])


def paint_plate(cv, rng, rect, text, km, left):
    """An arrow plate: blue, a white line round it, the cyclist, where to and how far. Its point is at the
    cell's right (or `left`) end: half the plate's height long, as the geometry cuts it."""
    from PIL import Image, ImageDraw
    K = 2
    h, w = _dims(rect)
    W, H = w * K, h * K
    blue = tuple(int(v * 255) for v in SIGN_BLUE)
    img = Image.new("RGB", (W, H), blue)
    d = ImageDraw.Draw(img)
    white, tip, m = (244, 246, 248), TIP * W, 0.09 * H
    poly = [(m, m), (W - tip - m * 0.3, m), (W - m * 1.5, H / 2), (W - tip - m * 0.3, H - m), (m, H - m), (m, m)]
    if left:
        poly = [(W - px, py) for px, py in poly]
    d.line(poly, fill=white, width=int(0.035 * H), joint="curve")
    x = (tip + 0.1 * H) if left else 0.22 * H
    draw_cyclist(d, x, 0.21 * H, 0.58 * H, white, int(0.04 * H))
    x += 0.58 * H * 1.25 + 0.14 * H
    d.text((x, 0.36 * H), text, anchor="lm", font=_font(int(0.3 * H)), fill=white)
    d.text((x, 0.68 * H), km, anchor="lm", font=_font(int(0.24 * H)), fill=white)
    a = weather(rng, img.resize((w, h), Image.LANCZOS))
    X, Y = _grid(rect)
    a = lerp(a, np.array(SNOW_LIT), 0.7 * smoothstep(0.1, 0.0, Y + 0.03 * fbm(rng, h, w, 1.4, 6)))  # rime under the snow on its top edge
    put(cv, rect, a, 0.0, 0.42)


def paint_picto(cv, rng, rect):
    from PIL import Image, ImageDraw
    K = 2
    h, w = _dims(rect)
    W, H = w * K, h * K
    img = Image.new("RGB", (W, H), tuple(int(v * 255) for v in SIGN_BLUE))
    d = ImageDraw.Draw(img)
    white = (244, 246, 248)
    d.rounded_rectangle([0.06 * W, 0.06 * H, 0.94 * W, 0.94 * H], radius=0.08 * W, outline=white, width=int(0.035 * W))
    draw_cyclist(d, 0.17 * W, 0.24 * H, 0.54 * H, white, int(0.045 * H))
    put(cv, rect, weather(rng, img.resize((w, h), Image.LANCZOS)), 0.0, 0.42)


def paint_notice(cv, rng, rect):
    """The notice on the lean-to: a laminated sheet, a green head, lines of small print, a scrap of map."""
    from PIL import Image, ImageDraw
    K = 4
    h, w = _dims(rect)
    W, H = w * K, h * K
    img = Image.new("RGB", (W, H), (236, 234, 226))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 0.16 * H], fill=(52, 104, 62))
    d.rectangle([0.08 * W, 0.05 * H, 0.6 * W, 0.1 * H], fill=(232, 236, 228))
    d.rectangle([0.08 * W, 0.22 * H, 0.92 * W, 0.52 * H], fill=(196, 214, 190))
    d.line([(0.1 * W, 0.46 * H), (0.36 * W, 0.3 * H), (0.6 * W, 0.42 * H), (0.9 * W, 0.26 * H)], fill=(40, 84, 150), width=int(0.02 * W))
    for i in range(9):
        yy = (0.58 + 0.042 * i) * H
        d.rectangle([0.08 * W, yy, (0.5 + 0.42 * rng.random()) * W, yy + 0.014 * H], fill=(96, 96, 96))
    put(cv, rect, weather(rng, img.resize((w, h), Image.LANCZOS), 0.03), 0.0, 0.35)


def build_textures():
    rng = np.random.default_rng(6611)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_snow(cv, rng, (0, 0, SIZE, SIZE))  # what is left over is snow
    paint_log(cv, rng, LOG)
    paint_planks(cv, rng, PLANK)
    paint_snow(cv, rng, SNOW)
    paint_trod(cv, rng, TROD)
    h, w = _dims(TAR)
    n = fbm(rng, h, w, 1.2, 6)
    put(cv, TAR, lerp(np.broadcast_to(rgb(30, 28, 28), (h, w, 3)), rgb(62, 56, 52), np.clip(0.5 + 0.3 * n, 0, 1)), 0.8 * n, 0.9)
    h, w = _dims(BLUE)
    put(cv, BLUE, np.broadcast_to(SIGN_BLUE * 0.9, (h, w, 3)) * (1 + 0.05 * fbm(rng, h, w, 2.0, 2)[..., None]), 0.0, 0.45)
    paint_notice(cv, rng, NOTICE)
    paint_fire(cv, rng, FIRE)
    paint_stack_ends(cv, rng, ENDS, STACK)
    paint_birch_bark(cv, rng, BARK)
    paint_split(cv, rng, SPLIT)
    paint_char(cv, rng, CHAR)
    paint_pad(cv, rng, PAD)
    for (text, km), pair in zip(PLATE_TEXT, PLATES):
        paint_plate(cv, rng, pair[0], text, km, False)
        paint_plate(cv, rng, pair[1], text, km, True)
    for rect in LOG_ENDS:
        paint_log_end(cv, rng, rect)
    paint_stone(cv, rng, STONE)
    paint_endgrain(cv, rng, ENDG)
    paint_stack_side(cv, rng, LEN)
    paint_picto(cv, rng, PICTO)
    paint_timber(cv, rng, POLE, rgb(96, 78, 58), rgb(156, 132, 98), rgb(196, 174, 138), paint=(0.27, SIGN_BLUE, (0.09, 0.125)))
    paint_timber(cv, rng, POST, rgb(70, 60, 46), rgb(120, 106, 82), rgb(160, 148, 124))
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: helpers
# ----------------------------------------------------------------------------------------------
V = lambda *p: np.array(p, float)
TIP = 0.16  # an arrow plate's point, as a share of its length


def face(mb, pts, rect, n=None, sub=(0, 0, 1, 1), turn=False):
    """A flat quad: pts = its bottom left, bottom right, top right, top left corners; `sub` = the part of the
    cell it wears (left, top, right, bottom as shares); `turn`: the cell's U runs up the quad instead."""
    pts = [np.asarray(p, float) for p in pts]
    if n is None:
        n = np.cross(pts[1] - pts[0], pts[3] - pts[0])
    l, t, r, b = sub
    uv = [(l, b), (l, t), (r, t), (r, b)] if turn else [(l, b), (r, b), (r, t), (l, t)]
    mb.quad(pts, [huv(rect, *q) for q in uv], [n] * 4)


def window(rng, rect, lu, lv, ppm):
    """A random part of a cell lu by lv metres at ppm pixels to the metre (all of it where that is too small)."""
    cw, ch = rect[2] - rect[0] - 4, rect[3] - rect[1] - 4
    su, sv = min(1.0, lu * ppm / cw), min(1.0, lv * ppm / ch)
    u0, v0 = rng.uniform(0, 1 - su), rng.uniform(0, 1 - sv)
    return (u0, v0, u0 + su, v0 + sv)


def obox(mb, rng, c, half, rect, ppm=200.0, skip=(), upright=False, sub=None):
    """A box about `c` with half-edges `half` (three vectors), every face wearing a piece of `rect` with the
    cell's U along the face's longer side (`upright`: its V, the cell's top towards +Y). `skip`: faces left out,
    as (which half-edge, +1 or -1)."""
    c, H = np.asarray(c, float), [np.asarray(v, float) for v in half]
    for k in range(3):
        for s in (1, -1):
            if (k, s) in skip:
                continue
            a, b = H[(k + 1) % 3], H[(k + 2) % 3]
            if np.linalg.norm(a) < np.linalg.norm(b):
                a, b = b, a
            if upright and a[1] < 0:
                a = -a
            o = c + H[k] * s
            la, lb = 2 * np.linalg.norm(a), 2 * np.linalg.norm(b)
            if upright:
                w = sub or window(rng, rect, lb, la, ppm)
                face(mb, [o - a - b, o - a + b, o + a + b, o + a - b], rect, unit(H[k]) * s, w)
            else:
                w = sub or window(rng, rect, la, lb, ppm)
                face(mb, [o - a - b, o + a - b, o + a + b, o - a + b], rect, unit(H[k]) * s, w)


def cyl(mb, rng, a, b, r, sides, rect, ppm=200.0, end=None, caps=(True, True), r1=None, upright=False, u0=None):
    """A round timber from a to b: the cell's U along it (`upright`: its V, b at the cell's top), the cell's
    height wrapped half way round it from its top and back (no seam). `end`: the cell of its sawn ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d, L = unit(b - a), float(np.linalg.norm(b - a))
    ref = UP if abs(d[1]) < 0.9 else V(1, 0, 0)
    e1 = unit(ref - d * np.dot(ref, d))
    e2 = np.cross(d, e1)
    r1 = r if r1 is None else r1
    cw = (rect[3] - rect[1] if upright else rect[2] - rect[0]) - 4
    span = min(1.0, L * ppm / cw)
    f0 = rng.uniform(0, 1 - span) if u0 is None else u0
    dirs = [e1 * math.cos(2 * math.pi * k / sides) + e2 * math.sin(2 * math.pi * k / sides) for k in range(sides + 1)]
    fa = [1 - abs(1 - 2 * k / sides) for k in range(sides + 1)]
    for k in range(sides):
        pts = [a + dirs[k] * r, b + dirs[k] * r1, b + dirs[k + 1] * r1, a + dirs[k + 1] * r]
        if upright:
            uv = [huv(rect, fa[k], 1 - f0), huv(rect, fa[k], 1 - f0 - span), huv(rect, fa[k + 1], 1 - f0 - span), huv(rect, fa[k + 1], 1 - f0)]
        else:
            uv = [huv(rect, f0, fa[k]), huv(rect, f0 + span, fa[k]), huv(rect, f0 + span, fa[k + 1]), huv(rect, f0, fa[k + 1])]
        mb.quad(pts, uv, [dirs[k], dirs[k], dirs[k + 1], dirs[k + 1]])
    for on, p, rr, n in ((caps[0], a, r, -d), (caps[1], b, r1, d)):
        if not on:
            continue
        er = end or rect
        t = rng.uniform(0, 6.28)
        ids = [mb.vert(p + dirs[k] * rr) for k in range(sides)]
        uv = [huv(er, 0.5 + 0.44 * math.cos(t + 2 * math.pi * k / sides), 0.5 + 0.44 * math.sin(t + 2 * math.pi * k / sides)) for k in range(sides)]
        for k in range(1, sides - 1):
            mb.tri((ids[0], ids[k], ids[k + 1]), (uv[0], uv[k], uv[k + 1]), [n] * 3)


def dress(mb, rng, t0, ctr, rect=None, lift=0.0, ppm=110.0):
    """Finish the triangles added since t0 as one soft skin: normals from their own faces (turned away from
    `ctr`), shared where points coincide; with `rect`, that cell laid over them from above."""
    key = lambda v: tuple(round(float(x), 4) for x in v)
    ctr, acc = np.asarray(ctr, float), {}
    idx = range(t0, len(mb.tris))
    for i in idx:
        p = [np.array(mb.verts[j]) for j in mb.tris[i]]
        g = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(g, (p[0] + p[1] + p[2]) / 3 - ctr) < 0:
            g = -g
        for q in p:
            acc[key(q)] = acc.get(key(q), 0) + g
    for i in idx:
        mb.nrm[i] = [tuple(unit(unit(acc[key(mb.verts[j])]) + UP * lift)) for j in mb.tris[i]]
    if rect:
        P = np.array([mb.verts[j] for i in idx for j in mb.tris[i]])
        lo, hi = P.min(0), P.max(0)
        M = max((rect[2] - rect[0] - 4) / ppm, hi[0] - lo[0], hi[2] - lo[2])
        ox, oz = rng.uniform(0, 1 - (hi[0] - lo[0]) / M), rng.uniform(0, 1 - (hi[2] - lo[2]) / M)
        for i in idx:
            mb.uvs[i] = [huv(rect, ox + (mb.verts[j][0] - lo[0]) / M, oz + (mb.verts[j][2] - lo[2]) / M) for j in mb.tris[i]]


Z2 = [(0.5, 0.5)] * 4  # texture coordinates to be laid by dress()


def snow_cap(mb, rng, x0, x1, z0, z1, yfn, thick, nx=3, nz=3, over=0.05, lump=0.18, edge=0.1, tfn=None):
    """Snow lying on a rectangle whose top is yfn(x, z): `thick` deep (times tfn(x, z)), swelling a little, its
    edge rounded and standing `over` proud of what it lies on, as a slab that has settled does."""
    t0 = len(mb.tris)

    def lines(a, b, n):
        e = min(edge, (b - a) * 0.3)
        return [a] + [float(v) for v in np.linspace(a + e, b - e, n)] + [b]
    xs, zs = lines(x0, x1, nx), lines(z0, z1, nz)
    nxs, nzs = len(xs), len(zs)
    P, B = {}, {}
    for i, x in enumerate(xs):
        for j, z in enumerate(zs):
            t = thick * (tfn(x, z) if tfn else 1.0)
            ex, ez = (-1 if i == 0 else 1 if i == nxs - 1 else 0), (-1 if j == 0 else 1 if j == nzs - 1 else 0)
            if ex or ez:
                P[i, j] = V(x + ex * over, yfn(x, z) + t * 0.5, z + ez * over)
                B[i, j] = V(x, yfn(x, z), z)
            else:
                ring1 = i in (1, nxs - 2) or j in (1, nzs - 2)
                P[i, j] = V(x, yfn(x, z) + t * (0.93 if ring1 else 1.0 + lump * rng.uniform(-1, 1)), z)
    for i in range(nxs - 1):
        for j in range(nzs - 1):
            mb.quad([P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]], Z2, [UP] * 4)
    rim = [(i, 0) for i in range(nxs)] + [(nxs - 1, j) for j in range(1, nzs)] + [(i, nzs - 1) for i in range(nxs - 2, -1, -1)] + [(0, j) for j in range(nzs - 2, 0, -1)]
    for a, b in zip(rim, rim[1:] + rim[:1]):
        mb.quad([P[a], P[b], B[b], B[a]], Z2, [UP] * 4)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    dress(mb, rng, t0, V(cx, yfn(cx, cz) - 0.3 - thick, cz), SNOW)


def snow_blob(mb, rng, c, rx, rz, h, n=5, foot=1.0):
    """A cushion of snow on a small top: a ring at its foot, a wider one half way up, its crown."""
    t0 = len(mb.tris)
    c = np.asarray(c, float)
    a0 = rng.uniform(0, 6.28)
    ring = lambda k, s, y: c + V(math.cos(a0 + 6.2832 * k / n) * rx * s, y, math.sin(a0 + 6.2832 * k / n) * rz * s)
    top = c + UP * h
    for k in range(n):
        mb.quad([ring(k, foot, 0), ring(k + 1, foot, 0), ring(k + 1, 1.22, h * 0.5), ring(k, 1.22, h * 0.5)], Z2, [UP] * 4)
        mb.tri([mb.vert(q) for q in (ring(k, 1.22, h * 0.5), ring(k + 1, 1.22, h * 0.5), top)], Z2[:3], [UP] * 3)
    dress(mb, rng, t0, c - UP * 0.2, SNOW)


def snow_heap(mb, rng, c, r, h, n=7, r_in=0.0, squash=1.0):
    """Snow heaped round a foot on the ground: its edge on y = 0, rising to h at r_in from the middle."""
    t0 = len(mb.tris)
    c = np.asarray(c, float)
    a0 = rng.uniform(0, 6.28)
    wob = [rng.uniform(0.8, 1.2) for _ in range(n)]
    pt = lambda k, s, y: V(c[0] + math.cos(a0 + 6.2832 * k / n) * r * s * (wob[k % n] if s > 0.9 else 1), y, c[2] + math.sin(a0 + 6.2832 * k / n) * r * s * squash * (wob[k % n] if s > 0.9 else 1))
    top = V(c[0], h, c[2])
    for k in range(n):
        mb.quad([pt(k, 1, 0), pt(k + 1, 1, 0), pt(k + 1, 0.5, h * 0.62), pt(k, 0.5, h * 0.62)], Z2, [UP] * 4)
        if r_in > 0:
            s = r_in / r
            mb.quad([pt(k, 0.5, h * 0.62), pt(k + 1, 0.5, h * 0.62), pt(k + 1, s, h), pt(k, s, h)], Z2, [UP] * 4)
        else:
            mb.tri([mb.vert(q) for q in (pt(k, 0.5, h * 0.62), pt(k + 1, 0.5, h * 0.62), top)], Z2[:3], [UP] * 3)
    dress(mb, rng, t0, V(c[0], -1.0, c[2]), SNOW)


def drift(mb, rng, nodes, ctr):
    """Snow drifted against a wall: `nodes` = [((x, z) at the wall, (x, z) the way out from it, how high up the
    wall, how far out)] along it; a hollow slope from the wall down to the ground."""
    t0 = len(mb.tris)
    prof = [(0.0, 1.0), (0.3, 0.6), (0.65, 0.2), (1.0, 0.0)]
    rows = []
    for (p, o, h, w) in nodes:
        o, h = unit(V(o[0], 0, o[1])), max(h, 0.05)  # (its ends too stand clear of the ground they would flicker in)
        row = []
        for k, (fw, fh) in enumerate(prof):
            j = 1 + 0.12 * rng.uniform(-1, 1) if 0 < k else 1.0
            q = V(p[0], 0, p[1]) + o * w * fw * j
            q[1] = h * fh * (1 + 0.1 * rng.uniform(-1, 1) if 0 < k < 3 else 1.0)
            row.append(q)
        rows.append(row)
    for ra, rb in zip(rows, rows[1:]):
        for k in range(len(prof) - 1):
            mb.quad([ra[k], rb[k], rb[k + 1], ra[k + 1]], Z2, [UP] * 4)
    dress(mb, rng, t0, ctr, SNOW)


def rock(mb, rng, c, rx, rz, h, n=6):
    """A fireplace stone: a lumpy boulder, its foot on y = 0."""
    t0 = len(mb.tris)
    c = np.asarray(c, float)
    a0 = rng.uniform(0, 6.28)
    wob = [[rng.uniform(0.82, 1.15) for _ in range(n)] for _ in range(2)]
    pt = lambda k, j: V(c[0] + math.cos(a0 + 6.2832 * k / n) * rx * (1.0, 0.86)[j] * wob[j][k % n], (0.0, h * 0.8 * wob[j][k % n])[j],
                        c[2] + math.sin(a0 + 6.2832 * k / n) * rz * (1.0, 0.86)[j] * wob[j][k % n])
    top = V(c[0] + rng.normal(0, 0.1) * rx, h, c[2] + rng.normal(0, 0.1) * rz)
    f = lambda k: 1 - abs(1 - 2 * (k % n) / n) if k < n else 0.0
    uv = lambda k, y: huv(STONE, f(k), 1 - y / h, inset=3.0)
    for k in range(n):
        a, b, cc, d = pt(k, 0), pt(k + 1, 0), pt(k + 1, 1), pt(k, 1)
        k1 = k + 1 if k + 1 < n else (n if n % 2 == 0 else 0)
        mb.quad([a, b, cc, d], [uv(k, a[1]), uv(k1, b[1]), uv(k1, cc[1]), uv(k, d[1])], [UP] * 4)
        mb.tri([mb.vert(q) for q in (d, cc, top)], [uv(k, d[1]), uv(k1, cc[1]), huv(STONE, 0.5 * (f(k) + f(k1)), 0.0, inset=3.0)], [UP] * 3)
    dress(mb, rng, t0, V(c[0], h * 0.2, c[2]))


def splitlog(mb, rng, c, d, L, r, roll=0.0):
    """A split length of birch about `c`, lying along `d`: bark on one face, split wood on the other two."""
    c, d = np.asarray(c, float), unit(d)
    ref = UP if abs(d[1]) < 0.9 else V(1, 0, 0)
    e1 = unit(ref - d * np.dot(ref, d))
    e2 = np.cross(d, e1)
    e1, e2 = e1 * math.cos(roll) + e2 * math.sin(roll), e2 * math.cos(roll) - e1 * math.sin(roll)
    sec = [e1 * 0.45 * r - e2 * 0.75 * r, e1 * 0.45 * r + e2 * 0.75 * r, -e1 * 0.75 * r]  # the bark's two edges, the pith
    a, b = c - d * L / 2, c + d * L / 2
    for k, rect in ((0, BARK), (1, SPLIT), (2, SPLIT)):
        p, q = sec[k], sec[(k + 1) % 3]
        n = unit(np.cross(d, q - p))
        if np.dot(n, p + q) < 0:
            n = -n
        face(mb, [a + p, b + p, b + q, a + q], rect, n, window(rng, rect, L, 2 * r, 520.0))
    uv = [huv(ENDG, 0.05, 0.06), huv(ENDG, 0.95, 0.06), huv(ENDG, 0.5, 0.95)]
    for p, n in ((a, -d), (b, d)):
        mb.tri([mb.vert(p + s) for s in sec], uv, [n] * 3)


def tread(mb, rect, x0, x1, z0, z1, y, nx=1, nz=1):
    """A cut-out cell lying on the snow, x across its U and z down its V."""
    for i in range(nx):
        for j in range(nz):
            fa, fb, ga, gb = i / nx, (i + 1) / nx, j / nz, (j + 1) / nz
            xa, xb, za, zb = x0 + (x1 - x0) * fa, x0 + (x1 - x0) * fb, z0 + (z1 - z0) * ga, z0 + (z1 - z0) * gb
            mb.quad([V(xa, y, zb), V(xb, y, zb), V(xb, y, za), V(xa, y, za)], [huv(rect, fa, gb), huv(rect, fb, gb), huv(rect, fb, ga), huv(rect, fa, ga)], [UP] * 4)


# ----------------------------------------------------------------------------------------------
# geometry: the lean-to
# ----------------------------------------------------------------------------------------------
LOG_R, COURSE = 0.1, 0.18  # a wall log's radius; one course above the next (they are scribed into each other)
WALL_X, WALL_Z, NOTCH = 1.4, 1.85, 0.28  # the walls' centre lines; how far a log runs on past the corner
EAVE_X, BACK_X, ROOF_Z, PITCH = 2.0, -1.9, 2.3, 0.31


def roof_y(x):
    """The underside of the lean-to's roof boards: 2.4 m at the front eave, falling to the back."""
    return 2.4 - (EAVE_X - x) * PITCH


def bench(mb, rng, x, z, L=1.6):
    """A plank bench lying along X."""
    obox(mb, rng, (x, 0.445, z), [(L / 2, 0, 0), (0, 0.025, 0), (0, 0, 0.17)], PLANK)
    for sx in (-1, 1):
        for sz in (-1, 1):
            obox(mb, rng, (x + sx * (L / 2 - 0.2), 0.21, z + sz * 0.12), [(0.035, 0, 0), (0, 0.21, 0), (0, 0, 0.035)], PLANK, skip=((1, 1), (1, -1)), upright=True, ppm=160.0)
    for sz in (-1, 1):
        obox(mb, rng, (x, 0.37, z + sz * 0.14), [(L / 2 - 0.14, 0, 0), (0, 0.05, 0), (0, 0, 0.014)], PLANK, skip=((1, 1), (0, 1), (0, -1)))


def woodshed(mb, rng, x0, x1, z0, z1):
    """A small open-fronted woodshed (its front at x1): four posts, boarded on three sides, a roof falling to the
    back, split birch stacked inside to shoulder height, its ends showing."""
    hf, hb = 1.62, 1.36
    ry = lambda x, z=0: hb + (hf - hb) * (x - x0) / (x1 - x0)
    for x in (x0, x1):
        for z in (z0, z1):
            obox(mb, rng, (x, ry(x) / 2, z), [(0.04, 0, 0), (0, ry(x) / 2, 0), (0, 0, 0.04)], PLANK, skip=((1, 1), (1, -1)), upright=True, ppm=110.0)
    face(mb, [V(x0, 0, z0), V(x0, 0, z1), V(x0, hb, z1), V(x0, hb, z0)], PLANK, V(-1, 0, 0), (0.0, 0.0, 0.62, 1.0), turn=True)  # boards upright
    for z, s in ((z0, -1), (z1, 1)):
        face(mb, [V(x0, 0, z), V(x1, 0, z), V(x1, hf, z), V(x0, hb, z)], PLANK, V(0, 0, s), (0.3, 0.0, 0.95, 0.84), turn=True)
    ov = 0.14
    c = V((x0 + x1) / 2, ry((x0 + x1) / 2) + 0.03, (z0 + z1) / 2)
    sl = V((x1 - x0) / 2 + ov, (hf - hb) / 2 * (1 + 2 * ov / (x1 - x0)), 0)
    obox(mb, rng, c, [sl, unit(np.cross(V(0, 0, 1), sl)) * 0.025, (0, 0, (z1 - z0) / 2 + ov)], TAR, skip=((1, 1),), ppm=60.0)
    top = lambda x, z: ry(x) + 0.06 + (x - c[0]) * 0.0
    snow_cap(mb, rng, x0 - ov, x1 + ov, z0 - ov, z1 + ov, top, 0.26, 2, 3, over=0.05, edge=0.09, tfn=lambda x, z: 1.0 + 0.25 * (z - c[2]) / (z1 - z0))
    sh, xf = 1.12, x1 - 0.1  # the stack
    face(mb, [V(xf, 0, z1 - 0.04), V(xf, 0, z0 + 0.04), V(xf, sh, z0 + 0.04), V(xf, sh, z1 - 0.04)], ENDS, V(1, 0, 0), (0.04, 0.0, 0.9, 1.0))
    face(mb, [V(xf, sh, z0 + 0.04), V(xf, sh, z1 - 0.04), V(x0, sh, z1 - 0.04), V(x0, sh, z0 + 0.04)], LEN, UP)
    for i in range(3):  # a few lengths on top, as they were thrown in
        splitlog(mb, rng, V(xf - 0.22 - 0.1 * rng.random(), sh + 0.045, z0 + 0.3 + 0.36 * i + 0.1 * rng.random()), V(1, 0, rng.normal(0, 0.25)), 0.36, 0.07, rng.uniform(-0.6, 0.6))


def build_laavu(seed):
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    log = lambda a, b, sides=8, caps=(True, True): cyl(mb, rng, a, b, LOG_R, sides, LOG, 200.0, end=LOG_ENDS[int(rng.integers(2))], caps=caps)
    jit = lambda: NOTCH + rng.uniform(-0.04, 0.04)
    # the back wall, and the sill and the head of the open front: logs along Z, on the even courses
    for i in range(7):
        log(V(-WALL_X, LOG_R + COURSE * i, -WALL_Z - jit()), V(-WALL_X, LOG_R + COURSE * i, WALL_Z + jit()), 6 if i < 6 else 8)
    for i in (0, 1, 11):
        log(V(WALL_X, LOG_R + COURSE * i, -WALL_Z - jit()), V(WALL_X, LOG_R + COURSE * i, WALL_Z + jit()))
    # the side walls, on the odd courses: whole logs up to the back wall's height, then each shorter than the
    # last, its back end under the roof
    for sz in (-1, 1):
        for j in range(11):
            y = LOG_R + COURSE * (j + 0.5)
            xs = EAVE_X - (2.4 - (y + LOG_R + 0.02)) / PITCH
            a = -WALL_X - jit() if xs < -WALL_X - NOTCH else xs
            log(V(a, y, sz * WALL_Z), V(WALL_X + jit(), y, sz * WALL_Z), 8, caps=(xs < -WALL_X - NOTCH or j < 9, True))
    # the floor: boards on bearers, level with the sill
    fy = 2 * LOG_R + COURSE - 0.01
    for k in range(2):
        za, zb = -WALL_Z + 0.08 + k * (WALL_Z - 0.08), -WALL_Z + 0.08 + (k + 1) * (WALL_Z - 0.08)
        face(mb, [V(-WALL_X + 0.08, fy, zb), V(WALL_X - 0.06, fy, zb), V(WALL_X - 0.06, fy, za), V(-WALL_X + 0.08, fy, za)], PLANK, UP, (0, 0, 1, 1) if k else (0, 1, 1, 0))
    # the roof: boards on rafters, a dark board round its edge, the winter's snow on it
    nstrip = 3
    for k in range(nstrip):
        xa, xb = BACK_X + (EAVE_X - BACK_X) * k / nstrip, BACK_X + (EAVE_X - BACK_X) * (k + 1) / nstrip
        face(mb, [V(xa, roof_y(xa), -ROOF_Z), V(xa, roof_y(xa), ROOF_Z), V(xb, roof_y(xb), ROOF_Z), V(xb, roof_y(xb), -ROOF_Z)], PLANK, V(PITCH, -1, 0),
             (0, 0, 1, 1) if k % 2 else (0, 1, 1, 0))
    sl = V(EAVE_X - BACK_X, roof_y(EAVE_X) - roof_y(BACK_X), 0) / 2
    up = unit(np.cross(V(0, 0, 1), sl))
    for z in (-ROOF_Z + 0.06, -0.75, 0.75, ROOF_Z - 0.06):
        c = V((EAVE_X + BACK_X) / 2, roof_y((EAVE_X + BACK_X) / 2), z) - up * 0.065
        obox(mb, rng, c, [sl * 0.995, up * 0.065, (0, 0, 0.035)], PLANK, skip=((1, 1), (0, -1)), ppm=110.0)
    ft, fb = 0.06, -0.1  # the edge board, above and below the boards' underside
    for x in (BACK_X, EAVE_X):
        s = 1 if x > 0 else -1
        face(mb, [V(x, roof_y(x) + fb, -ROOF_Z * s), V(x, roof_y(x) + fb, ROOF_Z * s), V(x, roof_y(x) + ft, ROOF_Z * s), V(x, roof_y(x) + ft, -ROOF_Z * s)], TAR, V(s, 0, 0))
    for z in (-ROOF_Z, ROOF_Z):
        s = 1 if z > 0 else -1
        face(mb, [V(BACK_X, roof_y(BACK_X) + fb, z), V(EAVE_X, roof_y(EAVE_X) + fb, z), V(EAVE_X, roof_y(EAVE_X) + ft, z), V(BACK_X, roof_y(BACK_X) + ft, z)], TAR, V(0, 0, s))
    snow_cap(mb, rng, BACK_X - 0.02, EAVE_X + 0.02, -ROOF_Z - 0.02, ROOF_Z + 0.02, lambda x, z: roof_y(x) + ft, 0.36, 5, 5, over=0.07, lump=0.1, edge=0.13,
             tfn=lambda x, z: 1.0 - 0.14 * z / ROOF_Z + 0.1 * (EAVE_X - x) / (EAVE_X - BACK_X))  # deeper in the lee, and down the slope
    # the notice, on the front ends of a side wall's logs
    face(mb, [V(WALL_X + NOTCH + 0.05, 1.12, WALL_Z + 0.13), V(WALL_X + NOTCH + 0.05, 1.12, WALL_Z - 0.13), V(WALL_X + NOTCH + 0.05, 1.52, WALL_Z - 0.13), V(WALL_X + NOTCH + 0.05, 1.52, WALL_Z + 0.13)],
         NOTICE, V(1, 0, 0))
    # the winter's drift: deep against the windward (-Z) wall, round the back, petering out along the lee wall
    w, b = WALL_Z + LOG_R + 0.01, -WALL_X - LOG_R - 0.01
    drift(mb, rng, [((1.72, -w), (0.3, -1), 0.0, 0.4), ((1.25, -w), (0, -1), 0.6, 1.3), ((0.2, -w), (0, -1), 0.9, 1.8), ((-0.9, -w), (0, -1), 0.84, 1.7),
                    ((b, -w), (-1, -1), 0.74, 1.6), ((b, -0.9), (-1, 0), 0.6, 1.3), ((b, 0.3), (-1, 0), 0.52, 1.15), ((b, 1.3), (-1, 0), 0.42, 1.0),
                    ((b, w), (-1, 1), 0.36, 0.9), ((-0.5, w), (0, 1), 0.3, 0.8), ((0.3, w), (0, 1), 0.2, 0.6), ((0.9, w), (0.3, 1), 0.0, 0.3)], V(0, -1.0, 0))
    for sz in (-1, 1):  # snow on the sill's ends, outside the walls
        snow_blob(mb, rng, V(WALL_X, 2 * LOG_R + COURSE - 0.03, sz * (WALL_Z + 0.2)), 0.1, 0.1, 0.09, 5)
    # the trodden snow, and the fire on it: stones round ash, charred logs, split birch ready
    tread(mb, PAD, PAD_X[0], PAD_X[1], PAD_Z[0], PAD_Z[1], 0.03, 3, 4)
    fx, fz = FIRE_AT
    tread(mb, FIRE, fx - FIRE_HALF, fx + FIRE_HALF, fz - FIRE_HALF, fz + FIRE_HALF, 0.055)
    n = 9
    for k in range(n):
        a = 6.2832 * (k + 0.2 * rng.uniform(-1, 1)) / n
        rock(mb, rng, V(fx + 0.53 * math.cos(a), 0, fz + 0.53 * math.sin(a)), rng.uniform(0.13, 0.19), rng.uniform(0.11, 0.16), 0.055 + rng.uniform(0.12, 0.19))
    for a, tilt, L in ((0.5, 0.1, 0.62), (2.3, 0.26, 0.56), (4.1, 0.05, 0.5)):
        d = V(math.cos(a), tilt, math.sin(a))
        c = V(fx, 0.13 + 0.5 * tilt * L, fz) + V(math.cos(a + 1.4), 0, math.sin(a + 1.4)) * 0.09
        cyl(mb, rng, c - d * L * 0.5, c + d * L * 0.5, 0.05, 5, CHAR, 400.0, r1=0.04)
    for sz in (-1, 1):
        bench(mb, rng, fx, fz + sz * 1.3)
    snow_cap(mb, rng, fx - 0.8, fx + 0.16, fz - 1.3 - 0.17, fz - 1.3 + 0.17, lambda x, z: 0.47, 0.1, 2, 1, over=0.02, edge=0.05, lump=0.12)  # the windward bench: half swept
    snow_cap(mb, rng, fx + 0.42, fx + 0.8, fz + 1.3 - 0.17, fz + 1.3 + 0.17, lambda x, z: 0.47, 0.09, 1, 1, over=0.02, edge=0.05)
    for p, d, roll in ((V(fx - 0.2, 0.1, fz + 0.86), V(1, 0, 0.2), 0.0), (V(fx - 0.14, 0.1, fz + 0.72), V(1, 0, -0.1), 0.5), (V(fx - 0.2, 0.2, fz + 0.8), V(1, 0.02, 0.5), 0.2)):
        splitlog(mb, rng, p, d, 0.36, 0.075, roll)
    # the woodshed, in the lee
    woodshed(mb, rng, 0.25, 1.15, 2.5, 3.75)
    return mb


# ----------------------------------------------------------------------------------------------
# geometry: the marker pole, the signpost, the woodpile
# ----------------------------------------------------------------------------------------------
POLE_H, POLE_W = 1.6, 0.045


def build_trailpole(seed, far=False):
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    if far:  # two crossed cards
        w = POLE_W * 0.9
        for d in (V(1, 0, 1), V(1, 0, -1)):
            d = unit(d) * w
            face(mb, [-d, d, d + UP * (POLE_H + 0.04), -d + UP * (POLE_H + 0.04)], POLE, np.cross(d, UP), (0.0, 0.0, 1.0, 0.985))
        return mb
    lean = V(0.012, 0, -0.008)
    obox(mb, rng, V(0, POLE_H / 2, 0) + lean * 0.5, [(POLE_W / 2, 0, 0), lean + UP * POLE_H / 2, (0, 0, POLE_W / 2)], POLE, skip=((1, -1), (1, 1)), upright=True, sub=(0, 0, 1, 1))
    snow_blob(mb, rng, V(0, POLE_H, 0) + lean, POLE_W * 0.5, POLE_W * 0.5, 0.05, 4)
    y0, s = POLE_H - 0.42, 0.13  # the cyclist's plate, on the faces the trail's riders come at
    for sx in (-1, 1):
        x = lean[0] * 0.8 + sx * (POLE_W / 2 + 0.006)
        face(mb, [V(x, y0, sx * s / 2), V(x, y0, -sx * s / 2), V(x, y0 + s, -sx * s / 2), V(x, y0 + s, sx * s / 2)], PICTO, V(sx, 0, 0))
    snow_heap(mb, rng, V(0.02, 0, 0.03), 0.3, 0.09, 6, r_in=0.03)
    return mb


def arrow_plate(mb, rng, y, dirz, pair, L=0.64, H=0.2, T=0.024, tail=0.1, xf=0.052):
    """A plate on the post's +X side pointing along +Z or -Z (`dirz`), read from both faces; snow along its top."""
    sh = L * (1 - TIP)
    out = lambda s, t, x: V(x, y + t * H, dirz * (s - tail))
    shape = [(0, 0), (sh, 0), (L, 0.5), (sh, 1), (0, 1)]
    for sx, x in ((1, xf + T), (-1, xf)):
        rect = pair[0] if sx * dirz < 0 else pair[1]
        fl = (lambda s: s / L) if sx * dirz < 0 else (lambda s: 1 - s / L)
        ids = [mb.vert(out(s, t, x)) for s, t in shape]
        uv = [huv(rect, fl(s), 1 - t) for s, t in shape]
        for k in range(1, 4):
            mb.tri((ids[0], ids[k], ids[k + 1]), (uv[0], uv[k], uv[k + 1]), [V(sx, 0, 0)] * 3)
    for (s0, t0), (s1, t1) in zip(shape, shape[1:] + shape[:1]):  # its edge
        if t0 == 1 and t1 == 1:
            continue  # under the snow
        n = V(0, -(s1 - s0), dirz * (t1 - t0) * H)
        face(mb, [out(s0, t0, xf), out(s1, t1, xf), out(s1, t1, xf + T), out(s0, t0, xf + T)], BLUE, V(0, n[1], -n[2]) if n[1] or n[2] else UP, (0.2, 0.2, 0.8, 0.8))
    t0 = len(mb.tris)
    ss = [-0.012, 0.03, sh * 0.35, sh * 0.7, sh - 0.02, sh + 0.035]
    hs = [0.0, 0.034, 0.05 * rng.uniform(0.8, 1.2), 0.046 * rng.uniform(0.8, 1.2), 0.03, 0.0]
    row = lambda s, h: [out(s, 1, xf - 0.008) + UP * (0.0 if h else -0.004), out(s, 1, xf + T / 2) + UP * (h - (0.3 * (s - sh) if s > sh else 0.0)),
                        out(s, 1, xf + T + 0.008) + UP * (0.0 if h else -0.004)]
    rows = [row(s, h) for s, h in zip(ss, hs)]
    rows[-1] = [p - UP * 0.5 * (ss[-1] - sh) for p in rows[-1]]
    for ra, rb in zip(rows, rows[1:]):
        for k in range(2):
            mb.quad([ra[k], rb[k], rb[k + 1], ra[k + 1]], Z2, [UP] * 4)
    dress(mb, rng, t0, out(sh / 2, 0.6, xf + T / 2), SNOW)


def build_trailsign(seed):
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    Hp = 2.35
    cyl(mb, rng, V(0, 0, 0), V(0.02, Hp, -0.01), 0.052, 8, POST, 190.0, end=LOG_ENDS[0], caps=(False, True), r1=0.046, upright=True, u0=0.0)
    snow_blob(mb, rng, V(0.02, Hp, -0.01), 0.046, 0.046, 0.075, 6)
    for k, (y, dz) in enumerate(((2.02, 1), (1.78, -1), (1.54, 1))):
        arrow_plate(mb, rng, y, dz, PLATES[k])
    snow_heap(mb, rng, V(-0.06, 0, 0.04), 0.42, 0.16, 7, r_in=0.06)
    return mb


PILE_L, PILE_D, PILE_H = 1.5, 0.38, 0.92  # the stack: along Z, the logs' length along X, its height


def build_woodpile(seed, far=False):
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    hz, hx = PILE_L / 2 - 0.03, PILE_D / 2
    top = PILE_H + 0.07
    if far:
        for sx in (-1, 1):
            face(mb, [V(sx * hx, 0, sx * hz), V(sx * hx, 0, -sx * hz), V(sx * hx, PILE_H, -sx * hz), V(sx * hx, PILE_H, sx * hz)], ENDS, V(sx, 0, 0))
        for sz in (-1, 1):
            face(mb, [V(-hx, 0, sz * hz), V(hx, 0, sz * hz), V(hx, PILE_H, sz * hz), V(-hx, PILE_H, sz * hz)], LEN, V(0, 0, sz), (0.0, 0.0, 1.0, 1.0), turn=True)
        t0 = len(mb.tris)
        a, b = [V(sx * (hx + 0.06), PILE_H, sz * (hz + 0.06)) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))], \
               [V(sx * hx * 0.5, top + 0.2, sz * (hz - 0.14)) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for k in range(4):
            mb.quad([a[k], a[(k + 1) % 4], b[(k + 1) % 4], b[k]], Z2, [UP] * 4)
        mb.quad(b, Z2, [UP] * 4)
        dress(mb, rng, t0, V(0, 0.5, 0), SNOW)
        return mb
    for sx in (-1, 1):  # the logs' ends
        face(mb, [V(sx * hx, 0, sx * hz), V(sx * hx, 0, -sx * hz), V(sx * hx, PILE_H, -sx * hz), V(sx * hx, PILE_H, sx * hz)], ENDS, V(sx, 0, 0))
    for sz in (-1, 1):  # the end logs' sides
        face(mb, [V(-hx, 0, sz * hz), V(hx, 0, sz * hz), V(hx, PILE_H, sz * hz), V(-hx, PILE_H, sz * hz)], LEN, V(0, 0, sz), (0.0, 0.0, 1.0, 1.0), turn=True)
    for sz in (-1, 1):  # the stakes that hold its ends
        for sx in (-1, 1):
            f = V(sx * hx * 0.62, 0, sz * (hz + 0.035))
            cyl(mb, rng, f, f + V(rng.normal(0, 0.015), 1.12 + 0.1 * rng.random(), sz * 0.05), 0.03, 5, POST, 190.0, end=LOG_ENDS[1], caps=(False, True), r1=0.024, upright=True)
    z = -hz + 0.09
    while z < hz - 0.06:  # the top row, real: it is what shows under the snow
        r = rng.uniform(0.07, 0.095)
        splitlog(mb, rng, V(rng.normal(0, 0.025), PILE_H + r * 0.38, z), V(1, rng.normal(0, 0.03), rng.normal(0, 0.06)), PILE_D + rng.uniform(-0.03, 0.05), r, rng.normal(math.pi if rng.random() < 0.7 else 0.0, 0.35))
        z += r * 1.7 + 0.01
    for _ in range(5):  # and a few that stand proud of the stack's faces
        sx = rng.choice([-1, 1])
        splitlog(mb, rng, V(sx * 0.03, rng.uniform(0.2, 0.8), rng.uniform(-hz + 0.1, hz - 0.1)), V(1, 0, 0), PILE_D + 0.07, 0.07, rng.uniform(0, 6.28))
    snow_cap(mb, rng, -hx - 0.03, hx + 0.03, -hz - 0.06, hz + 0.06, lambda x, zz: top, 0.3, 2, 4, over=0.06, edge=0.1, lump=0.16, tfn=lambda x, zz: 1.0 - 0.2 * zz / hz)
    drift(mb, rng, [((-hx, hz), (-0.4, 1), 0.0, 0.25), ((-hx, hz - 0.25), (-1, 0.3), 0.36, 0.7), ((-hx, 0.0), (-1, 0), 0.52, 0.9), ((-hx, -hz + 0.1), (-1, -0.3), 0.44, 0.8),
                    ((-hx + 0.05, -hz - 0.02), (-0.6, -1), 0.3, 0.6), ((hx * 0.5, -hz - 0.02), (0.2, -1), 0.0, 0.3)], V(0, -0.6, 0))
    tread(mb, TROD, hx - 0.05, hx + 1.35, -0.8, 0.8, 0.025)
    return mb


# ----------------------------------------------------------------------------------------------
PLANTS = {
    # name: (atlas, builder, triangle limit)
    "laavu_0": (ATLAS, lambda: build_laavu(7101), 3000),
    "trailpole_0": (ATLAS, lambda: build_trailpole(7201), 48),
    "trailsign_0": (ATLAS, lambda: build_trailsign(7301), 170),
    "woodpile_0": (ATLAS, lambda: build_woodpile(7401), 320),
    # (No far twins in the game: the poles and woodpiles only ever stand by the trail or a cabin, and a twin without
    # the snow heap / drift round its foot is too narrow for models_test. build_* still take far=True.)
}
# model: (the most vertices, its extent along X, up and along Z in metres: least and greatest of each)
LIMITS = {"laavu_0": (5200, (7.0, 9.5), (2.6, 3.2), (6.0, 8.5)), "trailpole_0": (110, (0.3, 0.8), (1.55, 1.75), (0.3, 0.8)),
          "trailsign_0": (330, (0.5, 1.0), (2.3, 2.5), (1.0, 1.4)), "woodpile_0": (620, (1.4, 2.8), (1.1, 1.5), (1.5, 2.6))}


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = [ATLAS], PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved

    def read(name):
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        return bu.accessor(j, b, pr["attributes"]["POSITION"]), j["accessors"][pr["indices"]]["count"] // 3

    for name in PLANTS:
        pos, tris = read(name)
        size = pos.max(0) - pos.min(0)
        far = name.endswith("_far")
        near = name[:-4] if far else name
        bad = []
        if abs(pos[:, 1].min()) > 1e-4:
            bad.append("its foot at %.4f m" % pos[:, 1].min())
        if far:  # a third of the near model at most, and about its size (tests/models_test.cpp)
            npos, nt = read(near)
            nsize = npos.max(0) - npos.min(0)
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
            if abs(size[1] - nsize[1]) > 0.2 * nsize[1]:
                bad.append("%.2f m high, the near model %.2f" % (size[1], nsize[1]))
        else:
            nv, *lim = LIMITS[name]
            if len(pos) > nv:
                bad.append("%d vertices, over %d" % (len(pos), nv))
            for axis, s, (lo, hi) in zip("XYZ", size, lim):
                if not lo <= s <= hi:
                    bad.append("%.2f m along %s, not %.1f to %.1f" % (s, axis, lo, hi))
        print("%-16s %4d triangles %4d vertices  size %s  min %s  max %s%s" % (name, tris, len(pos), [round(float(v), 2) for v in size], pos.min(0).round(2).tolist(),
                                                                              pos.max(0).round(2).tolist(), "".join("   FAIL: " + s for s in bad)))
        ok = ok and not bad
    # what they are for: the snow is white, the plates blue with white on them, the logs brown, the ash dark
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    px = lambda r: alb[r[1] + 3:r[3] - 3, r[0] + 3:r[2] - 3].reshape(-1, 3)

    def want(cond, what):
        if not cond:
            print("   FAIL:", what)
        return cond
    sn, pl, lg = px(SNOW).mean(0), px(PLATES[0][0]), px(LOG).mean(0)
    fr = alb[(FIRE[1] + FIRE[3]) // 2 - 20:(FIRE[1] + FIRE[3]) // 2 + 20, (FIRE[0] + FIRE[2]) // 2 - 20:(FIRE[0] + FIRE[2]) // 2 + 20].reshape(-1, 3).mean(0)
    print("snow mean sRGB %s, a plate's %s (white on it %.0f%%), the logs' %s, the ash's %s" % (
        sn.round().astype(int), pl.mean(0).round().astype(int), 100 * (pl.min(1) > 200).mean(), lg.round().astype(int), fr.round().astype(int)))
    ok &= want(sn.min() > 215 and sn[2] >= sn[0], "the snow is not white")
    ok &= want(np.median(pl, 0)[2] > 2.5 * np.median(pl, 0)[0] and 0.05 < (pl.min(1) > 200).mean() < 0.4, "the plates are not blue with white on them")
    ok &= want(lg[0] > lg[1] > lg[2] and lg.mean() < 130, "the logs are not brown")
    ok &= want(fr.mean() < 110, "the ash is not dark")
    return bool(ok)


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
bm.GROUND[ATLAS] = (0.84, 0.87, 0.92, 1)  # snow
SAMPLES = 48
VIEWS = {"laavu_0": (-38, 13, 0.62, (960, 720)), "trailpole_0": (-30, 6, 1.0, (480, 900)), "trailsign_0": (-22, 4, 1.0, (600, 900)),
         "woodpile_0": (-40, 14, 0.8, (960, 720))}  # azimuth, elevation, fill, the picture's size


def winter(sc):
    """The stage under a late-winter sun: snow on the ground, the lamp low, the exposure held down for it."""
    import bpy
    bm.ground(sc, ATLAS)
    sun = bpy.data.objects["sun"]
    sun.rotation_euler = (math.radians(64), 0, math.radians(-28))
    sun.data.energy = 3.2
    sun.data.color = (1.0, 0.95, 0.86)
    sc.view_settings.exposure = -0.75
    for m in bpy.data.materials:  # these are solid things: no light through them
        if m.name.startswith("plant:") and m.node_tree:
            for nd in m.node_tree.nodes:
                if nd.type == "MIX_SHADER" and not nd.inputs[0].is_linked:
                    nd.inputs[0].default_value = 0.0
    return sc


def render_one(name, view=None, suffix=""):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    az, el, fill, res = view or VIEWS[name]
    sc = winter(bu.stage(res, samples=SAMPLES))
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, az, el, fill=fill)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_row(items, out, res, gap, el, lens=85):
    """`items` = [(model, turned by how many degrees about the vertical)] in a row beside a 1.8 m figure."""
    import bpy
    bp.reset_scene()
    x, all_obs = 0.0, []
    bu.human(x, 0.0)
    x += 1.0
    for name, deg in items:
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pos = bu.accessor(j, b, j["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
        a = math.radians(deg)
        bx = pos[:, 0] * math.cos(a) + pos[:, 2] * math.sin(a)  # Blender's x after the turn (its y is -z)
        x += -float(bx.min()) + gap
        all_obs += bu.load_model(name, x=x, rot=a)
        x += float(bx.max())
    sc = winter(bu.stage(res, samples=SAMPLES))
    lo, hi = bu.bounds(all_obs)
    bu.aim(sc, [-0.6, -1.0, 0.0], [x + 0.3, 1.0, max(hi[2], 1.9)], -90, el, lens=lens, fill=1.0)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


def render_lineup(out):
    """Beside a 1.8 m figure: the lean-to from its front quarter, the woodpile, the signpost and the pole with their
    far twins; then the lean-to from the front, from its windward back quarter, the woodpile's back, the signpost's."""
    from PIL import Image
    saved = bu.PLANTS
    bu.PLANTS = PLANTS
    try:
        render_row([("laavu_0", -62), ("woodpile_0", -60), ("trailsign_0", -75), ("trailpole_0", -75)],
                   "/tmp/lapgear_row_a.png", (2400, 760), 0.6, 9.0)
        render_row([("laavu_0", -90), ("laavu_0", 128), ("woodpile_0", 120), ("trailsign_0", 105)], "/tmp/lapgear_row_b.png", (2400, 760), 0.6, 9.0)
    finally:
        bu.PLANTS = saved
    rows = [Image.open("/tmp/lapgear_row_%s.png" % c).convert("RGB") for c in "ab"]
    im = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS]
    what = {a for a in args if a not in PLANTS and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names or n[:-4] in names
    if "textures" in what:
        build_textures()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name):
                mb = weld(finish_plant(fn()))
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget of", limit)
                bp.export_model(name, atlas, mb)
    ok = "check" not in what or check()
    if "previews" in what:
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        try:
            for name in PLANTS:
                if sel(name) and not name.endswith("_far") and "lineup" not in args:
                    render_one(name)
        finally:
            bu.PLANTS = saved
        if not names:
            render_lineup(os.path.join(PREV, "lapgear_lineup.png"))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
