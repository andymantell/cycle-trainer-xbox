# build_utah.py - the Colorado Plateau set for the "Red rock canyon" biome: Utah juniper, two-needle
# pinyon, big sagebrush, narrowleaf yucca and rubber rabbitbrush (textured cards + bark tubes), and the
# roadside props of a Utah highway (delineator, mile marker, range fence, utility pole, falling-rocks
# sign, cattle guard; plain coloured geometry).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_utah.py              # textures + models + props + check + previews
#     python3 -I tools/plants/build_utah.py textures     # only the five atlases
#     python3 -I tools/plants/build_utah.py models       # only the plant .glb files (needs the atlases)
#     python3 -I tools/plants/build_utah.py props        # only the prop .glb files
#     python3 -I tools/plants/build_utah.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_utah.py previews     # Cycles previews + the two line-ups
#     python3 -I tools/plants/build_utah.py models previews juniper_0   # a name narrows models/props/previews
#
# Output (relative to the repo root):
#     game/assets/models/<name>.glb
#         juniper_0..2, pinyon_0..1, sage_0..2, yucca_0..1, rabbitbrush_0          (material "plant:<atlas>")
#         delineator, milemarker, fencepost, telepole, sign_fall, cattleguard     (materials "c_rrggbb")
#     game/assets/plants/textures/<atlas>_{albedo.jpg,normal.png,rough.jpg,mask.png}
#         atlas = juniper, pinyon, sage, yucca, rabbitbrush (1024x1024)
#     game/assets/plants/previews/<name>.png, utah_lineup.png, utah_props.png
#
# The plants follow build_plants.py (whose painting and mesh helpers this imports): Y up, metres,
# origin at the base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, no images embedded,
# baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside
# [0,1], card normals bent outward and up from the plant centre. Trunks and limbs are real tubes that
# use an opaque bark strip of the same atlas (the bark tiles around the strip; V ping-pongs along it).
# The props have no UVs: one primitive per colour, POSITION + NORMAL, signs face +Z.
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
import build_plants as bp  # noqa: E402
from build_plants import (Canvas, MeshBuilder, atlas_mean_linear, cell_uv, fbm, finish_cards, rgb,  # noqa: E402
                          smoothstep, unit)

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
UP = np.array([0.0, 1.0, 0.0])


def _dir(a):
    return np.array([math.sin(a), -math.cos(a)])  # image space, 0 = up, clockwise positive


def _inside(p, rect, m):
    return rect[0] + m <= p[0] <= rect[2] - m and rect[1] + m <= p[1] <= rect[3] - m


def _mix(a, b, t):
    return a + (b - a) * t


# ----------------------------------------------------------------------------------------------
# atlas layouts (rects in final pixels: x0, y0, x1, y1)
# ----------------------------------------------------------------------------------------------
TREE_BARK = (0, 0, 192, 1024)        # live bark strip, tiles horizontally inside the strip
TREE_DEAD = (192, 0, 320, 1024)      # weathered silver wood of dead limbs
TREE_CLUMPS = [(320, 0, 672, 300), (672, 0, 1024, 300), (320, 300, 672, 600), (672, 300, 1024, 600),
               (320, 600, 672, 880), (672, 600, 1024, 880)]
TREE_TWIGS = [(320, 880, 672, 1024), (672, 880, 1024, 1024)]  # bare dead sprays, base on the left edge

SAGE_BARK = (0, 0, 96, 1024)
SAGE_BOUGHS = [(96, 0, 560, 540), (560, 0, 1024, 540)]
SAGE_CLUSTERS = [(96, 540, 400, 1024), (400, 540, 704, 1024)]
SAGE_DEAD = (704, 540, 1024, 1024)

RABBIT_BOUGHS = [(0, 0, 512, 640), (512, 0, 1024, 640)]
RABBIT_TOPS = [(0, 640, 341, 1024), (341, 640, 682, 1024), (682, 640, 1024, 1024)]

YUCCA_FANS = [(0, 0, 300, 512), (300, 0, 600, 512), (600, 0, 900, 512)]
YUCCA_YOUNG = (300, 512, 600, 1024)
YUCCA_DRY = [(0, 512, 300, 1024), (600, 512, 900, 1024)]
YUCCA_STALK = (900, 0, 1024, 1024)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def paint_bark(cv, rng, rect, dark, mid, light, streak, shear, crack, warm=None, plates=0.0):
    """Opaque fibrous bark in `rect`, periodic across the strip. `shear` turns of spiral grain per
    strip height, `crack` darkens the furrows, `plates` adds cross-breaks (scaly pine bark)."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    n1 = fbm(rng, h, w, 1.9, 2, sx=1.0, sy=streak)
    n2 = fbm(rng, h, w, 1.1, 10, sx=1.0, sy=streak * 2.0)
    big = fbm(rng, h, w, 2.4, 1)
    ridge = 0.7 * n1 + 0.45 * n2
    if plates:
        cross = fbm(rng, h, w, 1.6, 4, sx=3.0, sy=1.0)
        ridge = ridge - plates * smoothstep(0.9, 1.5, np.abs(cross)) * 1.6
    if shear:
        sh = (np.arange(h) * shear * w / h).astype(int)
        ix = (np.arange(w)[None, :] + sh[:, None]) % w
        ridge, big = np.take_along_axis(ridge, ix, 1), np.take_along_axis(big, ix, 1)
    t = np.clip(ridge, -1.6, 1.6)
    col = mid + (light - mid) * np.clip(t, 0, 1)[..., None] + (dark - mid) * np.clip(-t, 0, 1)[..., None]
    if warm is not None:
        col = col + (warm - col) * (smoothstep(0.2, 1.4, big) * 0.55)[..., None]
    col *= (1 - crack * smoothstep(0.7, 1.5, -ridge))[..., None]
    col *= (1 + 0.05 * big)[..., None]
    sub = np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]
    cv.rgb[sub] = col
    cv.a[sub] = 1.0
    cv.hgt[sub] = 1.6 * ridge
    cv.rough[sub] = np.clip(0.86 + 0.05 * n2, 0, 1)


# ----------------------------------------------------------------------------------------------
# Photo-scanned bark (Poly Haven, CC0: polyhaven.com/license), laid over a strip that paint_bark
# has painted first (so the random draws, and every cell painted after it, stay as they were).
# The strip wraps once round the limb (u) and ping-pongs every `vper` metres along it (v): the
# scan's whole width, one tile, goes round (so it wraps without a seam) and `vper` metres of it
# along. Its colour is scaled so its mean is the painted strip's (the models' base colours, the
# far twins' and the impostors' stay right); its relief and roughness are the scan's own.
# Downloads cached in ~/.cache/cycle-trainer-materials (as tools/materials.py's).
# ----------------------------------------------------------------------------------------------
_SCAN_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "cycle-trainer-materials")


def _scan_maps(asset):
    sys.path.insert(0, os.path.dirname(HERE))
    import materials  # tools/materials.py: fetch() with its cache
    import io
    os.makedirs(_SCAN_CACHE, exist_ok=True)
    files = json.loads(materials.fetch(materials.API + asset, _SCAN_CACHE).decode())
    info = json.loads(materials.fetch("https://api.polyhaven.com/info/" + asset, _SCAN_CACHE).decode())
    out = {}
    for kind, fmt, mode in (("Diffuse", "jpg", "RGB"), ("Displacement", "png", "L"), ("Rough", "jpg", "L")):
        pick = files[kind]["2k"]
        url = (pick.get(fmt) or next(iter(pick.values())))["url"]
        img = Image.open(io.BytesIO(materials.fetch(url, _SCAN_CACHE)))
        if img.mode.startswith("I"):  # (16-bit greys: PIL's "L" would clip them all to white)
            out[kind] = np.asarray(img, np.float32) / 65535.0
        else:
            out[kind] = np.asarray(img.convert(mode), np.float32) / 255.0
    w_m, h_m = info["dimensions"][0] / 1000.0, info["dimensions"][1] / 1000.0
    return out, w_m, h_m


def scan_bark(cv, rect, asset, vper, circ, relief=1.0):
    """Lay the Poly Haven scan `asset` over the painted bark strip `rect` (see above). vper: the
    metres along the limb one strip's height stands for (the trees' tube() vper); circ: the
    trunk's girth, which the strip's width goes round (so the scan keeps its proportions there)."""
    maps, _, _ = _scan_maps(asset)
    sub = np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]
    th, tw = cv.rgb[sub].shape[:2]
    H, W = maps["Diffuse"].shape[:2]
    # The whole width across (the girth), and as much down as keeps its proportions over vper
    # metres (tiled if the scan is shorter).
    rows = max(8, int(round(W * vper / circ)))
    def crop(a):
        reps = -(-rows // a.shape[0])
        return np.concatenate([a] * reps, axis=0)[:rows]
    def fit(a):
        a = crop(a)
        img = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
        img = img.resize((tw, th), Image.LANCZOS)
        return np.asarray(img, np.float32) / 255.0
    col = fit(maps["Diffuse"])
    hgt = crop(maps["Displacement"])
    hgt = np.asarray(Image.fromarray(hgt.astype(np.float32), mode="F").resize((tw, th), Image.BILINEAR), np.float32)
    rough = fit(maps["Rough"])
    # Colour: the painted strip's mean, the scan's detail (in linear light).
    lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    srgb = lambda c: np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
    # (Measured as check_plants.py does: linear, of the atlas as written, after the canvas is
    # brought down from its supersampling, which with the scan's finer detail shifts the mean.)
    mean = lambda c: lin(bp.down(c)).reshape(-1, 3).mean(0)
    want = mean(cv.rgb[sub])
    base = lin(col)
    k = want / np.maximum(base.reshape(-1, 3).mean(0), 1e-4)
    for _ in range(8):
        k *= want / np.maximum(mean(srgb(np.clip(base * k, 0, 1))), 1e-4)
    cv.rgb[sub] = np.clip(srgb(np.clip(base * k, 0, 1)), 0, 1)
    cv.a[sub] = 1.0
    h = hgt - hgt.mean()
    cv.hgt[sub] = relief * 1.6 * h / max(float(h.std()), 1e-4)
    cv.rough[sub] = np.clip(rough, 0.5, 1.0)


def _blob_points(rng, rect, margin, nblob, spread, rmin, rmax, per_area):
    """Sample points of a lumpy mass around the cell centre: a union of discs."""
    cx, cy = (rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5
    rx, ry = (rect[2] - rect[0]) * 0.5 - margin, (rect[3] - rect[1]) * 0.5 - margin
    blobs = [(cx, cy, min(rx, ry) * 0.46)]
    for _ in range(nblob):
        r = min(rx, ry) * rng.uniform(rmin, rmax)
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0.25, 1.0) * spread
        blobs.append((cx + math.cos(a) * d * (rx - r), cy + math.sin(a) * d * (ry - r), r))
    pts = []
    for bx, by, r in blobs:
        for _ in range(int(per_area * r * r)):
            a, q = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()) * r
            pts.append((bx + math.cos(a) * q, by + math.sin(a) * q))
    return (cx, cy), blobs, pts


def _twig(cv, rng, a, b, w0, w1, ca, cb, nseg=6, wig=0.06, hamp=1.3, rough=0.85):
    a, b = np.array(a, float), np.array(b, float)
    ln = np.linalg.norm(b - a)
    side = np.array([-(b - a)[1], (b - a)[0]]) / (ln + 1e-9)
    prev, off = a, 0.0
    for i in range(1, nseg + 1):
        t = i / nseg
        off = off * 0.5 + rng.normal(0, wig) * ln * (1 - t)
        q = a + (b - a) * t + side * off
        cv.capsule(prev, q, _mix(w0, w1, (i - 1) / nseg) * 0.5, _mix(w0, w1, t) * 0.5, _mix(ca, cb, (i - 1) / nseg),
                   _mix(ca, cb, t), hamp=hamp, rough=rough, shade=0.22)
        prev = q
    return prev


def paint_juniper_clump(cv, rng, rect):
    """Scale-leaved juniper foliage: cord-like branchlets in fan sprays over a dark core."""
    (cx, cy), blobs, pts = _blob_points(rng, rect, 12, 10, 1.0, 0.20, 0.40, 0.050)
    base = (cx, rect[3] - 3)
    for bx, by, r in blobs:  # the woody twigs that carry the sprays (mostly hidden)
        _twig(cv, rng, base, (bx, by), 7, 3, rgb(96, 80, 66), rgb(118, 100, 82))
    dark, mid, light, sun = rgb(60, 66, 38), rgb(104, 110, 60), rgb(142, 144, 82), rgb(168, 166, 100)
    order = rng.permutation(len(pts))
    for layer in range(3):
        for i in order[:int(len(pts) * (1.0, 0.75, 0.42)[layer])]:
            p = np.array(pts[i]) + rng.normal(0, 3, 2)
            out = math.atan2(p[0] - base[0], -(p[1] - base[1]))
            a = out + rng.normal(0, 0.55)
            lit = np.clip(0.55 + 0.45 * (cy - p[1]) / (rect[3] - rect[1]) * 2 + rng.normal(0, 0.2), 0, 1)
            if layer == 0:
                edge = min(1.0, math.hypot((p[0] - cx) / (rect[2] - rect[0]), (p[1] - cy) / (rect[3] - rect[1])) * 2.6)
                c, r, ln, nside = _mix(dark, mid, 0.15 + 0.6 * edge) * rng.uniform(0.9, 1.1), 3.2, rng.uniform(16, 26), 3
            elif layer == 1:
                c, r, ln, nside = _mix(dark, mid, 0.5 + 0.5 * lit) * rng.uniform(0.9, 1.1), 1.7, rng.uniform(15, 24), 5
            else:
                c, r, ln, nside = _mix(mid, sun if rng.random() < 0.25 else light, lit) * rng.uniform(0.92, 1.08), 1.35, rng.uniform(13, 22), 6
            if rng.random() < 0.03:
                c = rgb(150, 122, 78) * rng.uniform(0.9, 1.1)  # a browned spray
            d = _dir(a)
            tip = p + d * ln
            if not (_inside(tip, rect, 5) and _inside(p, rect, 5)):
                continue
            cv.capsule(p, tip, r, r * 0.8, c * 0.92, c, hamp=0.6 + 0.5 * layer, rough=0.62, shade=0.16, hbase=0.5 * layer)
            for k in range(nside):
                f = (k + 1) / (nside + 1)
                s = 1 if k % 2 else -1
                q = p + d * ln * f
                e = q + _dir(a + s * rng.uniform(0.45, 0.8)) * ln * rng.uniform(0.3, 0.5) * (1.1 - 0.5 * f)
                if _inside(e, rect, 4):
                    cv.capsule(q, e, r * 0.9, r * 0.75, c * 0.95, c * 1.04, hamp=0.6 + 0.5 * layer, rough=0.62,
                               shade=0.16, hbase=0.5 * layer)
    for _ in range(int(rng.integers(5, 12))):  # glaucous berry cones
        p = np.array(pts[int(rng.integers(len(pts)))])
        if _inside(p, rect, 8):
            c = rgb(132, 142, 160) * rng.uniform(0.9, 1.08)
            cv.capsule(p, p, 2.6, 2.6, c, c, hamp=2.0, rough=0.5, shade=0.25, hbase=1.2)


def paint_pinyon_clump(cv, rng, rect):
    """Pinyon boughs: bottle-brush shoots of short paired needles, dark yellow-green."""
    (cx, cy), blobs, pts = _blob_points(rng, rect, 14, 10, 1.0, 0.20, 0.40, 0.024)
    base = (cx, rect[3] - 3)
    for bx, by, r in blobs:
        _twig(cv, rng, base, (bx, by), 8, 3.5, rgb(74, 62, 54), rgb(98, 82, 68))
    dark, mid, light = rgb(40, 46, 26), rgb(78, 88, 44), rgb(120, 126, 66)
    order = rng.permutation(len(pts))
    for layer in range(2):
        for i in order[:int(len(pts) * (1.0, 0.7)[layer])]:
            p = np.array(pts[i]) + rng.normal(0, 3, 2)
            out = math.atan2(p[0] - base[0], -(p[1] - base[1]))
            a = out * 0.75 + rng.normal(0, 0.5)  # shoots turn upward
            ln = rng.uniform(26, 44)
            d = _dir(a)
            tip = p + d * ln
            if not (_inside(tip, rect, 12) and _inside(p, rect, 12)):
                continue
            lit = np.clip(0.5 + 0.5 * (cy - p[1]) / (rect[3] - rect[1]) * 2 + rng.normal(0, 0.2), 0, 1)
            if layer == 0:
                edge = min(1.0, math.hypot((p[0] - cx) / (rect[2] - rect[0]), (p[1] - cy) / (rect[3] - rect[1])) * 2.6)
                core = _mix(dark, mid, 0.1 + 0.55 * edge) * rng.uniform(0.9, 1.1)
                cv.capsule(p, tip, 5.5, 4.0, core, core * 1.1, hamp=0.6, rough=0.6, shade=0.12)
                nc, c0, c1 = dark, _mix(dark, mid, 0.7), 0.9
            else:
                cv.capsule(p, tip, 1.6, 1.0, rgb(92, 76, 58), rgb(120, 110, 70), hamp=1.0, rough=0.8, shade=0.2, hbase=0.4)
                nc, c0, c1 = _mix(dark, mid, 0.6), _mix(mid, light, lit), 1.0
            n = int(ln / 1.7)
            for k in range(n):
                f = (k + rng.random()) / n
                s = 1 if k % 2 else -1
                q = p + d * ln * f
                na = a + s * rng.uniform(0.35, 0.95) * (1.0 - 0.55 * f)
                nl = rng.uniform(10, 17)
                e = q + _dir(na) * nl
                c = _mix(nc, c0, rng.random()) * rng.uniform(0.9, 1.1) * c1
                cv.capsule(q, e, 0.95, 0.6, c * 0.9, c * 1.08, hamp=0.9, rough=0.5, shade=0.12, hbase=0.4 + 0.6 * layer)
    for _ in range(int(rng.integers(1, 4))):  # small open cones
        p = np.array(pts[int(rng.integers(len(pts)))])
        if _inside(p, rect, 14):
            for k in range(7):
                a = k / 7 * 2 * math.pi
                q = p + np.array([math.cos(a), math.sin(a)]) * 4.5
                c = rgb(128, 96, 62) * rng.uniform(0.85, 1.1)
                cv.capsule(q, q, 3.4, 3.4, c, c, hamp=1.6, rough=0.8, shade=0.3, hbase=1.4)
            cv.capsule(p, p, 3.0, 3.0, rgb(92, 66, 44), rgb(92, 66, 44), hamp=1.2, rough=0.8, hbase=1.6)


def paint_dead_spray(cv, rng, rect, cols, horizontal=True, w0=7.0, n=3):
    """Bare weathered twigs branching from the cell's left edge (or its bottom)."""
    ca, cb = cols

    def grow(p, a, ln, w, depth):
        steps = max(2, int(ln / 12))
        for i in range(steps):
            a += rng.normal(0, 0.16)
            q = p + _dir(a) * 12
            if not _inside(q, rect, 5):
                return
            f = i / steps
            cv.capsule(p, q, max(w * (1 - 0.7 * f), 1.3) * 0.5, max(w * (1 - 0.7 * (i + 1) / steps), 1.3) * 0.5,
                       ca * rng.uniform(0.92, 1.06), cb, hamp=1.3, rough=0.9, shade=0.25)
            if depth < 3 and i >= 1 and rng.random() < (0.42, 0.34, 0.2)[depth]:
                grow(q.copy(), a + (1 if rng.random() < 0.5 else -1) * rng.uniform(0.45, 1.0), ln * (1 - f) * rng.uniform(0.5, 0.8) + 14,
                     max(w * 0.6, 1.6), depth + 1)
            p = q

    for k in range(n):
        if horizontal:
            p = np.array([rect[0] + 3.0, (rect[1] + rect[3]) * 0.5 + (k - (n - 1) / 2) * 10])
            grow(p, math.pi / 2 + (k - (n - 1) / 2) * 0.3 + rng.normal(0, 0.06), (rect[2] - rect[0]) * rng.uniform(0.8, 1.0), w0, 0)
        else:
            p = np.array([(rect[0] + rect[2]) * 0.5 + (k - (n - 1) / 2) * 9, rect[3] - 3.0])
            grow(p, (k - (n - 1) / 2) * 0.42 + rng.normal(0, 0.08), (rect[3] - rect[1]) * rng.uniform(0.75, 1.0), w0, 0)


def build_tree_textures(name):
    juniper = name == "juniper"
    rng = np.random.default_rng(4404 if juniper else 5505)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    if juniper:  # shaggy grey strips that shred lengthwise, red-brown where freshly peeled
        paint_bark(cv, rng, TREE_BARK, rgb(74, 62, 52), rgb(128, 116, 102), rgb(168, 160, 148), 14.0, 1, 0.5,
                   warm=rgb(132, 92, 64))
        paint_bark(cv, rng, TREE_DEAD, rgb(120, 116, 112), rgb(170, 168, 164), rgb(206, 204, 198), 18.0, 1, 0.35)
    else:  # furrowed, scaly plates, grey-brown to red-brown
        paint_bark(cv, rng, TREE_BARK, rgb(46, 38, 34), rgb(96, 80, 68), rgb(134, 116, 100), 7.0, 0, 0.6,
                   warm=rgb(118, 76, 54), plates=0.5)
        paint_bark(cv, rng, TREE_DEAD, rgb(104, 100, 96), rgb(150, 146, 140), rgb(186, 182, 174), 16.0, 0, 0.4)
    for rect in TREE_CLUMPS:
        (paint_juniper_clump if juniper else paint_pinyon_clump)(cv, rng, rect)
    grey = (rgb(150, 146, 140), rgb(186, 182, 174)) if juniper else (rgb(112, 104, 96), rgb(150, 142, 132))
    for rect in TREE_TWIGS:
        paint_dead_spray(cv, rng, rect, grey)
    finish_cards(cv, name, 1.1)


def _sage_leafcol(rng):
    dark, mid, light = rgb(100, 110, 99), rgb(143, 153, 139), rgb(187, 193, 177)
    t = rng.random()
    c = _mix(dark, mid, t * 2) if t < 0.5 else _mix(mid, light, t * 2 - 1)
    if rng.random() < 0.05:
        c = rgb(168, 160, 128)  # a dry leaf
    return c * (1 + rng.normal(0, 0.05))


def _sage_grow(cv, rng, p, ang, length, w0, depth, rect, leaves, spikes, leaf_from, branch, wood):
    step = 9.0
    n = max(2, int(length / step))
    p = np.array(p, float)
    a = ang
    for i in range(n):
        a += rng.normal(0, 0.13 if depth else 0.10) - 0.02 * a
        q = p + step * _dir(a)
        if not (_inside(q, rect, 14) or (i < 3 and _inside(q, rect, 1))):
            break
        f = i / n
        w = max(1.8, w0 * (1 - 0.65 * f))
        ca, cb = wood
        cv.capsule(p, q, w * 0.5, max(1.8, w0 * (1 - 0.65 * (i + 1) / n)) * 0.5, ca * rng.uniform(0.9, 1.08), cb,
                   hamp=1.3, rough=0.9, shade=0.25)
        if f >= leaf_from and (depth > 0 or f > 0.55):
            for _ in range(3):
                s = 1 if rng.random() < 0.5 else -1
                leaves.append((q + rng.normal(0, 1.2, 2), a + s * rng.uniform(0.15, 1.0), rng.uniform(9, 15), rng.uniform(3.6, 5.2)))
        if depth < 3 and i >= 2 and rng.random() < branch[min(depth, len(branch) - 1)]:
            s = 1 if rng.random() < 0.5 else -1
            _sage_grow(cv, rng, q, a + s * rng.uniform(0.35, 0.95), length * (1 - f) * rng.uniform(0.5, 0.85) + 34,
                       max(2.4, w * 0.62), depth + 1, rect, leaves, spikes, leaf_from * 0.5, branch, wood)
        p = q
    for d in np.linspace(-0.8, 0.8, 6):
        leaves.append((p.copy(), a + d + rng.normal(0, 0.1), rng.uniform(10, 16), rng.uniform(3.8, 5.4)))
    if depth >= 1 and rng.random() < spikes:  # last year's flower stalk, dry and tan, above the leaves
        sa = a * 0.5 + rng.normal(0, 0.12)
        ln = rng.uniform(40, 95)
        q, prev = p.copy(), p.copy()
        for k in range(int(ln / 7)):
            sa += rng.normal(0, 0.05)
            q = prev + _dir(sa) * 7
            if not _inside(q, rect, 6):
                break
            c = rgb(158, 142, 108) * rng.uniform(0.88, 1.08)
            cv.capsule(prev, q, 1.0, 0.8, c, c, hamp=1.2, rough=0.85, shade=0.2, hbase=0.6)
            if k > 1:
                e = q + _dir(sa + (1 if k % 2 else -1) * rng.uniform(0.5, 1.1)) * rng.uniform(3, 7)
                cv.capsule(q, e, 1.5, 1.2, c * 1.05, c * 0.95, hamp=1.3, rough=0.85, hbase=0.6)
            prev = q


def build_sage_textures():
    rng = np.random.default_rng(6606)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_bark(cv, rng, SAGE_BARK, rgb(66, 58, 52), rgb(118, 108, 98), rgb(160, 152, 142), 12.0, 1, 0.55,
               warm=rgb(120, 96, 76))
    wood = (rgb(104, 94, 84), rgb(140, 130, 118))

    def flush(leaves, rect):
        for i in rng.permutation(len(leaves)):
            p, a, ln, wd = leaves[i]
            if _inside(p + _dir(a) * ln, rect, 5) and _inside(p, rect, 5):
                cv.leaf(p, a, ln, wd, _sage_leafcol(rng), hamp=1.0, rough=rng.uniform(0.6, 0.72), shade=0.14, rib=0.05)

    for rect in SAGE_BOUGHS:
        leaves = []
        bx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
        for a in np.linspace(-0.62, 0.62, 4):
            _sage_grow(cv, rng, (bx + a * 26 + rng.normal(0, 3), by), a + rng.normal(0, 0.08), rng.uniform(380, 500),
                       rng.uniform(11, 15), 0, rect, leaves, 0.45, rng.uniform(0.3, 0.42), (0.26, 0.24, 0.14), wood)
        flush(leaves, rect)
    for rect in SAGE_CLUSTERS:
        leaves = []
        bx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
        for a in np.linspace(-0.55, 0.55, 5):
            _sage_grow(cv, rng, (bx + a * 16, by), a + rng.normal(0, 0.1), rng.uniform(300, 430), 5.5, 1, rect, leaves,
                       0.6, 0.1, (0.3, 0.26, 0.16), wood)
        flush(leaves, rect)
    paint_dead_spray(cv, rng, SAGE_DEAD, (rgb(124, 116, 108), rgb(164, 158, 148)), horizontal=False, w0=8.0, n=4)
    finish_cards(cv, "sage", 1.1)


def _rabbit_grow(cv, rng, p, ang, length, w0, rect, leaves, heads, woody):
    step = 10.0
    n = max(3, int(length / step))
    p = np.array(p, float)
    a = ang
    base_c, stem_c = rgb(126, 112, 92), rgb(160, 170, 136)
    for i in range(n):
        a += rng.normal(0, 0.05) - 0.03 * a
        q = p + step * _dir(a)
        if not (_inside(q, rect, 26) or (i < 3 and _inside(q, rect, 1))):
            break
        f = i / n
        w = max(2.0, w0 * (1 - 0.5 * f))
        c = _mix(base_c, stem_c, smoothstep(woody * 0.5, woody * 1.4 + 0.01, f)) * rng.uniform(0.94, 1.05)
        cv.capsule(p, q, w * 0.5, w * 0.5, c * 0.95, c, hamp=1.2, rough=0.8, shade=0.2)
        if f > woody:
            for _ in range(2):
                s = 1 if rng.random() < 0.5 else -1
                leaves.append((q.copy(), a + s * rng.uniform(0.25, 0.75), rng.uniform(20, 34), rng.uniform(2.6, 3.6)))
        if f > 0.55 and rng.random() < 0.16:
            s = 1 if rng.random() < 0.5 else -1
            _rabbit_grow(cv, rng, q, a + s * rng.uniform(0.25, 0.5), length * (1 - f) * 0.9 + 20, max(2.0, w * 0.75), rect,
                         leaves, heads, 0.0)
        p = q
    heads.append((p.copy(), a))


def _rabbit_heads(cv, rng, heads, rect):
    gold, deep, pale, green = rgb(232, 190, 44), rgb(196, 148, 30), rgb(244, 214, 92), rgb(150, 156, 92)
    for i in rng.permutation(len(heads)):
        p, a = heads[i]
        for _ in range(int(rng.integers(11, 18))):
            o = p + np.array([rng.normal(0, 11), rng.normal(0, 6) - 4])
            ha = a * 0.5 + rng.normal(0, 0.3)
            e = o + _dir(ha) * rng.uniform(7, 11)
            if not (_inside(e, rect, 4) and _inside(o, rect, 4)):
                continue
            cv.capsule(p, o, 0.9, 0.8, green * 0.9, green, hamp=0.8, rough=0.7)
            c = _mix(deep, pale if rng.random() < 0.3 else gold, rng.random()) * rng.uniform(0.94, 1.05)
            cv.capsule(o, e, 2.0, 2.9, _mix(green, c, 0.55), c, hamp=1.6, rough=0.62, shade=0.16, hbase=0.8)


def build_rabbitbrush_textures():
    rng = np.random.default_rng(7707)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)

    def leafcol():
        return _mix(rgb(104, 122, 84), rgb(156, 170, 128), rng.random()) * (1 + rng.normal(0, 0.05))

    def flush(leaves, heads, rect):
        for i in rng.permutation(len(leaves)):
            p, a, ln, wd = leaves[i]
            if _inside(p + _dir(a) * ln, rect, 5) and _inside(p, rect, 5):
                cv.leaf(p, a, ln, wd, leafcol(), hamp=1.0, rough=0.62, shade=0.15, rib=0.0)
        _rabbit_heads(cv, rng, heads, rect)

    for rect in RABBIT_BOUGHS:
        leaves, heads = [], []
        bx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
        for a in np.linspace(-0.5, 0.5, 9):
            _rabbit_grow(cv, rng, (bx + a * 40 + rng.normal(0, 3), by), a + rng.normal(0, 0.05), rng.uniform(470, 600),
                         rng.uniform(4.5, 6.5), rect, leaves, heads, 0.22)
        flush(leaves, heads, rect)
    for rect in RABBIT_TOPS:
        leaves, heads = [], []
        bx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
        for a in np.linspace(-0.85, 0.85, 12):
            _rabbit_grow(cv, rng, (bx + a * 14, by), a + rng.normal(0, 0.08), rng.uniform(190, 350), 4.0, rect, leaves,
                         heads, 0.05)
        flush(leaves, heads, rect)
    finish_cards(cv, "rabbitbrush", 1.0)


def _blade(cv, rng, base, ang, length, width, rect, dry=False, curve=0.0, fibres=True):
    """A stiff linear yucca leaf: pale base, white horny margin with curling fibres, brown spine tip."""
    nseg = 16
    pts, a = [np.array(base, float)], ang
    for i in range(nseg):
        a += curve / nseg
        pts.append(pts[-1] + _dir(a) * length / nseg)
    if not all(_inside(p, rect, 4) for p in pts[2:]):
        return False
    if dry:
        c_base, c_mid, c_tip, edge = rgb(150, 132, 104), rgb(178, 160, 122), rgb(150, 136, 110), rgb(196, 184, 152)
    else:
        g = rng.uniform(0, 1)
        c_base = rgb(178, 182, 138)
        c_mid = _mix(rgb(112, 130, 84), rgb(140, 152, 96), g)
        c_tip = _mix(rgb(122, 140, 96), rgb(150, 158, 104), g)
        edge = rgb(214, 216, 196)
    jit = rng.uniform(0.93, 1.06)

    def rad(t):
        return max(0.6, width * 0.5 * min(1.0, 0.62 + 1.9 * t) * (1 - smoothstep(0.35, 1.0, t) * 0.9))

    for inner in (False, True):
        for i in range(nseg):
            t0, t1 = i / nseg, (i + 1) / nseg
            if inner:
                c0 = _mix(_mix(c_base, c_mid, smoothstep(0.0, 0.22, t0)), c_tip, smoothstep(0.5, 1.0, t0)) * jit
                c1 = _mix(_mix(c_base, c_mid, smoothstep(0.0, 0.22, t1)), c_tip, smoothstep(0.5, 1.0, t1)) * jit
                if t1 > 0.96:
                    c1 = rgb(96, 70, 50)
                cv.capsule(pts[i], pts[i + 1], max(0.5, rad(t0) - 1.1), max(0.4, rad(t1) - 1.1), c0, c1, hamp=1.0,
                           rough=0.5, shade=-0.16 if not dry else 0.2, hbase=0.3)
            else:
                cv.capsule(pts[i], pts[i + 1], rad(t0), rad(t1), edge, edge, hamp=0.8, rough=0.6, shade=0.0)
    if fibres:
        for _ in range(int(rng.integers(5, 10))):
            i = int(rng.integers(2, nseg - 3))
            s = 1 if rng.random() < 0.5 else -1
            tan = unit(pts[i + 1] - pts[i])
            nrm = np.array([-tan[1], tan[0]]) * s
            p = pts[i] + nrm * rad(i / nseg)
            fa = math.atan2(nrm[0], -nrm[1])
            for k in range(4):
                fa += s * rng.uniform(-0.15, 0.55)
                q = p + _dir(fa) * rng.uniform(4, 7)
                if _inside(q, rect, 3):
                    cv.capsule(p, q, 0.75, 0.7, rgb(226, 224, 210), rgb(226, 224, 210), hamp=0.6, rough=0.7, hbase=0.5)
                p = q
    return True


def build_yucca_textures():
    rng = np.random.default_rng(8808)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    for rect in YUCCA_FANS:
        bx, by, h = (rect[0] + rect[2]) * 0.5, rect[3] - 3, rect[3] - rect[1]
        angs = np.linspace(-0.27, 0.27, 5) + rng.normal(0, 0.03, 5)
        for i in rng.permutation(5):
            ln = h * rng.uniform(0.74, 0.95) * (1 - 0.25 * abs(angs[i]))
            while not _blade(cv, rng, (bx + angs[i] * 22, by), angs[i], ln, rng.uniform(11, 14), rect, curve=rng.normal(0, 0.05)):
                ln *= 0.94
    rect = YUCCA_YOUNG
    bx, by, h = (rect[0] + rect[2]) * 0.5, rect[3] - 3, rect[3] - rect[1]
    angs = np.linspace(-0.2, 0.2, 7) + rng.normal(0, 0.02, 7)
    for i in rng.permutation(7):
        ln = h * rng.uniform(0.6, 0.94)
        while not _blade(cv, rng, (bx + angs[i] * 30, by), angs[i], ln, rng.uniform(10, 13), rect, curve=rng.normal(0, 0.03)):
            ln *= 0.94
    for rect in YUCCA_DRY:
        bx, by, h = (rect[0] + rect[2]) * 0.5, rect[3] - 3, rect[3] - rect[1]
        angs = np.linspace(-0.26, 0.26, 4) + rng.normal(0, 0.04, 4)
        for i in rng.permutation(4):
            ln = h * rng.uniform(0.6, 0.9)
            while not _blade(cv, rng, (bx + angs[i] * 20, by), angs[i], ln, rng.uniform(9, 12), rect, dry=True,
                             curve=rng.normal(0, 0.22), fibres=False):
                ln *= 0.92
    # flower stalk: bare scape below, a raceme of pendant cream bells above, buds at the tip
    rect = YUCCA_STALK
    bx, by, top = (rect[0] + rect[2]) * 0.5, rect[3] - 3, rect[1] + 16
    n = 40
    stem = [np.array([bx + 2.5 * math.sin(i * 0.5), by + (top - by) * i / n]) for i in range(n + 1)]
    for i in range(n):
        t = i / n
        c = _mix(rgb(120, 132, 92), rgb(168, 174, 128), t)
        cv.capsule(stem[i], stem[i + 1], _mix(5.0, 2.2, t), _mix(5.0, 2.2, (i + 1) / n), c * 0.94, c, hamp=1.4, rough=0.6, shade=0.25)
    for y in np.arange(by - 60, by - 330, -52):  # bracts on the scape
        s = 1 if rng.random() < 0.5 else -1
        cv.leaf((bx, y), s * rng.uniform(0.25, 0.5), rng.uniform(26, 40), 6, rgb(170, 168, 128), rough=0.6)
    cream, shade_c, green = rgb(238, 234, 208), rgb(206, 206, 170), rgb(176, 188, 134)
    y, k = by - 350.0, 0
    while y > top + 6:
        f = (by - 350 - y) / (by - 350 - top)
        s = 1 if k % 2 else -1
        o = np.array([bx + s * rng.uniform(10, 26) * (1 - 0.5 * f), y + rng.normal(0, 3)])
        cv.capsule((bx, y - 8), o, 1.2, 1.0, green, green, hamp=1.0, rough=0.6)
        size = _mix(1.0, 0.45, smoothstep(0.7, 1.0, f))
        ha = math.pi + s * rng.uniform(0.0, 0.5)
        for d in (-0.42, 0.42, 0.0):
            c = _mix(shade_c, cream, 0.5 + 0.5 * (d == 0.0)) * rng.uniform(0.96, 1.03)
            if f > 0.8:
                c = _mix(c, green, 0.45)
            cv.leaf(o, ha + d * (0.6 if f > 0.8 else 1.0), rng.uniform(38, 48) * size, rng.uniform(17, 21) * size, c,
                    hamp=1.4, rough=0.5, shade=0.14, rib=0.05)
        y -= rng.uniform(24, 34) * _mix(1.0, 0.6, f)
        k += 1
    finish_cards(cv, "yucca", 1.0)


# ----------------------------------------------------------------------------------------------
# plant geometry
# ----------------------------------------------------------------------------------------------
def tube(mb, pts, radii, sides, rect, vper, twist=0.0, ground=False, v0=0.0, vs=None, e1=None, a0=0.0, before=None, after=None):
    """Bark tube along a polyline. U wraps once around the strip `rect`, V ping-pongs every `vper`
    metres, `twist` (radians per metre) spirals the grain around the limb.
    Optional: `vs` gives each ring its V in strip heights (in place of s / vper), `e1` the first ring's frame and
    `a0` its turn (both to carry on from a parent tube); `before`, `after` the points of the limb either side of these,
    when it is laid in several tubes (so that they meet in the same ring at a bend). Returns the last ring's (e1, turn)."""
    pts = [np.array(p, float) for p in pts]
    n = len(pts)
    s, rings = v0, []
    x0, y0, x1, y1 = rect[0] + 1.0, rect[1] + 2.0, rect[2] - 1.0, rect[3] - 2.0
    for i in range(n):
        p0 = pts[i - 1] if i else pts[0] if before is None else np.asarray(before, float)
        p1 = pts[i + 1] if i + 1 < n else pts[-1] if after is None else np.asarray(after, float)
        t = unit(p1 - p0)
        if i:
            s += float(np.linalg.norm(pts[i] - pts[i - 1]))
        if e1 is None or abs(np.dot(e1, t)) > 0.95:
            h = np.array([1.0, 0, 0]) if abs(t[0]) < 0.8 else np.array([0, 0, 1.0])
            e1 = unit(h - t * np.dot(h, t))
        e1 = unit(e1 - t * np.dot(e1, t))
        e2 = np.cross(t, e1)
        m = (s / vper if vs is None else vs[i]) % 2.0
        v = (y1 - (y1 - y0) * (m if m <= 1 else 2 - m)) / SIZE
        ids, nr = [], []
        turn = twist * s if vs is None else a0 + twist * (s - v0)
        for j in range(sides):
            a = 2 * math.pi * j / sides + turn
            d = e1 * math.cos(a) + e2 * math.sin(a)
            p = pts[i] + d * radii[i]
            if ground and i == 0:
                p[1] = 0.0
            ids.append(mb.vert(p))
            nr.append(d)
        rings.append((ids, nr, v))
    for (ia, na, va), (ib, nb, vb) in zip(rings, rings[1:]):
        for j in range(sides):
            k = (j + 1) % sides
            ua, ub = (x0 + (x1 - x0) * j / sides) / SIZE, (x0 + (x1 - x0) * (j + 1) / sides) / SIZE
            mb.tri((ia[j], ia[k], ib[k]), ((ua, va), (ub, va), (ub, vb)), (na[j], na[k], nb[k]))
            mb.tri((ia[j], ib[k], ib[j]), ((ua, va), (ub, vb), (ua, vb)), (na[j], nb[k], nb[j]))
    return e1, turn


def quad_out(mb, pts, uv, cn):
    """Add a card quad wound so that its face normal agrees with its bent shading normals."""
    nr = [cn(p) for p in pts]
    g = np.cross(np.asarray(pts[1]) - np.asarray(pts[0]), np.asarray(pts[2]) - np.asarray(pts[0]))
    if np.dot(g, np.sum(nr, axis=0)) < 0:
        pts, uv, nr = pts[::-1], uv[::-1], nr[::-1]
    mb.quad(pts, uv, nr)


def bezier(p0, p1, p2, n):
    return [(1 - t) ** 2 * np.asarray(p0, float) + 2 * t * (1 - t) * np.asarray(p1, float) + t * t * np.asarray(p2, float)
            for t in np.linspace(0, 1, n + 1)]


def gnarl(rng, pts, amp):
    """Kink the inner points of a path sideways (twisted, wind-trained wood)."""
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        out.append(pts[i] + rng.normal(0, amp, 3) * np.array([1, 0.4, 1]))
    out.append(pts[-1])
    return out


def card(mb, rng, base, axis, side, h, w, rect, cn, bend=0.0, bend_dir=None):
    """One texture cell on a quad (or a strip bent once): `base` is the bottom centre, `axis` is up."""
    f = (0, 1) if rng.random() < 0.5 else (1, 0)
    if bend == 0.0:
        rows = [(base, 0.0), (base + axis * h, 1.0)]
    else:
        d2 = unit(axis * math.cos(bend) + bend_dir * math.sin(bend))
        rows = [(base, 0.0), (base + axis * h * 0.5, 0.5), (base + axis * h * 0.5 + d2 * h * 0.5, 1.0)]
    for (ca, fa), (cb, fb) in zip(rows, rows[1:]):
        pts = [ca - side * w / 2, ca + side * w / 2, cb + side * w / 2, cb - side * w / 2]
        uv = [cell_uv(rect, f[0], fa), cell_uv(rect, f[1], fa), cell_uv(rect, f[1], fb), cell_uv(rect, f[0], fb)]
        quad_out(mb, pts, uv, cn)


def clump(mb, rng, c, axis, s, rects, cn, cap=True, cross=2):
    """A foliage mass: `cross` cards through the axis plus a tilted cap card facing out along it."""
    axis = unit(axis)
    h0 = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.8 else np.array([0, 0, 1.0])
    e1 = unit(np.cross(axis, h0))
    e2 = np.cross(axis, e1)
    roll = rng.uniform(0, math.pi)
    for k in range(cross):
        rect = rects[int(rng.integers(len(rects)))]
        w = s * (rect[2] - rect[0]) / (rect[3] - rect[1])
        a = roll + k * math.pi / cross + rng.normal(0, 0.15)
        card(mb, rng, c - axis * s * 0.5, axis, e1 * math.cos(a) + e2 * math.sin(a), s, w, rect, cn)
    if cap:
        rect = rects[int(rng.integers(len(rects)))]
        w = s * (rect[2] - rect[0]) / (rect[3] - rect[1])
        n = unit(axis + e1 * rng.normal(0, 0.3) + e2 * rng.normal(0, 0.3))
        u = unit(UP - n * np.dot(UP, n)) if abs(n[1]) < 0.95 else unit(e1 - n * np.dot(e1, n))
        sd = np.cross(n, u)
        card(mb, rng, c + axis * s * 0.1 - u * s * 0.5, u, sd, s, w, rect, cn)


def sphere_dirs(rng, n, el_lo, el_hi, tries=24):
    """Best-candidate directions between two elevations (degrees)."""
    out = []
    for _ in range(n):
        best, bd = None, -1
        for _ in range(tries):
            y = rng.uniform(math.sin(math.radians(el_lo)), math.sin(math.radians(el_hi)))
            a = rng.uniform(0, 2 * math.pi)
            r = math.sqrt(max(0.0, 1 - y * y))
            d = np.array([r * math.cos(a), y, r * math.sin(a)])
            m = min([np.linalg.norm(d - o) for o in out], default=9.0)
            if m > bd:
                best, bd = d, m
        out.append(best)
    return out


def build_tree(seed, height, crown_w, crown_base, ntrunk, trunk_r, nlobes, lobe_r, per_lobe, clump_s, ndead,
               lean=(0.0, 0.0), spread=0.5, kink=0.06, twist=1.2, el=(-12, 80), dead_top=0.0, tsides=6, extra_twigs=3,
               vper=1.6, fill=0):
    """A woody tree: `ntrunk` twisted trunks from one base, a limb to each of `nlobes` foliage lobes
    on a lumpy crown ellipsoid, `per_lobe` clumps around each lobe, `ndead` bare silver limbs."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    lean = np.array([lean[0], 0.0, lean[1]])
    ry = (height - crown_base) * 0.5
    cc = np.array([0.0, crown_base + ry, 0.0]) + lean * (crown_base + ry)
    rad = np.array([crown_w * 0.5, ry, crown_w * 0.5])
    c0 = np.array([cc[0], crown_base + ry * 0.4, cc[2]])
    cn = lambda p: unit(unit(np.asarray(p) - c0) * 0.8 + UP * 0.45)
    smax = max(clump_s)
    lobes = []
    for d in sphere_dirs(rng, nlobes, *el):
        k = rng.uniform(0.62, 0.9)
        lobes.append(cc + d * (rad - np.array([smax, smax * 0.45, smax]) * 0.5) * k)
    # trunks: each takes the lobes of its azimuth sector
    a0 = rng.uniform(0, 2 * math.pi)
    az = [a0 + 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / ntrunk for k in range(ntrunk)]
    owner = []
    for lp in lobes:
        la = math.atan2(lp[2] - cc[2], lp[0] - cc[0])
        owner.append(int(np.argmin([abs((la - a + math.pi) % (2 * math.pi) - math.pi) for a in az])))
    trunks = []
    for k in range(ntrunk):
        mine = [lobes[i] for i in range(nlobes) if owner[i] == k]
        out = np.array([math.cos(az[k]), 0, math.sin(az[k])])
        base = out * (trunk_r * (0.5 if ntrunk > 1 else 0.0))
        if mine:
            m = np.mean(mine, axis=0)
            top = np.array([_mix(cc[0], m[0], spread), max(m[1] - 0.25 * ry, crown_base * 0.9 + 0.15), _mix(cc[2], m[2], spread)])
        else:
            top = cc + out * rad[0] * 0.3
        r0 = trunk_r * (1.0 if k == 0 else rng.uniform(0.6, 0.85))
        ctrl = base + out * rng.uniform(0.05, 0.3) * crown_w * 0.3 + UP * top[1] * rng.uniform(0.45, 0.7) + lean * top[1] * 0.2
        nseg = 6
        path = gnarl(rng, bezier(base, ctrl, top, nseg), kink)
        path[0] = np.array([base[0], 0.0, base[2]])
        radii = [r0 * (1.45 if i == 0 else 1.08 if i == 1 else 1.0 - 0.5 * (i - 1) / (nseg - 1)) for i in range(nseg + 1)]
        tube(mb, path, radii, tsides, TREE_BARK, vper, twist=twist, ground=True, v0=rng.uniform(0, 1))
        trunks.append((path, radii))
    # limbs to the lobes
    ends = []
    for i, lp in enumerate(lobes):
        path, radii = trunks[owner[i]]
        cand = [j for j in range(3, len(path)) if path[j][1] < lp[1] + 0.2] or [3]
        j = cand[int(rng.integers(len(cand)))] if rng.random() < 0.7 else cand[-1]
        p0 = path[j]
        mid = (p0 + lp) * 0.5 + rng.normal(0, kink * 1.6, 3) - UP * 0.08 * np.linalg.norm(lp - p0)
        r0 = radii[j] * rng.uniform(0.5, 0.7)
        bp_ = gnarl(rng, bezier(p0, mid, lp, 3), kink * 0.7)
        tube(mb, bp_, [r0, r0 * 0.75, r0 * 0.5, max(r0 * 0.28, 0.012)], 3, TREE_BARK, vper, twist=twist, v0=rng.uniform(0, 1))
        ends.append(lp)
    # foliage clumps
    for lp in lobes:
        for k in range(per_lobe):
            o = rng.normal(0, 1, 3)
            o = unit(o) * lobe_r * (0.0 if k == 0 else rng.uniform(0.6, 1.0)) * np.array([1, 0.7, 1])
            c = lp + o
            if k and np.dot(c - cc, lp - cc) < 0 and rng.random() < 0.7:
                c = lp - o
            c[1] = max(c[1], crown_base * 0.6 + smax * 0.3)
            ax = unit(unit((c - cc) / rad) + UP * 0.45 + rng.normal(0, 0.25, 3))
            clump(mb, rng, c, ax, rng.uniform(*clump_s), TREE_CLUMPS, cn, cross=1 if k % 3 else 2)
    for _ in range(fill):  # a few clumps on the crown's heart so one cannot see straight through
        c = cc + rng.normal(0, 0.28, 3) * rad
        clump(mb, rng, c, unit(UP + rng.normal(0, 0.5, 3)), rng.uniform(*clump_s), TREE_CLUMPS, cn, cap=False)
    # dead silver limbs, each ending in a bare spray
    def twig_cards(p, d, ln):
        for k in range(2):
            rect = TREE_TWIGS[int(rng.integers(2))]
            side = unit(np.cross(d, unit(rng.normal(0, 1, 3))))
            w = ln * (rect[3] - rect[1]) / (rect[2] - rect[0])
            # the spray cell lies on its side: its U axis runs along the limb
            pts = [p - side * w / 2, p + d * ln - side * w / 2, p + d * ln + side * w / 2, p + side * w / 2]
            uv = [cell_uv(rect, 0, 0), cell_uv(rect, 1, 0), cell_uv(rect, 1, 1), cell_uv(rect, 0, 1)]
            quad_out(mb, pts, uv, cn)

    for k in range(ndead):
        path, radii = trunks[k % ntrunk]
        top_one = dead_top > 0 and k == 0
        j = len(path) - 1 if top_one else int(rng.integers(2, len(path) - 1))
        p0 = path[j]
        if top_one:
            d = unit(UP + lean * 2 + rng.normal(0, 0.25, 3))
            ln = dead_top
        else:
            a = rng.uniform(0, 2 * math.pi)
            d = unit(np.array([math.cos(a), rng.uniform(0.1, 0.9), math.sin(a)]))
            ln = rng.uniform(0.25, 0.42) * crown_w
        r0 = radii[j] * (0.8 if top_one else 0.45)
        pts = gnarl(rng, [p0 + d * ln * t for t in (0, 0.35, 0.7, 1.0)], kink * 1.2)
        tube(mb, pts, [r0, r0 * 0.7, r0 * 0.42, 0.008], 4, TREE_DEAD, vper, twist=twist * 1.5, v0=rng.uniform(0, 1))
        twig_cards(pts[2], unit(pts[3] - pts[2] + rng.normal(0, 0.2, 3)), ln * 0.55)
        twig_cards(pts[1], unit(unit(np.cross(d, UP) + 1e-3) * (1 if rng.random() < 0.5 else -1) + d * 0.8), ln * 0.5)
    for _ in range(extra_twigs):  # dead twiggy wood under the crown
        path, radii = trunks[int(rng.integers(ntrunk))]
        p0 = path[int(rng.integers(2, len(path) - 2))]
        a = rng.uniform(0, 2 * math.pi)
        twig_cards(p0, unit(np.array([math.cos(a), rng.uniform(-0.1, 0.5), math.sin(a)])), rng.uniform(0.2, 0.3) * crown_w)
    return mb


def build_sage(seed, height, width, nlimb, nbough, nclump, ndead, lopside=(0.0, 0.0), limb_r=0.028):
    """Big sagebrush: a short gnarled trunk splitting into `nlimb` woody limbs, bough cards fanning from
    the fork, leafy clusters on an uneven dome, dead twiggy sticks through and under it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    lop = np.array([lopside[0], 0.0, lopside[1]])
    c0 = np.array([0.0, height * 0.25, 0.0]) + lop * 0.3
    cn = lambda p: unit(unit(np.asarray(p) - c0) * 0.8 + UP * 0.45)
    fork_h = height * rng.uniform(0.16, 0.24)
    fork = np.array([rng.normal(0, 0.02), fork_h, rng.normal(0, 0.02)]) + lop * 0.15
    tube(mb, [(0, 0, 0), fork * np.array([0.6, 0.5, 0.6]) + rng.normal(0, 0.012, 3), fork],
         [limb_r * 2.3, limb_r * 1.7, limb_r * 1.5], 5, SAGE_BARK, 0.5, twist=6.0, ground=True)
    a0 = rng.uniform(0, 2 * math.pi)
    tips = []
    for k in range(nlimb):
        a = a0 + 2 * math.pi * (k + rng.uniform(-0.25, 0.25)) / nlimb
        out = np.array([math.cos(a), 0, math.sin(a)])
        tip = fork + out * width * rng.uniform(0.2, 0.34) + UP * height * rng.uniform(0.22, 0.42) + lop * 0.5
        mid = (fork + tip) * 0.5 + out * width * 0.07 + rng.normal(0, 0.03, 3)
        tube(mb, [fork, mid, tip], [limb_r * 1.1, limb_r * 0.8, limb_r * 0.4], 4, SAGE_BARK, 0.5, twist=5.0,
             v0=rng.uniform(0, 1))
        tips.append((tip, out))
    for k in range(nbough):  # woody boughs from the fork, bent outward
        a = a0 + 0.5 + 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / nbough
        out = np.array([math.cos(a), 0, math.sin(a)])
        rect = SAGE_BOUGHS[int(rng.integers(2))]
        h = (height - fork_h * 0.5) * rng.uniform(0.82, 1.0)
        tl = math.radians(rng.uniform(12, 34))
        axis = unit(UP * math.cos(tl) + out * math.sin(tl) + lop)
        side = unit(np.cross(axis, out) + rng.normal(0, 0.25, 3))
        card(mb, rng, fork * np.array([1, 0.45, 1]), axis, side, h, h * (rect[2] - rect[0]) / (rect[3] - rect[1]), rect, cn,
             bend=math.radians(rng.uniform(8, 26)), bend_dir=out)
    dirs = sphere_dirs(rng, nclump, 8, 88)
    for i, d in enumerate(dirs):  # leafy clusters: an uneven, lumpy dome
        r = np.array([width * 0.5, height - fork_h, width * 0.5]) * rng.uniform(0.5, 0.78)
        s = height * rng.uniform(0.42, 0.6)
        c = np.array([0, fork_h * 1.1, 0]) + d * r * np.array([1, 0.62, 1]) + lop * (0.5 + d[1])
        ax = unit(d + UP * 0.9 + rng.normal(0, 0.2, 3))
        clump(mb, rng, c + ax * s * 0.12, ax, s, SAGE_CLUSTERS, cn, cap=(i % 3 == 0), cross=2)
    for k in range(ndead):  # dead sticks
        a = rng.uniform(0, 2 * math.pi)
        out = np.array([math.cos(a), 0, math.sin(a)])
        ax = unit(out * rng.uniform(0.5, 1.2) + UP * rng.uniform(0.3, 1.0))
        h = height * rng.uniform(0.5, 0.8)
        rect = SAGE_DEAD
        card(mb, rng, fork * np.array([1, rng.uniform(0.3, 0.9), 1]), ax, unit(np.cross(ax, UP) + rng.normal(0, 0.3, 3)), h,
             h * (rect[2] - rect[0]) / (rect[3] - rect[1]), rect, cn)
    return mb


def build_rabbitbrush(seed, height, width, ncentral, npetal, ncap):
    """Rubber rabbitbrush: a rounded broom of erect felted stems, each ending in a yellow flower
    cluster; cap cards of flower tops close the dome from above."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    c0 = np.array([0.0, height * 0.2, 0.0])
    cn = lambda p: unit(unit(np.asarray(p) - c0) * 0.8 + UP * 0.45)
    a0 = rng.uniform(0, math.pi)
    for i in range(ncentral):
        a = a0 + math.pi * (i + rng.uniform(-0.15, 0.15)) / ncentral
        rect = RABBIT_BOUGHS[int(rng.integers(2))]
        h = height * rng.uniform(0.93, 1.0)
        side = np.array([math.cos(a), 0, math.sin(a)])
        card(mb, rng, rng.normal(0, 0.015, 3) * np.array([1, 0, 1]), unit(UP + rng.normal(0, 0.05, 3)), side, h,
             h * (rect[2] - rect[0]) / (rect[3] - rect[1]), rect, cn)
    for i in range(npetal):
        a = a0 + 2 * math.pi * (i + rng.uniform(-0.25, 0.25)) / npetal
        out = np.array([math.cos(a), 0, math.sin(a)])
        rect = RABBIT_BOUGHS[int(rng.integers(2))]
        h = height * rng.uniform(0.78, 0.95)
        tl = math.radians(rng.uniform(16, 36))
        axis = unit(UP * math.cos(tl) + out * math.sin(tl))
        side = unit(np.cross(axis, out) + rng.normal(0, 0.3, 3) * np.array([1, 0, 1]))
        card(mb, rng, out * rng.uniform(0.01, 0.05), axis, side, h, h * (rect[2] - rect[0]) / (rect[3] - rect[1]), rect, cn,
             bend=math.radians(rng.uniform(4, 14)), bend_dir=out)
    for i, d in enumerate(sphere_dirs(rng, ncap, 25, 88)):
        rect = RABBIT_TOPS[int(rng.integers(3))]
        s = height * rng.uniform(0.42, 0.55)
        c = np.array([0, height * 0.42, 0]) + d * np.array([width * 0.3, height * 0.36, width * 0.3])
        ax = unit(d * 0.7 + UP + rng.normal(0, 0.15, 3))
        clump(mb, rng, c, ax, s, [rect], cn, cap=(i % 2 == 0), cross=1 if i % 2 == 0 else 2)
    return mb


def build_yucca(seed, rosettes, stalk=None):
    """Narrowleaf yucca. rosettes: list of (x, z, leaf length, fan cards, dry cards). Each card is a
    flat fan of stiff blades radiating from the rosette's heart. stalk: (rosette index, height)."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    for ri, (x, z, ln, nfan, ndry) in enumerate(rosettes):
        heart = np.array([x, ln * 0.16, z])
        c0 = heart - UP * ln * 0.1
        cn = lambda p, c0=c0: unit(unit(np.asarray(p) - c0) * 0.8 + UP * 0.45)

        def fan(d, length, rect, heart=heart):
            d = unit(d)
            ref = UP if abs(d[1]) < 0.9 else np.array([1.0, 0, 0])
            s0 = unit(np.cross(d, ref))
            s1 = np.cross(d, s0)
            r = rng.uniform(0, math.pi)
            side = s0 * math.cos(r) + s1 * math.sin(r)
            w = length * (rect[2] - rect[0]) / (rect[3] - rect[1])
            card(mb, rng, heart + d * 0.01, d, side, length, w, rect, cn)

        for d in sphere_dirs(rng, nfan, 6, 62):
            fan(d, ln * rng.uniform(0.86, 1.0), YUCCA_FANS[int(rng.integers(3))])
        for k in range(3):  # the upright young leaves of the heart
            fan(unit(UP + rng.normal(0, 0.16, 3)), ln * rng.uniform(0.8, 0.95), YUCCA_YOUNG)
        for d in sphere_dirs(rng, ndry, -16, 4):  # the skirt of dead leaves
            fan(d, ln * rng.uniform(0.6, 0.8), YUCCA_DRY[int(rng.integers(2))])
        if stalk and stalk[0] == ri:
            h = stalk[1]
            w = h * (YUCCA_STALK[2] - YUCCA_STALK[0]) / (YUCCA_STALK[3] - YUCCA_STALK[1])
            a0 = rng.uniform(0, math.pi)
            ax = unit(UP + rng.normal(0, 0.03, 3))
            top = heart + ax * (h * 0.6)
            cs = lambda p, top=top: unit(unit((np.asarray(p) - top) * np.array([1, 0.15, 1])) * 0.8 + UP * 0.45)
            for k in range(3):
                a = a0 + k * math.pi / 3
                card(mb, rng, heart, ax, np.array([math.cos(a), 0, math.sin(a)]), h, w, YUCCA_STALK, cs)
    return mb


PLANTS = {
    # name: (atlas, builder, triangle limit)
    "juniper_0": ("juniper", lambda: build_tree(101, 4.3, 4.0, 0.45, 3, 0.15, 10, 0.6, 9, (0.62, 0.95), 3, kink=0.09, twist=1.6, extra_twigs=2,
                                                fill=3, el=(-25, 80), tsides=5), 900),
    "juniper_1": ("juniper", lambda: build_tree(102, 2.9, 3.9, 0.3, 4, 0.11, 9, 0.55, 9, (0.58, 0.9), 2, kink=0.08, twist=1.6,
                                                spread=0.6, el=(-20, 75), fill=3, tsides=5), 900),
    "juniper_2": ("juniper", lambda: build_tree(103, 3.7, 3.3, 1.5, 2, 0.19, 7, 0.5, 9, (0.58, 0.9), 5, lean=(0.26, 0.08), kink=0.13,
                                                twist=2.6, el=(0, 80), dead_top=1.3, extra_twigs=4, fill=2), 900),
    "pinyon_0": ("pinyon", lambda: build_tree(111, 5.4, 4.4, 0.8, 1, 0.17, 13, 0.65, 8, (0.75, 1.1), 1, kink=0.06, twist=0.3,
                                              el=(-22, 85), extra_twigs=3, fill=6, vper=1.2), 900),
    "pinyon_1": ("pinyon", lambda: build_tree(112, 3.5, 3.4, 0.35, 2, 0.11, 11, 0.55, 9, (0.62, 0.95), 1, kink=0.05, twist=0.3,
                                              el=(-24, 85), extra_twigs=2, fill=5, vper=1.2), 900),
    "sage_0": ("sage", lambda: build_sage(121, 1.05, 1.35, 3, 8, 22, 3), 300),
    "sage_1": ("sage", lambda: build_sage(122, 0.68, 0.95, 3, 7, 18, 2, limb_r=0.02), 300),
    "sage_2": ("sage", lambda: build_sage(123, 1.28, 1.25, 4, 8, 19, 6, lopside=(0.12, -0.08), limb_r=0.034), 300),
    "yucca_0": ("yucca", lambda: build_yucca(131, [(0.0, 0.0, 0.46, 30, 9), (0.34, 0.12, 0.36, 22, 7), (-0.12, 0.33, 0.30, 18, 6)]), 300),
    "yucca_1": ("yucca", lambda: build_yucca(132, [(0.0, 0.0, 0.50, 44, 12)], stalk=(0, 1.15)), 300),
    "rabbitbrush_0": ("rabbitbrush", lambda: build_rabbitbrush(141, 0.86, 1.15, 3, 10, 22), 300),
}
ATLASES = ["juniper", "pinyon", "sage", "yucca", "rabbitbrush"]


def finish_plant(mb):
    """Keep every vertex on or above the ground (the base ring is at exactly y = 0)."""
    mb.verts = [(x, max(y, 0.0), z) for x, y, z in mb.verts]
    keep = []
    for i, t in enumerate(mb.tris):  # clamping can flatten a sliver: drop degenerate triangles
        p = [np.array(mb.verts[j]) for j in t]
        if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) > 1e-9:
            keep.append(i)
    mb.tris, mb.uvs, mb.nrm = [mb.tris[i] for i in keep], [mb.uvs[i] for i in keep], [mb.nrm[i] for i in keep]
    if min(v[1] for v in mb.verts) > 0:
        lo = min(v[1] for v in mb.verts)
        mb.verts = [(x, y - lo, z) for x, y, z in mb.verts]
    return mb


# ----------------------------------------------------------------------------------------------
# props: coloured geometry, one primitive per colour, no UVs
# ----------------------------------------------------------------------------------------------
class Prop:
    def __init__(self):
        self.v, self.f, self.m, self.sm, self.cols = [], [], [], [], []

    def mat(self, col):
        if col not in self.cols:
            self.cols.append(col)
        return self.cols.index(col)

    def poly(self, pts, col, away=None, smooth=False):
        """A flat polygon (may be concave). `away`: a point the face must look away from."""
        pts = [np.array(p, float) for p in pts]
        if away is not None:
            n = np.zeros(3)
            for a, b in zip(pts, pts[1:] + pts[:1]):
                n += np.cross(a, b)
            if np.dot(n, np.mean(pts, axis=0) - np.asarray(away, float)) < 0:
                pts = pts[::-1]
        i0 = len(self.v)
        self.v += [tuple(p) for p in pts]
        self.f.append(list(range(i0, i0 + len(pts))))
        self.m.append(self.mat(col))
        self.sm.append(smooth)

    def box(self, lo, hi, col, skip=()):
        (x0, y0, z0), (x1, y1, z1) = lo, hi
        c = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
        faces = {"-x": [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], "+x": [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)],
                 "-y": [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], "+y": [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
                 "-z": [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], "+z": [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]}
        for k, f in faces.items():
            if k not in skip:
                self.poly(f, col, away=c)

    def beam(self, a, b, w, h, col, up=(0, 1, 0), caps=True):
        """A w x h bar from a to b; `up` picks the direction h is measured along."""
        a, b = np.array(a, float), np.array(b, float)
        t = unit(b - a)
        u = np.array(up, float)
        u = unit(u - t * np.dot(u, t)) if abs(np.dot(u, t)) < 0.99 else unit(np.cross(t, (1, 0, 0)))
        s = np.cross(t, u)
        cs = [(-s * w - u * h) / 2, (s * w - u * h) / 2, (s * w + u * h) / 2, (-s * w + u * h) / 2]
        c = (a + b) / 2
        for i in range(4):
            j = (i + 1) % 4
            self.poly([a + cs[i], a + cs[j], b + cs[j], b + cs[i]], col, away=c)
        if caps:
            self.poly([a + o for o in cs], col, away=c)
            self.poly([b + o for o in cs], col, away=c)

    def cyl(self, a, b, ra, rb, n, col, caps=(True, True), arc=(0.0, 2 * math.pi), ref=(1, 0, 0)):
        """Smooth-shaded cylinder / cone frustum / partial pipe from a to b."""
        a, b = np.array(a, float), np.array(b, float)
        t = unit(b - a)
        r = np.array(ref, float)
        e1 = unit(r - t * np.dot(r, t)) if abs(np.dot(r, t)) < 0.99 else unit(np.cross(t, (0, 0, 1)))
        e2 = np.cross(t, e1)
        full = abs(arc[1] - arc[0] - 2 * math.pi) < 1e-6
        m = n if full else n + 1
        ang = [arc[0] + (arc[1] - arc[0]) * j / n for j in range(m)]
        i0 = len(self.v)
        for j in range(m):
            d = e1 * math.cos(ang[j]) + e2 * math.sin(ang[j])
            self.v.append(tuple(a + d * ra))
            self.v.append(tuple(b + d * rb))
        mi = self.mat(col)
        for j in range(n):
            k = (j + 1) % m
            self.f.append([i0 + 2 * j, i0 + 2 * k, i0 + 2 * k + 1, i0 + 2 * j + 1])
            self.m.append(mi)
            self.sm.append(True)
        if full:
            if caps[0] and ra > 1e-6:
                self.poly([a + (e1 * math.cos(x) + e2 * math.sin(x)) * ra for x in ang][::-1], col, away=b)
            if caps[1] and rb > 1e-6:
                self.poly([b + (e1 * math.cos(x) + e2 * math.sin(x)) * rb for x in ang], col, away=a)


def stroke_text(pr, strokes, origin, w, h, t, z, col):
    """Sign lettering: each stroke of a glyph (unit box) as a thick line with square ends."""
    for line in strokes:
        pts = [np.array([origin[0] + x * w, origin[1] + y * h]) for x, y in line]
        for a, b in zip(pts, pts[1:]):
            d = unit(np.append(b - a, 0))[:2]
            n = np.array([-d[1], d[0]]) * t / 2
            a2, b2 = a - d * t / 2, b + d * t / 2
            pr.poly([(*(a2 - n), z), (*(b2 - n), z), (*(b2 + n), z), (*(a2 + n), z)], col, away=(a[0], a[1], z - 1))
            z += 0.0003  # strokes overlap at their joints: keep them from being coplanar


GLYPHS = {
    "M": [[(0, 0), (0, 1), (0.5, 0.3), (1, 1), (1, 0)]],
    "I": [[(0.5, 0), (0.5, 1)]],
    "L": [[(0.05, 1), (0.05, 0), (0.95, 0)]],
    "E": [[(0.95, 1), (0.05, 1), (0.05, 0), (0.95, 0)], [(0.05, 0.5), (0.75, 0.5)]],
    "4": [[(0.72, 0), (0.72, 1), (0, 0.32), (1, 0.32)]],
    "7": [[(0, 1), (1, 1), (0.38, 0)]],
}


def u_channel(pr, x, z, h, col, w=0.07, d=0.035, t=0.006):
    """Steel U-channel sign post, open side to -Z, its web face at z."""
    pr.box((x - w * 0.28, 0, z - t), (x + w * 0.28, h, z), col)
    for s in (-1, 1):
        pr.beam((x + s * (w * 0.28 + d * 0.25), 0, z - d * 0.5), (x + s * (w * 0.28 + d * 0.25), h, z - d * 0.5), t, d * 1.1, col,
                up=(s * 0.45, 0, 1), caps=False)
        pr.box((x + s * w * 0.5 - (t if s > 0 else 0) - s * 0.0, 0, z - d - t), (x + s * w * 0.5 + (t if s < 0 else 0) + s * 0.012, h, z - d), col)


def prop_delineator():
    """UDOT-style flexible delineator: a white, slightly dished fibreglass-composite post 1.2 m out
    of the ground with a strip of retroreflective sheeting near the top on both faces."""
    pr = Prop()
    white, sheet, dirt, cap = "f1efe8", "c9ced2", "b9a892", "dedcd4"
    w, bow, t = 0.095, 0.010, 0.005
    xs = np.linspace(-w / 2, w / 2, 6)
    prof = [(x, bow * (1 - (2 * x / w) ** 2)) for x in xs]  # front face bows toward +Z

    def seg(y0, y1, col, lean0=0.0, lean1=0.0):
        for (xa, za), (xb, zb) in zip(prof, prof[1:]):
            pr.poly([(xa, y0, za + lean0), (xb, y0, zb + lean0), (xb, y1, zb + lean1), (xa, y1, za + lean1)], col, away=(0, (y0 + y1) / 2, -1))
            pr.poly([(xa, y0, za - t + lean0), (xb, y0, zb - t + lean0), (xb, y1, zb - t + lean1), (xa, y1, za - t + lean1)], col,
                    away=(0, (y0 + y1) / 2, 1))
        for s in (0, -1):
            x, z = prof[s]
            pr.poly([(x, y0, z + lean0), (x, y0, z - t + lean0), (x, y1, z - t + lean1), (x, y1, z + lean1)], col, away=(0, (y0 + y1) / 2, 0))

    seg(0.0, 0.14, dirt)            # splash-stained foot
    seg(0.14, 1.17, white)
    # rounded top
    top = [(x, 1.17 + 0.03 * math.sqrt(max(0.0, 1 - (2 * x / w) ** 2 * 0.75)), z) for x, z in prof]
    for (a, b), (ta, tb) in zip(zip(prof, prof[1:]), zip(top, top[1:])):
        pr.poly([(a[0], 1.17, a[1]), (b[0], 1.17, b[1]), tb, ta], white, away=(0, 1.18, -1))
        pr.poly([(a[0], 1.17, a[1] - t), (b[0], 1.17, b[1] - t), (tb[0], tb[1], tb[2] - t), (ta[0], ta[1], ta[2] - t)], white, away=(0, 1.18, 1))
        pr.poly([ta, tb, (tb[0], tb[1], tb[2] - t), (ta[0], ta[1], ta[2] - t)], cap, away=(0, 1.0, 0))
    # reflective sheeting 75 x 230 mm, both faces, following the dish
    inner = [(x, z) for x, z in prof if abs(x) < 0.04]
    inner = [(-0.0375, bow * (1 - (0.075 / w) ** 2))] + inner + [(0.0375, bow * (1 - (0.075 / w) ** 2))]
    for (xa, za), (xb, zb) in zip(inner, inner[1:]):
        pr.poly([(xa, 0.90, za + 0.0015), (xb, 0.90, zb + 0.0015), (xb, 1.13, zb + 0.0015), (xa, 1.13, za + 0.0015)], sheet, away=(0, 1, -1))
        pr.poly([(xa, 0.90, za - t - 0.0015), (xb, 0.90, zb - t - 0.0015), (xb, 1.13, zb - t - 0.0015), (xa, 1.13, za - t - 0.0015)], sheet,
                away=(0, 1, 1))
    return pr


def prop_milemarker():
    """MUTCD D10-2 reference location sign (10 x 27 in): white 'MILE' and two stacked digits on
    green with a white border, on a galvanised U-channel post; the top is at 1.52 m."""
    pr = Prop()
    green, white, back, steel, bolt = "0b6b47", "f2f1ea", "a7abad", "8b8f92", "c9cbcc"
    w, h, top = 0.254, 0.686, 1.52
    y0, zf = top - h, 0.012
    u_channel(pr, 0.0, 0.0, top - 0.04, steel)
    pr.box((-w / 2, y0, 0.0), (w / 2, top, zf), back, skip=("+z",))
    b, r = 0.012, 0.022  # border width, corner chamfer

    def outline(inset):
        x, ya, yb, c = w / 2 - inset, y0 + inset, top - inset, max(r - inset, 0.004)
        return [(-x + c, ya), (x - c, ya), (x, ya + c), (x, yb - c), (x - c, yb), (-x + c, yb), (-x, yb - c), (-x, ya + c)]

    o, i = outline(0.0), outline(b)
    for k in range(8):
        j = (k + 1) % 8
        pr.poly([(*o[k], zf), (*o[j], zf), (*i[j], zf), (*i[k], zf)], white, away=(0, 1, -1))
    pr.poly([(*p, zf) for p in i], green, away=(0, 1, -1))
    zt, x = zf + 0.004, -0.098
    for ch, cw in (("M", 0.046), ("I", 0.012), ("L", 0.034), ("E", 0.034)):
        stroke_text(pr, GLYPHS[ch], (x, top - 0.125), cw, 0.075, 0.011, zt, white)
        x += cw + 0.02
    stroke_text(pr, GLYPHS["4"], (-0.058, top - 0.37), 0.116, 0.19, 0.027, zt, white)
    stroke_text(pr, GLYPHS["7"], (-0.058, top - 0.635), 0.116, 0.19, 0.027, zt, white)
    for y in (top - 0.06, y0 + 0.06):
        pr.cyl((0, y, zf), (0, y, zf + 0.006), 0.008, 0.008, 6, bolt, caps=(False, True))
    return pr


def t_post(pr, x, h, green, white):
    """Studded steel T-post: flange on the wire side (+Z), stem behind it, white-dipped top."""
    for y0, y1, col in ((0.0, h - 0.13, green), (h - 0.13, h, white)):
        pr.box((x - 0.019, y0, 0.0), (x + 0.019, y1, 0.005), col, skip=("-y",) if y0 == 0 else ())
        pr.box((x - 0.003, y0, -0.03), (x + 0.003, y1, 0.0), col, skip=("-y", "+z") if y0 == 0 else ("+z",))
    for y in np.arange(0.06, h - 0.15, 0.057):  # the studs that hold the wire clips
        pr.poly([(x - 0.006, y, 0.005), (x + 0.006, y, 0.005), (x, y + 0.012, 0.011)], green, away=(x, y, -1))
        pr.poly([(x - 0.006, y, 0.005), (x + 0.006, y, 0.005), (x, y + 0.012, 0.011)][::-1], green, away=(x, y + 1, 0.011))


def prop_fencepost():
    """One panel of range fence: two steel T-posts 4 m apart (the far one is the next panel's first)
    and four strands of two-point barbed wire, with wire clips at the posts."""
    pr = Prop()
    green, white, wire, rust = "2f4a38", "d8d6cc", "77736c", "6b4f3c"
    h = 1.2
    for x in (0.0, 4.0):
        t_post(pr, x, h, green, white)
    rng = np.random.default_rng(77)
    for wi, y in enumerate((0.36, 0.60, 0.84, 1.08)):
        z = 0.009
        sag = 0.012 + 0.004 * wi
        xs = np.linspace(0.0, 4.0, 5)
        ys = [y - sag * (1 - (2 * x / 4.0 - 1) ** 2) for x in xs]
        for (xa, ya), (xb, yb) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
            pr.beam((xa, ya, z), (xb, yb, z), 0.005, 0.005, wire, caps=False)
        for x in np.arange(0.11, 3.95, 0.127):  # barbs: two short points twisted round the strand
            yb = y - sag * (1 - (2 * x / 4.0 - 1) ** 2)
            a = rng.uniform(0, math.pi)
            for k in range(2):
                d = np.array([0.35 if k else -0.35, math.cos(a + k * 1.6), math.sin(a + k * 1.6)])
                d = unit(d) * 0.016
                c = np.array([x, yb, z])
                n = unit(np.cross(d, (1, 0, 0))) * 0.0022
                pr.poly([c - d - n, c - d + n, c + d + n * 0.2, c + d - n * 0.2], rust if (wi + k) % 2 else wire)
        for x in (0.0, 4.0):  # clip
            pr.box((x - 0.024, y - 0.006, 0.004), (x + 0.024, y + 0.006, 0.013), wire, skip=("-z",))
    return pr


def prop_telepole():
    """A weathered wooden distribution pole, 9 m out of the ground: butt darkened by treatment, a
    2.4 m crossarm on the +Z face with flat braces, two pin insulators, a pole tag, and two
    conductors that run 20 m each way along X to their mid-span low point (poles 40 m apart)."""
    pr = Prop()
    butt, wood, grey, arm, steel, porcelain, tag, wire = "4a3b2f", "75624f", "8c7f70", "6a5a4a", "7d8083", "b8bcbb", "c4c6c6", "3c3d3f"
    hts = [0.0, 0.45, 1.3, 4.6, 8.2, 8.94]
    cols = [butt, butt, wood, wood, grey]
    rad = lambda y: 0.155 - 0.055 * y / 9.0 + (0.03 * (1 - y / 0.45) if y < 0.45 else 0.0)
    for (ya, yb), col in zip(zip(hts, hts[1:]), cols):
        pr.cyl((0, ya, 0), (0, yb, 0), rad(ya), rad(yb), 10, col, caps=(False, False))
    pr.cyl((0, 8.94, 0), (0.0, 9.0, 0.0), rad(8.94), rad(9.0) * 0.55, 10, grey, caps=(False, True))  # weathered, domed top
    # checks (drying cracks) down the shaft
    rng = np.random.default_rng(9)
    for k in range(5):
        a, y0 = rng.uniform(0, 2 * math.pi), rng.uniform(1.4, 6.0)
        ln = rng.uniform(1.0, 2.2)
        d = np.array([math.cos(a), 0, math.sin(a)])
        s = np.array([-d[2], 0, d[0]])
        p0, p1 = d * (rad(y0) + 0.002) + UP * y0, d * (rad(y0 + ln) + 0.002) + UP * (y0 + ln)
        pm = (p0 + p1) / 2
        pr.poly([p0, pm + s * 0.007, p1, pm - s * 0.007], butt, away=(0, pm[1], 0))
    ya = 8.25  # crossarm
    zc = rad(ya) + 0.045
    pr.box((-0.045, ya - 0.057, zc - 0.045 - 1.2 + 1.2), (0.045, ya + 0.057, zc + 0.045), arm)  # gain block against the pole
    pr.beam((0, ya, -1.2), (0, ya, 1.2), 0.092, 0.115, arm)
    # the arm runs along Z (across the line); it sits on the +X face of the pole
    for s in (-1, 1):  # flat steel braces
        pr.beam((0.05, ya - 0.03, s * 0.66), (rad(7.6) + 0.004, 7.6, s * 0.03), 0.032, 0.006, steel, up=(1, 0, 0))
    pr.cyl((-0.2, ya, 0), (0.07, ya, 0), 0.01, 0.01, 6, steel)  # through bolt
    wires = []
    for s in (-1, 1):  # pin insulators
        z = s * 1.05
        y = ya + 0.0575
        pr.cyl((0, y, z), (0, y + 0.10, z), 0.011, 0.011, 6, steel, caps=(False, False))
        pr.cyl((0, y + 0.075, z), (0, y + 0.10, z), 0.050, 0.044, 8, porcelain, caps=(True, False))
        pr.cyl((0, y + 0.10, z), (0, y + 0.125, z), 0.030, 0.030, 8, porcelain, caps=(True, False))
        pr.cyl((0, y + 0.125, z), (0, y + 0.150, z), 0.040, 0.036, 8, porcelain, caps=(True, False))
        pr.cyl((0, y + 0.150, z), (0, y + 0.172, z), 0.036, 0.016, 8, porcelain, caps=(False, True))
        wires.append((y + 0.112, z + s * 0.034))
    for y, z in wires:  # conductors: parabola with its low point at mid-span (x = +-20)
        sag, n = 0.55, 8
        for sx in (-1, 1):
            xs = [20.0 * (i / n) for i in range(n + 1)]
            pts = [(sx * x, y - sag * (1 - ((20.0 - x) / 20.0) ** 2), z) for x in xs]
            for a, b in zip(pts, pts[1:]):
                pr.beam(a, b, 0.014, 0.014, wire, caps=False)
    pr.box((-0.04, 1.62, rad(1.65) - 0.003), (0.04, 1.70, rad(1.65) + 0.004), tag)  # pole number tag
    pr.cyl((0.0, 0.0, -rad(0) - 0.012), (0.0, 2.6, -rad(2.6) - 0.012), 0.012, 0.012, 5, steel, caps=(False, True))  # ground-wire moulding
    return pr


def prop_sign_fall():
    """30 in yellow diamond warning sign with a falling-rocks pictogram (cliff, tumbling boulders,
    debris on the road), black border, on a galvanised square steel post; 2.4 m to the top corner."""
    pr = Prop()
    yellow, black, back, steel, bolt = "f6c20e", "1b1b1c", "a7abad", "8b8f92", "c9cbcc"
    half = 0.762 / math.sqrt(2)
    cy, zf = 2.4 - half, 0.030
    pr.beam((0, 0, 0), (0, cy + 0.30, 0), 0.051, 0.051, steel)
    pr.box((-0.03, cy - 0.30, 0.0255), (0.03, cy + 0.30, zf - 0.003), steel)  # mounting bracket strip

    def outline(inset, c):
        d = half - inset * math.sqrt(2)
        pts = []
        for k in range(4):
            a = k * math.pi / 2
            corner = np.array([math.cos(a), math.sin(a)]) * d
            for s in (-1, 1):
                t = np.array([math.cos(a + s * 3 * math.pi / 4), math.sin(a + s * 3 * math.pi / 4)])
                pts.append(corner + t * c * (1.0 if s < 0 else 1.0))
            pts[-2], pts[-1] = corner + np.array([math.cos(a - 3 * math.pi / 4), math.sin(a - 3 * math.pi / 4)]) * c, \
                corner + np.array([math.cos(a + 3 * math.pi / 4), math.sin(a + 3 * math.pi / 4)]) * c
        return pts

    P = lambda p, z=zf: (p[0], cy + p[1], z)
    o, b0, b1 = outline(0.0, 0.045), outline(0.013, 0.036), outline(0.032, 0.022)
    n = len(o)
    for k in range(n):
        j = (k + 1) % n
        pr.poly([P(o[k]), P(o[j]), P(b0[j]), P(b0[k])], yellow, away=(0, cy, -1))
        pr.poly([P(b0[k]), P(b0[j]), P(b1[j]), P(b1[k])], black, away=(0, cy, -1))
    pr.poly([P(p) for p in b1], yellow, away=(0, cy, -1))
    pr.poly([P(p, zf - 0.003) for p in o], back, away=(0, cy, 1))
    for k in range(n):
        j = (k + 1) % n
        pr.poly([P(o[k]), P(o[j]), P(o[j], zf - 0.003), P(o[k], zf - 0.003)], back, away=(0, cy, zf))
    zp = zf + 0.005
    cliff = [(-0.275, -0.125), (-0.262, 0.10), (-0.225, 0.165), (-0.178, 0.205), (-0.150, 0.150), (-0.128, 0.155),
             (-0.105, 0.075), (-0.085, 0.060), (-0.070, -0.010), (-0.040, -0.035), (-0.020, -0.100), (0.0, -0.125)]
    pr.poly([P(p, zp) for p in cliff], black, away=(0, cy, -1))
    pr.poly([P(p, zp) for p in [(-0.275, -0.150), (0.255, -0.150), (0.255, -0.125), (-0.275, -0.125)]], black, away=(0, cy, -1))
    rng = np.random.default_rng(5)
    for (x, y, r, m) in ((-0.035, 0.150, 0.040, 6), (0.060, 0.085, 0.052, 7), (0.030, -0.005, 0.030, 5), (0.150, 0.005, 0.040, 6),
                         (0.105, -0.085, 0.040, 6), (0.205, -0.100, 0.026, 5), (0.130, 0.105, 0.016, 5), (-0.010, 0.060, 0.014, 5)):
        a0 = rng.uniform(0, 6.28)
        pts = [(x + math.cos(a0 + 6.283 * k / m) * r * rng.uniform(0.78, 1.1), y + math.sin(a0 + 6.283 * k / m) * r * rng.uniform(0.78, 1.1))
               for k in range(m)]
        pr.poly([P(p, zp) for p in pts], black, away=(0, cy, -1))
    for y in (cy - 0.2, cy + 0.2):
        pr.cyl((0, y, zf), (0, y, zf + 0.007), 0.009, 0.009, 6, bolt, caps=(False, True))
    return pr


def prop_cattleguard():
    """A 7 m x 2.4 m cattle guard: twelve steel pipe rails across the road, flush at y = 0, over a
    shallow dark pit on cross beams, in a steel frame, with a painted pipe wing at each end."""
    pr = Prop()
    worn, rail, frame, beam, pit, paint, concrete = "9a968e", "5f554c", "4c4640", "3a332e", "262220", "c79a1e", "9b958a"
    L, W = 7.0, 2.4
    xa, xb = -L / 2 + 0.06, L / 2 - 0.06
    pr.poly([(xa, -0.10, -W / 2 + 0.06), (xb, -0.10, -W / 2 + 0.06), (xb, -0.10, W / 2 - 0.06), (xa, -0.10, W / 2 - 0.06)], pit, away=(0, -1, 0))
    r = 0.05
    for i in range(12):
        z = -1.1 + 0.2 * i
        c0, c1 = (xa, -r, z), (xb, -r, z)
        # pipe top half: the crown is polished by tyres, the flanks are rusty
        pr.cyl(c0, c1, r, r, 2, worn, arc=(math.radians(55), math.radians(125)), ref=(0, 0, 1))
        pr.cyl(c0, c1, r, r, 2, rail, arc=(math.radians(-10), math.radians(55)), ref=(0, 0, 1))
        pr.cyl(c0, c1, r, r, 2, rail, arc=(math.radians(125), math.radians(190)), ref=(0, 0, 1))
    for x in np.linspace(-2.8, 2.8, 5):  # cross beams under the rails
        pr.box((x - 0.05, -0.10, -W / 2 + 0.06), (x + 0.05, -0.052, W / 2 - 0.06), beam, skip=("-y", "-z", "+z"))
    for s in (-1, 1):  # frame: steel angle along the road edges, concrete sills at the ends
        z0, z1 = sorted((s * (W / 2 - 0.06), s * W / 2))
        pr.box((-L / 2, -0.10, z0), (L / 2, 0.0, z1), frame, skip=("-y",))
        x0, x1 = sorted((s * (L / 2 - 0.06), s * L / 2))
        pr.box((x0, -0.10, -W / 2 + 0.06), (x1, 0.0, W / 2 - 0.06), frame, skip=("-y", "-z", "+z"))
    for s in (-1, 1):  # wings: a pipe panel beside each end so stock cannot walk round
        x = s * (L / 2 + 0.07)
        pr.box((x - 0.11, -0.10, -W / 2), (x + 0.11, 0.02, W / 2), concrete, skip=("-y",))
        for z in (-W / 2 + 0.06, W / 2 - 0.06):
            pr.cyl((x, 0.02, z), (x, 1.15, z), 0.038, 0.038, 6, paint, caps=(False, True))
        for y in (0.30, 0.68, 1.06):
            pr.cyl((x, y, -W / 2 + 0.06), (x, y, W / 2 - 0.06), 0.027, 0.027, 6, paint, caps=(False, False))
        pr.cyl((x, 0.30, 0.0), (x, 1.06, 0.0), 0.022, 0.022, 6, paint, caps=(False, False))
    return pr


PROPS = {"delineator": prop_delineator, "milemarker": prop_milemarker, "fencepost": prop_fencepost,
         "telepole": prop_telepole, "sign_fall": prop_sign_fall, "cattleguard": prop_cattleguard}


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def export_prop(name, pr):
    import bpy
    bp.reset_scene()
    me = bpy.data.meshes.new(name)
    me.from_pydata([(p[0], -p[2], p[1]) for p in pr.v], [], pr.f)
    for col in pr.cols:
        mat = bpy.data.materials.new("c_" + col)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        lin = [srgb_to_linear(int(col[i:i + 2], 16) / 255.0) for i in (0, 2, 4)]
        bsdf.inputs["Base Color"].default_value = (*lin, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.8
        me.materials.append(mat)
    me.polygons.foreach_set("material_index", pr.m)
    me.polygons.foreach_set("use_smooth", pr.sm)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    path = os.path.join(MODEL_DIR, name + ".glb")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_image_format="NONE", export_yup=True,
                              export_texcoords=False, export_normals=True, export_tangents=False,
                              export_materials="EXPORT", export_animations=False, export_skins=False,
                              export_morph=False, export_cameras=False, export_lights=False, export_extras=False)
    print("wrote", path)


# ----------------------------------------------------------------------------------------------
# check
# ----------------------------------------------------------------------------------------------
CTYPE = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def load_glb(path):
    d = open(path, "rb").read()
    n = struct.unpack_from("<I", d, 12)[0]
    j = json.loads(d[20:20 + n])
    off = 20 + n
    m = struct.unpack_from("<I", d, off)[0]
    return j, d[off + 8:off + 8 + m]


def accessor(j, b, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    k = NCOMP[a["type"]]
    return np.frombuffer(b, CTYPE[a["componentType"]], a["count"] * k, o).reshape(a["count"], k)


def check():
    bad = []

    def ok(cond, what):
        if not cond:
            bad.append(what)
            print("   FAIL:", what)

    for atlas in ATLASES:
        for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png"):
            p = os.path.join(TEX, atlas + suf)
            ok(os.path.exists(p) and Image.open(p).size == (SIZE, SIZE), "texture " + atlas + suf)
        a = np.asarray(Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB"))
        m = np.asarray(Image.open(os.path.join(TEX, atlas + "_mask.png")).convert("L")) >= 128
        print("%-12s opaque %5.1f%%  albedo sRGB mean %s  baseColorFactor %s" % (
            atlas, 100 * m.mean(), a[m].mean(0).round().astype(int), np.round(atlas_mean_linear(atlas), 4).tolist()))
    for name in list(PLANTS) + list(PROPS):
        plant = name in PLANTS
        j, b = load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        ok(len(j["meshes"]) == 1, name + ": one mesh")
        ok(len(j["nodes"]) == 1 and not any(k in j["nodes"][0] for k in ("translation", "rotation", "scale", "matrix")),
           name + ": single node without transform")
        for k in ("images", "textures", "samplers", "skins", "animations"):
            ok(not j.get(k), name + ": no " + k)
        prims = j["meshes"][0]["primitives"]
        tris, lo, hi = 0, np.full(3, 1e9), np.full(3, -1e9)
        for pr in prims:
            ok(sorted(pr["attributes"]) == (["NORMAL", "POSITION", "TEXCOORD_0"] if plant else ["NORMAL", "POSITION"]),
               name + ": attributes %s" % sorted(pr["attributes"]))
            pos, nrm = accessor(j, b, pr["attributes"]["POSITION"]), accessor(j, b, pr["attributes"]["NORMAL"])
            idx = accessor(j, b, pr["indices"]).ravel()
            tris += len(idx) // 3
            lo, hi = np.minimum(lo, pos.min(0)), np.maximum(hi, pos.max(0))
            ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, name + ": unit normals")
            t = pos[idx.reshape(-1, 3)].astype(np.float64)
            ok((np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-12).all(), name + ": no degenerate triangles")
            if plant:
                uv = accessor(j, b, pr["attributes"]["TEXCOORD_0"])
                ok(uv.min() >= 0 and uv.max() <= 1, name + ": uv range %g..%g" % (uv.min(), uv.max()))
        ok(-0.12 < lo[1] < 0.12, name + ": lowest point %.3f" % lo[1])
        if plant:
            atlas, _, limit = PLANTS[name]
            ok(len(prims) == 1, name + ": one primitive")
            ok(tris <= limit, name + ": triangles %d <= %d" % (tris, limit))
            ok(len(j["materials"]) == 1 and j["materials"][0]["name"] == "plant:" + atlas, name + ": material name")
            pbr = j["materials"][0].get("pbrMetallicRoughness", {})
            bcf = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1]))
            ok(np.abs(bcf[:3] - atlas_mean_linear(atlas)).max() < 2e-3 and bcf[3] == 1, name + ": baseColorFactor")
            ok("baseColorTexture" not in pbr, name + ": no texture reference")
        else:
            ok(len(prims) == len(j["materials"]), name + ": one primitive per colour")
            ok(all(m["name"].startswith("c_") for m in j["materials"]), name + ": colour materials")
        print("%-14s tris %5d  prims %2d  min %s  max %s" % (name, tris, len(prims), lo.round(2).tolist(), hi.round(2).tolist()))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def plant_material(mat, atlas, cache={}):
    """Atlas material for Cycles: cut-out by the mask, DirectX normal map, 50 % translucency."""
    import bpy
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    def tex(suffix, srgb):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(os.path.join(TEX, atlas + suffix), check_existing=True)
        if not srgb:
            n.image.colorspace_settings.name = "Non-Color"
        return n
    alb = tex("_albedo.jpg", True)
    nt.links.new(alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex("_rough.jpg", False).outputs["Color"], bsdf.inputs["Roughness"])
    sep, comb, inv = nt.nodes.new("ShaderNodeSeparateColor"), nt.nodes.new("ShaderNodeCombineColor"), nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(tex("_normal.png", False).outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs[0], comb.inputs[0])
    nt.links.new(sep.outputs[1], inv.inputs[1])  # DirectX -> OpenGL green
    nt.links.new(inv.outputs[0], comb.inputs[1])
    nt.links.new(sep.outputs[2], comb.inputs[2])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(comb.outputs[0], nm.inputs["Color"])
    # Cycles blacks out a card whose bent normal leaves the hemisphere of its face (the game lights by
    # N.L alone), so the preview shades with the bent normal pulled part of the way back to the face normal.
    geo, add, nz = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeVectorMath"), nt.nodes.new("ShaderNodeVectorMath")
    nz.operation = "NORMALIZE"
    nt.links.new(nm.outputs["Normal"], add.inputs[0])
    sc_ = nt.nodes.new("ShaderNodeVectorMath")
    sc_.operation = "SCALE"
    sc_.inputs["Scale"].default_value = 0.12
    nt.links.new(geo.outputs["True Normal"], sc_.inputs[0])
    nt.links.new(sc_.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], nz.inputs[0])
    nt.links.new(nz.outputs[0], bsdf.inputs["Normal"])
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.5
    nt.links.new(tex("_mask.png", False).outputs["Color"], gt.inputs[0])
    tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(alb.outputs["Color"], tr.inputs["Color"])
    nt.links.new(nz.outputs[0], tr.inputs["Normal"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.5
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    cut = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(gt.outputs[0], cut.inputs[0])
    nt.links.new(clear.outputs[0], cut.inputs[1])
    nt.links.new(mix.outputs[0], cut.inputs[2])
    nt.links.new(cut.outputs[0], out.inputs["Surface"])


def load_model(name, x=0.0, y=0.0, rot=0.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.location.x += x
        ob.location.y += y
        ob.rotation_mode = "XYZ"
        ob.rotation_euler.z += rot
        if name in PLANTS:
            for m in ob.data.materials:
                plant_material(m, PLANTS[name][0])
    bpy.context.view_layer.update()
    return obs


def stage(res, samples=48, hole=None):
    """Red-desert ground (with a rectangular `hole` (centre x, half x, half y) for the cattle guard's pit), sky
    and a high sun; returns the scene."""
    import bpy
    sc = bpy.context.scene
    if hole:
        cx, hx, hy, far = hole[0], hole[1], hole[2], 300.0
        me = bpy.data.meshes.new("ground")
        me.from_pydata([(-far, -far, 0), (far, -far, 0), (far, far, 0), (-far, far, 0), (cx - hx, -hy, 0), (cx + hx, -hy, 0), (cx + hx, hy, 0), (cx - hx, hy, 0)],
                       [], [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        ob = bpy.data.objects.new("ground", me)
        sc.collection.objects.link(ob)
        bpy.context.view_layer.objects.active = ob
    else:
        bpy.ops.mesh.primitive_plane_add(size=600)
    gmat = bpy.data.materials.new("ground")
    gmat.use_nodes = True
    gb = gmat.node_tree.nodes["Principled BSDF"]
    gb.inputs["Base Color"].default_value = (0.42, 0.20, 0.12, 1)  # Entrada / Moenkopi red sand
    gb.inputs["Roughness"].default_value = 0.95
    bpy.context.object.data.materials.append(gmat)
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.50, 0.68, 0.98, 1)
    bg.inputs[1].default_value = 1.0
    sc.world = world
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 2.8
    sun.data.angle = math.radians(2)
    sun.rotation_euler = (math.radians(50), 0, math.radians(-35))
    sc.collection.objects.link(sun)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.seed = 1
    sc.cycles.transparent_max_bounces = 96  # many cut-out cards deep
    sc.cycles.max_bounces = 16
    try:
        sc.cycles.use_denoising = True
    except Exception:
        pass
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.image_settings.file_format = "PNG"
    return sc


def aim(sc, lo, hi, az, el, lens=50, fill=0.88):
    import bpy
    from mathutils import Vector
    lo, hi = Vector(lo), Vector(hi)
    ctr, rad = (lo + hi) / 2, (hi - lo).length / 2
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = lens
    cam.data.clip_end = 2000
    aspect = sc.render.resolution_x / sc.render.resolution_y
    fov = 2 * math.atan(18.0 / lens) / max(1.0, 1.0 / aspect) if aspect >= 1 else 2 * math.atan(18.0 / lens * aspect)
    dist = rad / math.sin(fov / 2) * fill
    a, e = math.radians(az), math.radians(el)
    cam.location = ctr + Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))) * dist
    cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam


def bounds(obs):
    from mathutils import Vector
    pts = [o.matrix_world @ Vector(c) for o in obs for c in o.bound_box]
    return [min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)]


def human(x, y):
    """A 1.8 m figure with a 1.8 m ranging pole banded every 30 cm."""
    import bpy

    def box(lo, hi, col):
        bpy.ops.mesh.primitive_cube_add(size=1, location=[(a + b) / 2 for a, b in zip(lo, hi)])
        ob = bpy.context.object
        ob.scale = [b - a for a, b in zip(lo, hi)]
        m = bpy.data.materials.new("h")
        m.use_nodes = True
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*col, 1)
        ob.data.materials.append(m)
    skin, shirt, jeans = (0.45, 0.30, 0.22), (0.10, 0.22, 0.45), (0.06, 0.07, 0.12)
    for s in (-1, 1):
        box((x + s * 0.11 - 0.07, y - 0.08, 0), (x + s * 0.11 + 0.07, y + 0.08, 0.88), jeans)
        box((x + s * 0.27 - 0.045, y - 0.05, 0.80), (x + s * 0.27 + 0.045, y + 0.05, 1.44), shirt)
    box((x - 0.21, y - 0.11, 0.88), (x + 0.21, y + 0.11, 1.48), shirt)
    box((x - 0.05, y - 0.05, 1.48), (x + 0.05, y + 0.05, 1.56), skin)
    box((x - 0.095, y - 0.10, 1.56), (x + 0.095, y + 0.10, 1.80), skin)
    for k in range(6):
        box((x + 0.50, y - 0.02, 0.3 * k), (x + 0.54, y + 0.02, 0.3 * (k + 1)), (0.8, 0.05, 0.03) if k % 2 == 0 else (0.9, 0.9, 0.9))


def render_one(name):
    import bpy
    bp.reset_scene()
    obs = load_model(name)
    sc = stage((640, 640), hole=(0.0, 3.5, 1.2) if name == "cattleguard" else None)
    lo, hi = bounds(obs)
    if name == "telepole":  # frame the pole, not its 40 m of wire
        lo, hi = [-2.0, -1.4, 0.0], [2.0, 1.4, 9.0]
    if name == "fencepost":
        aim(sc, lo, hi, -78, 8, fill=0.95)
    elif name == "cattleguard":
        aim(sc, lo, hi, -58, 26, fill=0.9)
    elif name in PROPS:
        aim(sc, lo, hi, -66, 5, fill=1.08)
    else:
        aim(sc, lo, hi, -58, 9 if PLANTS[name][0] in ("juniper", "pinyon") else 16)
    sc.render.filepath = os.path.join(PREV, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(names, out, gap, res, el=4.0, lens=85, crop=None):
    import bpy
    bp.reset_scene()
    x, all_obs, hole = 0.0, [], None
    human(x, 0.0)
    x += 1.2
    for name in names:
        j, b = load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        lo = np.min([j["accessors"][p["attributes"]["POSITION"]]["min"] for p in j["meshes"][0]["primitives"]], axis=0)
        hi = np.max([j["accessors"][p["attributes"]["POSITION"]]["max"] for p in j["meshes"][0]["primitives"]], axis=0)
        if crop and name in crop:
            lo[0], hi[0] = crop[name]
        x += -lo[0] + gap
        all_obs += load_model(name, x=x)
        if name == "cattleguard":
            hole = (x, 3.5, 1.2)
        x += hi[0]
    sc = stage(res, samples=40, hole=hole)
    lo, hi = bounds(all_obs)
    aim(sc, [-0.6, -1.0, 0.0], [x + 0.3, 1.0, hi[2]], -90, el, lens=lens, fill=1.0)
    sc.render.filepath = os.path.join(PREV, out)
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


# Solid far twins (superseded by tools/plants/textured_far.py, which keeps
# the near model's atlas and cards): a few solid triangles in the near model's place and size, for
# beyond the game's full-detail range. Coloured roughly here; match_far.py
# then gives them the near model's atlas hue.
FAR_COLS = {"juniper": ("5f6a45", "5a4636"), "pinyon": ("44532f", "5a4636"), "sage": ("8a9378", "5d5446"),
            "yucca": ("8d9a55", "6b6440"), "rabbitbrush": ("a8a04a", "6f6a45")}


def far_twin(name):
    j, b = load_glb(os.path.join(MODEL_DIR, name + ".glb"))
    pos = np.vstack([accessor(j, b, pr["attributes"]["POSITION"]) for m in j["meshes"] for pr in m["primitives"]])
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    c = (lo + hi) / 2
    h = hi[1]
    leaf, wood = FAR_COLS[PLANTS[name][0]]
    pr = Prop()

    def lobe(cx, cz, y0, ym, y1, rx, rz):
        eq = [(cx + rx, ym, cz), (cx, ym, cz + rz), (cx - rx, ym, cz), (cx, ym, cz - rz)]
        for i in range(4):
            a, b2 = eq[i], eq[(i + 1) % 4]
            pr.poly([a, b2, (cx, y1, cz)], leaf, away=(cx, ym, cz))
            pr.poly([b2, a, (cx, y0, cz)], leaf, away=(cx, ym, cz))
    rx, rz = (hi[0] - lo[0]) / 2, (hi[2] - lo[2]) / 2
    rng = np.random.default_rng(abs(hash(name)) % 1000)

    def crown(y0, y1, yr, sides, k):
        """A rounded, slightly irregular crown: a point below, two rings, a point on top."""
        rings = []
        for yy, f in ((y0 + (y1 - y0) * 0.3, 0.95), (y0 + (y1 - y0) * 0.68, 0.78)):
            ring = []
            for j in range(sides):
                t = 2 * math.pi * (j + 0.5 * (len(rings))) / sides
                w = f * (0.85 + 0.3 * rng.random())
                ring.append((c[0] + math.cos(t) * rx * w * k, yy + (rng.random() - 0.5) * 0.08 * (y1 - y0), c[2] + math.sin(t) * rz * w * k))
            rings.append(ring)
        mid = (c[0], (y0 + y1) / 2, c[2])
        bot, top = (c[0], y0, c[2]), (c[0], y1, c[2])
        for j in range(sides):
            a0, a1 = rings[0][j], rings[0][(j + 1) % sides]
            b0, b1 = rings[1][j], rings[1][(j + 1) % sides]
            pr.poly([a1, a0, bot], leaf, away=mid)
            pr.poly([a0, a1, b0], leaf, away=mid)
            pr.poly([a1, b1, b0], leaf, away=mid)
            pr.poly([b0, b1, top], leaf, away=mid)
    if name.startswith(("juniper", "pinyon")):
        r = 0.06 * h ** 0.5
        base = [(c[0] + r * math.cos(t), 0.0, c[2] + r * math.sin(t)) for t in (0.0, 2.1, 4.2)]
        for i in range(3):
            a, b2 = base[i], base[(i + 1) % 3]
            pr.poly([a, b2, (b2[0], 0.45 * h, b2[2]), (a[0], 0.45 * h, a[2])], wood, away=(c[0], 0.2 * h, c[2]))
        crown(0.25 * h, h, 0.55 * h, 6, 1.0)   # 24 triangles, and the trunk's 6
    else:
        crown(0.02, h, 0.45 * h, 5, 0.95)      # 20
    return pr


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS or a in PROPS]
    atl = [a for a in args if a in ATLASES] or ATLASES  # an atlas name narrows `textures`
    what = {a for a in args if a not in names and a not in ATLASES and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "props", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names
    if "textures" in what:
        for a in atl:
            {"sage": build_sage_textures, "yucca": build_yucca_textures, "rabbitbrush": build_rabbitbrush_textures}.get(
                a, lambda a=a: build_tree_textures(a))()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name):
                mb = finish_plant(fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget")
                bp.export_model(name, atlas, mb)
    if "props" in what:
        for name, fn in PROPS.items():
            if sel(name):
                export_prop(name, fn())
    if "far" in what:
        for name in PLANTS:
            if sel(name):
                export_prop(name + "_far", far_twin(name))
        print("(the game's twins are textured_far.py's: run it after this to replace these solid ones)")
    if "check" in what and not check():
        sys.exit(1)
    if "previews" in what:
        for name in list(PLANTS) + list(PROPS):
            if sel(name) and not (names == [] and "lineup" in args):
                render_one(name)
        if not names or "lineup" in args:
            render_lineup(list(PLANTS), "utah_lineup.png", 0.35, (2400, 640))
            render_lineup(list(PROPS), "utah_props.png", 0.5, (2000, 900), crop={"telepole": (-1.0, 1.0)})


if __name__ == "__main__":
    main()
