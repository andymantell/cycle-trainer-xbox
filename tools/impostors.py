#!/usr/bin/env python3
"""Impostors: pictures of each tree to stand in for it far off.

Each textured tree in game/assets/models (a plant atlas, at least
MIN_HEIGHT tall, not a "_mid" or "_far" twin nor a trunk's bole) is drawn, without light, from AZIMUTHS
bearings round it at each of ELEVATIONS heights above it, into a frame of
FRAME x FRAME pixels (supersampled SS x SS). Each frame holds:

    albedo  the colour the near tree's leaves and bark have in the game
            (the atlas texel times the vertex colour over the atlas's
            mean, as world_ps.hlsl's plantMaterial), cut-out in alpha
    normal  the surface's own normal in the model's space, normal-mapped
            as the game does it; alpha: how open to the sky it is
            (crowns are dark inside and underneath)

The frames of one tree are a layer of two texture arrays (frames side by
side by bearing, a row per elevation), written as DDS beside the other
materials with impostors.json saying which layer is which tree and the
square each frame covers (its centre and size, in the model's space):

    impostor_albedo.dds  BC3 sRGB
    impostor_normal.dds  BC3

The game draws a far-off tree as one square facing the camera through
that centre, picking the frames nearest the way it is seen from
(world_vs.hlsl, world_ps.hlsl; the shadow maps' see it from the sun).

Run by tools/materials.py (build_impostors -> build): each tree baked on
its own process, and kept in materials.py's cache under a hash of its
model, the atlases it uses and these two scripts, so a run bakes only the
trees whose inputs changed. On its own (no cache) it also writes
previews:  python3 tools/impostors.py --out /tmp/imp --preview /tmp/imp/png [--only sakura_0]
"""
import argparse
import json
import math
import os
import struct
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "game", "assets", "models")
PLANTS = os.path.join(ROOT, "game", "assets", "plants")

AZIMUTHS = 8
ELEVATIONS = [0.0, 22.5, 45.0]  # degrees above the tree (world_ps.hlsl's kImpElevStep)
FRAME = 128
SS = 3
MIN_HEIGHT = 2.0
# Atlases that are not plants: the rider, the bike, the houses' walls and roofs.
NOT_PLANTS = {"rider", "bike", "rider2", "bike2", "chalet", "adobe", "cabin", "cottage", "cottage_spring", "cottage_white", "croft", "fjordhouse_0", "fjordhouse_1", "fjordhouse_2", "farmhouse", "mas_0", "mas_1", "minka_0", "minka_1", "villa", "dunehouse", "seaside", "shrine", "longhouse", "rondavel", "masonry", "timber", "cornish"}
# Nor are these (animals, buildings, the trail's furniture): scenery.cpp asks for a picture only of what sways.
NOT_TREES = {"safari", "camel", "deer", "reindeer", "sheep", "churches", "farmprops", "ruins", "trailprops", "torii", "lapgear"}
ATLAS_SIZE = 1024
# The Xbox gives a mipmapped texture array the memory of the next power of two of layers: at 533 (every "_mid" twin,
# bole and giraffe had one) the two arrays took 1.4 GB, 700 MB more than at 503.
MOST = 256


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


# --- glTF (as core/meshes.cpp loadPart reads it) ---------------------------------

COMP = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path):
    d = open(path, "rb").read()
    js, bin_ = None, b""
    off = 12
    while off < len(d):
        length, kind = struct.unpack("<II", d[off:off + 8])
        chunk = d[off + 8:off + 8 + length]
        if kind == 0x4E4F534A:
            js = json.loads(chunk)
        elif kind == 0x004E4942:
            bin_ = chunk
        off += 8 + length
    return js, bin_


def accessor(js, bin_, i):
    a = js["accessors"][i]
    fmt, size = COMP[a["componentType"]]
    n = NCOMP[a["type"]]
    count = a["count"]
    bv = js["bufferViews"][a["bufferView"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", 0) or size * n
    dt = np.dtype(fmt).newbyteorder("<")
    raw = np.frombuffer(bin_, np.uint8, count=stride * (count - 1) + size * n, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(count, size * n), strides=(stride, 1))
    out = np.ascontiguousarray(rows).view(dt).reshape(count, n).astype(np.float64)
    if a.get("normalized") and fmt != "f":
        out = out / float(np.iinfo(dt).max)
        out = np.maximum(out, -1.0)
    return out


def quat_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def local_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], np.float64).reshape(4, 4).T
    m = np.eye(4)
    s = node.get("scale", [1, 1, 1])
    m[:3, :3] = quat_matrix(node.get("rotation", [0, 0, 0, 1])) * np.array(s)[None, :]
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def to_srgb_byte(f):
    """A material's base colour factor as the game stores it in a vertex: (byte)(f * 255) to sRGB."""
    lin = int(f * 255) / 255.0
    s = lin * 12.92 if lin <= 0.0031308 else 1.055 * lin ** (1 / 2.4) - 0.055
    return min(max(int(round(s * 255)), 0), 255)


def load_model(name, atlases):
    """Triangles as (pos[n,3,3], nrm[n,3,3] or None, uv[n,3,2] or None, atlas index or -1, colour (linear rgb))."""
    js, bin_ = read_glb(os.path.join(MODELS, name + ".glb"))
    nodes = js.get("nodes", [])
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i

    def world(i):
        m = local_matrix(nodes[i])
        while i in parent:
            i = parent[i]
            m = local_matrix(nodes[i]) @ m
        return m

    prims = []
    for i, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        m = world(i)
        turn = m[:3, :3]
        for p in js["meshes"][node["mesh"]]["primitives"]:
            if p.get("mode", 4) != 4:
                continue
            at = p["attributes"]
            if "POSITION" not in at:
                continue
            pos = accessor(js, bin_, at["POSITION"]) @ m[:3, :3].T + m[:3, 3]
            idx = accessor(js, bin_, p["indices"]).astype(np.int64)[:, 0] if "indices" in p else np.arange(len(pos))
            idx = idx[:len(idx) // 3 * 3].reshape(-1, 3)
            mat = js["materials"][p["material"]] if "material" in p else {}
            mname = mat.get("name", "")
            atlas = atlases.get(mname[6:], -1) if mname.startswith("plant:") else -1
            f = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])
            col = np.array([(to_srgb_byte(f[k]) / 255.0) ** 2.2 for k in range(3)])
            textured = atlas >= 0 and "NORMAL" in at and "TEXCOORD_0" in at
            nrm = uv = None
            if textured:
                n = accessor(js, bin_, at["NORMAL"]) @ turn.T
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
                nrm = n[idx]
                uv = accessor(js, bin_, at["TEXCOORD_0"])[idx]
            prims.append((pos[idx], nrm, uv, atlas if textured else -1, col))
    return prims


# --- the atlases ------------------------------------------------------------------

class Atlas:
    def __init__(self, name, spec):
        tex = os.path.normpath(os.path.join(PLANTS, spec.get("dir", "textures")))

        def load(file, mode):
            img = Image.open(os.path.join(tex, file)).convert(mode)
            if img.size != (ATLAS_SIZE, ATLAS_SIZE):
                img = img.resize((ATLAS_SIZE, ATLAS_SIZE), Image.LANCZOS)
            a = np.asarray(img, dtype=np.float32) / 255.0
            return a if a.ndim == 3 else a[:, :, None]

        self.albedo = srgb_to_linear(load(name + "_albedo.jpg", "RGB"))
        mask = os.path.join(tex, name + "_mask.png")
        self.mask = load(name + "_mask.png", "L")[:, :, 0] if os.path.exists(mask) else np.ones((ATLAS_SIZE, ATLAS_SIZE), np.float32)
        nxy = load(name + "_normal.png", "RGB")[:, :, :2] * 2 - 1
        self.normal = np.concatenate([nxy, np.sqrt(np.clip(1 - (nxy ** 2).sum(axis=2, keepdims=True), 0, 1))], axis=2)
        ao = os.path.join(tex, name + "_ao.png")
        self.ao = load(name + "_ao.png", "L")[:, :, 0] if os.path.exists(ao) else None
        self.translucency = float(spec.get("translucency", 0.0))
        solid = self.mask >= 0.5
        # The mean the vertex colour is a tint over (world_ps.hlsl's plantMaterial
        # takes it from the smallest mip, which tools/materials.py averages by alpha).
        self.mean = self.albedo[solid].mean(axis=0) if solid.any() else self.albedo.reshape(-1, 3).mean(axis=0)


def load_atlases():
    with open(os.path.join(PLANTS, "plants.json")) as f:
        spec = json.load(f)
    names = {p["name"]: i for i, p in enumerate(spec["plants"])}
    return names, spec["plants"]


# --- drawing ----------------------------------------------------------------------

def view_dir(az, el):
    """Model space, from the tree towards the camera (world_vs.hlsl's impostorView)."""
    phi, th = math.radians(az), math.radians(el)
    return np.array([math.cos(th) * math.sin(phi), math.sin(th), math.cos(th) * math.cos(phi)])


def axes(v):
    r = np.array([v[2], 0.0, -v[0]])
    r /= np.linalg.norm(r)
    u = np.cross(v, r)
    return r, u


def draw_frame(tris, centre, size, v, atlases, n):
    """One view: per pixel (n x n) albedo (linear), normal, model position, covered."""
    r, u = axes(v)
    zbuf = np.full((n, n), -np.inf)
    alb = np.zeros((n, n, 3))
    nor = np.zeros((n, n, 3))
    pos = np.zeros((n, n, 3))
    for P, N, UV, atlas, col in tris:
        d = P - centre
        sx = (d @ r / size + 0.5) * n
        sy = (0.5 - d @ u / size) * n
        sz = d @ v
        if N is None:
            fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            fn *= np.where(fn @ v < 0, -1.0, 1.0)[:, None]
        else:
            A = atlases[atlas]
            ratio = np.clip(col / np.maximum(A.mean, 0.01), 0, 4)
            # The normal map's frame per triangle, as world_ps.hlsl builds it from derivatives.
            e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
            du1, dv1 = UV[:, 1, 0] - UV[:, 0, 0], UV[:, 1, 1] - UV[:, 0, 1]
            du2, dv2 = UV[:, 2, 0] - UV[:, 0, 0], UV[:, 2, 1] - UV[:, 0, 1]
            det = du1 * dv2 - du2 * dv1
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)
            T = (e1 * dv2[:, None] - e2 * dv1[:, None]) / det[:, None]
            B = (e2 * du1[:, None] - e1 * du2[:, None]) / det[:, None]
            inv = 1.0 / np.sqrt(np.maximum(np.maximum((T * T).sum(1), (B * B).sum(1)), 1e-20))
            T *= inv[:, None]
            B *= inv[:, None]
        for k in range(len(P)):
            x, y = sx[k], sy[k]
            x0, x1 = max(int(math.floor(x.min())), 0), min(int(math.ceil(x.max())), n - 1)
            y0, y1 = max(int(math.floor(y.min())), 0), min(int(math.ceil(y.max())), n - 1)
            if x1 < x0 or y1 < y0:
                continue
            area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
            if abs(area) < 1e-9:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            w0 = ((x[1] - gx) * (y[2] - gy) - (x[2] - gx) * (y[1] - gy)) / area
            w1 = ((x[2] - gx) * (y[0] - gy) - (x[0] - gx) * (y[2] - gy)) / area
            w2 = 1 - w0 - w1
            inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if not inside.any():
                continue
            z = w0 * sz[k][0] + w1 * sz[k][1] + w2 * sz[k][2]
            sub = zbuf[y0:y1 + 1, x0:x1 + 1]
            ok = inside & (z > sub)
            if not ok.any():
                continue
            yy, xx = np.nonzero(ok)
            a0, a1, a2 = w0[ok][:, None], w1[ok][:, None], w2[ok][:, None]
            if N is None:
                c = np.broadcast_to(col, (len(yy), 3))
                nn = np.broadcast_to(fn[k], (len(yy), 3))
            else:
                t = a0 * UV[k, 0] + a1 * UV[k, 1] + a2 * UV[k, 2]
                tx = (np.floor(t[:, 0] * ATLAS_SIZE).astype(np.int64)) % ATLAS_SIZE
                ty = (np.floor(t[:, 1] * ATLAS_SIZE).astype(np.int64)) % ATLAS_SIZE
                keep = A.mask[ty, tx] >= 0.5
                if not keep.any():
                    continue
                yy, xx, tx, ty = yy[keep], xx[keep], tx[keep], ty[keep]
                a0, a1, a2 = a0[keep], a1[keep], a2[keep]
                c = A.albedo[ty, tx] * ratio
                if A.ao is not None:
                    c = c * (1 - 0.8 * (1 - A.ao[ty, tx]))[:, None]
                vn = a0 * N[k, 0] + a1 * N[k, 1] + a2 * N[k, 2]
                vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
                tn = A.normal[ty, tx]
                nn = tn[:, 0:1] * T[k] + tn[:, 1:2] * B[k] + tn[:, 2:3] * vn
                nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
            zz = (a0 * sz[k][0] + a1 * sz[k][1] + a2 * sz[k][2])[:, 0]
            Y, X = yy + y0, xx + x0
            zbuf[Y, X] = zz
            alb[Y, X] = c
            nor[Y, X] = nn
            pos[Y, X] = (a0 * P[k, 0] + a1 * P[k, 1] + a2 * P[k, 2])
    return alb, nor, pos, np.isfinite(zbuf)


def sky_openness(points, centre, size, g=28):
    """How open to the sky each surface point is: a coarse grid of what's
    solid (from every frame's visible points), marched upwards and out."""
    lo = centre - size / 2
    cell = size / g
    occ = np.zeros((g, g, g))
    ij = np.clip(((points - lo) / cell).astype(np.int64), 0, g - 1)
    occ[ij[:, 0], ij[:, 1], ij[:, 2]] = 1.0
    dirs = []
    for el in (90, 50, 15):
        for k in range(1 if el == 90 else 8):
            a = math.radians(k * 45 + (22.5 if el == 15 else 0))
            e = math.radians(el)
            dirs.append((math.cos(e) * math.cos(a), math.sin(e), math.cos(e) * math.sin(a), 1.0 + math.sin(e)))
    acc = np.zeros_like(occ)
    wsum = 0.0
    steps = g // 2
    for dx, dy, dz, w in dirs:
        depth = np.zeros_like(occ)
        for s in range(1, steps + 1):
            ox, oy, oz = int(round(dx * s)), int(round(dy * s)), int(round(dz * s))
            shifted = np.zeros_like(occ)
            src = occ[max(ox, 0):g + min(ox, 0), max(oy, 0):g + min(oy, 0), max(oz, 0):g + min(oz, 0)]
            shifted[max(-ox, 0):g + min(-ox, 0), max(-oy, 0):g + min(-oy, 0), max(-oz, 0):g + min(-oz, 0)] = src
            depth += shifted
        acc += w * np.exp(-0.45 * depth)
        wsum += w
    return acc / wsum, lo, cell


def bake(name, names, specs):
    tris = load_model(name, names)
    allp = np.concatenate([t[0].reshape(-1, 3) for t in tris])
    bmin, bmax = allp.min(axis=0), allp.max(axis=0)
    centre = (bmin + bmax) / 2
    # A square that holds the tree seen from any side: twice its furthest
    # point from the centre, and a little room so the filtering never reaches
    # the next frame.
    size = float(2 * np.linalg.norm(allp - centre, axis=1).max() * 1.04)
    n = FRAME * SS
    views = []
    for j, el in enumerate(ELEVATIONS):
        for i in range(AZIMUTHS):
            views.append((i, j, draw_frame(tris, centre, size, view_dir(i * 360.0 / AZIMUTHS, el), specs, n)))
    pts = np.concatenate([f[2][f[3]] for _, _, f in views])
    sky, lo, cell = sky_openness(pts, centre, size)
    g = sky.shape[0]
    W, H = FRAME * AZIMUTHS, FRAME * len(ELEVATIONS)
    albedo = np.zeros((H, W, 4))
    normal = np.zeros((H, W, 4))
    for i, j, (alb, nor, pos, cov) in views:
        # Open to the sky: the grid a cell out along the surface's normal (so a
        # leaf isn't hidden by its own cell), a little lower towards the trunk.
        q = np.clip(((pos + nor * cell * 1.2 - lo) / cell).astype(np.int64), 0, g - 1)
        ao = np.where(cov, sky[q[..., 0], q[..., 1], q[..., 2]], 0.0)
        c = cov.reshape(FRAME, SS, FRAME, SS).sum(axis=(1, 3))
        k = np.maximum(c, 1)[..., None]
        a_rgb = (alb * cov[..., None]).reshape(FRAME, SS, FRAME, SS, 3).sum(axis=(1, 3)) / k
        a_n = (nor * cov[..., None]).reshape(FRAME, SS, FRAME, SS, 3).sum(axis=(1, 3))
        a_n /= np.maximum(np.linalg.norm(a_n, axis=2, keepdims=True), 1e-9)
        a_ao = ao.reshape(FRAME, SS, FRAME, SS).sum(axis=(1, 3)) / k[..., 0]
        ys, xs = j * FRAME, i * FRAME
        albedo[ys:ys + FRAME, xs:xs + FRAME, :3] = a_rgb
        albedo[ys:ys + FRAME, xs:xs + FRAME, 3] = c / (SS * SS)
        normal[ys:ys + FRAME, xs:xs + FRAME, :3] = a_n
        normal[ys:ys + FRAME, xs:xs + FRAME, 3] = a_ao
    used = [t[3] for t in tris if t[3] >= 0]
    trans = max((specs[a].translucency for a in used), default=0.0)
    return albedo, normal, {"centre": [float(x) for x in centre], "size": size, "translucency": trans,
                            "outline": outline(albedo[..., 3] >= 0.5)}


def clip(poly, a, b, c):
    """The part of a convex polygon where a u + b v <= c (Sutherland-Hodgman)."""
    out = []
    for k in range(len(poly)):
        p, q = poly[k], poly[(k + 1) % len(poly)]
        fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
        if fp <= 0:
            out.append(p)
        if (fp < 0) != (fq < 0) and fp != fq:
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def outline(solid, margin=3.0):
    """The octagon (in a frame's 0..1 corner coordinates) round every frame's
    cut-out at once: the square cut down to what any view can show (a few
    texels spare for the mips), so the GPU shades less empty square."""
    rows, cols = len(ELEVATIONS), AZIMUTHS
    union = solid.reshape(rows, FRAME, cols, FRAME).any(axis=(0, 2))
    ys, xs = np.nonzero(union)
    if len(xs) == 0:
        return [[0, 0], [1, 0], [1, 1], [0, 1]]
    u, v = (xs + 0.5) / FRAME, (ys + 0.5) / FRAME
    m = margin / FRAME
    poly = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for a, b, c in ((-1, 0, -(u.min() - m)), (1, 0, u.max() + m), (0, -1, -(v.min() - m)), (0, 1, v.max() + m),
                    (-1, -1, -((u + v).min() - 1.41 * m)), (1, 1, (u + v).max() + 1.41 * m),
                    (-1, 1, -((u - v).min() - 1.41 * m)), (1, -1, (u - v).max() + 1.41 * m)):
        poly = clip(poly, a, b, c)
    return [[round(min(max(p[0], 0.0), 1.0), 4), round(min(max(p[1], 0.0), 1.0), 4)] for p in poly]


def fill(rgb, a, iters=6):
    """Spread the colour of covered texels into the uncovered ones next to
    them (so filtering at the cut-out's edge brings no dark fringe), then
    the mean beyond."""
    have = a > 0.02
    out = rgb.copy()
    mean = rgb[have].mean(axis=0) if have.any() else np.zeros(rgb.shape[2])
    for _ in range(iters):
        acc = np.zeros_like(out)
        cnt = np.zeros(have.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            s = np.roll(have, (dy, dx), axis=(0, 1))
            acc += np.roll(out, (dy, dx), axis=(0, 1)) * s[..., None]
            cnt += s
        grow = ~have & (cnt > 0)
        out[grow] = acc[grow] / cnt[grow][:, None]
        have = have | grow
    out[~have] = mean
    return out


def levels(albedo, normal):
    """Mips of one layer down to 4-pixel frames: the colour averaged by
    coverage and the cut-out's coverage kept at the 0.5 cut (as the plants'),
    normals averaged and made unit again."""
    rgb, a = albedo[..., :3], albedo[..., 3:4]
    nrm, ao = normal[..., :3], normal[..., 3:4]
    solid = a[..., 0] >= 0.5
    coverage = solid.mean()
    outA = [np.concatenate([linear_to_srgb(fill(rgb, a[..., 0])), a], axis=2)]
    outN = [np.concatenate([fill(nrm, a[..., 0]) * 0.5 + 0.5, fill(ao, a[..., 0])], axis=2)]
    f = FRAME
    while f > 4:
        h, w, _ = rgb.shape
        wsum = a.reshape(h // 2, 2, w // 2, 2, 1).sum(axis=(1, 3))
        rgb = (rgb * a).reshape(h // 2, 2, w // 2, 2, 3).sum(axis=(1, 3)) / np.maximum(wsum, 1e-4)
        nrm = (nrm * a).reshape(h // 2, 2, w // 2, 2, 3).sum(axis=(1, 3))
        nrm /= np.maximum(np.linalg.norm(nrm, axis=2, keepdims=True), 1e-9)
        ao = (ao * a).reshape(h // 2, 2, w // 2, 2, 1).sum(axis=(1, 3)) / np.maximum(wsum, 1e-4)
        a = wsum / 4
        lo_, hi = 0.0, 8.0
        for _ in range(20):
            k = (lo_ + hi) / 2
            if (np.clip(a * k, 0, 1) >= 0.5).mean() < coverage:
                lo_ = k
            else:
                hi = k
        ak = np.clip(a * hi, 0, 1)
        outA.append(np.concatenate([linear_to_srgb(fill(rgb, a[..., 0])), ak], axis=2))
        outN.append(np.concatenate([fill(nrm, a[..., 0]) * 0.5 + 0.5, fill(ao, a[..., 0])], axis=2))
        f //= 2
    return outA, outN


def tree_models(atlases):
    out = []
    for f in sorted(os.listdir(MODELS)):
        if not f.endswith(".glb") or f.endswith(("_far.glb", "_mid.glb")) or "bole_" in f or f.startswith("mam_"):
            continue
        name = f[:-4]
        js, bin_ = read_glb(os.path.join(MODELS, f))
        mats = [m.get("name", "") for m in js.get("materials", [])]
        plants = [m[6:] for m in mats if m.startswith("plant:")]
        if not plants or any(p in NOT_PLANTS or p in NOT_TREES or p not in atlases for p in plants):
            continue
        ys = []
        for m in js["meshes"]:
            for p in m["primitives"]:
                a = js["accessors"][p["attributes"]["POSITION"]]
                ys += [a["min"][1], a["max"][1]]
        if max(ys) - min(ys) < MIN_HEIGHT:
            continue
        if plants == ["roadside"] and not name.startswith("cordyline_"):  # (the signs and stalls share the palms' atlas)
            continue
        out.append(name)
    if len(out) > MOST:
        sys.exit(f"impostors: {len(out)} trees, and past {MOST} the Xbox holds twice the memory (tools/impostors.py MOST): leave some out")
    return out


def bake_all(only=None, log=print):
    names, plant_specs = load_atlases()
    models = tree_models(names)
    if only:
        models = [m for m in models if m in only]
    used = set()
    for m in models:
        js, _ = read_glb(os.path.join(MODELS, m + ".glb"))
        used |= {names[x["name"][6:]] for x in js.get("materials", []) if x.get("name", "").startswith("plant:")}
    specs = {i: Atlas(plant_specs[i]["name"], plant_specs[i]) for i in sorted(used)}
    layers, meta = [], {}
    for k, m in enumerate(models):
        t = time.time()
        albedo, normal, info = bake(m, names, specs)
        info["layer"] = k
        meta[m] = info
        layers.append((m, albedo, normal))
        log(f"impostor {m}: {time.time() - t:.1f} s")
    return layers, meta


def write(out, layers, meta, preview=None):
    sys.path.insert(0, HERE)
    import materials  # noqa: E402 (the block compressors and the DDS writer)
    W, H = FRAME * AZIMUTHS, FRAME * len(ELEVATIONS)
    alb, nor = [], []
    for name, albedo, normal in layers:
        la, ln = levels(albedo, normal)
        alb.append([materials.bc3(x) for x in la])
        nor.append([materials.bc3(x) for x in ln])
        if preview:
            os.makedirs(preview, exist_ok=True)
            Image.fromarray((np.clip(la[0], 0, 1) * 255).astype(np.uint8), "RGBA").save(os.path.join(preview, name + "_albedo.png"))
            Image.fromarray((np.clip(ln[0], 0, 1) * 255).astype(np.uint8), "RGBA").save(os.path.join(preview, name + "_normal.png"))
    if not layers:
        return
    materials.dds(os.path.join(out, "impostor_albedo.dds"), materials.BC3_UNORM_SRGB, W, alb, height=H)
    materials.dds(os.path.join(out, "impostor_normal.dds"), materials.BC3_UNORM, W, nor, height=H)
    with open(os.path.join(out, "impostors.json"), "w") as f:
        json.dump({"comment": "Written by tools/impostors.py: which layer of impostor_*.dds is which tree, and the square its frames cover (model space).",
                   "inputs": inputs_hash(), "azimuths": AZIMUTHS, "elevations": ELEVATIONS, "frame": FRAME, "models": meta}, f, indent=1)


BUILT_DIR = None  # materials.py's cache of made layers (None: nothing kept)
USED = set()      # the kept layers this run used (materials.py --prune-cache)


def tree_key(m, names, plant_specs):
    """What one tree's impostor is made from (see Atlas: the albedo, mask,
    normal and occlusion maps of each atlas it uses, and its entry)."""
    import materials
    js, _ = read_glb(os.path.join(MODELS, m + ".glb"))
    files, used = [os.path.join(MODELS, m + ".glb")], []
    for x in js.get("materials", []):
        if not x.get("name", "").startswith("plant:"):
            continue
        p = plant_specs[names[x["name"][6:]]]
        tex = os.path.normpath(os.path.join(PLANTS, p.get("dir", "textures")))
        files += [os.path.join(tex, p["name"] + e) for e in ("_albedo.jpg", "_mask.png", "_normal.png", "_ao.png")]
        used.append(p)
    return materials.layer_key("impostor", {"model": m, "atlases": used}, files,
                               scripts=(os.path.abspath(__file__), os.path.join(HERE, "materials.py")))


def make_tree(m):
    """One tree's impostor layer, compressed: ([albedo mips], [normal mips]), its info."""
    sys.path.insert(0, HERE)
    import materials
    names, plant_specs = load_atlases()
    js, _ = read_glb(os.path.join(MODELS, m + ".glb"))
    used = {names[x["name"][6:]] for x in js.get("materials", []) if x.get("name", "").startswith("plant:")}
    specs = {i: Atlas(plant_specs[i]["name"], plant_specs[i]) for i in sorted(used)}
    albedo, normal, info = bake(m, names, specs)
    la, ln = levels(albedo, normal)
    return ([materials.bc3(x) for x in la], [materials.bc3(x) for x in ln]), info


def build(out, jobs=1):
    """Every tree's impostor into out (as write()), the kept ones read back
    and the rest baked on up to jobs processes."""
    global USED
    sys.path.insert(0, HERE)
    import materials
    materials.BUILT = BUILT_DIR
    USED = materials.USED
    names, plant_specs = load_atlases()
    models = tree_models(names)
    items = [(tree_key(m, names, plant_specs), (m,)) for m in models]
    layers = materials.build_layers(items, make_tree, jobs, "impostors")
    W, H = FRAME * AZIMUTHS, FRAME * len(ELEVATIONS)
    meta = {}
    for k, (m, (_, info)) in enumerate(zip(models, layers)):
        info = dict(info)
        info["layer"] = k
        meta[m] = info
    if not layers:
        return
    materials.dds(os.path.join(out, "impostor_albedo.dds"), materials.BC3_UNORM_SRGB, W, [g[0] for g, _ in layers], height=H)
    materials.dds(os.path.join(out, "impostor_normal.dds"), materials.BC3_UNORM, W, [g[1] for g, _ in layers], height=H)
    with open(os.path.join(out, "impostors.json"), "w") as f:
        json.dump({"comment": "Written by tools/impostors.py: which layer of impostor_*.dds is which tree, and the square its frames cover (model space).",
                   "inputs": inputs_hash(), "azimuths": AZIMUTHS, "elevations": ELEVATIONS, "frame": FRAME, "models": meta}, f, indent=1)


def inputs_hash():
    """What the impostors are made from: the models, the plants' textures and this script."""
    import hashlib
    h = hashlib.sha1()
    files = [os.path.join(MODELS, f) for f in sorted(os.listdir(MODELS)) if f.endswith(".glb")]
    for d in (os.path.join(PLANTS, "textures"), os.path.join(ROOT, "game", "assets", "rider", "textures")):
        if os.path.isdir(d):
            files += [os.path.join(d, f) for f in sorted(os.listdir(d))]
    files += [os.path.join(PLANTS, "plants.json"), os.path.abspath(__file__)]
    for p in files:
        h.update(os.path.basename(p).encode())
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview", help="also write each tree's frames as PNGs here")
    ap.add_argument("--only", nargs="*", help="just these models")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    layers, meta = bake_all(a.only)
    write(a.out, layers, meta, a.preview)
    print(f"{len(layers)} impostors in {a.out}")


if __name__ == "__main__":
    sys.exit(main())
