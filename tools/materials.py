#!/usr/bin/env python3
"""The game's photo materials: download, compress, pack.

Each material in game/assets/materials/materials.json is a CC0 texture set
from Poly Haven (polyhaven.com, CC0), photo-scanned. This fetches each
one's maps at the size asked, makes mipmaps and block-compresses them, and
writes three texture arrays as DDS files the renderer loads
(d3d12/renderer.cpp loadMaterials). The list must match core/material.h's
kMaterialLibrary (names, order and tile sizes): this checks it first.

    albedo.dds   BC1 sRGB     the colour
    normal.dds   BC5          the normal's x and y (DirectX convention, +y down)
    surface.dds  BC1          r: roughness, g: height, b: ambient occlusion

The layer order is the order in materials.json, which is also what the
game's MaterialId enum (core/material.h) says.

And it bakes the far-off trees' impostors (tools/impostors.py):
impostor_albedo.dds, impostor_normal.dds and impostors.json.

It also packs the textured plants' own maps (game/assets/plants/textures,
made by tools/plants/build_plants.py), one layer per atlas in the order of
game/assets/plants/plants.json (core/material.h's kPlantAtlases):

    plants_albedo.dds   BC3 sRGB  the colour, the cut-out in alpha
    plants_normal.dds   BC5       the normal's x and y (DirectX convention)
    plants_surface.dds  BC1       r: roughness, g: translucency, b: occlusion

Their alpha mips keep the cut-out's coverage (so a plant doesn't thin out
with distance), and the colour under the cut-away parts is the plant's
average (so the edges don't darken).

    python3 tools/materials.py --out build/materials [--size 2048] [--cache ~/.cache/ph]

Needs numpy and Pillow. The encoders are plain range-fit block compressors:
not the best quality BC1 there is, but deterministic and dependency-free.
"""
import argparse
import hashlib
import io
import json
import os
import struct
import sys
import urllib.request

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LIST = os.path.join(ROOT, "game", "assets", "materials", "materials.json")
PLANTS = os.path.join(ROOT, "game", "assets", "plants")
API = "https://api.polyhaven.com/files/"

# DXGI formats
BC1_UNORM, BC1_UNORM_SRGB, BC3_UNORM, BC3_UNORM_SRGB, BC5_UNORM = 71, 72, 77, 78, 83


def fetch(url, cache):
    name = os.path.join(cache, hashlib.sha1(url.encode()).hexdigest() + os.path.splitext(url)[1])
    if not os.path.exists(name):
        req = urllib.request.Request(url, headers={"User-Agent": "cycle-trainer-materials/1"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        with open(name + ".part", "wb") as f:
            f.write(data)
        os.replace(name + ".part", name)
    with open(name, "rb") as f:
        return f.read()


def load_map(asset, kind, size, cache):
    """One map of a Poly Haven texture as float32 HxWxC in 0..1."""
    files = json.loads(fetch(API + asset, cache).decode())
    res = "2k" if size <= 2048 else "4k"
    url = files[kind][res]["png" if kind.startswith("nor") else "jpg"]["url"]
    img = Image.open(io.BytesIO(fetch(url, cache)))
    img = img.convert("RGB" if kind in ("Diffuse", "nor_dx") else "L")
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32) / 255.0
    return a if a.ndim == 3 else a[:, :, None]


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def mips(img, kind):
    """Every level down to 4x4 (block compression's smallest), box filtered."""
    levels = [img]
    work = srgb_to_linear(img) if kind == "albedo" else img
    while work.shape[0] > 4:
        h, w, c = work.shape
        work = work.reshape(h // 2, 2, w // 2, 2, c).mean(axis=(1, 3))
        if kind == "normal":
            # Renormalise (x, y in 0..1 -> -1..1, z rebuilt) so far mips stay flat-ish and unit.
            v = work * 2 - 1
            n = v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-6)
            work = n * 0.5 + 0.5
        levels.append(linear_to_srgb(work) if kind == "albedo" else work)
    return levels


def blocks(img):
    """HxWxC -> (H/4 * W/4) x 16 x C, blocks in row order."""
    h, w, c = img.shape
    return img.reshape(h // 4, 4, w // 4, 4, c).transpose(0, 2, 1, 3, 4).reshape(-1, 16, c)


def bc1(img):
    """RGB in 0..1 -> BC1 blocks (4-colour mode), range fit along the principal axis."""
    b = blocks(img[:, :, :3]) * 255.0
    mean = b.mean(axis=1, keepdims=True)
    d = b - mean
    cov = np.einsum("nki,nkj->nij", d, d)
    axis = np.ones((len(b), 3), np.float32)
    for _ in range(4):  # power iteration
        axis = np.einsum("nij,nj->ni", cov, axis)
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-6)
    t = np.einsum("nki,ni->nk", d, axis)
    lo = mean[:, 0] + axis * t.min(axis=1, keepdims=True)
    hi = mean[:, 0] + axis * t.max(axis=1, keepdims=True)

    def pack(c):
        c = np.clip(np.rint(c * np.array([31, 63, 31]) / 255.0), 0, [31, 63, 31]).astype(np.uint16)
        return (c[:, 0] << 11) | (c[:, 1] << 5) | c[:, 2]

    def unpack(p):
        r, g, bl = (p >> 11) & 31, (p >> 5) & 63, p & 31
        return np.stack([r * 255 / 31, g * 255 / 63, bl * 255 / 31], axis=1).astype(np.float32)

    c0, c1 = pack(hi), pack(lo)
    swap = c0 < c1
    c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
    e0, e1 = unpack(c0), unpack(c1)
    pal = np.stack([e0, e1, (2 * e0 + e1) / 3, (e0 + 2 * e1) / 3], axis=1)  # n x 4 x 3
    dist = ((b[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(axis=3)  # n x 16 x 4
    idx = dist.argmin(axis=2).astype(np.uint32)
    same = c0 == c1  # one colour: c0 > c1 can't hold, all index 0 is still 4-colour safe only if c0 > c1
    idx[same] = 0
    bits = (idx << (2 * np.arange(16, dtype=np.uint32))).sum(axis=1).astype(np.uint32)
    out = np.zeros((len(b), 8), np.uint8)
    out[:, 0:2] = c0.astype("<u2").view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = c1.astype("<u2").view(np.uint8).reshape(-1, 2)
    out[:, 4:8] = bits.astype("<u4").view(np.uint8).reshape(-1, 4)
    return out.tobytes()


def bc4(chan):
    """n x 16 values in 0..1 -> BC4 blocks (8-value mode)."""
    v = chan * 255.0
    hi, lo = v.max(axis=1), v.min(axis=1)
    r0, r1 = np.rint(hi).astype(np.int32), np.rint(lo).astype(np.int32)
    flat = r0 == r1
    r0 = np.where(flat & (r0 < 255), r0 + 1, r0)
    r1 = np.where(flat & (r0 == r1), r1 - 1, r1)
    f0, f1 = r0[:, None].astype(np.float32), r1[:, None].astype(np.float32)
    # palette: index 0 = r0, 1 = r1, 2..7 = ((8-i) r0 + (i-1) r1) / 7
    pal = np.concatenate([f0, f1] + [((7 - (i - 1)) * f0 + (i - 1) * f1) / 7 for i in range(2, 8)], axis=1)
    idx = np.abs(v[:, :, None] - pal[:, None, :]).argmin(axis=2).astype(np.uint64)
    bits = (idx << (3 * np.arange(16, dtype=np.uint64))).sum(axis=1)
    out = np.zeros((len(v), 8), np.uint8)
    out[:, 0] = r0
    out[:, 1] = r1
    out[:, 2:8] = bits.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :6]
    return out


def bc5(img):
    b = blocks(img[:, :, :2])
    return np.concatenate([bc4(b[:, :, 0]), bc4(b[:, :, 1])], axis=1).tobytes()


def bc3(img):
    """RGBA in 0..1 -> BC3 blocks: BC4 alpha, then BC1 colour."""
    a = bc4(blocks(img[:, :, 3:4])[:, :, 0])
    c = np.frombuffer(bc1(img[:, :, :3]), np.uint8).reshape(-1, 8)
    return np.concatenate([a, c], axis=1).tobytes()


def plant_mips(img):
    """RGBA albedo (sRGB colour) -> mips whose alpha keeps the top level's
    coverage at the 0.5 cut, colour averaged by alpha."""
    rgb, a = srgb_to_linear(img[:, :, :3]), img[:, :, 3:4]
    solid = a[:, :, 0] >= 0.5
    mean = rgb[solid].mean(axis=0) if solid.any() else rgb.reshape(-1, 3).mean(axis=0)
    rgb = np.where(a > 0.02, rgb, mean)  # the cut-away parts: the average
    coverage = solid.mean()
    levels = [np.concatenate([linear_to_srgb(rgb), a], axis=2)]
    while rgb.shape[0] > 4:
        h, w, _ = rgb.shape
        wsum = a.reshape(h // 2, 2, w // 2, 2, 1).sum(axis=(1, 3))
        rgb = (rgb * a).reshape(h // 2, 2, w // 2, 2, 3).sum(axis=(1, 3))
        a = wsum / 4
        rgb = np.where(wsum > 1e-4, rgb / np.maximum(wsum, 1e-4), mean)
        # The scale that brings this level's coverage back to the top's.
        lo, hi = 0.0, 8.0
        for _ in range(20):
            k = (lo + hi) / 2
            if (np.clip(a * k, 0, 1) >= 0.5).mean() < coverage:
                lo = k
            else:
                hi = k
        levels.append(np.concatenate([linear_to_srgb(rgb), np.clip(a * hi, 0, 1)], axis=2))
    return levels


def load_local(path, size, mode):
    img = Image.open(path).convert(mode)
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32) / 255.0
    return a if a.ndim == 3 else a[:, :, None]


def build_plants(out):
    """The plants' arrays from their local textures, or nothing if there are none."""
    path = os.path.join(PLANTS, "plants.json")
    if not os.path.exists(path) or not os.path.isdir(os.path.join(PLANTS, "textures")):
        return
    with open(path) as f:
        spec = json.load(f)
    size = spec.get("size", 1024)
    albedo, normal, surface = [], [], []
    for p in spec["plants"]:
        name = p["name"]
        tex = os.path.normpath(os.path.join(PLANTS, p.get("dir", "textures")))
        print(f"plant {name}", flush=True)
        col = load_local(os.path.join(tex, name + "_albedo.jpg"), size, "RGB")
        mask_path = os.path.join(tex, name + "_mask.png")
        mask = load_local(mask_path, size, "L") if os.path.exists(mask_path) else np.ones((size, size, 1), np.float32)
        nor = load_local(os.path.join(tex, name + "_normal.png"), size, "RGB")
        rough = load_local(os.path.join(tex, name + "_rough.jpg"), size, "L")
        trans = np.full_like(rough, float(p.get("translucency", 0.0)))
        ao_path = os.path.join(tex, name + "_ao.png")
        ao = load_local(ao_path, size, "L") if os.path.exists(ao_path) else np.ones_like(rough)
        albedo.append([bc3(x) for x in plant_mips(np.concatenate([col, mask], axis=2))])
        normal.append([bc5(x) for x in mips(nor, "normal")])
        surface.append([bc1(x) for x in mips(np.concatenate([rough, trans, ao], axis=2), "surface")])
    dds(os.path.join(out, "plants_albedo.dds"), BC3_UNORM_SRGB, size, albedo)
    dds(os.path.join(out, "plants_normal.dds"), BC5_UNORM, size, normal)
    dds(os.path.join(out, "plants_surface.dds"), BC1_UNORM, size, surface)


def build_impostors(out):
    """The far-off trees' pictures (tools/impostors.py), from the models and the plants' textures."""
    if not os.path.isdir(os.path.join(PLANTS, "textures")):
        return
    import impostors
    key = impostors.inputs_hash()
    try:
        with open(os.path.join(out, "impostors.json")) as f:
            fresh = json.load(f).get("inputs") == key
    except (OSError, ValueError):
        fresh = False
    if fresh and all(os.path.exists(os.path.join(out, n)) for n in ("impostor_albedo.dds", "impostor_normal.dds")):
        print("impostors: up to date", flush=True)
        return
    layers, meta = impostors.bake_all()
    impostors.write(out, layers, meta)


def dds(path, fmt, size, layers, height=None):
    """layers: list (one per array slice) of lists of compressed mips.
    size: the width (and the height, unless given)."""
    nmips = len(layers[0])
    DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000
    linear = len(b"".join(layers[0]))
    header = struct.pack("<4sIIIIIII44x", b"DDS ", 124, DDSD, height or size, size, linear, 0, nmips)
    pf = struct.pack("<II4s20x", 32, 0x4, b"DX10")
    caps = struct.pack("<IIII4x", 0x1000 | 0x400000 | 0x8, 0, 0, 0)
    dx10 = struct.pack("<IIIII", fmt, 3, 0, len(layers), 0)  # TEXTURE2D, array size
    with open(path, "wb") as f:
        f.write(header + pf + caps + dx10)
        for mipsOf in layers:
            for m in mipsOf:
                f.write(m)


def check_library(mats):
    """materials.json against core/material.h's kMaterialLibrary: the same layers, in the same order, the same tiles."""
    import re
    with open(os.path.join(ROOT, "game", "core", "material.h")) as f:
        h = f.read()
    body = h[h.index("kMaterialLibrary[] = {"):]
    body = body[: body.index("};")]
    lib = [(n, float(t)) for n, t in re.findall(r'\{"([a-z_]+)",\s*([0-9.]+)f\}', body)]
    want = [(m["name"], float(m["tile"])) for m in mats]
    if lib != want:
        sys.exit(f"materials.json and core/material.h's kMaterialLibrary differ:\n  json: {want}\n  .h:   {lib}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache", "cycle-trainer-materials"))
    ap.add_argument("--plants-only", action="store_true", help="only the plants' arrays (no download)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(LIST) as f:
        check_library(json.load(f)["materials"])
    build_plants(a.out)
    build_impostors(a.out)
    if a.plants_only:
        return 0
    os.makedirs(a.cache, exist_ok=True)
    with open(LIST) as f:
        mats = json.load(f)["materials"]
    albedo, normal, surface = [], [], []
    for m in mats:
        src = m["polyhaven"]
        print(f"{m['name']}: {src}", flush=True)
        col = load_map(src, "Diffuse", a.size, a.cache)
        nor = load_map(src, "nor_dx", a.size, a.cache)
        rough = load_map(src, "Rough", a.size, a.cache)
        height = load_map(src, "Displacement", a.size, a.cache)
        ao = load_map(src, "AO", a.size, a.cache)
        surf = np.concatenate([rough, height, ao], axis=2)
        albedo.append([bc1(x) for x in mips(col, "albedo")])
        normal.append([bc5(x) for x in mips(nor, "normal")])
        surface.append([bc1(x) for x in mips(surf, "surface")])
    dds(os.path.join(a.out, "albedo.dds"), BC1_UNORM_SRGB, a.size, albedo)
    dds(os.path.join(a.out, "normal.dds"), BC5_UNORM, a.size, normal)
    dds(os.path.join(a.out, "surface.dds"), BC1_UNORM, a.size, surface)
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
