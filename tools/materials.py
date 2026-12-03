#!/usr/bin/env python3
"""The game's photo materials: download, compress, pack.

Each material in game/assets/materials/materials.json is a CC0 texture set
from Poly Haven (polyhaven.com, CC0). This fetches each one's maps at the
size asked, makes mipmaps and block-compresses them, and writes three
texture arrays as DDS files the renderer loads (d3d12/textures.cpp):

    albedo.dds   BC1 sRGB     the colour
    normal.dds   BC5          the normal's x and y (DirectX convention, +y down)
    surface.dds  BC1          r: roughness, g: height, b: ambient occlusion

The layer order is the order in materials.json, which is also what the
game's MaterialId enum (core/material.h) says.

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
API = "https://api.polyhaven.com/files/"

# DXGI formats
BC1_UNORM, BC1_UNORM_SRGB, BC5_UNORM = 71, 72, 83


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


def dds(path, fmt, size, layers):
    """layers: list (one per array slice) of lists of compressed mips."""
    nmips = len(layers[0])
    DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000
    linear = len(b"".join(layers[0]))
    header = struct.pack("<4sIIIIIII44x", b"DDS ", 124, DDSD, size, size, linear, 0, nmips)
    pf = struct.pack("<II4s20x", 32, 0x4, b"DX10")
    caps = struct.pack("<IIII4x", 0x1000 | 0x400000 | 0x8, 0, 0, 0)
    dx10 = struct.pack("<IIIII", fmt, 3, 0, len(layers), 0)  # TEXTURE2D, array size
    with open(path, "wb") as f:
        f.write(header + pf + caps + dx10)
        for mipsOf in layers:
            for m in mipsOf:
                f.write(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache", "cycle-trainer-materials"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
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
