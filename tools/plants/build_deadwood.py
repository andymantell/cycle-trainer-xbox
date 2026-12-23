# build_deadwood.py - fallen trunks, an old stump and the roots across a trail, from photogrammetry scans, in all of the scans' detail.
#
# Run (Python 3 with numpy and Pillow, and a C++ compiler as `c++`; about a minute):
#
#     python3 tools/plants/build_deadwood.py
#
# Sources: Poly Haven (polyhaven.com), CC0, see SCANS and game/assets/plants/CREDITS.md. Their
# meshes and their own photos are used, laid beside each other on two atlases.
#
# Output: game/assets/models/<name>.patches, the scan in patches at every level of detail
# (game/core/patches.h; tools/rocks/cluster_rocks.cpp makes them, and rock patches' notes are in
# build_rock_patches.py), and three whole models of it for everything that doesn't take patches:
# <name>.glb, <name>_mid.glb and <name>_far.glb. The atlases: deadwood, deadwood2 and deadwood3.
#
# A trunk lies along X with the ground it was found on at y = 0, a stump stands on it.
# The roots were scanned with the earth they run through. That earth is taken away (out_of_the_earth),
# so that they come up out of whatever the trail is made of.
import json
import os
import struct
import subprocess
import sys
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rocks"))
import build_rock_patches as patches  # noqa: E402

ASSETS = os.path.normpath(os.path.join(HERE, "..", "..", "game", "assets"))
TEX = os.path.join(ASSETS, "plants", "textures")
MODELS = os.path.join(ASSETS, "models")
CACHE = "/tmp/deadwood"
SIZE = 1024
LEVELS = (2600, 700, 60)

# name: the scan, its atlas, where on it (left, top, width, height, as shares), and how much lighter its photo is made (the
# thin trunk and the roots were scanned soaking wet, near black, and read as holes in a dry wood's floor)
SCANS = {
    "fallen_0": ("dead_tree_trunk_02", "deadwood", (0, 0, 1, 1), 1),
    "fallen_1": ("dead_tree_trunk", "deadwood2", (0, 0, 0.5, 1), 2),
    "oldstump_0": ("tree_stump_01", "deadwood2", (0.5, 0, 0.5, 1), 1.15),
    "trailroots_0": ("pine_roots/a", "deadwood3", (0, 0, 0.5, 1), 2.4),
    "trailroots_1": ("pine_roots/b", "deadwood3", (0.5, 0, 0.5, 1), 2.4),
}


def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ask = urllib.request.Request(url, headers={"User-Agent": "model-fetch/1.0"})
        with urllib.request.urlopen(ask, timeout=120) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
    return path


def scan(asset):
    """Its vertices, normals and texture coordinates, in the game's axes (y up), and triangles. ("asset/x": the part of it whose name ends in x.)"""
    asset, _, piece = asset.partition("/")
    with open(fetch("https://api.polyhaven.com/files/" + asset, f"{CACHE}/{asset}.json")) as f:
        files = json.load(f)
    gltf = files["gltf"]["1k"]["gltf"]
    with open(fetch(gltf["url"], f"{CACHE}/{asset}/scan.gltf")) as f:
        g = json.load(f)
    with open(fetch(gltf["include"][asset + ".bin"]["url"], f"{CACHE}/{asset}/scan.bin"), "rb") as f:
        raw = f.read()

    def read(i):
        a = g["accessors"][i]
        b = g["bufferViews"][a["bufferView"]]
        kind = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        return np.frombuffer(raw, kind, a["count"] * n, b.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, n)

    nodes = [n for n in g["nodes"] if not piece or n["name"].endswith("_" + piece)]
    prims = g["meshes"][nodes[0]["mesh"]]["primitives"]
    # (Where a part lies beside the others doesn't matter.)
    assert len(nodes) == 1 and len(prims) == 1 and not any(k in nodes[0] for k in ("matrix", "rotation", "scale")), asset
    at = prims[0]["attributes"]
    maps = {k: next(files[n]["2k"] for n in (k, piece + "_" + k.lower().replace("diffuse", "diff")) if n in files) for k in ("Diffuse", "nor_dx", "Rough", "AO")}
    maps = {k: v["jpg" if "jpg" in v else "png"]["url"] for k, v in maps.items()}
    return read(at["POSITION"]), read(at["NORMAL"]), read(at["TEXCOORD_0"]), read(prims[0]["indices"]).reshape(-1, 3), maps


CELL, ROOT, COVER = 0.01, 0.075, 0.009  # metres: the ground's grid, half the widest root, how much of the scan's ground goes under the trail's
WIDER, HIGHER, CRUMB = 1.9, 1.25, 0.12  # the roots of a pine as old as those the game's trails run under; and the least length of a piece worth keeping (metres, scanned)


def spread(h, r, pick):
    """The least or greatest (pick) of h within r cells of each."""
    out = h
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            if i * i + j * j <= r * r:
                near = np.pad(h, r, mode="edge")[r + i:r + i + h.shape[0], r + j:r + j + h.shape[1]]
                out = pick(out, near)
    return out


def out_of_the_earth(v, n, t, f):
    """Roots without the earth they were scanned in: the ground's own shape (what is left of the scan's once anything as
    narrow as a root is worn off) is taken from under them, and what then lies below y = 0 is left out."""
    lo = v[:, [0, 2]].min(0) - 0.1
    at = (v[:, [0, 2]] - lo) / CELL
    h = np.full(np.int32(at.max(0)) + 12, np.inf, np.float32)
    i = np.int32(at)
    np.minimum.at(h, (i[:, 0], i[:, 1]), v[:, 1])
    while np.isinf(h).any():  # (where there is no scan: its edge's height)
        h = np.where(np.isinf(h), spread(h, 1, np.minimum), h)
    r = round(ROOT / CELL)
    h = spread(spread(h, r, np.minimum), r, np.maximum)
    for _ in range(9):  # (smooth)
        q = np.pad(h, 1, mode="edge")
        h = (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:] + 2 * h) / 6
    slope = np.gradient(h, CELL)

    def under(a):
        p = np.clip(at - 0.5, 0, None)
        i = np.int32(p)
        w = p - i
        return sum(a[i[:, 0] + x, i[:, 1] + z] * np.abs(1 - x - w[:, 0]) * np.abs(1 - z - w[:, 1]) for x in (0, 1) for z in (0, 1))

    v, n = v.copy(), n.copy()
    v[:, 1] -= under(h) + COVER
    n[:, 0] += n[:, 1] * under(slope[0])
    n[:, 2] += n[:, 1] * under(slope[1])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    f = f[(v[f][:, :, 1] > -0.004).any(1)]
    # Crumbs of earth and bits of twig, each a piece of its own: gone. (Pieces: by place, as a seam in the photo parts corners.)
    _, place = np.unique(np.round(v * 1e5).astype(np.int64), axis=0, return_inverse=True)
    q = place.reshape(-1)[f]
    piece = np.arange(place.max() + 1)
    while True:
        least = piece[q].min(1)
        new = piece.copy()
        for k in range(3):
            np.minimum.at(new, q[:, k], least)
        new = new[new]
        if (new == piece).all():
            break
        piece = new
    of = piece[q[:, 0]]
    lo, hi = np.full((len(piece), 3), np.inf), np.full((len(piece), 3), -np.inf)
    for k in range(3):
        np.minimum.at(lo, of, v[f[:, k]])
        np.maximum.at(hi, of, v[f[:, k]])
    big = (np.hypot(hi[:, 0] - lo[:, 0], hi[:, 2] - lo[:, 2]) > CRUMB) & (hi[:, 1] > 0.012)
    f = f[big[of]]
    grow = np.array([WIDER, HIGHER, WIDER], np.float32)
    v, n = v * grow, n / grow
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    used, f = np.unique(f, return_inverse=True)
    return v[used], n[used], t[used], f.reshape(-1, 3)


def noise(p, seed):
    """Smooth noise at points in space, 0 to 1."""
    i = np.floor(p).astype(np.int64)
    u = p - i
    u = u * u * (3 - 2 * u)
    total = 0
    for c in np.ndindex(2, 2, 2):
        q = i + c
        h = (q[:, 0] * 73856093 ^ q[:, 1] * 19349663 ^ q[:, 2] * 83492791 ^ seed * 2654435761) & 0xFFFFFFFF
        h = (h ^ h >> 13) * 1274126177 & 0xFFFFFFFF
        total = total + ((h ^ h >> 16) & 0xFFFF) / 65535 * np.abs(1 - np.array(c) - u).prod(1)
    return total


def mossed(photo, w, h, v, n, t, f):
    """The moss of a damp wood on a trunk's upper side, thickest where the rain runs, over the photo (sRGB, 0 to 255)."""
    a = np.clip(1.1 * n[:, 1] - 0.55 + 1.3 * (noise(v * 2.3, 1) - 0.5) + 0.6 * (noise(v * 9, 2) - 0.5), 0, 0.35) / 0.35
    sheet = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(sheet)
    for corners, much in zip((np.clip(t, 0, 1) * (w, h))[f].reshape(-1, 6).tolist(), np.uint8(255 * a[f].mean(1)).tolist()):
        if much:
            draw.polygon(corners, fill=much, outline=much)
    cover = np.asarray(sheet.filter(ImageFilter.GaussianBlur(1.2)), np.float32)[..., None] / 255
    # It fills the cracks last: the bark's highest and lightest parts show through where it is thin.
    grain = photo.mean(2, keepdims=True)
    soft = np.asarray(Image.fromarray(np.uint8(grain[..., 0])).filter(ImageFilter.GaussianBlur(6)), np.float32)[..., None]
    detail = np.clip((grain - soft) / 60, -1, 1)
    cover = np.clip(cover * 1.5 - 0.25 - 0.5 * detail, 0, 1) * 0.88
    rng = np.random.default_rng(3)
    tufts = sum(np.asarray(Image.fromarray(np.uint8(rng.integers(0, 256, (h // k, w // k)))).resize((w, h), Image.BICUBIC), np.float32) for k in (1, 2, 5))[..., None] / 765
    green = np.array([92, 98, 44], np.float32) * (0.62 + 0.76 * tufts + 0.25 * detail)
    return photo * (1 - cover) + green * cover


def lay(asset, maps, sheets, rect, gain, mesh):
    x, y, w, h = (round(v * SIZE) for v in rect)

    def load(kind, mode):
        img = Image.open(fetch(maps[kind], f"{CACHE}/{asset.replace('/', '_')}_{kind}" + os.path.splitext(maps[kind])[1]))
        return img.convert(mode).resize((w, h), Image.LANCZOS)

    # (The scans' photos are flatly lit: what the nooks lose of the sky is put back, half of it.)
    light = 0.5 + 0.5 * np.asarray(load("AO", "L"), np.float32)[..., None] / 255
    photo = linear(np.asarray(load("Diffuse", "RGB")))
    photo = gain * photo / (1 + (gain - 1) * photo)  # (white stays white)
    photo = np.where(photo <= 0.0031308, photo * 12.92, 1.055 * photo ** (1 / 2.4) - 0.055) * 255 * light
    if mesh:
        photo = np.clip(mossed(photo, w, h, *mesh), 0, 255)
    sheets["albedo"].paste(Image.fromarray(np.uint8(photo + 0.5)), (x, y))
    sheets["normal"].paste(load("nor_dx", "RGB"), (x, y))
    sheets["rough"].paste(load("Rough", "L"), (x, y))


def linear(c):
    c = np.asarray(c, np.float64) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def glb(name, atlas, tint, v, n, t, f):
    used, f = np.unique(f, return_inverse=True)
    v, n, t, f = v[used], n[used], t[used], f.reshape(-1)
    parts = [v.astype("<f4"), n.astype("<f4"), t.astype("<f4"), f.astype("<u2")]
    views, blob = [], b""
    for i, a in enumerate(parts):
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": 34963 if i == 3 else 34962})
        blob += a.tobytes() + b"\0" * (-a.nbytes % 4)
    acc = [{"bufferView": i, "componentType": 5126, "count": len(v), "type": k} for i, k in enumerate(("VEC3", "VEC3", "VEC2"))]
    acc[0].update(min=v.min(0).astype(float).tolist(), max=v.max(0).astype(float).tolist())
    acc.append({"bufferView": 3, "componentType": 5123, "count": len(f), "type": "SCALAR"})
    doc = {"asset": {"version": "2.0", "generator": "build_deadwood.py"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
           "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
           "materials": [{"name": "plant:" + atlas, "pbrMetallicRoughness": {"baseColorFactor": [*tint, 1], "metallicFactor": 0}}],
           "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": acc}
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(os.path.join(MODELS, name + ".glb"), "wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON") + text +
                  struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def main():
    exe = patches.tool()
    atlases = {a: {k: Image.new("L" if k == "rough" else "RGB", (SIZE, SIZE), (128, 128, 255) if k == "normal" else 0) for k in ("albedo", "normal", "rough")}
               for _, a, _, _ in SCANS.values()}
    read = {name: scan(asset) for name, (asset, *_) in SCANS.items()}
    for name, (asset, atlas, rect, gain) in SCANS.items():
        lay(asset, read[name][4], atlases[atlas], rect, gain, name.startswith("fallen_") and read[name][:4])
    tint = {}
    for atlas, sheets in atlases.items():
        path = os.path.join(TEX, atlas)
        sheets["albedo"].save(path + "_albedo.jpg", quality=92)
        sheets["normal"].save(path + "_normal.png")
        sheets["rough"].save(path + "_rough.jpg", quality=90)
        Image.new("L", (SIZE, SIZE), 255).save(path + "_mask.png")
        tint[atlas] = linear(np.asarray(Image.open(path + "_albedo.jpg"))).reshape(-1, 3).mean(0).tolist()
    for name, (asset, atlas, (x, y, w, h), _) in SCANS.items():
        v, n, t, f, _ = read[name]
        if name.startswith("trailroots_"):
            v, n, t, f = out_of_the_earth(v, n, t, f)
        t = np.clip(t, 0, 1) * np.array([w, h], np.float32) + np.array([x, y], np.float32)
        raw, cut = f"{CACHE}/{name}.bin", f"{CACHE}/{name}.levels"
        with open(raw, "wb") as out:
            out.write(struct.pack("<ii", len(v), len(f)) + v.astype("<f4").tobytes() + n.astype("<f4").tobytes() + t.astype("<f4").tobytes() + f.astype("<u4").tobytes())
        subprocess.run([exe, raw, os.path.join(MODELS, name + ".patches"), repr(float(v[:, 1].max())), cut, *map(str, LEVELS)], check=True)
        levels = np.fromfile(cut, "<u4")
        for suffix in ("", "_mid", "_far"):
            k, levels = int(levels[0]), levels[1:]
            glb(name + suffix, atlas, tint[atlas], v, n, t, levels[:k].reshape(-1, 3))
            levels = levels[k:]
            print("  %s%s: %d triangles" % (name, suffix, k // 3))


if __name__ == "__main__":
    main()
