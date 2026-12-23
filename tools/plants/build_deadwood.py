# build_deadwood.py - fallen trunks and an old stump, from photogrammetry scans, in all of the scans' detail.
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
# <name>.glb, <name>_mid.glb and <name>_far.glb. The atlases: deadwood and deadwood2.
#
# A trunk lies along X with the ground it was found on at y = 0, a stump stands on it.
import json
import os
import struct
import subprocess
import sys
import urllib.request

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rocks"))
import build_rock_patches as patches  # noqa: E402

ASSETS = os.path.normpath(os.path.join(HERE, "..", "..", "game", "assets"))
TEX = os.path.join(ASSETS, "plants", "textures")
MODELS = os.path.join(ASSETS, "models")
CACHE = "/tmp/deadwood"
SIZE = 1024
LEVELS = (2600, 700, 60)

# name: the scan, its atlas, where on it (left, top, width, height, as shares)
SCANS = {
    "fallen_0": ("dead_tree_trunk_02", "deadwood", (0, 0, 1, 1)),
    "fallen_1": ("dead_tree_trunk", "deadwood2", (0, 0, 0.5, 1)),
    "oldstump_0": ("tree_stump_01", "deadwood2", (0.5, 0, 0.5, 1)),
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
    """Its vertices, normals and texture coordinates, in the game's axes (y up), and triangles."""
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

    prims = g["meshes"][0]["primitives"]
    assert len(g["meshes"]) == 1 and len(prims) == 1 and not any(k in g["nodes"][0] for k in ("matrix", "rotation", "scale", "translation")), asset
    at = prims[0]["attributes"]
    maps = {k: files[k]["2k"]["jpg" if "jpg" in files[k]["2k"] else "png"]["url"] for k in ("Diffuse", "nor_dx", "Rough", "AO")}
    return read(at["POSITION"]), read(at["NORMAL"]), read(at["TEXCOORD_0"]), read(prims[0]["indices"]).reshape(-1, 3), maps


def lay(asset, maps, sheets, rect):
    x, y, w, h = (round(v * SIZE) for v in rect)

    def load(kind, mode):
        img = Image.open(fetch(maps[kind], f"{CACHE}/{asset}/{kind}" + os.path.splitext(maps[kind])[1]))
        return img.convert(mode).resize((w, h), Image.LANCZOS)

    # (The scans' photos are flatly lit: what the nooks lose of the sky is put back, half of it.)
    light = 0.5 + 0.5 * np.asarray(load("AO", "L"), np.float32)[..., None] / 255
    photo = np.asarray(load("Diffuse", "RGB"), np.float32) * light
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
               for _, a, _ in SCANS.values()}
    read = {name: scan(asset) for name, (asset, *_) in SCANS.items()}
    for name, (asset, atlas, rect) in SCANS.items():
        lay(asset, read[name][4], atlases[atlas], rect)
    tint = {}
    for atlas, sheets in atlases.items():
        path = os.path.join(TEX, atlas)
        sheets["albedo"].save(path + "_albedo.jpg", quality=92)
        sheets["normal"].save(path + "_normal.png")
        sheets["rough"].save(path + "_rough.jpg", quality=90)
        Image.new("L", (SIZE, SIZE), 255).save(path + "_mask.png")
        tint[atlas] = linear(np.asarray(Image.open(path + "_albedo.jpg"))).reshape(-1, 3).mean(0).tolist()
    for name, (asset, atlas, (x, y, w, h)) in SCANS.items():
        v, n, t, f, _ = read[name]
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
