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
# The roots across a trail are modelled (root_web), as finely as the scans, in the bark of a scan: roots as they are
# scanned come with the bank they grow in, and taken out of it they are bits and pieces that lead nowhere.
import json
import math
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
ROOT_LEVELS = (2600, 700, 240)  # (their web, six metres across, is nothing at 60)

# name: the scan, its atlas, where on it (left, top, width, height, as shares), and how much lighter its photo is made (the
# thin trunk was scanned soaking wet, near black, and read as a hole in a dry wood's floor)
SCANS = {
    "fallen_0": ("dead_tree_trunk_02", "deadwood", (0, 0, 1, 1), 1),
    "fallen_1": ("dead_tree_trunk", "deadwood2", (0, 0, 0.5, 1), 2),
    "oldstump_0": ("tree_stump_01", "deadwood2", (0.5, 0, 0.5, 1), 1.15),
    "trailroots_0": ("chinese_cedar_bark", "deadwood3", (0, 0, 1, 1), 1.9),  # (modelled: root_web; only its bark is a photo)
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

    nodes = g["nodes"]
    prims = g["meshes"][nodes[0]["mesh"]]["primitives"]
    # (Where a part lies beside the others doesn't matter.)
    assert len(nodes) == 1 and len(prims) == 1 and not any(k in nodes[0] for k in ("matrix", "rotation", "scale")), asset
    at = prims[0]["attributes"]
    return read(at["POSITION"]), read(at["NORMAL"]), read(at["TEXCOORD_0"]), read(prims[0]["indices"]).reshape(-1, 3), photos(asset)


def photos(asset):
    """Where its photos are."""
    with open(fetch("https://api.polyhaven.com/files/" + asset, f"{CACHE}/{asset}.json")) as f:
        files = json.load(f)
    maps = {k: files[k]["2k"] for k in ("Diffuse", "nor_dx", "Rough", "AO")}
    return {k: v["jpg" if "jpg" in v else "png"]["url"] for k, v in maps.items()}


def bedded(v, n):
    """A trunk laid down along its underside: scanned propped on its broken limb, it had half its length in the air."""
    x = np.arange(-0.9, v[:, 0].max(), 0.1)
    under = np.array([v[np.abs(v[:, 0] - a) < 0.1, 1].min() for a in x])
    slope, up = np.polyfit(x, under, 1)
    c, s = np.array([1, slope]) / math.hypot(1, slope)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)  # (rows turned: x' = c x + s y, y' = c y - s x)
    return (v - np.array([0, up + 0.03, 0], np.float32)) @ turn, n @ turn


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
    green = np.array([88, 106, 40], np.float32) * (0.62 + 0.76 * tufts + 0.25 * detail)
    photo = 0.3 * grain + 0.7 * photo  # (the bare wood was scanned in a warm light: red, among living trunks)
    return photo * (1 - cover) + green * cover


MARKS = (0, 0.06, 0.03, 0.08, 0.03, 0.06, 0)  # the riding line over the "Roots" obstacle at each metre (core/obstacle.cpp)
STUMP = np.array([3.0, -2.1])  # where the old stump they grow from stands (putRoots in core/scenery.cpp): x down the trail, z to its right
BARK, STEP = 1.6, 0.021  # metres of root to the bark's photo; between two corners
WIDE, THIN = ((0, 0.25), (0.25, 0.25), (0.5, 0.25)), ((0.75, 0.125), (0.875, 0.125))  # the photo's strips (left, width): one goes once round a root


def smooth(rows, step):
    """A smooth line through `rows` (Catmull-Rom; x, y, z, radius), a point each `step` metres along it."""
    p = np.array(rows, float)
    e = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for i in range(1, len(e) - 2):
        a, b, c, d = e[i - 1:i + 3]
        u = np.linspace(0, 1, 40, endpoint=False)[:, None]
        out.append(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3))
    out = np.concatenate(out + [p[-1:]])
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(out[:, :3], axis=0), axis=1))])
    at = np.linspace(0, along[-1], max(int(along[-1] / step), 2))
    return np.stack([np.interp(at, along, out[:, k]) for k in range(4)], 1), at


def tube(q, at, strip, seed):
    """A root's skin round the line q: knuckled and fluted, a little flat, its photo's middle on top."""
    ahead = np.gradient(q[:, :3], axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    side = np.cross(ahead, [0, 1, 0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, ahead)
    n = max(int(2 * math.pi * q[:, 3].max() / STEP), 8)
    a = np.linspace(-math.pi, math.pi, n + 1)[None, :]
    out = side[:, None] * np.sin(a)[..., None] * 1.12 + up[:, None] * np.cos(a)[..., None] * 0.9
    r = q[:, None, 3:4]
    flat = (q[:, None, :3] + out * r).reshape(-1, 3)
    knuckles = 0.42 * (noise(flat * 5, seed) - 0.5) + 0.3 * (noise(flat * 14, seed + 1) - 0.5) + 0.16 * (noise(flat * 40, seed + 2) - 0.5)
    turn = 2.2 * np.sin(at[:, None] * 1.3 + seed) + at[:, None] * 0.8
    flutes = 0.07 * np.sin(3 * a + turn) + 0.05 * np.sin(5 * a - 1.7 * turn)
    v = q[:, None, :3] + out * r * (1 + knuckles.reshape(len(q), -1) + flutes)[..., None]
    v[:, -1] = v[:, 0]
    along = (at / BARK + 0.37 * seed) % 2  # (there and back again over the photo)
    left, wide = strip
    t = np.stack(np.broadcast_arrays(left + wide * (0.04 + 0.92 * (a / (2 * math.pi) + 0.5)), (1 - np.abs(1 - along))[:, None]), -1)
    i = np.arange((len(q) - 1) * (n + 1)).reshape(-1, n + 1)[:, :-1].reshape(-1)
    f = np.concatenate([np.stack([i, i + 1, i + n + 1], 1), np.stack([i + 1, i + n + 2, i + n + 1], 1)])
    return v.reshape(-1, 3), t.reshape(-1, 2), f


def root_lines(seed):
    """The lines the roots run along (each a list of x, y, z, radius)."""
    rng = np.random.default_rng(seed)
    roots, forks = [], []

    def grow(p, y, way, r, length, depth, bend):
        """One that sets out from p (x, z) at height y that way (radians from down the trail to its right), and its own forks."""
        rows, steps, out = [], max(int(length / 0.27), 4), rng.uniform(-0.1, 0.5)
        for i in range(steps + 1):
            k = i / steps
            rr = r * (1 - 0.62 * k) * rng.uniform(0.9, 1.12)
            out = np.clip(out + rng.uniform(-0.55, 0.5), -0.75, 0.55)  # (how far its middle is out of the soil, in its own thickness)
            if i:
                y = rr * out
                if abs(p[1]) < 0.75:  # (no higher than the wheels are lifted)
                    y = min(y, np.interp(p[0], range(7), MARKS) - rr)
            if i >= steps - 1:
                y = -1.3 * rr - 0.05 * (i - steps + 2)
            rows.append((p[0], y, p[1], rr))
            if 0 < i < steps - 2 and depth and rr > 0.016 and rng.random() < (0.5 if depth > 1 else 0.33):
                forks.append((p, y, way + rng.choice((-1, 1)) * rng.uniform(0.35, 0.85), rr * rng.uniform(0.5, 0.75), length * (1 - 0.5 * k) * rng.uniform(0.45, 0.8), depth - 1))
            way += bend * 0.27 + rng.normal(0, 0.2)
            p = p + 0.27 * np.array([math.cos(way), math.sin(way)])
        return rows

    for x, r, bend in ((1.0, 0.07, -0.35), (2.0, 0.05, 0.2), (3.0, 0.085, 0.12), (4.0, 0.05, -0.2), (5.0, 0.07, 0.35)):
        cross = np.array([x, 0.0])
        way = math.atan2(-STUMP[1], x - STUMP[0])
        d, side = np.array([math.cos(way), math.sin(way)]), np.array([-math.sin(way), math.cos(way)])
        far, y = np.linalg.norm(cross - STUMP), MARKS[int(x)] - 0.93 * r
        rows = [(STUMP + d * 0.15, 0.06, 1.9), (STUMP + d * 0.55, 0.05, 2.0), (STUMP + d * 0.95, 0.03, 1.8)]  # (from well inside it: no root's end shows)
        for k, out, wide in ((0.62, 0.35, 1.45), (0.8, -0.35, 1.2)):
            rows.append((STUMP + d * far * k + side * bend * rng.uniform(0.15, 0.45), r * out, wide))
            if rng.random() < 0.85:  # (one forks off before it gets to the wheels)
                forks.append((rows[-1][0], r * out, way + rng.choice((-1, 1)) * rng.uniform(0.3, 0.7), r * rng.uniform(0.45, 0.65), rng.uniform(1.2, 2.2), 2))
        roots.append([(p[0], h, p[1], r * w) for p, h, w in rows] + grow(cross, y, way + bend * 0.5, r, rng.uniform(1.5, 2.3), 2, bend))
    for x in (0.4, 2.5, 3.6, 5.6):  # (and thin ones of its neighbours', from the trail's other side)
        p = np.array([x + rng.uniform(-0.2, 0.2), rng.uniform(1.1, 1.6)])
        roots.append(grow(p, -0.08, -math.pi / 2 + rng.uniform(-0.7, 0.7), rng.uniform(0.024, 0.036), rng.uniform(1.8, 2.8), 1, rng.uniform(-0.3, 0.3)))
    while forks:
        p, y, way, r, length, depth = forks.pop(0)
        if r > 0.011:
            rows = grow(p, y, way, r, length, depth, rng.uniform(-0.4, 0.4))
            roots.append([(*rows[0][:3], 1.35 * r)] + rows[1:])
    return roots


def root_web(seed=5):
    """The roots of an old tree across a trail, worn out of its bed by wheels and rain. They leave the stump thick, cross
    the way with their tops on the riding line at the metre marks, fork, rise and dip, and end under the ground. x runs
    down the trail from 0 to 6 m, z to its right, 0 where the wheels go."""
    vs, ts, fs, k = [], [], [], 0
    for i, rows in enumerate(root_lines(seed)):
        q, at = smooth(rows, STEP)
        v, t, f = tube(q, at, WIDE[i % 3] if max(row[3] for row in rows) > 0.05 else THIN[i % 2], 11 + 3 * i)
        vs.append(v), ts.append(t), fs.append(f + k)
        k += len(v)
    v, t, f = np.concatenate(vs), np.concatenate(ts), np.concatenate(fs)
    f = f[(v[f][:, :, 1] > -0.07).any(1)]
    _, place = np.unique(np.round(v * 1e5).astype(np.int64), axis=0, return_inverse=True)
    place = place.reshape(-1)
    n = np.zeros((place.max() + 1, 3))
    flat = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for j in range(3):
        np.add.at(n, place[f[:, j]], flat)
    n = n[place]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    used, f = np.unique(f, return_inverse=True)
    print("  root_web: %d roots, %d corners" % (len(vs), len(used)))
    return v[used].astype(np.float32), n[used].astype(np.float32), t[used].astype(np.float32), f.reshape(-1, 3).astype(np.uint32)


def worn(photo):
    """The bark's strips as a trail wears them: rubbed pale and grey along the top, the soil's brown down the sides."""
    x = (np.arange(photo.shape[1]) + 0.5) / photo.shape[1]
    much = np.zeros_like(x)
    for left, wide in (*WIDE, *THIN):
        u = (x - left) / wide
        much += np.where((u >= 0) & (u < 1), np.exp(-(((u - 0.5) / 0.13) ** 2)), 0)
    grain = photo.mean(2, keepdims=True)
    rubbed = (0.65 * grain + 0.35 * photo) * np.array([1.36, 1.28, 1.14], np.float32)
    soil = photo * np.array([0.86, 0.8, 0.7], np.float32)
    return soil + (rubbed - soil) * much[None, :, None]


def lay(asset, maps, sheets, rect, gain, mesh, trodden):
    x, y, w, h = (round(v * SIZE) for v in rect)

    def load(kind, mode):
        img = Image.open(fetch(maps[kind], f"{CACHE}/{asset}_{kind}" + os.path.splitext(maps[kind])[1]))
        return img.convert(mode).resize((w, h), Image.LANCZOS)

    # (The scans' photos are flatly lit: what the nooks lose of the sky is put back, half of it.)
    light = 0.5 + 0.5 * np.asarray(load("AO", "L"), np.float32)[..., None] / 255
    photo = linear(np.asarray(load("Diffuse", "RGB")))
    photo = gain * photo / (1 + (gain - 1) * photo)  # (white stays white)
    photo = np.where(photo <= 0.0031308, photo * 12.92, 1.055 * photo ** (1 / 2.4) - 0.055) * 255 * light
    if mesh:
        photo = np.clip(mossed(photo, w, h, *mesh), 0, 255)
    if trodden:
        photo = np.clip(worn(photo), 0, 255)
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
    read = {name: scan(asset) for name, (asset, *_) in SCANS.items() if name != "trailroots_0"}
    read["fallen_0"] = (*bedded(*read["fallen_0"][:2]), *read["fallen_0"][2:])
    read["trailroots_0"] = (*root_web(), photos("chinese_cedar_bark"))
    for name, (asset, atlas, rect, gain) in SCANS.items():
        lay(asset, read[name][4], atlases[atlas], rect, gain, name.startswith("fallen_") and read[name][:4], name == "trailroots_0")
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
        t = np.clip(t, 0, 1) * np.array([w, h], np.float32) + np.array([x, y], np.float32)
        raw, cut = f"{CACHE}/{name}.bin", f"{CACHE}/{name}.levels"
        with open(raw, "wb") as out:
            out.write(struct.pack("<ii", len(v), len(f)) + v.astype("<f4").tobytes() + n.astype("<f4").tobytes() + t.astype("<f4").tobytes() + f.astype("<u4").tobytes())
        subprocess.run([exe, raw, os.path.join(MODELS, name + ".patches"), repr(float(v[:, 1].max())), cut, *map(str, ROOT_LEVELS if name == "trailroots_0" else LEVELS)], check=True)
        levels = np.fromfile(cut, "<u4")
        for suffix in ("", "_mid", "_far"):
            k, levels = int(levels[0]), levels[1:]
            glb(name + suffix, atlas, tint[atlas], v, n, t, levels[:k].reshape(-1, 3))
            levels = levels[k:]
            print("  %s%s: %d triangles" % (name, suffix, k // 3))


if __name__ == "__main__":
    main()
