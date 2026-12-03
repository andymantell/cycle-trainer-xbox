# check_rocks.py - checks the canyon's rock models against what the game and its tests expect.
#
#     python3 -I tools/rocks/check_rocks.py
#
# Per model: triangles within budget, footprint and height against the models they replaced,
# lowest point within 0.12 m of the ground, no node transform, POSITION + NORMAL only, one
# primitive per colour, no textures, and how many triangles are long and thin.
import json
import os
import struct
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MODELS = os.path.join(ROOT, "game", "assets", "models")
# name: (budget, old triangles, old (x0, x1), old height, old (z0, z1))
SPEC = {
    "redrock_0": (700, 75, (-1.196, 1.496), 0.788, (-0.858, 0.785)),
    "redrock_1": (700, 92, (-1.431, 1.133), 0.787, (-0.900, 0.971)),
    "redrock_2": (700, 97, (-1.048, 1.468), 0.781, (-1.000, 1.270)),
    "redrock_0_far": (30, 15, (-1.196, 1.308), 0.884, (-0.898, 0.777)),
    "redrock_1_far": (30, 15, (-1.058, 1.003), 0.880, (-0.926, 0.957)),
    "redrock_2_far": (30, 15, (-1.089, 1.131), 0.894, (-0.966, 0.960)),
    "hoodoo_0": (1500, 180, (-1.379, 1.517), 4.991, (-1.433, 1.306)),
    "hoodoo_1": (1500, 244, (-1.905, 1.853), 7.057, (-1.767, 1.720)),
}


def read(name):
    b = open(os.path.join(MODELS, name + ".glb"), "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    blob = b[28 + n:]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt = {5123: np.uint16, 5125: np.uint32, 5126: np.float32, 5121: np.uint8}[a["componentType"]]
        w = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(blob, dt, a["count"] * w, off).reshape(-1, w)
    tris, colours, attrs = [], [], set()
    for m in j["meshes"]:
        for p in m["primitives"]:
            pos = acc(p["attributes"]["POSITION"])
            tris.append(pos[acc(p["indices"]).ravel()].reshape(-1, 3, 3))
            attrs |= set(p["attributes"])
            c = j["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorFactor"][:3]
            colours.append("#" + "".join("%02x" % round(255 * (12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055)) for x in c))
    return j, np.concatenate(tris), colours, attrs


def main():
    bad = 0
    info = {}
    for name, (budget, old_tris, ox, oh, oz) in SPEC.items():
        j, t, colours, attrs = read(name)
        lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
        info[name] = (len(t), lo, hi)
        e = np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2)
        area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        aspect = e.max(1) ** 2 / np.maximum(2 * area, 1e-12)   # longest edge over the height on it
        errs = []
        if len(t) > budget:
            errs.append("over budget")
        if not -0.12 < lo[1] < 0.12:
            errs.append("not on the ground")
        base = name.replace("_far", "")
        _, _, bx, bh, bz = SPEC[base]
        if abs(hi[1] - bh) > 0.15 * bh:
            errs.append("height")
        if max(abs(lo[0] - bx[0]), abs(hi[0] - bx[1]), abs(lo[2] - bz[0]), abs(hi[2] - bz[1])) > 0.1 * (bx[1] - bx[0]):
            errs.append("footprint")
        if any(k in n for n in j["nodes"] for k in ("translation", "rotation", "scale", "matrix")):
            errs.append("node transform")
        if attrs != {"POSITION", "NORMAL"}:
            errs.append("attributes %s" % sorted(attrs))
        if len(set(colours)) != len(colours):
            errs.append("a colour in two primitives")
        if j.get("images") or j.get("textures"):
            errs.append("textures")
        if (area < 1e-7).any():
            errs.append("degenerate triangles")
        if name.endswith("_far"):
            n_near, nlo, nhi = info[base]
            if len(t) * 3 > n_near or abs((hi[1] - lo[1]) - (nhi[1] - nlo[1])) > 0.1 * (nhi[1] - nlo[1]):
                errs.append("far twin against near")
        bad += bool(errs)
        print("%-14s %4d tris (budget %4d, was %3d)  x %.2f..%.2f (was %.2f..%.2f)  y %.2f..%.2f (was 0..%.2f)  z %.2f..%.2f (was %.2f..%.2f)"
              % (name, len(t), budget, old_tris, lo[0], hi[0], *ox, lo[1], hi[1], oh, lo[2], hi[2], *oz))
        print("               %d colours: %s" % (len(colours), " ".join(sorted(colours))))
        print("               thin triangles: median aspect %.1f, 95%% under %.1f, %d over 8  %s"
              % (np.median(aspect), np.percentile(aspect, 95), int((aspect > 8).sum()), "FAIL: " + ", ".join(errs) if errs else "ok"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
