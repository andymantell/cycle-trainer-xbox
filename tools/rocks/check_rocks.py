# check_rocks.py - checks the canyon's rock models against what the game and its tests expect.
#
#     python3 -I tools/rocks/check_rocks.py
#
# Per model: triangles within budget, footprint and height against the models they replaced,
# lowest point within 0.12 m of the ground, no node transform, POSITION + NORMAL only, one
# primitive per colour, no textures, and how many triangles are long and thin.
# The mossy boulders (tools/rocks/build_mossrocks.py) besides: they sit up to 0.15 m into the
# ground; the near ones are smooth (materials named "smooth:...", one normal per vertex, the
# same on both sides of a border between colours), the far ones flat ("c_<hex>").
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
    "mossrock_0": (110, 93, (-1.25, 1.73), 0.96, (-0.84, 1.03)),
    "mossrock_1": (110, 93, (-1.10, 1.38), 1.10, (-0.98, 1.15)),
    "mossrock_2": (110, 93, (-1.41, 1.94), 0.80, (-1.04, 1.02)),
    "mossrock_0_far": (20, 15, (-1.25, 1.73), 0.96, (-0.84, 1.03)),
    "mossrock_1_far": (20, 15, (-1.10, 1.38), 1.10, (-0.98, 1.15)),
    "mossrock_2_far": (20, 15, (-1.41, 1.94), 0.80, (-1.04, 1.02)),
}
SMOOTH = ("mossrock_0", "mossrock_1", "mossrock_2")   # smooth-shaded: see smooth_errors()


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
    tris, colours, attrs, smooth = [], [], set(), []
    for m in j["meshes"]:
        for p in m["primitives"]:
            pos = acc(p["attributes"]["POSITION"])
            tris.append(pos[acc(p["indices"]).ravel()].reshape(-1, 3, 3))
            attrs |= set(p["attributes"])
            smooth.append((j["materials"][p["material"]].get("name", ""), pos, acc(p["attributes"]["NORMAL"]),
                           acc(p["indices"]).reshape(-1, 3)))
            c = j["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorFactor"][:3]
            colours.append("#" + "".join("%02x" % round(255 * (12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055)) for x in c))
    return j, np.concatenate(tris), colours, attrs, smooth


def smooth_errors(name, prims):
    """Near mossrocks: "smooth:" materials, unit normals that face out, and one normal per place
    (in a primitive and across primitives). Their far twins and all else: no "smooth:" material."""
    errs = []
    names = [p[0] for p in prims]
    if name not in SMOOTH:
        return ["a smooth: material"] if any(n.startswith("smooth:") for n in names) else [], ""
    if not all(n.startswith("smooth:") for n in names):
        errs.append("material names %s" % names)
    pos = np.concatenate([p[1] for p in prims])
    nrm = np.concatenate([p[2] for p in prims])
    if np.abs(np.linalg.norm(nrm, axis=1) - 1).max() > 1e-3:
        errs.append("normals not unit")
    places = {}
    for q, n in zip(np.round(pos, 5), nrm):
        places.setdefault(tuple(q), []).append(n)
    split = sum(1 for ns in places.values() if np.ptp(np.array(ns), axis=0).max() > 1e-3)
    if split:
        errs.append("%d places with more than one normal (a seam or a facet)" % split)
    if any(len(np.unique(np.round(p[1], 5), axis=0)) != len(p[1]) for p in prims):
        errs.append("a vertex twice in one primitive")
    out = 0
    for _, q, n, ix in prims:   # the vertex normals lie with the faces' own
        f = np.cross(q[ix[:, 1]] - q[ix[:, 0]], q[ix[:, 2]] - q[ix[:, 0]])
        f /= np.maximum(np.linalg.norm(f, axis=1), 1e-12)[:, None]
        out += int((np.einsum("fkc,fc->fk", n[ix], f) < 0.3).sum())
    if out:
        errs.append("%d corner normals far off their face" % out)
    return errs, "smooth: %d vertices written for %d places" % (len(pos), len(places))


def main():
    bad = 0
    info = {}
    for name, (budget, old_tris, ox, oh, oz) in SPEC.items():
        j, t, colours, attrs, prims = read(name)
        lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
        info[name] = (len(t), lo, hi)
        e = np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2)
        area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        aspect = e.max(1) ** 2 / np.maximum(2 * area, 1e-12)   # longest edge over the height on it
        errs = []
        if len(t) > budget:
            errs.append("over budget")
        if not (-0.151 if name.startswith("mossrock") else -0.12) < lo[1] < 0.12:
            errs.append("not on the ground")
        more, note = smooth_errors(name, prims)
        errs += more
        base = name.replace("_far", "")
        _, _, bx, bh, bz = SPEC[base]
        if abs(hi[1] - bh) > 0.15 * bh:
            errs.append("height")
        if name.startswith("mossrock") and max(abs((hi[0] - lo[0]) / (bx[1] - bx[0]) - 1), abs((hi[2] - lo[2]) / (bz[1] - bz[0]) - 1)) > 0.15:
            errs.append("width or depth")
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
        print("               %d colours: %s%s" % (len(colours), " ".join(sorted(colours)), "   " + note if note else ""))
        print("               thin triangles: median aspect %.1f, 95%% under %.1f, %d over 8  %s"
              % (np.median(aspect), np.percentile(aspect, 95), int((aspect > 8).sum()), "FAIL: " + ", ".join(errs) if errs else "ok"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
