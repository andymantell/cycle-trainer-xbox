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
# The granite boulders (tools/rocks/build_boulders.py), rock_N, rock_N_mid, rock_N_far: budgets
# 2600 / 600 / 60 triangles, one primitive, the sides up to 0.15 m into the ground; the height may
# be up to 25% off the model replaced. Near and mid are smooth ("smooth:stone_<hex>"; a place may
# carry more than one normal only along a real fracture edge, counted here) and carry
# TEXCOORD_0 = (u, v): u = baked ambient occlusion in 0..1 (0 a closed crevice, 1 open), and
# v = -(1 + h), h = the vertex's height above the ground over the model's height, in 0..1 (so v
# runs -1 at the foot to -2 at the top; the shader takes v < -0.5 as the mark of these models).
# The far twins are flat ("c_<hex>") with POSITION and NORMAL only.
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
# The granite boulders: (near box) x, height, z; rock_3 and rock_4 replace nothing ("was" is what
# build_boulders.py made of them).
BOULDERS = {
    "rock_0": ((-1.35, 1.40), 0.76, (-0.98, 0.93)),
    "rock_1": ((-1.31, 0.96), 0.84, (-0.85, 0.98)),
    "rock_2": ((-1.10, 1.44), 0.75, (-0.94, 1.27)),
    "rock_3": ((-1.30, 1.30), 0.82, (-0.67, 0.67)),
    "rock_4": ((-1.35, 1.35), 0.93, (-0.71, 0.71)),
    # tools/rocks/build_boulders2.py: the savanna's kopjes and the rainforest's stream boulders, in the same
    # format, on the boxes of the faceted models they replaced
    "kopje_0": ((-1.24, 1.73), 1.17, (-0.96, 0.99)),
    "kopje_1": ((-1.06, 1.46), 1.45, (-1.11, 1.18)),
    "kopje_2": ((-1.47, 1.95), 1.02, (-1.10, 1.08)),
    "mossrock_0": ((-1.49, 1.49), 0.96, (-0.94, 0.94)),
    "mossrock_1": ((-1.24, 1.24), 1.10, (-1.07, 1.07)),
    "mossrock_2": ((-1.67, 1.67), 0.80, (-1.03, 1.03)),
}
BOULDER_WAS = {"rock_0": 75, "rock_1": 90, "rock_2": 88, "kopje_0": 90, "kopje_1": 90, "kopje_2": 90,
               "mossrock_0": 105, "mossrock_1": 103, "mossrock_2": 105}
for _name, (_x, _h, _z) in BOULDERS.items():
    for _suffix, _budget in (("", 2600), ("_mid", 600), ("_far", 60)):
        SPEC[_name + _suffix] = (_budget, BOULDER_WAS.get(_name, 0), _x, _h, _z)
SMOOTH = ()   # (the old mossy boulders of build_mossrocks.py, smooth-shaded: see smooth_errors(); replaced)


def is_boulder(name):
    return name.split("_far")[0].split("_mid")[0] in BOULDERS


def read(name):
    b = open(os.path.join(MODELS, name + ".glb"), "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    blob = b[28 + n:]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt = {5123: np.uint16, 5125: np.uint32, 5126: np.float32, 5121: np.uint8}[a["componentType"]]
        w = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(blob, dt, a["count"] * w, off).reshape(-1, w)
    tris, colours, attrs, smooth = [], [], set(), []
    for m in j["meshes"]:
        for p in m["primitives"]:
            pos = acc(p["attributes"]["POSITION"])
            tris.append(pos[acc(p["indices"]).ravel()].reshape(-1, 3, 3))
            attrs |= set(p["attributes"])
            smooth.append((j["materials"][p["material"]].get("name", ""), pos, acc(p["attributes"]["NORMAL"]),
                           acc(p["indices"]).reshape(-1, 3),
                           acc(p["attributes"]["TEXCOORD_0"]) if "TEXCOORD_0" in p["attributes"] else None))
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
    for _, q, n, ix, _ in prims:   # the vertex normals lie with the faces' own
        f = np.cross(q[ix[:, 1]] - q[ix[:, 0]], q[ix[:, 2]] - q[ix[:, 0]])
        f /= np.maximum(np.linalg.norm(f, axis=1), 1e-12)[:, None]
        out += int((np.einsum("fkc,fc->fk", n[ix], f) < 0.3).sum())
    if out:
        errs.append("%d corner normals far off their face" % out)
    return errs, "smooth: %d vertices written for %d places" % (len(pos), len(places))


def boulder_errors(name, prims, height):
    """The granite boulders: one primitive, finite data, unit normals; near and mid smooth with
    TEXCOORD_0 = (occlusion, -(1 + height share)); far flat with no UVs."""
    errs = []
    if len(prims) != 1:
        return ["%d primitives" % len(prims)], ""
    mat, pos, nrm, ix, uv = prims[0]
    if not (np.isfinite(pos).all() and np.isfinite(nrm).all() and (uv is None or np.isfinite(uv).all())):
        errs.append("NaN or infinite values")
    if np.abs(np.linalg.norm(nrm, axis=1) - 1).max() > 1e-3:
        errs.append("normals not unit")
    if ix.max() >= len(pos) or len(np.unique(ix)) != len(pos):
        errs.append("indices")
    f = np.cross(pos[ix[:, 1]] - pos[ix[:, 0]], pos[ix[:, 2]] - pos[ix[:, 0]])
    f /= np.maximum(np.linalg.norm(f, axis=1), 1e-12)[:, None]
    dots = np.einsum("fkc,fc->fk", nrm[ix], f)
    # (The far twin too: smooth, with TEXCOORD_0, as near and mid are.)
    if not mat.startswith("smooth:stone_"):
        errs.append("material name %s" % mat)
    # (A far twin's few faces are averaged plainly: one corner on a sharp fold may lean past its face.)
    if (dots < 0.0).sum() > (1 if name.endswith("_far") else 0):
        errs.append("%d corner normals facing away from their face" % int((dots < 0.0).sum()))
    if uv is None:
        return errs + ["no TEXCOORD_0"], ""
    h = np.clip(pos[:, 1] / height, 0, 1)
    if uv[:, 0].min() < 0 or uv[:, 0].max() > 1:
        errs.append("u (occlusion) outside 0..1")
    if np.abs(uv[:, 1] + 1 + h).max() > 1e-4:
        errs.append("v is not -(1 + h): off by %.4f" % float(np.abs(uv[:, 1] + 1 + h).max()))
    places = {}
    for q, n, t in zip(np.round(pos, 5), nrm, uv):
        places.setdefault(tuple(q), []).append((n, t))
    split = sum(1 for ns in places.values() if len(ns) > 1)
    if any(np.ptp(np.array([t for _, t in ns]), axis=0).max() > 1e-5 for ns in places.values()):
        errs.append("a UV seam")
    if split > 0.08 * len(places):
        errs.append("%d of %d places split: more than fracture edges" % (split, len(places)))
    return errs, "smooth: %d vertices for %d places (%d on a fracture edge); u %.2f..%.2f, median %.2f; v %.2f..%.2f" % (
        len(pos), len(places), split, uv[:, 0].min(), uv[:, 0].max(), float(np.median(uv[:, 0])), uv[:, 1].min(), uv[:, 1].max())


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
        boulder = is_boulder(name)
        if not (-0.151 if name.startswith("mossrock") or boulder else -0.12) < lo[1] < 0.12:
            errs.append("not on the ground")
        base = name.replace("_far", "").replace("_mid", "")
        _, _, bx, bh, bz = SPEC[base]
        if boulder:
            more, note = boulder_errors(name, prims, info[base][2][1] if base in info else hi[1])
            if not -0.151 < lo[1] < -0.08:
                errs.append("sides not 8 to 15 cm into the ground")
        else:
            more, note = smooth_errors(name, prims)
        errs += more
        if abs(hi[1] - bh) > (0.25 if boulder else 0.15) * bh:
            errs.append("height")
        if name.startswith("mossrock") and max(abs((hi[0] - lo[0]) / (bx[1] - bx[0]) - 1), abs((hi[2] - lo[2]) / (bz[1] - bz[0]) - 1)) > 0.15:
            errs.append("width or depth")
        if max(abs(lo[0] - bx[0]), abs(hi[0] - bx[1]), abs(lo[2] - bz[0]), abs(hi[2] - bz[1])) > 0.1 * (bx[1] - bx[0]):
            errs.append("footprint")
        if any(k in n for n in j["nodes"] for k in ("translation", "rotation", "scale", "matrix")):
            errs.append("node transform")
        if attrs != ({"POSITION", "NORMAL", "TEXCOORD_0"} if boulder else {"POSITION", "NORMAL"}):
            errs.append("attributes %s" % sorted(attrs))
        if len(set(colours)) != len(colours):
            errs.append("a colour in two primitives")
        if j.get("images") or j.get("textures"):
            errs.append("textures")
        if (area < 1e-7).any():
            errs.append("degenerate triangles")
        if name.endswith("_far") or name.endswith("_mid"):
            n_near, nlo, nhi = info[base]
            if len(t) * 3 > n_near or abs((hi[1] - lo[1]) - (nhi[1] - nlo[1])) > 0.1 * (nhi[1] - nlo[1]):
                errs.append("far twin against near")
        bad += bool(errs)
        if boulder and (aspect > 8).mean() > (0.08 if name.endswith("_far") else 0.03):
            errs.append("too many splinters")
        print("%-14s %4d tris (budget %4d, was %3d)  x %.2f..%.2f (was %.2f..%.2f)  y %.2f..%.2f (was 0..%.2f)  z %.2f..%.2f (was %.2f..%.2f)"
              % (name, len(t), budget, old_tris, lo[0], hi[0], *ox, lo[1], hi[1], oh, lo[2], hi[2], *oz))
        print("               %d colours: %s%s" % (len(colours), " ".join(sorted(colours)), "   " + note if note else ""))
        print("               thin triangles: median aspect %.1f, 95%% under %.1f, %d over 8  %s"
              % (np.median(aspect), np.percentile(aspect, 95), int((aspect > 8).sum()), "FAIL: " + ", ".join(errs) if errs else "ok"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
