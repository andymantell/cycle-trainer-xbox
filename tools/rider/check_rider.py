"""Check the rider and bike .glb files against the game's textured-model
format: one mesh, no node transform, POSITION + NORMAL + TEXCOORD_0 only,
every material named plant:<one of the four rider and bike atlases>, no images, uv within 0..1, unit
normals that agree with the winding, and the four kit colours in each body.

    python3 -I tools/rider/check_rider.py
"""
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_rider import KIT, KIT_D, MODELS, SETS, TRIM, TRIM_D  # noqa: E402
from meshkit import read_glb  # noqa: E402


def main():
    bad = 0
    names = sorted({s[k] for s in SETS.values() for k in ("frame", "wheel", "crank", "pedal", "body", "head", "thigh", "shin", "foot")})
    for name in names:
        path = os.path.join(MODELS, name + ".glb")
        lo, hi, tris, cols, j = read_glb(path)
        d = open(path, "rb").read()
        jl = struct.unpack_from("<I", d, 12)[0]
        b = d[20 + jl + 8:]
        atlases = ("bike", "bike2", "rider", "rider2")

        def acc(i):
            a = j["accessors"][i]
            bv = j["bufferViews"][a["bufferView"]]
            n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
            dt = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[a["componentType"]]
            return np.frombuffer(b, dt, a["count"] * n, bv.get("byteOffset", 0)).reshape(-1, n)
        errs = []
        if len(j["meshes"]) != 1 or len(j["nodes"]) != 1 or any(k in j["nodes"][0] for k in ("translation", "rotation", "scale", "matrix")):
            errs.append("one mesh on one node with no transform")
        if any(j.get(k) for k in ("images", "textures", "samplers", "skins", "animations")):
            errs.append("images or other extras")
        if any(m["name"] not in ["plant:" + a for a in atlases] for m in j["materials"]):
            errs.append("material names")
        for pr in j["meshes"][0]["primitives"]:
            if sorted(pr["attributes"]) != ["NORMAL", "POSITION", "TEXCOORD_0"] or pr.get("mode", 4) != 4:
                errs.append("attributes")
            P, N, T = (acc(pr["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
            idx = acc(pr["indices"]).ravel().reshape(-1, 3)
            if T.min() < 0 or T.max() > 1:
                errs.append("uv range")
            if np.abs(np.linalg.norm(N, axis=1) - 1).max() > 1e-3:
                errs.append("unit normals")
            t = P[idx]
            gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            if (np.sum(gn * N[idx].sum(1), axis=1) < 0).any():
                errs.append("winding against normals")
        if "body" in name:
            for c in (KIT, TRIM, KIT_D, TRIM_D):
                if not any(max(abs(a - b) for a, b in zip(c, k)) <= 1 for k in cols):
                    errs.append("kit colour %s missing" % (c,))
        print("%-12s %5d tris, %2d primitives  %s" % (name, tris, len(j["materials"]), "ok" if not errs else "FAIL: " + ", ".join(sorted(set(errs)))))
        bad += bool(errs)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
