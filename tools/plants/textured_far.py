#!/usr/bin/env python3
"""Far twins for the Utah plants and the broadleaved trees that keep the near model's look: the same
atlas (material "plant:<atlas>"), its trunk, and a share of its leaf cards,
each card grown about its centre so the crown keeps about the same cover.
From the road they read as the same tree, not a faceted solid one.

    python3 -I tools/plants/textured_far.py            # all of them
    python3 -I tools/plants/textured_far.py juniper_0  # just these

The near model's cards are its 4-vertex islands (two triangles each); its
wood is the bigger islands, of which the far twin keeps the few biggest
(the trunk and main limbs).
"""
import json
import math
import os
import struct
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(ROOT, "game", "assets", "models")
# name: (share of the cards kept, how much each grows, wood islands kept)
PLANTS = {
    "juniper_0": (0.22, 1.75, 1), "juniper_1": (0.22, 1.75, 1), "juniper_2": (0.22, 1.75, 1),
    "pinyon_0": (0.22, 1.75, 1), "pinyon_1": (0.22, 1.75, 1),
    "sage_0": (0.3, 1.5, 1), "sage_1": (0.3, 1.5, 1), "sage_2": (0.3, 1.5, 1),
    "yucca_0": (0.3, 1.4, 0), "yucca_1": (0.3, 1.4, 0),
    "rabbitbrush_0": (0.3, 1.5, 0),
    # the broadleaves and birches (tools/plants/build_broadleaf.py)
    "tree_0": (0.1, 2.4, 1), "tree_1": (0.09, 2.1, 1), "tree_2": (0.12, 2.15, 1),
    # the Autumn woods' trees (tools/plants/build_autumn.py)
    "autumn_0": (0.13, 1.95, 1), "autumn_1": (0.1, 1.95, 1), "autumn_2": (0.13, 1.95, 1), "autumn_3": (0.12, 1.9, 1),
    "birch_0": (0.14, 1.9, 3), "birch_1": (0.14, 1.9, 3), "birch_2": (0.14, 1.9, 3), "birch_3": (0.14, 1.9, 3),  # (their trunk is three islands: foot, white bark, dark top)
}


def read(path):
    data = open(path, "rb").read()
    n = struct.unpack_from("<I", data, 12)[0]
    js = json.loads(data[20:20 + n])
    binc = data[20 + n + 8:]

    def acc(i):
        a = js["accessors"][i]
        v = js["bufferViews"][a["bufferView"]]
        dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        arr = np.frombuffer(binc, dt, a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0))
        return arr.reshape(a["count"], k) if k > 1 else arr
    (p,) = js["meshes"][0]["primitives"]
    at = p["attributes"]
    return js, acc(at["POSITION"]).copy(), acc(at["NORMAL"]).copy(), acc(at["TEXCOORD_0"]).copy(), acc(p["indices"]).reshape(-1, 3)


def write(path, name, near_js, P, N, U, I):
    chunks, views, accs = [], [], []

    def add(arr, ctype, typ, target, minmax=False):
        raw = arr.tobytes()
        off = sum(len(c) for c in chunks)
        chunks.append(raw + b"\0" * (-len(raw) % 4))
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw), "target": target})
        a = {"bufferView": len(views) - 1, "componentType": ctype, "count": len(arr), "type": typ}
        if minmax:
            a["min"], a["max"] = arr.min(axis=0).tolist(), arr.max(axis=0).tolist()
        accs.append(a)
        return len(accs) - 1
    pa = add(P.astype(np.float32), 5126, "VEC3", 34962, True)
    na = add(N.astype(np.float32), 5126, "VEC3", 34962)
    ua = add(U.astype(np.float32), 5126, "VEC2", 34962)
    ia = add(I.astype(np.uint16).reshape(-1), 5123, "SCALAR", 34963)
    binc = b"".join(chunks)
    js = {"asset": {"generator": "tools/plants/textured_far.py", "version": "2.0"}, "scene": 0,
          "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
          "materials": near_js["materials"],
          "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": pa, "NORMAL": na, "TEXCOORD_0": ua}, "indices": ia, "material": 0}]}],
          "buffers": [{"byteLength": len(binc)}], "bufferViews": views, "accessors": accs}
    body = json.dumps(js, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 4)
    out = struct.pack("<II", len(body), 0x4E4F534A) + body + struct.pack("<II", len(binc), 0x004E4942) + binc
    open(path, "wb").write(struct.pack("<III", 0x46546C67, 2, 12 + len(out)) + out)


def islands(n, I):
    par = list(range(n))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b, c in I:
        par[f(b)] = f(a)
        par[f(c)] = f(a)
    tris = defaultdict(list)
    for t, tri in enumerate(I):
        tris[f(int(tri[0]))].append(t)
    return list(tris.values())


def far_twin(name, share, grow, wood_kept):
    # (build_broadleaf.py leaves a lean build of its trees, a slim trunk and the cards, as <name>_farsrc.glb)
    src = os.path.join(MODELS, name + "_farsrc.glb")
    near_js, P, N, U, I = read(src if os.path.exists(src) else os.path.join(MODELS, name + ".glb"))
    isl = islands(len(P), I)
    cards = [t for t in isl if len({int(v) for tt in t for v in I[tt]}) == 4]
    wood = sorted((t for t in isl if len({int(v) for tt in t for v in I[tt]}) > 4), key=len, reverse=True)[:wood_kept]
    # An even spread of the cards: sorted round the crown and up it, every k-th.
    cen = lambda t: P[np.unique(I[t].reshape(-1))].mean(axis=0)
    mid = P.mean(axis=0)
    cards.sort(key=lambda t: (round(float(cen(t)[1]) * 2), math.atan2(cen(t)[2] - mid[2], cen(t)[0] - mid[0])))
    step = 1.0 / share
    keep = [cards[int(i * step)] for i in range(int(len(cards) * share))]
    P2, N2, U2, I2 = [], [], [], []
    remap = {}

    def take(ts, about=None):
        for t in ts:
            tri = []
            for v in I[t]:
                v = int(v)
                if v not in remap:
                    p = P[v] if about is None else about + (P[v] - about) * grow
                    remap[v] = len(P2)
                    P2.append(p)
                    N2.append(N[v])
                    U2.append(U[v])
                tri.append(remap[v])
            I2.append(tri)
    for t in wood:
        take(t)
    for t in keep:
        take(t, cen(t))
    P2 = np.array(P2)
    P2[:, 1] = np.maximum(P2[:, 1], 0.0)  # grown low cards stay above the ground
    write(os.path.join(MODELS, name + "_far.glb"), name + "_far", near_js, P2, np.array(N2), np.array(U2), np.array(I2))
    print(f"{name}_far: {len(I2)} triangles, {len(keep)} of {len(cards)} cards")


names = sys.argv[1:] or list(PLANTS)
for n in names:
    far_twin(n, *PLANTS[n])
