#!/usr/bin/env python3
"""Recolour the plain far twins (<name>_far.glb) of the textured plants so
they match their near models from a distance: each far material keeps its
brightness relative to the others but takes the near model's average hue
(the near model's baseColorFactor, its atlas's mean colour).

    python3 -I tools/plants/match_far.py
"""
import json
import os
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(ROOT, "game", "assets", "models")
# (Not the Utah juniper and pinyon: their atlases' means include the bark,
# so build_utah.py colours their twins itself.)
PLANTS = ["cactus_0", "cactus_1", "scrub_0", "scrub_1", "pine_0", "pine_1", "pine_2", "flowers_0", "flowers_1", "bush_0", "bush_1",
          "sage_0", "sage_1", "sage_2", "yucca_0", "yucca_1",
          "rabbitbrush_0"]


def read(path):
    with open(path, "rb") as f:
        data = f.read()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, path
    n, kind = struct.unpack_from("<II", data, 12)
    assert kind == 0x4E4F534A
    js = json.loads(data[20:20 + n])
    rest = data[20 + n:]
    return version, js, rest


def write(path, version, js, rest):
    body = json.dumps(js, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 4)
    out = struct.pack("<II", len(body), 0x4E4F534A) + body + rest
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, version, 12 + len(out)) + out)


def lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


for name in PLANTS:
    _, near, _ = read(os.path.join(MODELS, name + ".glb"))
    target = near["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3]
    path = os.path.join(MODELS, name + "_far.glb")
    version, js, rest = read(path)
    mats = js.get("materials", [])
    cols = [m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1]) for m in mats]
    avg = sum(lum(c) for c in cols) / max(len(cols), 1)
    for m, c in zip(mats, cols):
        k = lum(c) / max(avg, 1e-6)
        m.setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = [round(min(t * k, 1.0), 4) for t in target] + [1.0]
    write(path, version, js, rest)
    print(name + "_far", [m["pbrMetallicRoughness"]["baseColorFactor"] for m in mats])
