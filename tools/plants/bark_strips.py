#!/usr/bin/env python3
"""The trees' photo-scanned bark strips, for the game's high-resolution bark (world_ps barkStrip).

Each tree atlas squeezes its bark into a narrow strip (48-64 px round the whole trunk), which
build_utah.scan_bark fills with a Poly Haven scan (the scan's whole width round the girth, `vper`
metres of it along the strip). Close up that is about 50 px a metre round the trunk: blurred. The
game draws those texels from the full-size scan instead (a layer of the photo-material arrays,
game/assets/materials/materials.json "bark_*"), mapped exactly as scan_bark laid it into the strip,
and with relief (parallax occlusion mapping) from its height map near the camera.

This writes game/core/bark.h: for each strip its atlas, its rectangle (UV), the library layer,
how far down the scan the strip goes (rows / scan height), the bark's relief depth in metres and
the colour scale that brings the scan's mean to the strip's own (linear: the atlas's strip may
have been painted over or tinted after the scan, and the far twins and impostors use the atlas).

The table below repeats each scan_bark call's arguments: change both together.

    python3 -I tools/plants/bark_strips.py          # needs numpy, Pillow and the network (cached)
"""
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import build_utah as bu  # noqa: E402
import build_autumn as ba  # noqa: E402
import build_spring as bs  # noqa: E402
import build_plants as bp  # noqa: E402
import build_more as bm  # noqa: E402
import build_japan as bj  # noqa: E402
import build_last as bl  # noqa: E402

# Poly Haven asset -> its layer in materials.json.
LAYER = {
    "jolcham_oak_bark_01": "bark_oak",
    "bark_willow": "bark_hawthorn",
    "bark_willow_02": "bark_maple",
    "pine_bark": "bark_pine",
    "japanese_cedar_bark": "bark_cedar",
    "sakura_bark": "bark_sakura",
    "chinese_hackberry_bark": "bark_beech",
    "japanese_hackberry_bark": "bark_hornbeam",
}
# How deep the bark's furrows are, metres (the scan's height 0..1 spans this): oak's ridges
# 2-3 cm, the willow-like scans (maple, hawthorn) 1.5, pine's plates 2.5, the cedar's stringy
# bark 1.2, cherry's smooth banded bark a few mm.
DEPTH = {"bark_oak": 0.025, "bark_hawthorn": 0.015, "bark_maple": 0.015, "bark_pine": 0.025,
         "bark_cedar": 0.012, "bark_sakura": 0.004, "bark_beech": 0.003, "bark_hornbeam": 0.006}

# (atlas, rect in its pixels, scan, vper, circ): as the scan_bark calls. Each atlas's strips
# together (the renderer indexes them by atlas: first and count).
# Beech and hornbeam: their strips are painted, not scanned (smooth grey bark), so the full-size
# scan (Chinese hackberry, smooth grey with lichen spots, for beech; Japanese hackberry, fluted,
# for hornbeam) is a picture of its own there, keeping its proportions round the tree's girth
# (trunk_r, vper as build_autumn.TREES; Spring's V twice as often) and matched to the strip's colour.
STRIPS = [
    ("autumn", ba.AU_BARK["oak"], "jolcham_oak_bark_01", 1.3, 2 * math.pi * 0.2),
    ("autumn", ba.AU_BARK["maple"], "bark_willow_02", 1.6, 2 * math.pi * 0.14),
    ("autumn", ba.AU_BARK["beech"], "chinese_hackberry_bark", 1.6, 2 * math.pi * 0.145),
    ("autumn", ba.AU_BARK["hornbeam"], "japanese_hackberry_bark", 1.6, 2 * math.pi * 0.12),
    ("spring", bs.BARK["oak"], "jolcham_oak_bark_01", 0.65, 2 * math.pi * 0.2),
    ("spring", bs.BARK["maple"], "bark_willow_02", 0.8, 2 * math.pi * 0.14),
    ("spring", bs.BARK["may"], "bark_willow", 0.8, 2 * math.pi * 0.17),
    ("spring", bs.BARK["beech"], "chinese_hackberry_bark", 0.8, 2 * math.pi * 0.145),
    ("spring", bs.BARK["hornbeam"], "japanese_hackberry_bark", 0.8, 2 * math.pi * 0.12),
    ("pine", bp.PINE_BARK, "pine_bark", 2.0, 2 * math.pi * 0.15),
    ("sakura", bm.SK_BARK, "sakura_bark", 1.4, 2 * math.pi * 0.19),
    ("med", bm.MD_BARK["pine"], "pine_bark", 1.8, 2 * math.pi * 0.25),
    ("med", bm.MD_BARK["cypress"], "japanese_cedar_bark", 1.6, 2 * math.pi * 0.17),
    ("japan", bj.CD_BARK, "japanese_cedar_bark", 2.0, 2 * math.pi * 0.15),
    ("snowpine", bl.SN_BARK, "pine_bark", 2.0, 2 * math.pi * 0.12),
    ("hedge", bl.HW_BARK, "bark_willow", 1.6, 2 * math.pi * 0.11),
]

# Drawn in grey (the scan's luminance, coloured by the strip's mean): the stand-in scans, whose own
# hue (brown) is far from the painted bark's (grey), so a per-channel scale would blow up their blue.
GREY = {"bark_beech", "bark_hornbeam"}

TEX = os.path.join(ROOT, "game", "assets", "plants", "textures")
OUT = os.path.join(ROOT, "game", "core", "bark.h")


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def main():
    rows_out = []
    scans = {}
    for atlas, rect, asset, vper, circ in STRIPS:
        if asset not in scans:
            maps, _, _ = bu._scan_maps(asset)
            col = maps["Diffuse"]
            lc = lin(col).reshape(-1, 3)
            scans[asset] = (col.shape[1], col.shape[0], lc.mean(0), float((lc @ np.array([0.2126, 0.7152, 0.0722])).mean()))
        W, H, scan_mean, scan_lum = scans[asset]
        rows = max(8, int(round(W * vper / circ)))  # (as scan_bark)
        img = Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB")
        size = img.size[0]
        a = np.asarray(img, np.float32) / 255.0
        x0, y0, x1, y1 = rect
        strip = lin(a[y0 + 2:y1 - 2, x0 + 1:x1 - 1]).reshape(-1, 3).mean(0)
        layer = LAYER[asset]
        grey = layer in GREY
        k = strip / max(scan_lum, 1e-4) if grey else strip / np.maximum(scan_mean, 1e-4)
        rows_out.append((atlas, [x0 / size, y0 / size, x1 / size, y1 / size], layer, -rows / H if grey else rows / H, DEPTH[layer], k))
        print(f"{atlas:9s} {layer:13s} rect {rect} rows {rows}/{H} k {np.round(k, 3)}")
    with open(OUT, "w") as f:
        f.write("// Made by tools/plants/bark_strips.py: don't edit by hand.\n")
        f.write("// The trees' photo-scanned bark strips (build_utah.scan_bark): world_ps draws their texels\n")
        f.write("// from the full-size scan, a layer of the photo-material arrays (core/material.h\n")
        f.write("// kMaterialLibrary \"bark_*\"), mapped as scan_bark laid it in, with relief near the camera.\n")
        f.write("#pragma once\n\n")
        f.write("struct BarkStrip {\n")
        f.write("  const char* atlas;   // core/material.h kPlantAtlases\n")
        f.write("  float rect[4];       // its strip in the atlas: u0, v0, u1, v1\n")
        f.write("  const char* layer;   // core/material.h kMaterialLibrary\n")
        f.write("  float vScale;        // the scan's height that the strip's height stands for (below 0: drawn in grey)\n")
        f.write("  float depth;         // metres the bark's height map spans (its relief)\n")
        f.write("  float k[3];          // linear colour scale: the scan's mean (in grey: its luminance) to the strip's\n")
        f.write("};\n\n")
        f.write("constexpr BarkStrip kBarkStrips[] = {\n")
        for atlas, r, layer, vs, d, k in rows_out:
            rr = ", ".join(f"{x:.6f}f" for x in r)
            kk = ", ".join(f"{x:.4f}f" for x in k)
            f.write(f'    {{"{atlas}", {{{rr}}}, "{layer}", {vs:.5f}f, {d:.4f}f, {{{kk}}}}},\n')
        f.write("};\n")
        f.write("constexpr int kBarkStripCount = int(sizeof kBarkStrips / sizeof kBarkStrips[0]);\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
