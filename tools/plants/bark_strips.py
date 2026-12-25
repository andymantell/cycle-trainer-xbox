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
import build_broadleaf as bb  # noqa: E402
import build_lapland as blp  # noqa: E402
import build_savanna as bsv  # noqa: E402
import build_wild as bw  # noqa: E402
import build_rainforest as brf  # noqa: E402
import build_rotorua as brt  # noqa: E402
import build_tropic as btr  # noqa: E402
import build_woodfloor as bwf  # noqa: E402
import build_oak as bo  # noqa: E402
import build_fjord_trees as bft  # noqa: E402
import build_rftrees as brt2  # noqa: E402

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
    "trident_maple_bark": "bark_sycamore",
    "tree_bark_03": "bark_rough",
    "fever_tree_bark": "bark_fever",
    "metasequoia_bark": "bark_redwood",
    "chinese_cedar_bark": "bark_stringy",
    "palm_tree_bark": "bark_palm",
}
# How deep the bark's furrows are, metres (the scan's height 0..1 spans this): oak's ridges
# 2-3 cm, the willow-like scans (maple, hawthorn) 1.5, pine's plates 2.5, the cedar's stringy
# bark 1.2, cherry's smooth banded bark a few mm.
DEPTH = {"bark_oak": 0.025, "bark_hawthorn": 0.015, "bark_maple": 0.015, "bark_pine": 0.025,
         "bark_cedar": 0.012, "bark_sakura": 0.004, "bark_beech": 0.003, "bark_hornbeam": 0.006,
         "bark_sycamore": 0.008, "bark_rough": 0.02, "bark_fever": 0.002, "bark_redwood": 0.03, "bark_stringy": 0.015,
         "bark_palm": 0.006}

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
    # The rest of the trees: painted strips, each given the nearest scan Poly Haven has (CC0), drawn
    # in proportion round the girth (radius and vper as the builders' trunks; wraps: how many times
    # the strip goes round, tubew/trunk rep). No birch scan exists there: birches keep their strips.
    ("broadleaf", bb.BL_BARK["sycamore"], "trident_maple_bark", 1.6, 2 * math.pi * 0.17),
    ("broadleaf", bb.BL_BARK["beech"], "chinese_hackberry_bark", 1.6, 2 * math.pi * 0.15),
    ("broadleaf", bb.BL_BARK["rowan"], "sakura_bark", 1.6, 2 * math.pi * 0.11),
    ("med", bm.MD_BARK["olive"], "tree_bark_03", 1.6, 2 * math.pi * 0.2),
    ("juniper", bu.TREE_BARK, "chinese_cedar_bark", 1.6, 2 * math.pi * 0.15),
    ("pinyon", bu.TREE_BARK, "pine_bark", 1.6, 2 * math.pi * 0.17),
    ("tropic", btr.CO_TRUNK, "palm_tree_bark", btr.CO_VPER, 2 * math.pi * 0.13),
    ("savanna", bw.AC_BARK, "tree_bark_03", 1.6, 2 * math.pi * 0.2),
    ("savanna", bw.BB_BARK, "japanese_hackberry_bark", 3.0, 2 * math.pi * 1.7, 4),
    ("jungle", bw.JG_BARK, "chinese_hackberry_bark", 2.0, 2 * math.pi * 0.3),
    ("jungle", bw.KP_BARK, "chinese_hackberry_bark", 2.4, 2 * math.pi * 0.5, 2),
    ("rainforest", brf.RG_BARK, "japanese_hackberry_bark", brf.RG_VPER, 2 * math.pi * 1.0, brf.RG_WRAPS),
    ("bushland", bsv.TB_BARK, "tree_bark_03", 1.3, 2 * math.pi * 0.08),
    ("bushland", bsv.EU_BARK, "trident_maple_bark", 2.5, 2 * math.pi * 0.3),
    ("bushland", bsv.FV_BARK, "fever_tree_bark", 4.0, 2 * math.pi * 0.3),
    ("woodfloor", bwf.BRANCH_BARK, "tree_bark_03", 1.7, 2 * math.pi * 0.05),
    # The stumps' and the sawn logs' (the trail's "Roots" and "Log pile", the woods' stump and log): scans laid in.
    ("woodfloor", bwf.STUMP_BARK, bwf.STUMP_SCAN, bwf.STUMP_VPER, 2 * math.pi * bwf.STUMP_R),
    ("woodfloor", bwf.POLE_BARK, bwf.POLE_SCAN, bwf.POLE_VPER, 2 * math.pi * bwf.POLE_R),
    ("lapland", blp.SP_BARK, "pine_bark", 1.0, 2 * math.pi * 0.15),
    ("lapland", blp.PI_BARK, "pine_bark", 0.36 * 15 * 1.01, 2 * math.pi * 0.17),
    ("lapland", blp.PI_ORANGE, "pine_bark", 0.36 * 15 * 1.01, 2 * math.pi * 0.12),
    ("rotorua", brt.RW_BARK, "metasequoia_bark", 12.0, 2 * math.pi * 1.0, brt.RW_REP),
    ("rotorua", brt.RP_BARK, "pine_bark", 9.0, 2 * math.pi * 0.35, brt.RP_REP),
    ("rotorua", brt.KN_BARK, "chinese_cedar_bark", 1.1, 2 * math.pi * 0.05),
    # The English woods' real-height trees (build_oak.py, build_woodtrees.py; their autumn atlases
    # hold the same strip): each limb's tube wraps the strip once round, vper scaled by its radius
    # from the 0.36 m trunk the scan was laid for. Oak, beech and maple are scans laid in; hornbeam
    # is painted (no fluted grey scan on Poly Haven) and given the Japanese hackberry, as above.
    # Silver birch keeps its painted strip (no birch scan).
    ("oak", bo.BARK, "jolcham_oak_bark_01", bo.VPER, 2 * math.pi * 0.36),
    ("beech", bo.BARK, "chinese_hackberry_bark", bo.VPER, 2 * math.pi * 0.36),
    ("hornbeam", bo.BARK, "japanese_hackberry_bark", bo.VPER, 2 * math.pi * 0.36),
    ("maple", bo.BARK, "tree_bark_03", bo.VPER, 2 * math.pi * 0.36),
    ("oakau", bo.BARK, "jolcham_oak_bark_01", bo.VPER, 2 * math.pi * 0.36),
    ("beechau", bo.BARK, "chinese_hackberry_bark", bo.VPER, 2 * math.pi * 0.36),
    ("hornbeamau", bo.BARK, "japanese_hackberry_bark", bo.VPER, 2 * math.pi * 0.36),
    ("mapleau", bo.BARK, "tree_bark_03", bo.VPER, 2 * math.pi * 0.36),
    # Rotorua's real-height trees (build_rotorua_trees.py), laid as the oak's: scans laid in.
    ("sequoia", bo.BARK, "metasequoia_bark", 4.0, 2 * math.pi * 0.36),
    ("radiata", bo.BARK, "pine_bark", 4.0, 2 * math.pi * 0.36),
    ("kunzea", bo.BARK, "chinese_cedar_bark", 4.0, 2 * math.pi * 0.36),
    # The Alpine stage's real-height trees (build_alpine_trees.py), likewise.
    ("spruce", bo.BARK, "pine_bark", 4.0, 2 * math.pi * 0.36),
    ("larch", bo.BARK, "metasequoia_bark", 4.0, 2 * math.pi * 0.36),
    ("arolla", bo.BARK, "chinese_cedar_bark", 4.0, 2 * math.pi * 0.36),
    # The Fjords stage's real-height trees (build_fjord_trees.py). The Scots pine's strip is in three parts (the lower
    # trunk's plates, a tawny stretch, the orange of the upper trunk and limbs), each a third of a strip's height and
    # of its 4 m. The rowan's is the cherry scan, greyed. The downy birch keeps its painted strip (no birch scan).
    ("nordpine", bft.PINE_ORANGE, "pine_bark", bft.PINE_VPER, 2 * math.pi * 0.36),
    ("nordpine", bft.PINE_TAWNY, "pine_bark", bft.PINE_VPER, 2 * math.pi * 0.36),
    ("nordpine", bft.PINE_PLATE, "pine_bark", bft.PINE_VPER, 2 * math.pi * 0.36),
    ("rowan", bo.BARK, "sakura_bark", 4.0, 2 * math.pi * 0.36),
    # The Rainforest's real-height trees (build_rftrees.py): each species' strip with its scan laid in, at the
    # oaks' proportions (VPER metres up a 0.36 m trunk, its girth round).
    ("gavilan", brt2.BARK, brt2.SCANS["gavilan"], brt2.VPER, brt2.CIRC),
    ("virola", brt2.BARK, brt2.SCANS["virola"], brt2.VPER, brt2.CIRC),
    ("ceiba", brt2.BARK, brt2.SCANS["ceiba"], brt2.VPER, brt2.CIRC),
    ("almendro", brt2.BARK, brt2.SCANS["almendro"], brt2.VPER, brt2.CIRC),
    # The Lapland stage's real-height trees (build_lapland_trees.py): the spruce's strip as the Alpine spruce's, the
    # Scots pine's as the nordpine's three stretches. The mountain birch keeps its painted strip (no birch scan).
    ("snowspruce", bo.BARK, "pine_bark", 4.0, 2 * math.pi * 0.36),
    ("snowscots", bft.PINE_ORANGE, "pine_bark", bft.PINE_VPER, 2 * math.pi * 0.36),
    ("snowscots", bft.PINE_TAWNY, "pine_bark", bft.PINE_VPER, 2 * math.pi * 0.36),
    ("snowscots", bft.PINE_PLATE, "pine_bark", bft.PINE_VPER, 2 * math.pi * 0.36),
    # The Dunes stage's black pine (build_dunes_trees.py): the pine scan greyed and darkened, in the nordpine's three
    # stretches (its Scots pine wears the nordpine atlas itself).
    ("corsican", bft.PINE_ORANGE, "pine_bark", bft.PINE_VPER, 2 * math.pi * 0.36),
    ("corsican", bft.PINE_TAWNY, "pine_bark", bft.PINE_VPER, 2 * math.pi * 0.36),
    ("corsican", bft.PINE_PLATE, "pine_bark", bft.PINE_VPER, 2 * math.pi * 0.36),
    # The Cherry blossom valley's real-height trees (build_sakura_trees.py), laid as the oak's: the cherry's strip the
    # cherry scan darkened, the sugi's the Japanese cedar scan brought to its red-brown.
    ("yoshino", bo.BARK, "sakura_bark", 4.0, 2 * math.pi * 0.36),
    ("sugi", bo.BARK, "japanese_cedar_bark", 4.0, 2 * math.pi * 0.36),
    # Tuscany's and Provence's real-height trees (build_med_trees.py), laid as the oak's, one strip each: the olive's
    # the willow scan greyed, the cypress's the Japanese cedar scan greyed, the stone pine's the pine scan.
    ("olivetree", bo.BARK, "bark_willow_02", 4.0, 2 * math.pi * 0.36),
    ("ccypress", bo.BARK, "japanese_cedar_bark", 4.0, 2 * math.pi * 0.36),
    ("umbrella", bo.BARK, "pine_bark", 4.0, 2 * math.pi * 0.36),
    # The Savanna's real-height thorn trees (build_savanna_trees.py), laid as the oak's, one strip each: the umbrella
    # thorn's the willow scan darkened and browned, the fever tree's the fever tree scan (a dull green) brought to its
    # powdery yellow-green (drawn in grey: its luminance, in the strip's colour).
    ("tortilis", bo.BARK, "bark_willow_02", 4.0, 2 * math.pi * 0.36),
    ("yfever", bo.BARK, "fever_tree_bark", 4.0, 2 * math.pi * 0.36),
    # The Red rock canyon's real-height trees (build_canyon_trees.py), laid as the oak's, one strip each: the Utah
    # juniper's the Chinese cedar scan (stringy) greyed to silver-tan, the pinyon's the pine scan darkened and greyed.
    ("osteo", bo.BARK, "chinese_cedar_bark", 4.0, 2 * math.pi * 0.36),
    ("edulis", bo.BARK, "pine_bark", 4.0, 2 * math.pi * 0.36),
    # The British stages' real-height hawthorn (build_hawthorn_trees.py), laid as the oak's, one strip: the willow scan
    # (grey-brown, in short scaly ridges) greyed.
    ("thorn", bo.BARK, "bark_willow_02", 4.0, 2 * math.pi * 0.36),
]

# Atlases whose trees stand in boles of modelled bark (build_boles.py): a second strip for those, an atlas higher, the
# whole scan to its height, with no relief of the shader's (the furrows are in the mesh).
BOLES = {"oak": 2, "oakau": 2, "beech": 2, "beechau": 2, "hornbeam": 2, "hornbeamau": 2, "maple": 2, "mapleau": 2, "sequoia": 4, "radiata": 2,
         "spruce": 2, "larch": 2, "sugi": 2, "nordpine": 2, "corsican": 1,
         "olivetree": 2, "ccypress": 2, "umbrella": 1, "yoshino": 2, "tortilis": 2, "osteo": 2, "edulis": 2,
         "gavilan": 2, "virola": 2, "ceiba": 4, "almendro": 4}  # (atlas: how many times round, as build_boles.py wraps)

# Drawn in grey (the scan's luminance, coloured by the strip's mean): the stand-in scans, whose own
# hue (brown) is far from the painted bark's (grey), so a per-channel scale would blow up their blue.
GREY = {"bark_beech", "bark_hornbeam"}  # (and any strip whose scale's channels differ by more than GREY_SPREAD)
GREY_SPREAD = 1.5

# The strips build_utah.scan_bark laid its scan into (the rest are painted).
SCAN_LAID = {(a, tuple(r)) for a, r, *_ in STRIPS[:16] if (a, tuple(r)) not in
             {("autumn", tuple(ba.AU_BARK["beech"])), ("autumn", tuple(ba.AU_BARK["hornbeam"])),
              ("spring", tuple(bs.BARK["beech"])), ("spring", tuple(bs.BARK["hornbeam"]))}}
SCAN_LAID |= {("woodfloor", tuple(bwf.STUMP_BARK)), ("woodfloor", tuple(bwf.POLE_BARK))}
SCAN_LAID |= {(a, tuple(bo.BARK)) for a in ("oak", "beech", "maple", "oakau", "beechau", "mapleau")}
SCAN_LAID |= {(a, tuple(bo.BARK)) for a in ("sequoia", "radiata")}  # (kanuka's is greyed after: drawn in grey)
SCAN_LAID |= {(a, tuple(bo.BARK)) for a in ("spruce", "larch")}  # (the arolla's is greyed after: drawn in grey)
SCAN_LAID |= {(s, tuple(brt2.BARK)) for s in brt2.SPECIES}
SCAN_LAID |= {("snowspruce", tuple(bo.BARK))}  # (Lapland's spruce: the Alpine spruce's strip)
SCAN_LAID |= {(a, tuple(bo.BARK)) for a in ("yoshino", "sugi")}  # (the Cherry blossom valley's: each its own tree's scan)
SCAN_LAID |= {("umbrella", tuple(bo.BARK))}  # (the stone pine's: the pine scan nearly as it is; the olive's and the cypress's are greyed after: drawn in grey if their scale says so)

TEX = os.path.join(ROOT, "game", "assets", "plants", "textures")
OUT = os.path.join(ROOT, "game", "core", "bark.h")


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def main():
    rows_out = []
    scans = {}
    order = []  # (each atlas's strips together, in their first's order)
    for st in STRIPS:
        if st[0] not in order:
            order.append(st[0])
    for st in sorted(STRIPS, key=lambda st: order.index(st[0])):
        atlas, rect, asset, vper, circ = st[:5]
        wraps = st[5] if len(st) > 5 else 1
        circ = circ / wraps  # (the girth the strip's width goes round)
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
        k = strip / np.maximum(scan_mean, 1e-4)
        laid = (atlas, tuple(rect)) in SCAN_LAID  # (the atlas holds this very scan: matched as it is)
        grey = layer in GREY or (not laid and k.max() / max(k.min(), 1e-4) > GREY_SPREAD)
        if grey:
            k = strip / max(scan_lum, 1e-4)
        rows_out.append((atlas, [x0 / size, y0 / size, x1 / size, y1 / size], layer, -rows / H if grey else rows / H, DEPTH[layer], k, wraps))
        if atlas in BOLES and tuple(rect) in (tuple(bo.BARK), tuple(bft.PINE_PLATE)):  # (a pine's: its lower trunk's plates)
            rows_out.append((atlas, [x0 / size, y0 / size - 1, x1 / size, y1 / size - 1], layer, -1.0 if grey else 1.0, 0.0, k, BOLES[atlas]))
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
        f.write("  int wraps;           // how many times the strip goes round its trunk (1, 2, 4 or 8)\n")
        f.write("};\n\n")
        f.write("constexpr BarkStrip kBarkStrips[] = {\n")
        for atlas, r, layer, vs, d, k, wraps in rows_out:
            rr = ", ".join(f"{x:.6f}f" for x in r)
            kk = ", ".join(f"{x:.4f}f" for x in k)
            f.write(f'    {{"{atlas}", {{{rr}}}, "{layer}", {vs:.5f}f, {d:.4f}f, {{{kk}}}, {wraps}}},\n')
        f.write("};\n")
        f.write("constexpr int kBarkStripCount = int(sizeof kBarkStrips / sizeof kBarkStrips[0]);\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
