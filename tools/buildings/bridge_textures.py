# bridge_textures.py - the bridges' two tiling photo textures, as textured-model atlases.
#
# Run:  python3 -I tools/buildings/bridge_textures.py [name ...]   (no names: every set)
#
# The bridges (core/scenery.cpp bridgeOver) are built along the road's own curve, so they aren't
# models: their quads carry texture coordinates in metres instead, and the atlas repeats (the
# plants' sampler wraps). Two CC0 photo sets from Poly Haven (polyhaven.com), at 1k:
#   masonry  castle_wall_varriation  coursed stone, for a road's bridge
#   timber   weathered_planks        grey boards, for a trail's footbridge
#   drystone stone_wall              rough unmortared stones (2 m across), for the field walls
#                                    (core/walls.cpp)
# Written to game/assets/plants/textures/<name>_{albedo.jpg,normal.png,rough.jpg,ao.png,mask.png}
# (the mask all opaque). Normals are DirectX (nor_dx), like the other atlases.
import io
import json
import os
import sys
import urllib.request

from PIL import Image

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TEX = os.path.join(ROOT, "game", "assets", "plants", "textures")
SETS = {"masonry": "castle_wall_varriation", "timber": "weathered_planks", "drystone": "stone_wall"}
MAPS = {"Diffuse": ("_albedo.jpg", "RGB"), "nor_dx": ("_normal.png", "RGB"), "Rough": ("_rough.jpg", "L"), "AO": ("_ao.png", "L")}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "cycle-trainer-materials/1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    want = sys.argv[1:] or list(SETS)
    for name, asset in SETS.items():
        if name not in want:
            continue
        files = json.loads(get("https://api.polyhaven.com/files/" + asset).decode())
        for kind, (suffix, mode) in MAPS.items():
            fmt = "png" if kind.startswith("nor") else "jpg"
            img = Image.open(io.BytesIO(get(files[kind]["1k"][fmt]["url"]))).convert(mode).resize((1024, 1024), Image.LANCZOS)
            path = os.path.join(TEX, name + suffix)
            img.save(path, quality=90) if suffix.endswith(".jpg") else img.save(path)
            print(path)
        Image.new("L", (1024, 1024), 255).save(os.path.join(TEX, name + "_mask.png"))


if __name__ == "__main__":
    main()
