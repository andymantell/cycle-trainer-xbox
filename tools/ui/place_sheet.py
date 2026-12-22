#!/usr/bin/env python3
"""The place picker's photographs (game/assets/ui/places.jpg): one sheet of
tiles, in the order of the game's scenery choices (core/ride_menu.cpp):
Mixed, each biome in BiomeId's order, then the real places.

    python3 tools/ui/place_sheet.py <folder of p-<key>.jpg stills from the game>

The stills are the game's own (tools/xbox.py shots, or a CI shots list), any
size 10:7 or so; Mixed is made of four of the others.
"""
import os
import sys

from PIL import Image, ImageOps

TILE = (400, 280)  # 281 x 196 on a 1080p screen, with some to spare
COLS = 6
ORDER = ["mixed", "alpine", "autumn", "canyon", "winter", "coast", "tuscany", "moor", "dunes", "volcano",
         "rainforest", "savanna", "fjord", "provence", "sakura", "coastpath", "spring", "cleave", "skimdalen"]
MIXED = ["fjord", "canyon", "winter", "savanna"]


def main():
    folder = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "../../game/assets/ui/places.jpg")

    def still(key, size):
        with Image.open(os.path.join(folder, f"p-{key}.jpg")) as im:
            return ImageOps.fit(im.convert("RGB"), size, Image.LANCZOS)

    rows = (len(ORDER) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * TILE[0], rows * TILE[1]))
    for i, key in enumerate(ORDER):
        x, y = i % COLS * TILE[0], i // COLS * TILE[1]
        if key == "mixed":
            w, h = TILE[0] // 2, TILE[1] // 2
            for j, k in enumerate(MIXED):
                sheet.paste(still(k, (w, h)), (x + j % 2 * w, y + j // 2 * h))
        else:
            sheet.paste(still(key, TILE), (x, y))
    sheet.save(out, quality=88)
    print(out, sheet.size, os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
