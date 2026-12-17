#!/usr/bin/env python3
"""Turntables: the camera taken right round the rider, as a GIF.

A still often hides a change in the land's shape (gullies, spurs) that shows
at once when the view moves. This writes a shot list that takes the camera
round the rider in steps (--orbit, degrees), for `xbox.py shots` (or the
desktop's --shot-list), and puts the pictures it makes together as GIFs.

  python tools/turntable.py list <out.txt> <name> <steps> -- <game options>
      e.g. ... list shots/tt.txt moor 36 -- --bike mtb --biome moor --seed 6 --view chase --s 1300 --zoom 3.8
      Add --pair "<option>" to make a second turntable with that option
      (e.g. --pair "--erosion off"): <name>-off frames, for a side by side.
  python tools/turntable.py gif <pictures dir> <name> <out.gif> [--width 640] [--ms 120]
      <name>-o000.jpg ... in order; with <name>-off-o*.jpg there too, the two side by side.

The GIF needs Pillow (pip install pillow).
"""
import glob
import os
import sys


def make_list(out, name, steps, opts, pair):
    lines = [f"# Turntable {name}: {steps} steps round the rider (tools/turntable.py)."]
    for tag, extra in [("", "")] + ([("-off", " " + pair)] if pair else []):
        for i in range(steps):
            deg = 360.0 * i / steps
            lines.append(f"{name}{tag}-o{i:03d} {opts}{extra} --orbit {deg:.1f}")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{out}: {len(lines) - 1} pictures")


def make_gif(folder, name, out, width, ms):
    from PIL import Image, ImageDraw

    def frames(prefix):
        return sorted(glob.glob(os.path.join(folder, f"{prefix}-o[0-9][0-9][0-9].*")))

    a, b = frames(name), frames(name + "-off")
    if not a:
        sys.exit(f"no {name}-o###.* pictures in {folder}")
    out_frames = []
    for i, path in enumerate(a):
        im = Image.open(path).convert("RGB")
        h = round(im.height * width / im.width)
        im = im.resize((width, h), Image.LANCZOS)
        if b and i < len(b):
            other = Image.open(b[i]).convert("RGB").resize((width, h), Image.LANCZOS)
            both = Image.new("RGB", (width * 2 + 4, h), (0, 0, 0))
            both.paste(im, (0, 0))
            both.paste(other, (width + 4, 0))
            d = ImageDraw.Draw(both)
            d.text((8, 6), "new", fill=(255, 255, 255))
            d.text((width + 12, 6), "before", fill=(255, 255, 255))
            im = both
        out_frames.append(im.quantize(colors=255, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG))
    out_frames[0].save(out, save_all=True, append_images=out_frames[1:], duration=ms, loop=0, optimize=True)
    print(f"{out}: {len(out_frames)} frames")


def main(argv):
    if len(argv) >= 5 and argv[1] == "list" and "--" in argv:
        cut = argv.index("--")
        head, opts = argv[2:cut], argv[cut + 1:]
        pair = None
        if "--pair" in head:
            k = head.index("--pair")
            pair = head[k + 1]
            head = head[:k] + head[k + 2:]
        out, name, steps = head[0], head[1], int(head[2])
        make_list(out, name, steps, " ".join(opts), pair)
    elif len(argv) >= 5 and argv[1] == "gif":
        rest = argv[2:]
        width, ms = 640, 120
        if "--width" in rest:
            k = rest.index("--width"); width = int(rest[k + 1]); rest = rest[:k] + rest[k + 2:]
        if "--ms" in rest:
            k = rest.index("--ms"); ms = int(rest[k + 1]); rest = rest[:k] + rest[k + 2:]
        make_gif(rest[0], rest[1], rest[2], width, ms)
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv)
