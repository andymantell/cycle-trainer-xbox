#!/usr/bin/env python3
"""A/B swipe page: drag a divider across a picture to wipe between two
versions (new / before). Works for stills (JPG/PNG) and videos (MP4, played
in sync with frame stepping), e.g. turntables from tools/turntable.py.

  python tools/abswipe/abswipe.py <out dir> [--title T] [--note N] [--labels new before] [--fps 30] \\
      <name> <a file> <b file> [<name> <a> <b> ...]
  python tools/abswipe/abswipe.py <out dir> [...] --stack <name> <video.mp4> [...]
      a video with A on top and B below (tools/turntable.py video --stack):
      one video keeps the two exactly in step.

Writes <out dir>/index.html, pairs.js and copies of the files. Open
index.html in a browser (or publish the folder as a page). Several pairs
get buttons to switch between them.
"""
import json
import os
import shutil
import sys


def main(argv):
    args = argv[1:]
    if len(args) < 4:
        print(__doc__)
        sys.exit(2)
    opts = {"title": "A/B swipe", "note": "", "labels": ["new", "before"], "fps": 30}
    out, rest = args[0], args[1:]
    while rest and rest[0].startswith("--") and rest[0] != "--stack":
        k = rest.pop(0)[2:]
        if k == "labels":
            opts["labels"] = [rest.pop(0), rest.pop(0)]
        elif k == "fps":
            opts["fps"] = float(rest.pop(0))
        else:
            opts[k] = rest.pop(0)
    os.makedirs(out, exist_ok=True)
    pairs = []
    while rest:
        n = len(pairs)
        if rest[0] == "--stack":
            _, name, src = rest[:3]
            rest = rest[3:]
            dst = f"{n:02d}-stack{os.path.splitext(src)[1].lower()}"
            shutil.copyfile(src, os.path.join(out, dst))
            pairs.append({"name": name, "stack": dst})
            continue
        if len(rest) < 3:
            sys.exit("files come in threes: <name> <a> <b>")
        name, a, b = rest[:3]
        rest = rest[3:]
        item = {"name": name}
        for key, src in (("a", a), ("b", b)):
            dst = f"{n:02d}-{key}{os.path.splitext(src)[1].lower()}"
            shutil.copyfile(src, os.path.join(out, dst))
            item[key] = dst
        pairs.append(item)
    opts["pairs"] = pairs
    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copyfile(os.path.join(here, "index.html"), os.path.join(out, "index.html"))
    with open(os.path.join(out, "pairs.js"), "w") as f:
        f.write("window.PAIRS = " + json.dumps(opts, indent=1) + ";\n")
    print(f"{out}/index.html: {len(pairs)} pair(s)")


if __name__ == "__main__":
    main(sys.argv)
