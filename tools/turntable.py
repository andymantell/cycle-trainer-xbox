#!/usr/bin/env python3
"""Turntables: the camera taken right round the rider, as a GIF.

A still often hides a change in the land's shape (gullies, spurs) that shows
at once when the view moves. This writes a shot list that takes the camera
round the rider in steps (--orbit, degrees), for `xbox.py shots` (or the
desktop's --shot-list), and puts the pictures it makes together as a video
(MP4, 30 fps) or a GIF.

Smooth review needs small steps: 360 steps (1 degree) at 30 fps is a 12 s
turn. The Xbox takes about 0.33 s a picture, so 360 (720 with --pair) is
2-4 minutes. 36 steps looked like a slideshow (Andy, 2026-12-17).

  python tools/turntable.py list <out.txt> <name> <steps> -- <game options>
      e.g. ... list shots/tt.txt moor 360 -- --bike mtb --biome moor --seed 6 --view chase --s 1300 --zoom 3.8
      Add --pair "<option>" to make a second turntable with that option
      (e.g. --pair "--erosion off"): <name>-off frames, for a side by side.
  python tools/turntable.py video <pictures dir> <name> <out.mp4> [--width 960] [--fps 30] [--crf N] [--stack]
      --stack: new on top of before in one video (always the same frame in
      both), for the swipe viewer: tools/abswipe/abswipe.py --stack. Defaults to
      1280 wide at CRF 26 (--width, --crf): 360 moor frames 14-20 MB. Project files
      refuse uploads over 20 MiB; pages take 32 MiB a file (1920 at CRF 21 was
      122 MB: grass changes every pixel every frame).
  python tools/turntable.py gif <pictures dir> <name> <out.gif> [--width 480] [--fps 30]
      <name>-o000.jpg ... in order; with <name>-off-o*.jpg there too, the two side by side.

Both need Pillow (pip install pillow); video also needs ffmpeg on the PATH.
Prefer the video: a 360-frame GIF is tens of MB and GIF timing is in 10 ms
units (30 fps plays as 33).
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


def pictures(folder, name, width, stack=False):
    """The turntable's frames: side by side with the -off ones when there
    (or new above before with stack)."""
    from PIL import Image, ImageDraw

    def frames(prefix):
        return sorted(glob.glob(os.path.join(folder, f"{prefix}-[oc][0-9][0-9][0-9].*")))

    a, b = frames(name), frames(name + "-off")
    if not a:
        sys.exit(f"no {name}-o###.* pictures in {folder}")
    from concurrent.futures import ThreadPoolExecutor
    import io

    def grab(path):  # the network share is slow one file at a time
        with open(path, "rb") as f:
            return io.BytesIO(f.read())

    pool = ThreadPoolExecutor(16)
    a_data = pool.map(grab, a)
    b_data = list(pool.map(grab, b)) if b else []
    b = b_data
    for i, data in enumerate(a_data):
        im = Image.open(data).convert("RGB")
        h = round(im.height * width / im.width)
        im = im.resize((width, h), Image.LANCZOS)
        if b and i < len(b) and stack:
            other = Image.open(b[i]).convert("RGB").resize((width, h), Image.LANCZOS)
            both = Image.new("RGB", (width, h * 2))
            both.paste(im, (0, 0))
            both.paste(other, (0, h))
            im = both
        elif b and i < len(b):
            other = Image.open(b[i]).convert("RGB").resize((width, h), Image.LANCZOS)
            both = Image.new("RGB", (width * 2 + 4, h), (0, 0, 0))
            both.paste(im, (0, 0))
            both.paste(other, (width + 4, 0))
            d = ImageDraw.Draw(both)
            d.text((8, 6), "new", fill=(255, 255, 255))
            d.text((width + 12, 6), "before", fill=(255, 255, 255))
            im = both
        yield im


def make_gif(folder, name, out, width, fps):
    from PIL import Image
    out_frames = [im.quantize(colors=255, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG)
                  for im in pictures(folder, name, width)]
    ms = round(1000 / fps / 10) * 10
    out_frames[0].save(out, save_all=True, append_images=out_frames[1:], duration=ms, loop=0, optimize=True)
    print(f"{out}: {len(out_frames)} frames, {ms} ms each")


def make_video(folder, name, out, width, fps, stack=False, crf=21):
    """Frames go straight into ffmpeg as raw RGB (no temporary PNGs)."""
    import subprocess
    proc = None
    n = 0
    for n, im in enumerate(pictures(folder, name, width, stack), 1):
        if im.width % 2 or im.height % 2:  # H.264 wants even sizes
            im = im.crop((0, 0, im.width // 2 * 2, im.height // 2 * 2))
        if proc is None:
            proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{im.width}x{im.height}", "-framerate", str(fps), "-i", "-",
                 "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        proc.stdin.write(im.tobytes())
    if proc:
        proc.stdin.close()
        if proc.wait():
            sys.exit("ffmpeg failed")
    print(f"{out}: {n} frames at {fps} fps")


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
    elif len(argv) >= 5 and argv[1] in ("gif", "video"):
        rest = argv[2:]
        width, fps = (480 if argv[1] == "gif" else 960), 30
        width_given = "--width" in rest
        if width_given:
            k = rest.index("--width"); width = int(rest[k + 1]); rest = rest[:k] + rest[k + 2:]
        crf = None
        if "--crf" in rest:
            k = rest.index("--crf"); crf = int(rest[k + 1]); rest = rest[:k] + rest[k + 2:]
        if "--fps" in rest:
            k = rest.index("--fps"); fps = float(rest[k + 1]); rest = rest[:k] + rest[k + 2:]
        stack = "--stack" in rest
        rest = [r for r in rest if r != "--stack"]
        if stack and argv[1] == "video":
            make_video(rest[0], rest[1], rest[2], width if width_given else 1280, fps, True, crf=crf or 26)
        else:
            if argv[1] == "gif":
                make_gif(rest[0], rest[1], rest[2], width, fps)
            else:
                make_video(rest[0], rest[1], rest[2], width, fps, crf=crf or 21)
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv)
