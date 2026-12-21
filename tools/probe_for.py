#!/usr/bin/env python3
"""Which GPU probe configurations a change needs: the --probe-only value
from the files a branch changed, so a probe times only what the change is
about (each a second or two on the Xbox) instead of the default 18 or all 57.

    python tools/probe_for.py origin/main...HEAD      # prints e.g.  trees,bark,shadows
    python tools/probe_for.py --files game/d3d12/clouds.hlsli tools/plants/x.py

It maps paths to the probe's tags (core/gpu_probe.cpp, ProbeConfig::tags).
It prints:
  - "baseline" when nothing the GPU draws changed (the two baselines: the
    probe then just says what the frame costs, to compare with main's);
  - "" (empty: the default core set) when a change reaches the renderer as a
    whole (renderer.cpp, world shaders) and no narrower rule says more;
  - otherwise the tags, comma-separated, for --probe-only.
The baselines are always run either way. A change with its own "as before"
switch should add a probe configuration tagged for its area, so this finds it.
"""
import argparse
import re
import subprocess
import sys

# (path pattern, tags). Every rule that matches adds its tags.
RULES = [
    (r"^tools/(plants|impostors\.py)|^game/assets/(plants|models)/", "trees"),
    (r"bark", "bark,trees"),
    (r"^game/core/grass|grass_vs|grass2_vs|grass_ps|grass\.hlsli", "grass"),
    (r"^game/core/detail|^game/d3d12/detail|^tools/rocks/", "detail,rocks"),
    (r"^game/core/(walls|place)\.|^tools/(walls|buildings|places)/", "scenery,shadows"),
    (r"^game/core/(terrain|landform|road|route|paths|mud)\.|^game/assets/materials/|^tools/materials\.py", "land"),
    (r"clouds?|cloud_", "clouds,weather"),
    (r"^game/core/(lighting|skylight)\.", "light"),
    (r"^game/core/(weather|atmosphere)\.|sky_|atmosphere\.hlsli", "weather,post"),
    (r"water_ps|reflect_ps|mirror\.hlsli", "water"),
    (r"(ao|gi|canopy|composite|bloom_(down|up)|blur|resolve|exposure)_|shafts_ps|post(_cs)?\.hlsli|post_vs", "post"),
    (r"depth_|shadow", "shadows"),
    (r"^game/core/(rider|wake|particles)|particle_|^tools/rider/", "rider"),
    (r"^game/core/fauna|^tools/animals/", "fauna"),
    (r"^game/core/(stage_draw|view)\.", "scenery,lod"),
]
# Changes that reach the whole frame: the default core set, unless a rule above says more.
BROAD = r"^game/d3d12/(renderer\.(cpp|h)|world(_imp)?_(ps|vs)\.hlsl|world\.hlsli|prepass_)"
# What the GPU never sees: tests, docs, the bridge, the firmware, CI, shots files.
INERT = r"^(game/tests/|docs/|firmware/|protocol/|\.github/|shots/|README|tools/(xbox|xbox_build|fakebridge|fakegame|trainerlink|probe_for)\.py)|\.md$"


def tags_for(files):
    tags, broad, render = [], False, False
    for f in files:
        f = f.replace("\\", "/")
        if re.search(INERT, f):
            continue
        hit = False
        for pat, t in RULES:
            if re.search(pat, f):
                hit = True
                tags += [x for x in t.split(",") if x not in tags]
        if re.search(BROAD, f):
            broad = True
        render = render or hit or f.startswith("game/d3d12/")
    if tags:
        return ",".join(tags)
    if broad or render:
        return ""
    return "baseline"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("range", nargs="?", default="origin/main...HEAD", help="a git diff range (default origin/main...HEAD)")
    ap.add_argument("--files", nargs="*", help="these paths instead of a git range")
    a = ap.parse_args()
    files = a.files if a.files is not None else subprocess.check_output(["git", "diff", "--name-only", a.range], text=True).split()
    print(tags_for(files))


if __name__ == "__main__":
    sys.exit(main())
