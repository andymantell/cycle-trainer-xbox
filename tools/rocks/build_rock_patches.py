# build_rock_patches.py - the boulders rock_{0..4} in all of their scans' detail, and the kopjes and
# stream boulders kopje_{0..2}, mossrock_{0..2} in much of theirs, as small patches
# at every level of detail, for the game to choose among patch by patch (game/core/patches.h),
# after Unreal's Nanite.
#
# Run (Python 3 with numpy, and a C++ compiler as `c++`; the kopjes and stream boulders need the
# Blender module `bpy` too; a minute or two):
#
#     python3 tools/rocks/build_rock_patches.py              # all
#     python3 tools/rocks/build_rock_patches.py kopje_1      # only the named ones
#
# Output: game/assets/models/<name>.patches (cluster_rocks.cpp writes them):
#     "PAT1", vertices, patches, 0             uint32 each
#     least corner, size, the rock's height    float32: 3, 3, 1 (metres)
#     per vertex   x y z (0..65535 over the size), the normal as an octahedron's two (int16),
#                  how open to the sky (0..65535)
#     per patch    game/core/patches.h Patch (80 bytes)
#     per patch    192 indices (uint16), filled up with triangles of no size
# The patches come coarsest first.
#
# The scans, and where each stands, are build_boulders.py's: the same rocks in the same places,
# without the 2 cm voxels and the collapse to 2,600 triangles. So the two fit each other, and
# physics and placement go on using the .glb files. The kopjes and stream boulders are
# build_boulders2.py's, their stacks of scans joined and their corners weathered as there, but on
# a finer skin and worn less (FINE).
#
# meshoptimizer 1.0 (MIT, Arseny Kapoulkine) does the simplifying; its source is fetched into
# CACHE, and is not part of the game.
import os
import struct
import subprocess
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_boulders as boulders  # noqa: E402

CACHE = "/tmp/meshoptimizer-1.0"
MESHOPT = "https://raw.githubusercontent.com/zeux/meshoptimizer/v1.0/"
SOURCES = ["demo/clusterlod.h"] + ["src/" + s for s in (
    "meshoptimizer.h", "allocator.cpp", "clusterizer.cpp", "indexgenerator.cpp", "partition.cpp",
    "quantization.cpp", "simplifier.cpp", "spatialorder.cpp", "vcacheoptimizer.cpp", "vfetchoptimizer.cpp")]
HERE = os.path.dirname(os.path.abspath(__file__))


def tool():
    os.makedirs(CACHE, exist_ok=True)
    here = []
    for s in SOURCES:
        path = os.path.join(CACHE, os.path.basename(s))
        if not os.path.exists(path):
            with urllib.request.urlopen(MESHOPT + s, timeout=60) as r:
                data = r.read()
            with open(path, "wb") as f:
                f.write(data)
        here.append(path)
    exe = os.path.join(CACHE, "cluster_rocks")
    subprocess.run(["c++", "-std=c++17", "-O2", "-I", CACHE, "-o", exe, os.path.join(HERE, "cluster_rocks.cpp")]
                   + [p for p in here if p.endswith(".cpp")], check=True)
    return exe


def surface(i):
    """The scan as build_boulders places it, in the game's axes, without what lies deep in the
    ground or in no triangle. Returns (verts, triangles, height)."""
    v, f, box = boulders.place(i)
    height = box[1]
    v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)
    f = f[(v[f][:, :, 1] > boulders.BOTTOM).any(1)]
    # (Vertices the scan splits for its texture's seams are one again: a seam would hold still at every level.)
    v, back = np.unique(v.astype(np.float32), axis=0, return_inverse=True)
    f = back.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    used, f = np.unique(f, return_inverse=True)
    return v[used], f.reshape(-1, 3), height


# Of the worn ones: the skin's voxels in metres (the vertices must number under 65,536), and the
# share of the smoothing's reach that is kept, so that grit too small for the old models shows.
FINE = {"kopje": (0.028, 0.3), "mossrock": (0.028, 0.4)}


def worn_surface(name):
    import build_boulders2 as worn
    kept = boulders.NAMES, boulders.OLD, boulders.SCANS, boulders.VOXEL, boulders.CACHE, boulders.fetch
    worn.hook()
    boulders.reset_scene()
    voxel, share = FINE[name.split("_")[0]]
    # (A pass of smoothing reaches as far as a voxel, and passes add up as their square root.)
    rounds = max(2, round(worn.SCANS[name]["round"] * (share * boulders.VOXEL / voxel) ** 2))
    boulders.VOXEL = voxel
    skin, box, _ = worn.worn_stone(name, rounds)
    v, f = boulders.get_verts(skin.data), boulders.get_tris(skin.data)
    boulders.NAMES, boulders.OLD, boulders.SCANS, boulders.VOXEL, boulders.CACHE, boulders.fetch = kept
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1).astype(np.float32), f, box[1]


def main():
    exe = tool()
    names = boulders.NAMES + [k + "_%d" % i for k in FINE for i in range(3)]
    for name in sys.argv[1:] or names:
        v, f, height = surface(boulders.NAMES.index(name)) if name in boulders.NAMES else worn_surface(name)
        raw = os.path.join(CACHE, name + ".bin")
        with open(raw, "wb") as out:
            out.write(struct.pack("<ii", len(v), len(f)) + v.tobytes() + f.astype("<u4").tobytes())
        subprocess.run([exe, raw, os.path.join(boulders.MODEL_DIR, name + ".patches"), repr(float(height))], check=True)


if __name__ == "__main__":
    main()
