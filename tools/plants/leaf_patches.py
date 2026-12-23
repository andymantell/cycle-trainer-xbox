#!/usr/bin/env python3
"""The clumps of leaf in the trees' atlases, for the game's close-up foliage (core/leaf_sprays.cpp).

A tree's leaves are painted sprays on flat cards one to three metres across. Close to, the cards show:
all the leaves of a spray lie in one plane, and seen nearly edge on they smear into streaks. Near the
camera the game lays each card out as its clumps instead (a rosette, a few leaves, a conifer's frond),
each tilted and folded its own way, so this finds the clumps: each leaf cell's mask is parted where
the leaves are thinnest, and each part's outline taken as a polygon of at most four corners, with the
point it hangs from (towards the spray's foot).

This writes game/core/leaf_patches.h. Run it again after painting an atlas anew, and add a new tree's
atlas to TREES below.

    python3 -I tools/plants/leaf_patches.py          # needs numpy, scipy, scikit-image, Pillow
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TEX = os.path.join(ROOT, "game", "assets", "plants", "textures")
OUT = os.path.join(ROOT, "game", "core", "leaf_patches.h")
SIZE = 1024
CORNERS = 4

# The leaf cells (pixels, as the cards' texture coordinates have them): the trees' common layout
# (build_oak.py and those after it), and the few atlases that have their own.
COMMON = [(98, 2, 558, 398), (562, 2, 1022, 398), (98, 402, 403, 718), (407, 402, 712, 718), (716, 402, 1022, 718),
          (98, 722, 398, 1022), (402, 722, 702, 1022), (706, 722, 1022, 1022)]
CELLS = {
    "tortilis": COMMON[:2] + [(98, 402, 558, 558), (562, 402, 1022, 558), (98, 562, 558, 718), (562, 562, 1022, 718)] + COMMON[5:],
    "ccypress": [(98, 2, 326, 468), (330, 2, 558, 468), (562, 2, 790, 468), (794, 2, 1022, 468), (98, 472, 394, 1022),
                 (398, 472, 694, 1022), (698, 472, 1022, 1022)],
    "thorn": COMMON[:6] + [(402, 722, 702, 992), (706, 722, 1022, 992)],
}
CELLS["yfever"] = CELLS["tortilis"]

# How a kind of foliage hangs: how far its clumps are pitched and rolled out of the spray's plane and
# folded across a diagonal (radians, at most), how many pixels across a clump is, and how much longer
# than wide (a conifer's fronds run up the spray).
BROAD = (0.75, 0.70, 0.55, 46, 1.0)
FINE = (0.60, 0.70, 0.45, 46, 1.0)      # small or feathered leaves
WHOLE = None                            # blossom that fills its card from side to side: left on it (it only fades edge on)
NEEDLE = (0.22, 0.55, 0.55, 34, 2.2)    # fronds: they roll and droop to both sides, but still point along the spray
TUFT = (0.45, 0.60, 0.50, 42, 1.3)      # pines: tufts of needles
TREES = {
    "oak": BROAD, "beech": BROAD, "hornbeam": BROAD, "maple": BROAD, "silverbirch": BROAD,
    "oakau": BROAD, "beechau": BROAD, "hornbeamau": BROAD, "mapleau": BROAD, "silverbirchau": BROAD,
    "gavilan": FINE, "virola": BROAD, "ceiba": BROAD, "almendro": BROAD,
    "downybirch": BROAD, "rowan": FINE, "yoshino": WHOLE, "olivetree": FINE, "thorn": FINE,
    "tortilis": FINE, "yfever": FINE, "kunzea": FINE,
    "sequoia": NEEDLE, "spruce": NEEDLE, "larch": NEEDLE, "snowspruce": NEEDLE, "sugi": NEEDLE, "ccypress": NEEDLE,
    "radiata": TUFT, "arolla": TUFT, "nordpine": TUFT, "corsican": TUFT, "umbrella": TUFT, "snowscots": TUFT,
    "osteo": TUFT, "edulis": TUFT,
}


def simplify(h, k):
    """A convex polygon round `h` with at most k corners: the edge whose loss adds the least area goes first."""
    h = [np.array(p, float) for p in h]
    while len(h) > k:
        best, n = None, len(h)
        for i in range(n):
            a, b, c, d = h[i - 1], h[i], h[(i + 1) % n], h[(i + 2) % n]
            u, v, w = b - a, c - d, c - b
            den = u[0] * v[1] - u[1] * v[0]
            if abs(den) < 1e-9:
                continue
            t = (w[0] * v[1] - w[1] * v[0]) / den
            if t <= 0:
                continue
            q = b + u * t
            area = abs(w[0] * (q[1] - b[1]) - w[1] * (q[0] - b[0])) / 2
            if best is None or area < best[0]:
                best = (area, i, q)
        if best is None:
            break
        _, i, q = best
        h[i] = q
        h.pop((i + 1) % n)
    return np.array(h)


def clumps(mask, rect, across, long):
    """[(corners, hang point, centre)] of a cell's clumps, in the atlas's pixels."""
    x0, y0, x1, y1 = rect
    m = mask[y0:y1, x0:x1]
    small = m if long == 1.0 else np.asarray(Image.fromarray(m).resize((x1 - x0, int((y1 - y0) / long)), Image.NEAREST))
    dens = ndi.gaussian_filter(small.astype(float), across * 0.45)
    fat = ndi.binary_opening(small, iterations=2)
    deep = ndi.gaussian_filter(ndi.distance_transform_edt(fat), 1.2)
    peaks = peak_local_max(dens + 0.02 * deep, min_distance=int(across * 0.75), labels=fat.astype(int), exclude_border=False)
    marks = np.zeros(small.shape, int)
    for i, (a, b) in enumerate(peaks):
        marks[a, b] = i + 1
    lab = watershed(-0.35 * dens - 0.05 * np.minimum(deep, 6), marks, mask=ndi.binary_dilation(small))
    near = ndi.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
    lab = lab[tuple(near)]  # (a piece cut off from every clump goes with the nearest)
    if long != 1.0:
        lab = np.asarray(Image.fromarray(lab.astype(np.int32)).resize((x1 - x0, y1 - y0), Image.NEAREST))
    foot, out = np.array([(x1 - x0) / 2, y1 - y0]), []
    for i in range(1, lab.max() + 1):
        ys, xs = np.nonzero((lab == i) & m)
        if len(xs) < 40:
            continue
        p = np.stack([xs, ys], 1).astype(float)
        p = np.concatenate([p, p + [1, 0], p + [0, 1], p + [1, 1]])
        h = simplify(p[ConvexHull(p).vertices], CORNERS)
        h = np.clip(h, 0, [x1 - x0, y1 - y0])
        c = np.array([xs.mean(), ys.mean()])
        way = foot - c
        far = float(np.linalg.norm(way))
        piv = c + way / max(far, 1e-6) * min(across * 0.7 * long, far)
        out.append((h + [x0, y0], piv + [x0, y0], c + [x0, y0]))
    return out


def main():
    rows, trees = [], []
    for name, kind in TREES.items():
        if kind is None:
            trees.append('    {"%s", 0, 0, 0, %d, 0},' % (name, len(rows)))
            continue
        pitch, roll, fold, across, long = kind
        mask = np.asarray(Image.open(os.path.join(TEX, name + "_mask.png")).convert("L")) >= 128
        assert mask.shape == (SIZE, SIZE), name
        first, count = len(rows), []
        for ci, rect in enumerate(CELLS.get(name, COMMON)):
            single = (rect[3] - rect[1]) <= 302 and rect[0] < 700 and rect[1] > 700  # (one shoot seen large: its leaves are big)
            got = clumps(mask, rect, across * (1.6 if single else 1.0), long)
            count.append(len(got))
            for h, p, c in got:
                q = lambda v: "%d, %d" % tuple(np.clip(np.rint(v), 0, SIZE).astype(int))
                rows.append("    {{%d, %d, %d, %d}, {%s}, {%s}, %d, {%s}}," % (*rect, q(p), q(c), len(h), ", ".join("{%s}" % q(v) for v in h)))
        trees.append('    {"%s", %.2ff, %.2ff, %.2ff, %d, %d},' % (name, pitch, roll, fold, first, len(rows) - first))
        print("%-14s clumps per cell %s" % (name, count))
    with open(OUT, "w") as f:
        f.write("""// Made by tools/plants/leaf_patches.py: don't edit by hand.
// The clumps of leaf in the trees' atlases (core/leaf_sprays.h), in the atlas's pixels (1024 across).
#pragma once
#include <cstdint>

struct LeafPatch {
  int16_t cell[4];       // the spray's cell: x0, y0, x1, y1
  int16_t hang[2];       // the point the clump hangs from, towards the spray's foot
  int16_t centre[2];
  int16_t corners;       // its outline, convex
  int16_t at[%d][2];
};
struct LeafTree {
  const char* atlas;       // core/material.h kPlantAtlases
  float pitch, roll, fold; // how far its clumps leave the spray's plane (radians, at most)
  int first, count;        // in kLeafPatches
};

constexpr LeafPatch kLeafPatches[] = {
%s
};
constexpr LeafTree kLeafTrees[] = {
%s
};
""" % (CORNERS, "\n".join(rows), "\n".join(trees)))
    print("wrote %s: %d clumps" % (OUT, len(rows)))


if __name__ == "__main__":
    sys.exit(main())
