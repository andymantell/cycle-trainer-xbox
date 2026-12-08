# build_birds.py - builds the birds the game flies over and through its stages (game/core/fauna.cpp) and
# their texture atlas. This is the first batch, the British birds:
#
#     crow, raven                     carrion crow, common raven
#     buzzard, redkite                common buzzard, red kite
#     herringgull                     herring gull (adult)
#     robin, blackbird, bluetit, chaffinch, jay, stonechat      the small birds (males where they differ)
#     swallow                         barn swallow
#     woodpigeon                      common wood pigeon
#     pheasant, redgrouse             common pheasant (cock), red grouse
#     greyheron                       grey heron
#
# The game draws a bird as a flipbook: one static mesh per frame of the wingbeat, and a few held poses.
#
#     bird_<species>_f0 .. _f<N-1>    one wingbeat, the frames equally spaced in time, looping; f0 is the top
#                                     of the upstroke. 8 frames for the big birds (crows, raptors, gulls,
#                                     herons, pigeons), 6 for the small birds, the swallow and the game birds
#     bird_<species>_glide            wings held out (soaring, gliding)
#     bird_<species>_fold             in flight with the wings shut (a small bird's bounding flight)
#     bird_<species>_stand            standing on the ground, wings folded
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/animals/build_birds.py                 # textures + models + previews + check
#     python3 -I tools/animals/build_birds.py textures        # only the atlas
#     python3 -I tools/animals/build_birds.py models          # only the .glb files
#     python3 -I tools/animals/build_birds.py previews        # only the preview renders
#     python3 -I tools/animals/build_birds.py robin jay ...   # any step, only for these species
#     python3 -I tools/animals/build_birds.py check           # verify the written files
#
# Output (relative to the repo root):
#     game/assets/models/bird_<species>_<pose>.glb
#     game/assets/plants/textures/birds_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/birds_lineup.png, bird_<species>_flap.png
#
# The birds use the textured plants' pipeline, as the deer do (tools/animals/build_deer.py): Y up, metres,
# life size, the head towards +X, the wings along +-Z; one mesh / one primitive per .glb with POSITION,
# NORMAL (smooth), TEXCOORD_0, material "plant:birds", no images embedded; DirectX normal map;
# baseColorFactor = the mean linear colour of the atlas's opaque texels. A flying bird's origin is its
# centre of mass, between the wing roots; a standing bird's is on the ground between its feet. There are
# no "_far" twins: the game stops drawing a bird by its size and distance.
#
# How a bird is made. Each species is a table of measurements (length and wingspan from the field
# guides, the bill, head, neck, trunk and tail in metres, the wing's plan) and a painting of its plumage.
#   The body is one skin lofted through rings along its spine: the trunk (an egg, deeper below), the
#     neck (a curve between the trunk's and the head's directions: an S for the standing heron, a
#     tucked-back bulge for the flying one), the head; the bill is a four-sided cone (a ridge above), the
#     tail a fan of feather rays that opens and shuts, the legs tubes with toes.
#   A wing is built as a wing is: an arm from the shoulder to the wrist and a hand beyond it, with the
#     flight feathers as rays. The secondaries stand along the arm and point back; the primaries stand
#     along the hand and fan from pointing back (the innermost) to pointing along the hand (the
#     outermost). To fold it, the arm shortens (the elbow flexing), the hand swings back about the wrist
#     and the primaries close like a fan, which is what a wing does on the upstroke and at rest. The
#     wing's sheet is those rays' bases, middles and tips; it is lifted about the shoulder, bent again at
#     the wrist (the hand droops on the upstroke and is bowed up by the air on the downstroke), twisted,
#     arched, and curled up at the fingers. The wing is painted in feather space (across: from the body
#     to the tip, ray by ray; down: from the leading edge to the feathers' tips), so the pattern folds
#     with the feathers, and the slots between a soaring bird's fingers are cut out by the atlas's mask
#     where the outer primaries part.
#   A wing and the tail are two sheets, upper and under, a few millimetres apart: the game draws both
#     faces of a triangle, and a kite's underwing is not its upperwing.
#   A wingbeat (flap_pose): the downstroke with the wing straight and the primaries spread, sweeping
#     forward; the upstroke with the wrist flexed, the hand folded back and hanging (a small bird nearly
#     shuts its wing), the tail spreading a little on the downstroke.
#
# The atlas is a grid of cells, one a species (4 x 4 of 256 px here), each cell laid out the same: the
# body's side (tail base on the left, bill on the right, back at the top, belly at the bottom: both
# sides of the bird share it), the wing above and below, half the tail above and below, the bill, the
# legs. A second batch goes in an atlas of its own: add its species to ATLASES (see there).
# Everything is procedural with fixed seeds. Budgets: 400 triangles a small bird, 900 a big one.
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
from build_plants import fbm, smoothstep, save_rgb, encode_normal  # noqa: E402

TEX, PREV, MODEL_DIR = bp.TEX, bp.PREV, bp.MODEL_DIR
S = 1024
SS = 2          # the atlas is painted at twice its size
INSET = 1.5     # texels kept clear of a region's edge
BUDGET_SMALL, BUDGET_BIG = 400, 900

# Which species are in which atlas, in the order of their cells (row by row). An atlas is cut into the
# smallest square grid that holds its species: 16 -> 4 x 4 cells of 256 px; a second batch of up to 36
# in "birds2" -> 6 x 6 cells of 170 px (register it after "birds" in core/material.h and plants.json).
ATLASES = {
    "birds": ["crow", "raven", "buzzard", "redkite", "herringgull", "robin", "blackbird", "bluetit", "chaffinch", "jay",
              "stonechat", "swallow", "woodpigeon", "pheasant", "redgrouse", "greyheron"],
}
# A cell's layout, in 256ths of the cell: (x0, y0, x1, y1).
LAYOUT = {
    "body": (0, 0, 256, 96),          # u: tail base .. bill base along the spine; v: back (top) .. belly
    "wing_up": (0, 98, 170, 160),     # u: body .. tip, ray by ray; v: leading edge .. the feathers' tips
    "wing_lo": (0, 162, 170, 224),
    "tail_up": (172, 98, 212, 160),   # u: the middle feather .. the outermost; v: base .. tip
    "tail_lo": (214, 98, 254, 160),
    "bill": (172, 162, 212, 192),     # u: base .. tip; v: the ridge (top) .. under the chin
    "leg": (214, 162, 254, 192),
}
WING_SPLIT = 0.45   # where the wrist is across the wing's painting: secondaries to its left, primaries right


def rgb(r, g, b):
    return np.array([r, g, b], np.float32) / 255.0


def lerp(a, b, t):
    return a + (b - a) * t


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def atlas_of(name):
    for a, names in ATLASES.items():
        if name in names:
            return a
    raise KeyError(name)


def region(name, key, s=S):
    """A species' region of its atlas, in pixels of an s-sized atlas."""
    names = ATLASES[atlas_of(name)]
    n = int(math.ceil(math.sqrt(len(names))))
    cell = s // n
    i = names.index(name)
    cx, cy = (i % n) * cell, (i // n) * cell
    x0, y0, x1, y1 = (int(round(v * cell / 256.0)) for v in LAYOUT[key])
    return cx + x0 + 1, cy + y0 + 1, cx + x1 - 1, cy + y1 - 1


def reg_uv(name, key, u, v):
    x0, y0, x1, y1 = region(name, key)
    return ((x0 + INSET + min(max(u, 0.0), 1.0) * (x1 - x0 - 2 * INSET)) / S, (y0 + INSET + min(max(v, 0.0), 1.0) * (y1 - y0 - 2 * INSET)) / S)


# ----------------------------------------------------------------------------------------------
# the species: measurements (metres, degrees)
# ----------------------------------------------------------------------------------------------
# L: bill tip to tail tip; span: wingtip to wingtip, spread. bill: (length, depth, width, shape, pitch).
# hr: the head's radius. neck: (length, radius, rings). td, tw: the trunk's depth and width.
# tail: (length, profile: the feathers' lengths from the middle one to the outermost, half width of its
# base as a share of tw, half spread shut, half spread open).
# wing: arm = the wrist's place along the spread wing (0 shoulder .. 1 tip); croot, cwrist: the chord at
# the body and at the wrist, as shares of the wing's length; prim: the primaries' lengths, innermost to
# outermost; slots: how many gaps between the outermost primaries show ("fingers"); sweep: how far back
# the hand points; armfwd: how far forward of the shoulder the wrist is.
# flap: up, down: the arm's angle at the top and the bottom of the beat; fold: how far the wing folds on
# the upstroke (1 = shut); hand_dn, hand_up: the hand's bend at the wrist, up on the downstroke, down on
# the upstroke; sw: fore-and-aft sweep; tw_dn, tw_up: twist; curl: the fingers' upturn; bow: arching.
# Sizes: RSPB and BTO BirdFacts (length, wingspan, wing = wrist to tip), Svensson's Collins Bird Guide.
def _wing(arm, croot, cwrist, prim, slots=0, sweep=8, armfwd=6, bulge=0.0, sectilt=12, nsec=None, depth=0.5, fan=1.0):
    return dict(arm=arm, croot=croot, cwrist=cwrist, prim=prim, slots=slots, sweep=sweep, armfwd=armfwd, bulge=bulge,
                sectilt=sectilt, nsec=nsec or (5 if len(prim) > 5 else 3), depth=depth, fan=fan)


def _flap(up, down, fold, hand_dn=10, hand_up=28, sw=14, tw_dn=12, tw_up=20, curl=10, bow=0):
    return dict(up=up, down=down, fold=fold, hand_dn=hand_dn, hand_up=hand_up, sw=sw, tw_dn=tw_dn, tw_up=tw_up, curl=curl, bow=bow)


def _stand(pitch, tarsus, toe, legr, na=65, n0=None, n1=None, head=0, tailp=0, tibia=0.0, nscale=1.0):
    return dict(pitch=pitch, tarsus=tarsus, toe=toe, legr=legr, na=na, n0=n0, n1=n1, head=head, tailp=tailp, tibia=tibia, nscale=nscale)


ROUND, SQUARE, WEDGE, NOTCH, FORK, STREAMER, POINT, FAN = ((1, 0.99, 0.95, 0.86), (1, 1, 1, 0.97), (1, 0.96, 0.87, 0.72),
                                                           (0.93, 0.96, 1, 1), (0.66, 0.74, 0.87, 1.0), (0.44, 0.46, 0.52, 1.0),
                                                           (1, 0.70, 0.46, 0.28), (1, 1, 0.98, 0.92))
SMALL_PRIM = [0.66, 0.74, 0.83, 0.85, 0.72]   # a short round wing: the inner primaries no longer than the secondaries

BIRDS = {
    "crow": dict(big=True, L=0.47, span=0.95, bill=(0.055, 0.022, 0.017, "stout", -4), hr=0.028, neck=(0.03, 0.027, 1), td=0.13, tw=0.11,
                 tail=(0.18, ROUND, 0.16, 5, 22), eye=0.20,
                 wing=_wing(0.42, 0.50, 0.50, [0.52, 0.56, 0.60, 0.63, 0.64, 0.62, 0.54], slots=5),
                 flap=_flap(46, -36, 0.38, curl=14), glide=dict(elev=4, hand=-4, fold=0.08, curl=6),
                 stand=_stand(22, 0.06, 0.045, 0.0045, na=62, tailp=10)),
    "raven": dict(big=True, L=0.64, span=1.30, bill=(0.08, 0.034, 0.024, "stout", -5), hr=0.037, neck=(0.065, 0.04, 2), td=0.155, tw=0.135,
                  tail=(0.25, WEDGE, 0.16, 7, 26), eye=0.17, shaggy=0.5,
                  wing=_wing(0.42, 0.46, 0.46, [0.48, 0.53, 0.58, 0.63, 0.66, 0.66, 0.58], slots=5, sweep=10),
                  flap=_flap(42, -32, 0.34, curl=14), glide=dict(elev=2, hand=-3, fold=0.10, curl=6, tail=0.75)),
    "buzzard": dict(big=True, L=0.54, span=1.20, bill=(0.036, 0.024, 0.02, "hook", -8), hr=0.034, neck=(0.025, 0.034, 1), td=0.145, tw=0.135,
                    tail=(0.21, FAN, 0.2, 9, 42), eye=0.2,
                    wing=_wing(0.46, 0.50, 0.52, [0.54, 0.58, 0.62, 0.65, 0.66, 0.63, 0.54], slots=5, bulge=0.06),
                    flap=_flap(38, -28, 0.30, curl=18), glide=dict(elev=11, hand=3, fold=0.02, curl=22, tail=1.0)),
    "redkite": dict(big=True, L=0.63, span=1.75, bill=(0.036, 0.021, 0.018, "hook", -8), hr=0.030, neck=(0.03, 0.028, 1), td=0.115, tw=0.105,
                    tail=(0.33, FORK, 0.16, 6, 26), eye=0.2,
                    wing=_wing(0.44, 0.36, 0.36, [0.38, 0.43, 0.50, 0.58, 0.64, 0.66, 0.60], slots=5, sweep=18, armfwd=14),
                    flap=_flap(36, -28, 0.34, hand_up=34, curl=14), glide=dict(elev=6, hand=-10, fold=0.12, curl=8, tail=0.5)),
    "herringgull": dict(big=True, L=0.60, span=1.44, bill=(0.058, 0.021, 0.014, "gull", -3), hr=0.033, neck=(0.045, 0.032, 2), td=0.14, tw=0.125,
                        tail=(0.18, SQUARE, 0.18, 6, 26), eye=0.16,
                        wing=_wing(0.47, 0.30, 0.30, [0.31, 0.36, 0.43, 0.52, 0.60, 0.66, 0.68], slots=0, sweep=12, armfwd=10, fan=0.85),
                        flap=_flap(40, -32, 0.32, hand_up=32, curl=4), glide=dict(elev=8, hand=-14, fold=0.16, curl=0)),
    "robin": dict(big=False, L=0.14, span=0.21, bill=(0.012, 0.0045, 0.004, "cone", 0), hr=0.0125, neck=(0.004, 0.0115, 1), td=0.056, tw=0.052,
                  tail=(0.058, SQUARE, 0.13, 4, 24), eye=0.26,
                  wing=_wing(0.36, 0.66, 0.66, SMALL_PRIM, sweep=15, fan=0.85), flap=_flap(72, -62, 0.88, hand_up=20, sw=20, curl=6), fold=True,
                  stand=_stand(40, 0.026, 0.016, 0.0011, na=72, head=4, tailp=26)),
    "blackbird": dict(big=False, L=0.245, span=0.36, bill=(0.023, 0.0075, 0.006, "cone", 0), hr=0.016, neck=(0.012, 0.0145, 1), td=0.07, tw=0.064,
                      tail=(0.105, ROUND, 0.13, 4, 24), eye=0.22,
                      wing=_wing(0.36, 0.60, 0.60, [0.60, 0.68, 0.77, 0.80, 0.68], sweep=15, fan=0.85), flap=_flap(70, -60, 0.82, hand_up=20, sw=18, curl=6), fold=True,
                      stand=_stand(20, 0.034, 0.024, 0.002, na=60, tailp=14)),
    "bluetit": dict(big=False, L=0.115, span=0.18, bill=(0.008, 0.0042, 0.0036, "cone", 0), hr=0.011, neck=(0.003, 0.0102, 1), td=0.043, tw=0.041,
                    tail=(0.05, SQUARE, 0.13, 4, 24), eye=0.22,
                    wing=_wing(0.36, 0.66, 0.66, SMALL_PRIM, sweep=15, fan=0.85), flap=_flap(72, -62, 0.9, hand_up=20, sw=20, curl=6), fold=True),
    "chaffinch": dict(big=False, L=0.145, span=0.26, bill=(0.012, 0.0075, 0.0062, "cone", 0), hr=0.0115, neck=(0.006, 0.0105, 1), td=0.047, tw=0.044,
                      tail=(0.066, NOTCH, 0.13, 4, 24), eye=0.2,
                      wing=_wing(0.36, 0.60, 0.60, [0.60, 0.69, 0.80, 0.85, 0.78], sweep=14, fan=0.85), flap=_flap(72, -62, 0.88, hand_up=20, sw=20, curl=6), fold=True,
                      stand=_stand(26, 0.019, 0.014, 0.0011, na=66, tailp=2)),
    "jay": dict(big=False, L=0.34, span=0.55, bill=(0.03, 0.013, 0.01, "stout", -2), hr=0.023, neck=(0.018, 0.021, 1), td=0.092, tw=0.084,
                tail=(0.15, SQUARE, 0.14, 4, 24), eye=0.2,
                wing=_wing(0.38, 0.66, 0.68, [0.68, 0.75, 0.82, 0.82, 0.68], slots=3, sweep=15, fan=0.9), flap=_flap(62, -52, 0.7, hand_up=24, sw=16, curl=10), fold=True),
    "stonechat": dict(big=False, L=0.125, span=0.20, bill=(0.011, 0.004, 0.0036, "cone", 0), hr=0.0115, neck=(0.003, 0.0105, 1), td=0.045, tw=0.043,
                      tail=(0.048, SQUARE, 0.13, 4, 24), eye=0.24,
                      wing=_wing(0.36, 0.66, 0.66, SMALL_PRIM, sweep=15, fan=0.85), flap=_flap(72, -62, 0.9, hand_up=20, sw=20, curl=6), fold=True,
                      stand=_stand(46, 0.022, 0.014, 0.001, na=78, head=2, tailp=22)),
    "swallow": dict(big=False, L=0.18, span=0.33, bill=(0.007, 0.003, 0.006, "cone", 0), hr=0.0105, neck=(0.004, 0.0098, 1), td=0.037, tw=0.037,
                    tail=(0.095, STREAMER, 0.12, 5, 24), eye=0.2,
                    wing=_wing(0.27, 0.36, 0.32, [0.34, 0.45, 0.60, 0.76, 0.88], sweep=28, armfwd=12),
                    flap=_flap(48, -46, 0.6, hand_up=26, sw=14, curl=4), glide=dict(elev=2, hand=-6, fold=0.2, curl=0, tail=0.35)),
    "woodpigeon": dict(big=True, L=0.41, span=0.78, bill=(0.022, 0.0085, 0.007, "cone", -6), hr=0.02, neck=(0.03, 0.022, 2), td=0.112, tw=0.112,
                       tail=(0.15, SQUARE, 0.17, 5, 28), eye=0.2,
                       wing=_wing(0.37, 0.46, 0.46, [0.48, 0.54, 0.62, 0.68, 0.72, 0.72, 0.64], sweep=12),
                       flap=_flap(66, -52, 0.5, sw=16, curl=8), glide=dict(elev=14, hand=-2, fold=0.08, curl=4, tail=0.6),
                       stand=_stand(16, 0.032, 0.035, 0.004, na=72, tailp=2)),
    "pheasant": dict(big=False, L=0.85, span=0.80, bill=(0.028, 0.015, 0.012, "stout", -8), hr=0.026, neck=(0.06, 0.027, 2), td=0.155, tw=0.14,
                     tail=(0.47, POINT, 0.10, 3, 12), eye=0.18,
                     wing=_wing(0.40, 0.62, 0.62, [0.62, 0.68, 0.74, 0.74, 0.62], slots=3, sweep=15, fan=0.9), flap=_flap(56, -50, 0.5, sw=14, curl=8, bow=-8),
                     glide=dict(elev=2, hand=-12, fold=0.05, curl=-8, bow=-6, tail=0.5),
                     stand=_stand(14, 0.078, 0.06, 0.006, na=68, n0=50, tailp=14)),
    "redgrouse": dict(big=False, L=0.38, span=0.60, bill=(0.014, 0.011, 0.009, "stout", -10), hr=0.023, neck=(0.025, 0.025, 1), td=0.13, tw=0.125,
                      tail=(0.11, ROUND, 0.2, 8, 34), eye=0.18,
                      wing=_wing(0.40, 0.58, 0.58, [0.58, 0.64, 0.70, 0.70, 0.58], slots=3, sweep=15, fan=0.9), flap=_flap(56, -50, 0.5, sw=14, curl=8, bow=-8),
                      glide=dict(elev=2, hand=-12, fold=0.05, curl=-8, bow=-6, tail=0.6),
                      stand=_stand(14, 0.042, 0.04, 0.007, na=66, tailp=6)),
    # (0.94 m is a heron laid out straight; flying, with the neck drawn back, it is about 0.65 m from the bill to
    # the tail and its legs trail a hand's length beyond.)
    "greyheron": dict(big=True, L=0.94, span=1.75, bill=(0.12, 0.024, 0.016, "dagger", -3), hr=0.027, neck=(0.36, 0.02, 5), td=0.15, tw=0.125,
                      tail=(0.16, SQUARE, 0.18, 6, 22), eye=0.18, trunk=0.30, flight_neck=dict(nscale=0.42, nrad=1.9, na=10, n0=-62, n1=58),
                      legs=dict(tibia=0.15, tarsus=0.17, toe=0.09, legr=0.007),
                      wing=_wing(0.50, 0.46, 0.46, [0.48, 0.52, 0.56, 0.59, 0.60, 0.58, 0.50], slots=4, sweep=6, depth=0.3),
                      flap=_flap(40, -44, 0.26, hand_up=26, curl=10, bow=-14, sw=10),
                      stand=_stand(42, 0.17, 0.09, 0.007, na=88, n0=118, n1=15, head=-4, tibia=0.15, tailp=4)),
}
for _n, _b in BIRDS.items():
    _b["name"] = _n
    _b["frames"] = 8 if _b["big"] else 6
    _b["budget"] = BUDGET_BIG if _b["big"] else BUDGET_SMALL
    bl, hr, (nl, _, _) = _b["bill"][0], _b["hr"], _b["neck"]
    _b["tl"] = _b.get("trunk") or _b["L"] - 0.85 * _b["tail"][0] - nl - 1.95 * hr - bl   # the trunk's length
    _b["Lw"] = (_b["span"] - 0.8 * _b["tw"]) / 2                                      # a wing's length, shoulder to tip


def poses_of(sp):
    return ["f%d" % i for i in range(sp["frames"])] + [k for k in ("glide", "fold", "stand") if sp.get(k)]


def model_names(names):
    return ["bird_%s_%s" % (n, p) for n in names for p in poses_of(BIRDS[n])]


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
class Mesh(bp.MeshBuilder):
    def grid(self, P, N, UV):
        """A grid of points (rows, cols, 3) with their normals and atlas coordinates, as triangles wound to
        agree with the normals. Collapsed quads (a row drawn to a point) are left out."""
        P, N = np.asarray(P, float), np.asarray(N, float)
        R, C = P.shape[:2]
        idx = [[self.vert(P[i, j]) for j in range(C)] for i in range(R)]
        for i in range(R - 1):
            for j in range(C - 1):
                q = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
                # split along the shorter diagonal
                if np.linalg.norm(P[q[1]] - P[q[3]]) < np.linalg.norm(P[q[0]] - P[q[2]]):
                    q = q[1:] + q[:1]
                for tri in ((0, 1, 2), (0, 2, 3)):
                    c3 = [q[k] for k in tri]
                    p3 = [P[a] for a in c3]
                    g = np.cross(p3[1] - p3[0], p3[2] - p3[0])
                    gl = np.linalg.norm(g)
                    if gl < 1e-9 * max(1.0, 1e3 * np.linalg.norm(p3[1] - p3[0]) * np.linalg.norm(p3[2] - p3[0])) or gl < 3e-10:
                        continue
                    if np.dot(g, N[c3[0]] + N[c3[1]] + N[c3[2]]) < 0:
                        c3, g = c3[::-1], -g
                    gs = g / gl
                    # a corner whose smooth normal looks away from this face (a sharp fold) leans to the face's
                    n3 = [N[a] if np.dot(N[a], gs) > 0.05 else unit(N[a] + gs * (0.1 - np.dot(N[a], gs))) for a in c3]
                    self.tri([idx[a][b] for a, b in c3], [tuple(UV[a]) for a in c3], n3)


def grid_normals(P, ref, wrap=False):
    """Smooth normals of a grid of points, each turned to the side its `ref` vector looks to. wrap: the
    last column is the first again."""
    P = np.asarray(P, float)
    R, C = P.shape[:2]
    N = np.zeros_like(P)
    for i in range(R - 1):
        for j in range(C - 1):
            fn = np.cross(P[i + 1, j + 1] - P[i, j], P[i + 1, j] - P[i, j + 1])
            if np.dot(fn, ref[i, j] + ref[i + 1, j + 1]) < 0:
                fn = -fn
            for a in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)):
                N[a] += fn
    if wrap:
        N[:, 0] += N[:, -1]
        N[:, -1] = N[:, 0]
    for i in range(R):  # a row drawn to a point has one normal
        if np.abs(P[i] - P[i, :1]).max() < 1e-9:
            N[i] = N[i].sum(0)
    bad = np.linalg.norm(N, axis=-1) < 1e-14
    N[bad] = np.asarray(ref, float)[bad]
    return unit(N)


def ang(a):
    r = math.radians(a)
    return np.array([math.cos(r), math.sin(r)])


# The trunk's rings: how far along it (0 the tail's root .. 1 the neck's), where that is on the plumage
# map (see Paint: q), and the ring's size.
TRUNK = [(0.0, 0.0, 0.24), (0.1, 0.08, 0.52), (0.28, 0.22, 0.84), (0.5, 0.40, 1.0), (0.72, 0.55, 0.96), (0.9, 0.65, 0.78), (1.0, 0.70, 0.60)]
HEAD = [(0.1, 0.86, 0.80), (0.9, 0.91, 1.0), (1.6, 0.96, 0.72), (1.95, 1.0, 0.0)]   # along the head (in head radii), q, size


def spine(sp, pitch=0.0, na=None, n0=None, n1=None, head=0.0, nscale=1.0, nrad=1.0):
    """The body's rings in the side view, the tail's root at the origin and the trunk pitched up by
    `pitch`: each a centre, half heights above and below, a half width, and its place q on the plumage
    map. The neck is a curve from the trunk's end to the back of the head: its chord at the angle na,
    leaving at n0 and arriving at n1."""
    tl, td, tw, hr = sp["tl"], sp["td"], sp["tw"], sp["hr"]
    nl, nr, nn = sp["neck"]
    bd = sp["bill"][1]
    d = ang(pitch)
    na = pitch if na is None else na
    n0 = pitch if n0 is None else n0
    n1 = head if n1 is None else n1
    rings = [dict(c=-d * 0.04 * tl, hu=0.0, hd=0.0, w=0.0, q=0.0)]
    for t, q, r in TRUNK:
        hu, hd, w = r * td * 0.45, r * td * 0.55, r * tw * 0.5
        if t == 1.0:
            hu, hd, w = lerp(hu, nr * nrad, 0.45), lerp(hd, nr * nrad, 0.3), lerp(w, nr * nrad, 0.45)
        rings.append(dict(c=d * tl * t, hu=hu, hd=hd, w=w, q=q))
    F = d * tl
    chord = nl * nscale
    P3 = F + ang(na) * chord
    P1, P2 = F + ang(n0) * chord / 3, P3 - ang(n1) * chord / 3
    for k in range(1, nn + 1):
        t = k / (nn + 1.0)
        c = (1 - t) ** 3 * F + 3 * (1 - t) ** 2 * t * P1 + 3 * (1 - t) * t * t * P2 + t ** 3 * P3
        r = nr * nrad * (1.0 + 0.12 * (1 - t))
        rings.append(dict(c=c, hu=r, hd=r * (1 + sp.get("shaggy", 0.0) * math.sin(math.pi * min(1.0, t + 0.2))), w=r, q=lerp(0.70, 0.84, t)))
    hdir = ang(head)
    for x, q, r in HEAD:
        rr = max(r * hr, 0.56 * bd, 0.3 * hr) if r == 0.0 else r * hr
        rings.append(dict(c=P3 + hdir * x * hr, hu=rr, hd=rr * 0.92, w=rr * (0.92 if r else 0.8), q=q))
    C = np.array([r["c"] for r in rings])
    T = np.zeros_like(C)
    T[1:-1] = C[2:] - C[:-2]
    T[0], T[-1] = d, hdir
    T = unit(T)
    T[-2] = unit(T[-2] + hdir)
    for r, t in zip(rings, T):
        r["n"] = np.array([-t[1], t[0]])

    def trunk(t, up=0.0, side=0.0):   # a point of the trunk: t along it, up (in td) above its axis, side (in tw)
        p = d * tl * t + np.array([-d[1], d[0]]) * up * td
        return np.array([p[0], p[1], side * tw])
    return dict(rings=rings, d=d, hdir=hdir, billbase=rings[-1]["c"], trunk=trunk, pitch=pitch, head=head)


def spine_ref(sp):
    """Where each ring is along the body's painting (0 the tail's root .. 1 the bill's base), and its q."""
    if "sref" not in sp:
        nl, _, nn = sp["neck"]
        x = [-0.04 * sp["tl"]] + [t * sp["tl"] for t, _, _ in TRUNK] + [sp["tl"] + nl * k / (nn + 1.0) for k in range(1, nn + 1)]
        x += [sp["tl"] + nl + h * sp["hr"] for h, _, _ in HEAD]
        x = np.array(x)
        sp["sref"] = (x - x[0]) / (x[-1] - x[0])
        sp["qref"] = np.array([r["q"] for r in spine(sp)["rings"]])
        sp["blen"] = float(x[-1] - x[0])
    return sp["sref"], sp["qref"]


def body_mesh(m, sp, sk, C):
    rings = sk["rings"]
    sref, _ = spine_ref(sp)
    R = len(rings)
    P, ref, UV = np.zeros((R, C + 1, 3)), np.zeros((R, C + 1, 3)), np.zeros((R, C + 1, 2))
    for i, r in enumerate(rings):
        for j in range(C + 1):
            th = math.radians(-90 + 360.0 * (j % C) / C)
            sn, cs = math.sin(th), math.cos(th)
            h = r["hu"] if sn > 0 else r["hd"]
            p2 = r["c"] + r["n"] * h * sn
            P[i, j] = (p2[0], p2[1], r["w"] * cs)
            ref[i, j] = (r["n"][0] * sn, r["n"][1] * sn, cs)
            UV[i, j] = reg_uv(sp["name"], "body", sref[i], abs(2.0 * j / C - 1.0))
    ref[0] = (-sk["d"][0], -sk["d"][1], 0)
    N = grid_normals(P, ref, wrap=True)
    m.grid(P, N, UV)


BILLS = {"cone": [(0, 1, 0), (0.55, 0.58, 0), (1, 0, 0)],
         "stout": [(0, 1, 0), (0.5, 0.86, 0), (0.85, 0.42, -0.12), (1, 0, -0.32)],
         "hook": [(0, 1, 0), (0.5, 0.9, 0), (0.8, 0.52, -0.2), (1, 0, -0.8)],
         "gull": [(0, 1, 0), (0.6, 0.92, 0), (0.86, 0.6, -0.1), (1, 0, -0.45)],
         "dagger": [(0, 1, 0), (0.45, 0.66, 0), (1, 0, 0)]}


def bill_mesh(m, sp, sk):
    bl, bd, bw, shape, bpitch = sp["bill"]
    d = ang(sk["head"] + bpitch)
    n = np.array([-d[1], d[0]])
    emb = 0.3 * sp["hr"]
    rows = [(-emb / bl, 1.0, 0.0)] + BILLS[shape]
    if not sp["big"] and len(rows) > 4:
        rows = rows[:3] + rows[-1:]
    R = len(rows)
    P, ref, UV = np.zeros((R, 5, 3)), np.zeros((R, 5, 3)), np.zeros((R, 5, 2))
    for i, (t, r, drop) in enumerate(rows):
        c = sk["billbase"] + d * bl * t + n * drop * bd
        for j, (up, side, v) in enumerate(((1, 0, 0.0), (0, 1, 0.5), (-0.8, 0, 1.0), (0, -1, 0.5), (1, 0, 0.0))):
            p2 = c + n * up * r * bd / 2
            P[i, j] = (p2[0], p2[1], side * r * bw / 2)
            ref[i, j] = (n[0] * up, n[1] * up, side)
            UV[i, j] = reg_uv(sp["name"], "bill", t, v)
    ref[-1] = (d[0], d[1], 0)
    m.grid(P, grid_normals(P, ref, wrap=True), UV)


def to_world(sk, p):
    """A point given in the trunk's own frame (x along it from the tail's root, y up, z to the right)."""
    d = sk["d"]
    p = np.asarray(p, float)
    out = p.copy()
    out[..., 0] = p[..., 0] * d[0] - p[..., 1] * d[1]
    out[..., 1] = p[..., 0] * d[1] + p[..., 1] * d[0]
    return out


def thin(sp):
    """How far apart a wing's (and the tail's) upper and under sheets are at their edges."""
    return max(0.0012, 0.005 * sp["span"])


def tail_mesh(m, sp, sk, spread=0.0, tpitch=0.0, under=True):
    tlen, prof, bwf, s0, s1 = sp["tail"]
    nh = 3 if sp["big"] else 2
    half = lerp(s0, s1, spread)
    bw = bwf * sp["tw"]
    K = 2 * nh + 1
    P, UV = np.zeros((K, 2, 3)), np.zeros((K, 2))
    up = np.array([math.sin(math.radians(tpitch)), math.cos(math.radians(tpitch)), 0.0])
    for i, k in enumerate(range(-nh, nh + 1)):
        x = abs(k) / float(nh)
        b = math.radians(half * k / nh)
        t = math.radians(tpitch)
        dk = np.array([-math.cos(b) * math.cos(t), math.cos(b) * math.sin(t), math.sin(b)])
        base = np.array([0.06 * tlen, 0.012 * sp["td"], bw * k / nh]) - up * 0.10 * bw * x * x
        ln = tlen * 1.03 * float(np.interp(x, np.linspace(0, 1, len(prof)), prof))
        P[i, 0], P[i, 1] = base, base + dk * ln - up * 0.05 * tlen * x * x   # (a little roofed: the outer feathers lower)
        UV[i] = (x, 0)
    P = to_world(sk, P)
    upw = to_world(sk, up)
    N = grid_normals(P, np.broadcast_to(upw, P.shape))
    name = sp["name"]
    m.grid(P, N, np.array([[reg_uv(name, "tail_up", UV[i, 0], v) for v in (0, 1)] for i in range(K)]))
    if under:
        th = thin(sp)
        P2 = P - N * np.array([1.6 * th, th])[None, :, None]
        m.grid(P2, -N, np.array([[reg_uv(name, "tail_lo", UV[i, 0], v) for v in (0, 1)] for i in range(K)]))


def plan(sp, f, unit_len, spread=1.0):
    """A wing's plan, flat: each feather ray's base and tip as (out from the shoulder, forward), and
    its place u across the wing's painting. f: how far it is folded (0 spread .. 1 shut)."""
    W = sp["wing"]
    ns, prim = W["nsec"], W["prim"]
    # the arm, spread and shut: shut, the wrist lies just ahead of and below the shoulder (the elbow
    # folded back along the body), however long the arm is
    a0 = math.radians(W["armfwd"])
    armv = lerp(W["arm"] * unit_len * np.array([math.cos(a0), math.sin(a0)]), sp["td"] * np.array([0.40, 0.20]), f)
    bases, tips, us = [], [], []
    for i in range(ns + 1):
        t = i / float(ns)
        base = armv * t
        tilt = math.radians(lerp(0.0, W["sectilt"], t) * (1 - f) + lerp(-2.0, -9.0, t) * f)   # shut: the tips drawn up together
        ln = lerp(W["croot"], W["cwrist"], t ** 0.8) * unit_len * (1 + W["bulge"] * math.sin(math.pi * t))
        bases.append(base)
        tips.append(base + ln * np.array([math.sin(tilt), -math.cos(tilt)]))
        us.append(WING_SPLIT * t)
    wrist = bases[-1]
    sig = lerp(W["sweep"], 99.0, f)
    hd = np.array([math.cos(math.radians(sig)), -math.sin(math.radians(sig))])
    lm = 0.28 * (1 - W["arm"]) * unit_len
    n = len(prim)
    for j in range(1, n + 1):
        e = (j / float(n)) ** W["fan"]
        a_ext = lerp(90.0 - W["sectilt"], W["sweep"], e)
        a = math.radians(sig + (a_ext - W["sweep"]) * (1 - 0.88 * f) * spread)
        base = wrist + hd * lm * j / n
        bases.append(base)
        tips.append(base + prim[j - 1] * unit_len * np.array([math.cos(a), -math.sin(a)]))
        us.append(WING_SPLIT + (1 - WING_SPLIT) * j / n)
    return np.array(bases), np.array(tips), np.array(us), ns


def wing_unit(sp):
    """The length the wing's plan is measured in, so that spread it reaches the species' wingspan."""
    if "unit" not in sp:
        _, tips, _, _ = plan(sp, 0.0, 1.0)
        sp["unit"] = sp["Lw"] / tips[:, 0].max()
    return sp["unit"]


def wing_points(sp, wp):
    """A right wing's sheet about its shoulder, in the trunk's frame: points (rays, rows, 3), their upward
    normals, and each ray's u and each row's v on the wing's painting. wp: elev (the arm above level),
    hand (the hand's bend at the wrist), fold, sweep (back), tw_in and tw_out (twist: trailing edge
    down), curl (the fingers' upturn), bow (arching along the wing), spread (of the primaries' fan),
    yaw (tucked: the tips drawn in to the tail)."""
    Lw = sp["Lw"]
    f = wp.get("fold", 0.0)
    bases, tips, us, ns = plan(sp, f, wing_unit(sp), wp.get("spread", 1.0))
    vs = [0.0, 0.3, 0.65, 1.0] if sp["big"] else [0.0, 0.45, 1.0]
    s = math.radians(wp.get("sweep", 0.0))
    rot = np.array([[math.cos(s), math.sin(s)], [-math.sin(s), math.cos(s)]])
    bases, tips = bases @ rot.T, tips @ rot.T
    aw = bases[ns, 0]
    elev, bow, hand, curl = wp.get("elev", 0.0), wp.get("bow", 0.0), wp.get("hand", 0.0), wp.get("curl", 0.0)
    mrg = 0.08 * Lw

    def phi(a):
        a = np.asarray(a, float)
        return np.radians(elev + bow * np.clip(a / Lw, 0, 1.3) + hand * smoothstep(aw - mrg, aw + mrg, a)
                          + curl * np.clip((a - aw) / max(Lw - aw, 1e-6), 0, 1.3) ** 2)
    aa = np.linspace(0, 1.4 * Lw, 281)
    ph = phi(aa)
    da = aa[1] - aa[0]
    Y = np.concatenate([[0], np.cumsum((np.sin(ph[1:]) + np.sin(ph[:-1])) * 0.5 * da)])
    Z = np.concatenate([[0], np.cumsum((np.cos(ph[1:]) + np.cos(ph[:-1])) * 0.5 * da)])
    K, R = len(us), len(vs)
    P, up = np.zeros((K, R, 3)), np.zeros((K, R, 3))
    camber = wp.get("camber", 0.045)
    for k in range(K):
        tw = math.radians(lerp(wp.get("tw_in", 0.0), wp.get("tw_out", 0.0), us[k]))
        ray = tips[k] - bases[k]
        ln = np.linalg.norm(ray)
        for r, v in enumerate(vs):
            p = bases[k] + ray * v * math.cos(tw)
            h = -ln * v * math.sin(tw) + camber * ln * math.sin(math.pi * v) * (1 - 0.7 * f)
            a = p[0]
            if a >= 0:
                y, z, pa = np.interp(a, aa, Y), np.interp(a, aa, Z), float(phi(a))
            else:
                pa = float(ph[0])
                y, z = a * math.sin(pa), a * math.cos(pa)
            up[k, r] = (0, math.cos(pa), -math.sin(pa))
            P[k, r] = np.array([p[1], y, z]) + up[k, r] * h
    yaw = math.radians(wp.get("yaw", 0.0))
    if yaw:
        x, z = P[..., 0].copy(), P[..., 2].copy()
        P[..., 0], P[..., 2] = x * math.cos(yaw) - z * math.sin(yaw), z * math.cos(yaw) + x * math.sin(yaw)
    return P, grid_normals(P, up), us, vs


def wings_mesh(m, sp, sk, wp, under=True, tuck=False):
    P, N, us, vs = wing_points(sp, wp)
    sh = np.array([0.76, 0.19, 0.50]) if tuck else np.array([0.74, 0.13, 0.40])
    sh = np.array([sh[0] * sp["tl"], sh[1] * sp["td"], sh[2] * sp["tw"]])
    name = sp["name"]
    th = thin(sp)
    gap = np.array([0.0, 2.0, 1.5, 1.0] if sp["big"] else [0.0, 1.8, 1.0]) * th
    for side in (1, -1):
        mir = np.array([1, 1, side])
        Pw, Nw = to_world(sk, (P + sh) * mir), to_world(sk, N * mir)
        m.grid(Pw, Nw, np.array([[reg_uv(name, "wing_up", u, v) for v in vs] for u in us]))
        if under:
            m.grid(Pw - Nw * gap[None, :, None], -Nw, np.array([[reg_uv(name, "wing_lo", u, v) for v in vs] for u in us]))


def tube(m, name, pts, radii, sides=3, key="leg", v0=0.0, v1=1.0):
    pts = np.asarray(pts, float)
    R = len(pts)
    P, ref, UV = np.zeros((R, sides + 1, 3)), np.zeros((R, sides + 1, 3)), np.zeros((R, sides + 1, 2))
    for i in range(R):
        t = unit(pts[min(i + 1, R - 1)] - pts[max(i - 1, 0)])
        e1 = unit(np.cross(t, (0, 0, 1)) if abs(t[2]) < 0.9 else np.cross(t, (1, 0, 0)))
        e2 = np.cross(t, e1)
        for j in range(sides + 1):
            a = 2 * math.pi * (j % sides) / sides
            o = e1 * math.cos(a) + e2 * math.sin(a)
            P[i, j], ref[i, j] = pts[i] + o * radii[i], o
            UV[i, j] = reg_uv(name, key, j / float(sides), lerp(v0, v1, i / (R - 1.0)))
    m.grid(P, grid_normals(P, ref, wrap=True), UV)


def foot(m, sp, at, toe, r, side):
    """Three toes forward and one back, flat on the ground at `at`."""
    name = sp["name"]
    for yaw, ln in ((-32 + 6 * side, 1.0), (0 + 6 * side, 1.1), (32 + 6 * side, 1.0), (180, 0.6)):
        d = np.array([math.cos(math.radians(yaw)), 0, math.sin(math.radians(yaw))])
        s = np.array([-d[2], 0, d[0]])
        P = np.array([[at - s * r * 0.9 + (0, 0.9 * r, 0), at + s * r * 0.9 + (0, 0.9 * r, 0)],
                      [at + d * toe * ln - s * r * 0.45 + (0, 0.25 * r, 0), at + d * toe * ln + s * r * 0.45 + (0, 0.25 * r, 0)]])
        N = np.broadcast_to(np.array([0.0, 1.0, 0.0]), P.shape)
        m.grid(P, N, np.array([[reg_uv(name, "leg", 0.2, 0.75), reg_uv(name, "leg", 0.8, 0.75)], [reg_uv(name, "leg", 0.2, 1.0), reg_uv(name, "leg", 0.8, 1.0)]]))


def standing_legs(m, sp, sk, st):
    """The legs of a standing bird, and how far the whole bird must come down to stand on them."""
    tarsus, tibia, toe, r = st["tarsus"], st["tibia"], st["toe"], st["legr"]
    hip = sk["trunk"](0.46, -0.2)
    belly = sk["trunk"](0.46, -0.52)
    fx = sk["trunk"](0.52)[0]
    ankle_y = tarsus * 0.97
    ground = belly[1] - (ankle_y + tibia * 0.97) - 0.02 * sp["td"]   # the ground's height under the trunk as it is
    for side in (1, -1):
        z = side * 0.26 * sp["tw"]
        ft = np.array([fx, ground, z])
        ankle = ft + (-0.22 * tarsus, ankle_y, 0)
        pts, rad = [np.array([hip[0], hip[1], z * 1.15]), ankle, ft], [r * 2.2, r * 1.15, r]
        if tibia:   # a wader's bare shank above the heel
            knee = ankle + (0.16 * tibia, tibia * 0.97, 0)
            pts, rad = [np.array([hip[0], hip[1], z * 1.15]), knee, ankle, ft], [r * 3.0, r * 1.3, r * 1.2, r]
        tube(m, sp["name"], pts, rad, v1=0.75)
        foot(m, sp, ft, toe, r, side)
    return ground, fx


def trailing_legs(m, sp, sk):
    """A flying heron's legs, straight out behind, the feet beyond the tail."""
    lg = sp["legs"]
    for side in (1, -1):
        z = side * 0.028
        hip = sk["trunk"](0.3, -0.3, 0)
        hip[2] = z * 1.6
        heel = to_world(sk, np.array([-0.02 - lg["tibia"] * 0.55, -0.05 * sp["td"], z]))
        end = heel + to_world(sk, np.array([-lg["tarsus"], -0.012, 0]))
        toe = end + to_world(sk, np.array([-lg["toe"], -0.012, side * 0.008]))
        tube(m, sp["name"], [hip, heel, end, toe], [lg["legr"] * 2.6, lg["legr"] * 1.25, lg["legr"], lg["legr"] * 0.9])


def flap_pose(sp, p):
    """The wing at phase p of the beat (0 = the top of the upstroke, 0.5 = the bottom of the downstroke)."""
    F = sp["flap"]
    c, s = math.cos(2 * math.pi * p), math.sin(2 * math.pi * p)
    dn, upk = max(s, 0.0), max(-s, 0.0)
    fold = F["fold"] * max(0.0, math.sin(2 * math.pi * (p - 0.45))) ** 0.8   # the wrist flexes as the downstroke ends
    return dict(elev=(F["up"] + F["down"]) / 2 + (F["up"] - F["down"]) / 2 * c, fold=fold,
                hand=F["hand_dn"] * dn - F["hand_up"] * upk * (1 - 0.5 * fold), bow=F["bow"],
                sweep=F["sw"] * 0.5 * c + 14 * fold, tw_out=-F["tw_dn"] * dn + F["tw_up"] * upk, tw_in=-0.3 * F["tw_dn"] * dn + 0.3 * F["tw_up"] * upk,
                curl=F["curl"] * dn, spread=1.0 + 0.1 * dn, tail=0.25 + 0.3 * dn)


TUCK = dict(elev=-75, fold=1.0, yaw=8, camber=0.02)


def build(name, pose):
    sp = BIRDS[name]
    m = Mesh()
    C = 8
    fly = dict(sp.get("flight_neck", {}))
    if pose == "stand":
        st = sp["stand"]
        sk = spine(sp, pitch=st["pitch"], na=st["na"], n0=st["n0"], n1=st["n1"], head=st["head"], nscale=st["nscale"])
        body_mesh(m, sp, sk, C)
        bill_mesh(m, sp, sk)
        tail_mesh(m, sp, sk, 0.0, st["tailp"], under=False)
        wings_mesh(m, sp, sk, TUCK, under=False, tuck=True)
        ground, fx = standing_legs(m, sp, sk, st)
        org = np.array([fx, ground, 0.0])
    else:
        sk = spine(sp, **fly)
        body_mesh(m, sp, sk, C)
        bill_mesh(m, sp, sk)
        if pose == "fold":
            tail_mesh(m, sp, sk, 0.0, 0.0, under=False)
            wings_mesh(m, sp, sk, TUCK, under=False, tuck=True)
        else:
            if pose == "spread":   # (for looking at the wing's plan: flat out, the tail half open)
                wp = dict(tail=0.5)
            else:
                wp = dict(sp["glide"]) if pose == "glide" else flap_pose(sp, int(pose[1:]) / float(sp["frames"]))
            tail_mesh(m, sp, sk, wp.get("tail", 0.3), wp.get("tailp", 0.0))
            wings_mesh(m, sp, sk, wp)
        if "legs" in sp:
            trailing_legs(m, sp, sk)
        org = sk["trunk"](0.66)
    m.verts = [(v[0] - org[0], v[1] - org[1], v[2] - org[2]) for v in m.verts]
    if pose == "stand":
        lo = min(v[1] for v in m.verts)
        m.verts = [(v[0], v[1] - lo, v[2]) for v in m.verts]
    return m


# ----------------------------------------------------------------------------------------------
# plumage
# ----------------------------------------------------------------------------------------------
# A body is painted on a map of its side: q along it and v round it.
#   q: 0 the tail's root, 0.08 rump, 0.22 hind body (vent below), 0.40 the middle (belly below, back
#      above), 0.55 breast and shoulders (mantle above), 0.65-0.70 the neck's root, 0.70-0.84 the neck
#      (nape above, throat below), 0.86 the back of the head, 0.91 the eye, 0.96 forehead and chin,
#      1 the bill's base.
#   v: 0 the middle of the belly .. 0.5 the side .. 1 the middle of the back.
# A wing on u (0 the body .. WING_SPLIT the wrist .. 1 the tip) and v (0 the leading edge .. 1 the
# feathers' tips; the coverts end and the flight feathers show at K.cl); a tail on x (0 the middle
# feather .. 1 the outermost) and v (0 its root .. 1 its tip); a bill on u (base .. tip) and v (ridge ..
# chin). Colours from the field guides and photographs (see the species' notes).
def band(x, a, b, s):
    return smoothstep(a - s, a + s, x) * (1 - smoothstep(b - s, b + s, x))


def put(img, col, m):
    img += (np.asarray(col, np.float32) - img) * np.clip(m, 0, 1)[..., None]


def bars(x, n, duty=0.5, soft=0.25):
    """n dark bars across x in 0..1, each `duty` of its period wide."""
    s = np.cos(2 * np.pi * x * n)
    thr = math.cos(math.pi * duty)
    return smoothstep(thr - soft, thr + soft, s)


class K:
    """One species' canvases: the coordinates of each region's texels, and noise to break the colours up."""

    def __init__(self, sp, rng, shape):
        self.sp, self.shape = sp, shape
        sref, qref = spine_ref(sp)
        (h, w, U, V) = shape["body"]
        self.q, self.v = np.interp(U, sref, qref).astype(np.float32), 1 - V
        self.bu = U
        (_, _, self.wu, self.wv) = shape["wing_up"]
        (_, _, self.tx, self.tv) = shape["tail_up"]
        (_, _, self.lu, self.lv) = shape["bill"]
        self.cl = 0.45 - 0.22 * smoothstep(0.45, 0.95, self.wu)
        self.nb = fbm(rng, h, w, 1.6, 3.0)
        self.sb = fbm(rng, h, w, 1.0, 4.0, sx=5.0, sy=1.0)      # streaks along the body
        self.fb = fbm(rng, h, w, 0.6, 12.0)                     # fine speckle
        hw, ww = self.wu.shape
        self.nw = fbm(rng, hw, ww, 1.6, 3.0)
        self.fw = fbm(rng, hw, ww, 0.8, 8.0)
        self.nt = fbm(rng, *self.tx.shape, 1.6, 2.0)

    def fill(self, key, col):
        h, w = self.shape[key][:2]
        return np.broadcast_to(np.asarray(col, np.float32), (h, w, 3)).copy()

    def m(self, q0, q1, v0, v1, sq=0.012, sv=0.04):
        """A patch of the body."""
        return band(self.q, q0, q1, sq) * band(self.v, v0, v1, sv)

    def wm(self, u0, u1, v0, v1, su=0.015, sv=0.03):
        """A patch of the wing."""
        return band(self.wu, u0, u1, su) * band(self.wv, v0, v1, sv)

    def wing(self, cov, fl, tip=None, tipfrom=0.8):
        """Coverts over flight feathers, the feathers' ends darker."""
        img = self.fill("wing_up", cov)
        put(img, fl, smoothstep(-0.03, 0.03, self.wv - self.cl))
        if tip is not None:
            put(img, tip, smoothstep(tipfrom - 0.08, tipfrom + 0.08, self.wv) * smoothstep(0.3, 0.6, self.wu))
        return img

    def tail(self, col, tip=None, tipfrom=0.7):
        img = self.fill("tail_up", col)
        if tip is not None:
            put(img, tip, smoothstep(tipfrom - 0.05, tipfrom + 0.05, self.tv))
        return img

    def bill(self, col, tip=None, tipfrom=0.6, under=None):
        img = self.fill("bill", col)
        if under is not None:
            put(img, under, smoothstep(0.5, 0.7, self.lv))
        if tip is not None:
            put(img, tip, smoothstep(tipfrom - 0.06, tipfrom + 0.06, self.lu))
        return img


BLACK = rgb(21, 21, 24)


def paint_crow(k, raven=False):
    # Carrion crow: black all over with a blue-purple gloss on the back and wings, the underwing's flight
    # feathers a little greyer; bill and legs black. (The raven the same, glossier, its throat shaggy.)
    gloss = rgb(36, 36, 54) if raven else rgb(32, 32, 46)
    b = k.fill("body", BLACK)
    put(b, gloss, k.m(0.05, 0.86, 0.55, 2) * (0.55 + 0.3 * k.nb))
    put(b, rgb(30, 30, 33), k.m(0.2, 0.7, -1, 0.3) * 0.5)
    if raven:
        put(b, rgb(44, 44, 54), k.m(0.70, 0.9, -1, 0.35) * np.clip(0.5 + 0.9 * k.sb, 0, 1) * 0.8)   # hackles
    wu = k.wing(rgb(26, 26, 34), rgb(19, 19, 23))
    put(wu, gloss, smoothstep(0.1, -0.1, k.wv - k.cl) * (0.4 + 0.3 * k.nw))
    wl = k.wing(rgb(27, 27, 29), rgb(46, 46, 50), rgb(30, 30, 33), 0.75)
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=k.tail(rgb(20, 20, 25)), tail_lo=k.tail(rgb(34, 34, 37)),
                bill=k.bill(rgb(24, 24, 26)), leg=rgb(26, 26, 28), rough=0.5, eye=dict(iris=rgb(40, 30, 24)))


def paint_raven(k):
    return paint_crow(k, True)


def paint_buzzard(k):
    # Common buzzard, the usual mid-brown bird: dark brown above; the throat and upper breast brown, a
    # pale crescent across the lower breast, the belly barred; underwing: brown lining, a dark comma at
    # the wrist, whitish flight feathers finely barred, with dark tips and a dark trailing edge; the tail
    # grey-brown with many narrow bars and a broader one near the tip; yellow cere and legs.
    brown, dark, cream = rgb(92, 67, 46), rgb(52, 38, 30), rgb(222, 204, 170)
    b = k.fill("body", brown)
    put(b, rgb(112, 84, 58), np.clip(0.5 + 0.8 * k.fb, 0, 1) * 0.5)                         # pale feather edges
    put(b, rgb(104, 78, 54), k.m(0.84, 2, -1, 2) * 0.7)
    put(b, rgb(150, 122, 92), k.m(0.84, 2, -1, 0.45) * np.clip(0.5 + k.sb, 0, 1) * 0.7)     # the throat streaked paler
    under = k.m(-1, 0.62, -1, 0.42, sv=0.06)
    put(b, cream, under)
    put(b, rgb(98, 70, 48), under * bars(k.q + 0.01 * k.nb, 26, 0.5) * smoothstep(0.50, 0.42, k.q) * 0.85)   # the belly barred
    put(b, cream, k.m(0.40, 0.52, -1, 0.40, sq=0.03, sv=0.06) * 0.85)                        # the breast band
    put(b, rgb(96, 70, 48), k.m(0.54, 0.80, -1, 0.44, sq=0.03) * np.clip(0.75 + 0.5 * k.sb, 0, 1))   # the dark upper breast
    put(b, rgb(205, 186, 150), k.m(-1, 0.16, -1, 0.5) * 0.8)
    wu = k.wing(brown, rgb(70, 54, 42), rgb(42, 33, 28), 0.82)
    put(wu, rgb(118, 90, 62), smoothstep(0.05, -0.05, k.wv - k.cl) * np.clip(0.4 + 0.9 * k.fw, 0, 1) * 0.6)
    put(wu, rgb(52, 40, 32), smoothstep(-0.02, 0.05, k.wv - k.cl) * bars(k.wv, 7, 0.3) * 0.35)
    wl = k.fill("wing_lo", rgb(232, 226, 210))
    fl = smoothstep(-0.03, 0.03, k.wv - k.cl)
    put(wl, rgb(150, 140, 128), fl * bars(k.wv + 0.01 * k.nw, 9, 0.3) * 0.55 * smoothstep(0.95, 0.6, k.wu))    # fine bars
    put(wl, rgb(205, 196, 182), fl * smoothstep(0.5, 0.2, k.wu) * 0.5)                         # the secondaries greyer
    put(wl, rgb(56, 46, 40), smoothstep(0.86, 0.92, k.wv))                                      # the dark trailing edge
    put(wl, rgb(40, 33, 30), smoothstep(0.74, 0.86, k.wu) * smoothstep(0.50, 0.62, k.wv))        # the fingers' dark ends
    put(wl, rgb(126, 94, 64), 1 - fl)                                                           # the lining
    put(wl, rgb(170, 140, 100), (1 - fl) * band(k.wv, 0.2, 0.33, 0.04) * smoothstep(0.42, 0.3, k.wu) * 0.7)
    put(wl, rgb(84, 62, 46), (1 - fl) * np.clip(0.3 + 0.9 * k.fw, 0, 1) * 0.5)
    put(wl, rgb(46, 34, 28), k.wm(0.40, 0.60, -1, 0.40, 0.03, 0.05) * smoothstep(0.02, -0.06, k.wv - k.cl - 0.04))   # the carpal patch
    tu = k.tail(rgb(126, 100, 74))
    put(tu, rgb(66, 50, 40), bars(k.tv, 9, 0.35) * 0.8 * smoothstep(0.84, 0.8, k.tv))
    put(tu, rgb(50, 38, 32), band(k.tv, 0.82, 0.94, 0.02))
    put(tu, rgb(190, 170, 140), smoothstep(0.95, 0.98, k.tv))
    tl = k.tail(rgb(214, 204, 186))
    put(tl, rgb(150, 136, 120), bars(k.tv, 9, 0.3) * 0.5 * smoothstep(0.84, 0.8, k.tv))
    put(tl, rgb(84, 70, 60), band(k.tv, 0.82, 0.94, 0.02))
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=tu, tail_lo=tl, bill=_cere(k), leg=rgb(226, 188, 54), rough=0.8,
                eye=dict(iris=rgb(70, 46, 28)))


def _cere(k):
    """A raptor's bill: a yellow cere, a dark hook."""
    img = k.bill(rgb(40, 38, 38))
    put(img, rgb(90, 96, 104), band(k.lu, 0.38, 0.6, 0.06) * 0.7)
    put(img, rgb(232, 194, 52), smoothstep(0.42, 0.34, k.lu))
    return img


def paint_redkite(k):
    # Red kite: a pale grey streaked head; rufous body with dark streaks; above, rufous-brown coverts with a
    # pale band across them and dark flight feathers; below, the rufous lining, black fingers, the white
    # "windows" in the inner primaries, grey barred secondaries; the forked tail orange-rufous above, pale
    # below with dark corners; yellow cere and legs, a pale eye.
    ruf, dk = rgb(162, 82, 38), rgb(54, 40, 34)
    b = k.fill("body", ruf)
    put(b, rgb(84, 48, 30), np.clip(k.sb - 0.2, 0, 1) * 0.75 * k.m(-1, 0.84, -1, 2))        # dark shaft streaks
    put(b, rgb(122, 74, 44), k.m(-1, 0.80, 0.58, 2) * 0.8)
    put(b, rgb(96, 62, 42), k.m(-1, 0.80, 0.58, 2) * np.clip(0.4 + 0.9 * k.fb, 0, 1) * 0.5)
    head = k.m(0.80, 2, -1, 2, sq=0.03)
    put(b, rgb(212, 206, 196), head)
    put(b, rgb(110, 100, 92), head * np.clip(k.sb - 0.1, 0, 1) * 0.8)
    put(b, rgb(176, 96, 50), k.m(-1, 0.2, -1, 0.5))
    wu = k.wing(rgb(128, 76, 44), rgb(58, 44, 38), rgb(26, 23, 23), 0.6)
    put(wu, rgb(196, 164, 122), band(k.wv, k.cl - 0.24, k.cl - 0.06, 0.04) * smoothstep(0.56, 0.44, k.wu) * (0.6 + 0.3 * k.fw))   # the pale covert band
    put(wu, rgb(30, 26, 26), smoothstep(0.5, 0.6, k.wu) * smoothstep(-0.03, 0.03, k.wv - k.cl + 0.1))
    put(wu, rgb(120, 96, 80), k.wm(0.5, 0.74, 0.3, 0.62, 0.04, 0.06) * 0.6)                 # the window shows a little above
    wl = k.fill("wing_lo", rgb(112, 102, 96))
    fl = smoothstep(-0.03, 0.03, k.wv - k.cl)
    put(wl, rgb(72, 62, 58), fl * bars(k.wv, 8, 0.35) * 0.5)
    put(wl, rgb(50, 42, 40), smoothstep(0.88, 0.94, k.wv))
    win = smoothstep(0.47, 0.53, k.wu) * fl
    put(wl, rgb(242, 240, 232), win)                                                          # the window
    put(wl, rgb(150, 140, 132), win * bars(k.wv, 9, 0.25) * 0.35 * smoothstep(0.85, 0.6, k.wu))
    put(wl, rgb(26, 23, 23), win * smoothstep(-0.05, 0.05, k.wv - lerp(0.84, 0.5, smoothstep(0.55, 0.9, k.wu))))   # black tips, longer on the fingers
    put(wl, ruf, 1 - fl)
    put(wl, rgb(86, 50, 32), (1 - fl) * np.clip(k.fw, 0, 1) * 0.6)
    put(wl, rgb(60, 42, 34), band(k.wv, k.cl - 0.12, k.cl, 0.025) * (0.85 - 0.3 * smoothstep(0.3, 0.1, k.wu)))   # dark greater coverts
    put(wl, rgb(44, 32, 28), k.wm(0.44, 0.62, -1, 0.26, 0.03, 0.04))
    tu = k.tail(rgb(198, 104, 44))
    put(tu, rgb(120, 66, 34), bars(k.tv, 8, 0.2) * 0.35)
    put(tu, rgb(70, 46, 36), smoothstep(0.9, 0.97, k.tv) * smoothstep(0.5, 0.9, k.tx))
    tl = k.tail(rgb(232, 206, 176))
    put(tl, rgb(214, 150, 100), smoothstep(0.5, 0.0, k.tx) * 0.5)
    put(tl, rgb(84, 62, 52), smoothstep(0.88, 0.96, k.tv) * smoothstep(0.4, 0.85, k.tx))
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=tu, tail_lo=tl, bill=_cere(k), leg=rgb(228, 190, 56), rough=0.8,
                eye=dict(iris=rgb(226, 206, 130)))


def paint_herringgull(k):
    # Herring gull, adult in summer: white, the back and upperwing pale grey, the trailing edge white, the
    # wingtip black with white spots ("mirrors"); yellow bill with a red spot on the lower mandible, pale
    # eye, pink legs.
    white, grey, blk = rgb(246, 246, 244), rgb(164, 172, 182), rgb(22, 22, 24)
    b = k.fill("body", white)
    put(b, grey, k.m(0.26, 0.70, 0.60, 2, sq=0.02, sv=0.05))
    put(b, rgb(226, 228, 230), k.m(-1, 0.6, -1, 0.2) * 0.6)
    wu = k.fill("wing_up", grey)
    put(wu, white, smoothstep(0.90, 0.94, k.wv) * smoothstep(0.78, 0.70, k.wu))
    put(wu, white, smoothstep(0.035, 0.015, k.wv) * smoothstep(0.5, 0.4, k.wu) * 0.8)
    tipm = smoothstep(-0.03, 0.03, k.wv - (0.92 - 0.80 * smoothstep(0.68, 1.0, k.wu))) * smoothstep(0.66, 0.70, k.wu)
    spots = smoothstep(0.955, 0.975, k.wv) + band(k.wv, 0.76, 0.88, 0.015) * smoothstep(0.90, 0.93, k.wu)
    put(wu, blk, tipm)
    put(wu, white, tipm * np.clip(spots, 0, 1))
    wl = k.fill("wing_lo", rgb(244, 244, 242))
    put(wl, rgb(206, 210, 216), smoothstep(-0.03, 0.03, k.wv - k.cl) * smoothstep(0.92, 0.88, k.wv) * 0.8)
    put(wl, rgb(34, 34, 38), tipm)
    put(wl, white, tipm * np.clip(spots, 0, 1))
    bill = k.bill(rgb(238, 204, 62))
    put(bill, rgb(214, 44, 30), band(k.lu, 0.62, 0.82, 0.03) * smoothstep(0.52, 0.66, k.lv))
    put(bill, rgb(244, 226, 150), smoothstep(0.9, 0.97, k.lu))
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=k.tail(white), tail_lo=k.tail(rgb(240, 240, 238)), bill=bill, leg=rgb(228, 168, 164),
                rough=0.75, eye=dict(iris=rgb(238, 228, 150), ring=rgb(236, 170, 40)))


def paint_robin(k):
    # Robin: olive-brown above; the face (to above the eye and the forehead) and breast orange-red, edged
    # with blue-grey down the side of the neck and breast; whitish belly, buff flanks.
    brown, orange, grey = rgb(120, 99, 68), rgb(220, 108, 46), rgb(150, 158, 166)
    b = k.fill("body", brown)
    put(b, rgb(234, 226, 210), k.m(-1, 0.60, -1, 0.34, sv=0.05))
    put(b, rgb(178, 152, 114), k.m(-1, 0.56, 0.26, 0.50, sv=0.06) * 0.8)
    top = lerp(0.50, 0.70, smoothstep(0.74, 0.86, k.q)) + 0.14 * smoothstep(0.955, 0.985, k.q)   # the red's upper edge
    red = smoothstep(0.50, 0.56, k.q) * smoothstep(0.03, -0.03, k.v - top)
    edge = smoothstep(0.47, 0.53, k.q) * smoothstep(0.045, -0.02, k.v - top - 0.07) * smoothstep(0.97, 0.9, k.q)
    put(b, grey, edge * 0.9)
    put(b, orange, red)
    wu = k.wing(rgb(114, 94, 66), rgb(92, 78, 60))
    put(wu, rgb(150, 122, 84), band(k.wv, k.cl - 0.04, k.cl + 0.01, 0.012) * smoothstep(0.5, 0.4, k.wu) * 0.7)   # buff tips to the greater coverts
    put(wu, rgb(134, 110, 76), smoothstep(-0.03, 0.03, k.wv - k.cl) * bars(k.wu, 14, 0.3) * 0.5)
    wl = k.wing(rgb(190, 172, 146), rgb(138, 126, 112))
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=k.tail(rgb(108, 90, 66)), tail_lo=k.tail(rgb(128, 112, 92)),
                bill=k.bill(rgb(48, 40, 34)), leg=rgb(128, 92, 76), rough=0.85, eye=dict())


def paint_blackbird(k):
    # Blackbird, the cock: black, the flight feathers a shade browner; orange-yellow bill and eye ring.
    b = k.fill("body", rgb(24, 22, 21))
    put(b, rgb(34, 31, 29), np.clip(0.5 + k.nb, 0, 1) * 0.4)
    wu = k.wing(rgb(26, 24, 23), rgb(36, 32, 28))
    wl = k.wing(rgb(34, 32, 31), rgb(58, 54, 52))
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=k.tail(rgb(24, 22, 21)), tail_lo=k.tail(rgb(36, 34, 33)),
                bill=k.bill(rgb(244, 164, 26)), leg=rgb(58, 46, 38), rough=0.62, eye=dict(ring=rgb(242, 172, 30)))


def paint_bluetit(k):
    # Blue tit: blue cap ringed with white, white cheeks, a dark line through the eye to the nape, a
    # blue-black collar and chin; green back; yellow below with a faint dark line down the belly; blue
    # wings with a white bar; blue tail.
    blue, white, navy, yellow, green = rgb(58, 112, 198), rgb(246, 246, 240), rgb(24, 32, 70), rgb(238, 216, 62), rgb(126, 150, 80)
    b = k.fill("body", green)
    put(b, yellow, k.m(-1, 0.82, -1, 0.56, sv=0.05))
    put(b, rgb(226, 228, 200), k.m(-1, 0.18, -1, 0.5))
    put(b, rgb(70, 76, 70), k.m(0.30, 0.62, -1, 0.05, sq=0.04, sv=0.03) * 0.8)
    put(b, rgb(110, 140, 120), k.m(-1, 0.3, 0.6, 2) * 0.5)
    put(b, white, k.m(0.835, 2, 0.26, 2, sq=0.008))                 # the face
    put(b, navy, k.m(0.795, 0.845, 0.26, 2, sq=0.008))              # the collar round the nape
    put(b, navy, k.m(0.80, 0.985, 0.22, 0.31, sq=0.01, sv=0.015))   # and under the cheek
    put(b, navy, k.m(0.90, 2, -1, 0.30, sq=0.012, sv=0.02))         # the chin
    put(b, navy, k.m(0.83, 2, 0.575, 0.645, sq=0.006, sv=0.012))    # the eye stripe
    put(b, blue, k.m(0.865, 0.975, 0.80, 2, sq=0.01, sv=0.02))      # the cap
    put(b, white, k.m(0.80, 0.83, 0.86, 2, sq=0.006, sv=0.03) * 0.8)   # the nape spot
    wu = k.wing(rgb(66, 112, 190), rgb(72, 100, 150))
    put(wu, rgb(54, 62, 84), smoothstep(0.0, 0.3, k.wv - k.cl) * 0.7)
    put(wu, white, band(k.wv, k.cl - 0.04, k.cl + 0.005, 0.01) * band(k.wu, 0.10, 0.46, 0.02))
    put(wu, green, smoothstep(0.12, 0.04, k.wu) * smoothstep(0.5, 0.3, k.wv) * 0.8)
    wl = k.wing(rgb(226, 224, 190), rgb(150, 152, 160))
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=k.tail(rgb(70, 108, 176)), tail_lo=k.tail(rgb(126, 136, 156)),
                bill=k.bill(rgb(36, 36, 42)), leg=rgb(98, 112, 132), rough=0.85, eye=dict())


def paint_chaffinch(k):
    # Chaffinch, the cock in spring: blue-grey crown and nape, rusty-pink face and breast, chestnut mantle,
    # green rump; black wings with a white shoulder patch and a white bar (and the primaries' white bases),
    # which flash in flight; white outer tail feathers.
    cap, pink, chest, green, white = rgb(112, 138, 170), rgb(202, 128, 106), rgb(136, 90, 60), rgb(124, 140, 76), rgb(246, 246, 240)
    b = k.fill("body", chest)
    put(b, green, k.m(-1, 0.36, 0.56, 2, sq=0.03))
    put(b, pink, k.m(0.30, 2, -1, 0.56, sq=0.05, sv=0.05))
    put(b, rgb(232, 204, 190), k.m(-1, 0.40, -1, 0.40, sq=0.06))
    put(b, rgb(242, 238, 228), k.m(-1, 0.2, -1, 0.45, sq=0.04))
    put(b, pink, k.m(0.80, 2, -1, 0.70, sq=0.02, sv=0.03))
    put(b, cap, k.m(0.775, 2, 0.70, 2, sq=0.012, sv=0.03))
    put(b, cap, k.m(0.76, 0.84, 0.45, 2, sq=0.012, sv=0.05) * 0.85)
    put(b, rgb(30, 28, 30), k.m(0.972, 2, 0.5, 2, sq=0.006, sv=0.05))
    dark = rgb(44, 40, 38)
    wu = k.wing(dark, dark)
    put(wu, rgb(150, 150, 96), smoothstep(-0.02, 0.06, k.wv - k.cl) * bars(k.wu, 13, 0.22) * 0.55)   # yellow-green edges
    put(wu, white, k.wm(-1, 0.40, 0.07, 0.30, 0.02, 0.025))                                            # the shoulder
    put(wu, cap, smoothstep(0.07, 0.03, k.wv) * smoothstep(0.42, 0.36, k.wu) * 0.7)
    put(wu, white, band(k.wv, k.cl - 0.05, k.cl + 0.015, 0.01) * smoothstep(0.50, 0.46, k.wu))          # the bar
    put(wu, white, k.wm(0.50, 0.80, 0.25, 0.34, 0.02, 0.015) * 0.9)                                    # the primaries' bases
    put(wu, chest, smoothstep(0.1, 0.03, k.wu) * smoothstep(0.35, 0.55, k.wv) * 0.6)
    wl = k.wing(rgb(238, 236, 228), rgb(150, 146, 142))
    put(wl, rgb(232, 232, 226), band(k.wv, k.cl, k.cl + 0.16, 0.03) * 0.8)
    tu = k.tail(rgb(48, 46, 44))
    put(tu, rgb(104, 116, 108), smoothstep(0.3, 0.0, k.tx) * 0.8)
    put(tu, white, smoothstep(0.62, 0.72, k.tx) * smoothstep(0.2, 0.35, k.tv))
    tl = k.tail(rgb(78, 76, 74))
    put(tl, white, smoothstep(0.55, 0.68, k.tx) * smoothstep(0.15, 0.3, k.tv))
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=tu, tail_lo=tl, bill=k.bill(rgb(112, 132, 158), rgb(60, 66, 80), 0.8),
                leg=rgb(142, 106, 92), rough=0.85, eye=dict())


def paint_jay(k):
    # Jay: pinkish-brown; a pale crown streaked black, a black moustache, a white throat; the rump and
    # vent white (the flash as it flies away) against a black tail; wings black with a white patch on the
    # secondaries and the blue, black-barred coverts.
    pink, white = rgb(190, 152, 130), rgb(244, 242, 236)
    b = k.fill("body", pink)
    put(b, rgb(170, 138, 126), k.m(0.3, 0.80, 0.58, 2) * 0.7)
    put(b, rgb(206, 170, 148), k.m(0.2, 0.6, -1, 0.35) * 0.7)
    put(b, white, k.m(-1, 0.25, 0.50, 2, sq=0.02, sv=0.05))
    put(b, white, k.m(-1, 0.20, -1, 0.5, sq=0.03))
    put(b, rgb(236, 226, 214), k.m(0.84, 0.985, -1, 0.30, sq=0.012, sv=0.03))
    crown = k.m(0.88, 2, 0.76, 2, sq=0.012, sv=0.03)
    put(b, rgb(228, 218, 208), crown)
    put(b, rgb(34, 30, 32), crown * np.clip(k.sb * 1.3, 0, 1))
    slant = k.v + (k.q - 0.92) * 1.2
    put(b, rgb(24, 22, 24), band(k.q, 0.845, 0.975, 0.008) * band(slant, 0.31, 0.445, 0.02))
    blk = rgb(26, 24, 26)
    wu = k.wing(rgb(178, 138, 118), blk)
    put(wu, rgb(64, 52, 50), smoothstep(-0.02, 0.05, k.wv - k.cl) * smoothstep(0.5, 0.56, k.wu) * bars(k.wu, 9, 0.3) * 0.7)   # the primaries' pale edges
    put(wu, white, band(k.wu, 0.16, 0.455, 0.015) * band(k.wv - k.cl, 0.0, 0.24, 0.02))
    bluez = band(k.wu, 0.16, 0.72, 0.015) * band(k.wv - k.cl, -0.2, 0.0, 0.015)
    put(wu, rgb(70, 150, 228), bluez)
    put(wu, rgb(200, 226, 246), bluez * bars(k.wv * 3 + k.wu * 0.4, 7, 0.3) * 0.6)
    put(wu, rgb(18, 22, 40), bluez * bars(k.wv * 3 + k.wu * 0.4 + 0.07, 7, 0.34))
    put(wu, rgb(110, 60, 40), smoothstep(0.10, 0.04, k.wu) * smoothstep(0.02, 0.08, k.wv - k.cl) * 0.9)
    wl = k.wing(rgb(176, 148, 132), rgb(96, 88, 86))
    tu = k.tail(blk)
    put(tu, rgb(90, 96, 110), smoothstep(0.22, 0.05, k.tv) * 0.7)
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=tu, tail_lo=k.tail(rgb(44, 42, 44)), bill=k.bill(rgb(52, 48, 48)),
                leg=rgb(166, 126, 104), rough=0.85, eye=dict(iris=rgb(196, 204, 220)))


def paint_stonechat(k):
    # Stonechat, the cock: black head and throat, a white patch on the side of the neck, orange-rufous
    # breast paling to the belly, dark streaked back, a whitish rump, a white patch on the inner wing.
    blk, orange = rgb(24, 22, 22), rgb(216, 116, 56)
    b = k.fill("body", rgb(60, 48, 40))
    put(b, rgb(110, 84, 60), k.m(-1, 0.78, 0.5, 2) * np.clip(0.45 + k.sb, 0, 1) * 0.7)
    put(b, rgb(236, 220, 196), k.m(-1, 0.76, -1, 0.5, sv=0.05))
    put(b, orange, k.m(0.36, 0.76, -1, 0.52, sq=0.06, sv=0.05))
    put(b, rgb(226, 160, 104), k.m(0.2, 0.42, 0.2, 0.52, sq=0.05, sv=0.06) * 0.7)
    put(b, rgb(228, 218, 206), k.m(0.06, 0.22, 0.58, 2, sq=0.02, sv=0.04))
    put(b, blk, k.m(0.775, 2, -1, 2, sq=0.012))
    put(b, blk, k.m(0.73, 2, -1, 0.30, sq=0.012, sv=0.04))
    put(b, rgb(246, 246, 240), k.m(0.66, 0.79, 0.30, 0.64, sq=0.012, sv=0.03))
    wu = k.wing(rgb(52, 44, 38), rgb(44, 38, 34))
    put(wu, rgb(104, 82, 60), bars(k.wu, 13, 0.25) * 0.5)
    put(wu, rgb(246, 246, 240), k.wm(-1, 0.2, 0.22, 0.44, 0.02, 0.025))
    wl = k.wing(rgb(120, 110, 102), rgb(84, 78, 74))
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=k.tail(rgb(34, 30, 28)), tail_lo=k.tail(rgb(52, 48, 46)),
                bill=k.bill(rgb(26, 26, 26)), leg=rgb(28, 28, 28), rough=0.85, eye=dict())


def paint_swallow(k):
    # Barn swallow: glossy blue-black above; chestnut-red forehead and throat, a blue-black band below it;
    # cream underparts and wing lining; a row of white spots across the tail, the outer feathers drawn
    # out into streamers.
    blue, red, cream = rgb(28, 38, 84), rgb(152, 50, 28), rgb(240, 228, 206)
    b = k.fill("body", blue)
    put(b, rgb(44, 60, 120), k.m(-1, 2, 0.6, 2) * np.clip(0.5 + k.nb, 0, 1) * 0.5)
    put(b, cream, k.m(-1, 0.72, -1, 0.47, sv=0.04))
    put(b, red, k.m(0.775, 2, -1, 0.44, sq=0.012, sv=0.03))
    put(b, red, k.m(0.952, 2, 0.3, 2, sq=0.008))
    put(b, rgb(246, 226, 200), k.m(-1, 0.2, -1, 0.47) * 0.6)
    wu = k.wing(rgb(28, 36, 74), rgb(30, 32, 44))
    wl = k.wing(rgb(232, 218, 196), rgb(74, 74, 82))
    tu = k.tail(rgb(26, 32, 62))
    spots = band(k.tv, 0.30, 0.40, 0.012) * smoothstep(0.15, 0.3, k.tx) * smoothstep(0.9, 0.8, k.tx)
    put(tu, rgb(240, 238, 230), spots * 0.9)
    tl = k.tail(rgb(60, 62, 72))
    put(tl, rgb(244, 242, 236), spots)
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=tu, tail_lo=tl, bill=k.bill(rgb(24, 24, 26)), leg=rgb(40, 36, 36),
                rough=0.55, eye=dict())


def paint_woodpigeon(k):
    # Wood pigeon: blue-grey head, a white patch on the side of the neck with green and purple gloss above
    # it, a pinkish breast, grey-brown back and wings; a white bar across the wing at the bend, blackish
    # primaries; the tail grey with a broad black end (below: a pale band across the middle); the bill
    # red at the base and yellow at the tip, a pale eye, pinkish-red legs.
    head, mauve, mantle, white = rgb(118, 133, 154), rgb(180, 146, 152), rgb(128, 126, 124), rgb(246, 246, 242)
    b = k.fill("body", mantle)
    put(b, rgb(138, 150, 168), k.m(-1, 0.40, 0.55, 2, sq=0.04))
    put(b, rgb(196, 196, 200), k.m(-1, 0.5, -1, 0.5, sq=0.05, sv=0.06))
    put(b, mauve, k.m(0.40, 0.74, -1, 0.56, sq=0.05, sv=0.06))
    put(b, rgb(210, 210, 212), k.m(-1, 0.18, -1, 0.5))
    put(b, head, k.m(0.70, 2, -1, 2, sq=0.02))
    put(b, rgb(92, 140, 116), k.m(0.70, 0.80, 0.62, 2, sq=0.012, sv=0.04) * 0.85)
    put(b, rgb(156, 112, 150), k.m(0.685, 0.735, 0.30, 0.8, sq=0.012, sv=0.05) * 0.7)
    put(b, white, k.m(0.715, 0.785, 0.40, 0.72, sq=0.01, sv=0.03))
    wu = k.wing(rgb(130, 128, 126), rgb(82, 82, 88))
    put(wu, rgb(148, 154, 166), smoothstep(0.05, -0.02, k.wv - k.cl) * smoothstep(0.25, 0.42, k.wu) * 0.8)
    put(wu, rgb(44, 44, 50), smoothstep(0.5, 0.56, k.wu) * smoothstep(-0.12, -0.06, k.wv - k.cl))     # primaries and their coverts
    put(wu, rgb(200, 200, 204), smoothstep(0.55, 0.6, k.wu) * smoothstep(0.0, 0.06, k.wv - k.cl) * bars(k.wu, 12.7, 0.08, 0.06) * 0.45)   # their pale edges
    bar = band(k.wu, 0.36, 0.56, 0.015) * smoothstep(0.03, -0.03, k.wv - k.cl + 0.02) * smoothstep(-0.04, 0.02, k.wv - lerp(0.30, 0.0, smoothstep(0.36, 0.56, k.wu)))
    put(wu, white, np.clip(bar + band(k.wu, 0.44, 0.60, 0.015) * smoothstep(0.10, 0.05, k.wv), 0, 1))    # the white bar, out to the wing's edge
    wl = k.wing(rgb(150, 154, 162), rgb(104, 104, 112))
    tu = k.tail(rgb(122, 128, 140), rgb(34, 34, 40), 0.66)
    tl = k.tail(rgb(48, 48, 54))
    put(tl, rgb(206, 206, 210), band(k.tv, 0.36, 0.66, 0.02))
    bill = k.bill(rgb(206, 84, 96), rgb(236, 200, 96), 0.55)
    put(bill, white, band(k.lu, 0.1, 0.36, 0.04) * smoothstep(0.35, 0.2, k.lv) * 0.8)
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=tu, tail_lo=tl, bill=bill, leg=rgb(194, 84, 98), rough=0.8,
                eye=dict(iris=rgb(238, 232, 176)))


def paint_pheasant(k):
    # Pheasant, a ring-necked cock: dark green head with the red wattle round the eye, a white collar;
    # copper-chestnut body scaled with black, golden flanks spotted black, a grey-green rump; pale
    # sandy wing coverts; the long buff tail barred black.
    green, red, copper, gold, white = rgb(22, 64, 50), rgb(208, 30, 30), rgb(168, 82, 34), rgb(206, 152, 62), rgb(246, 246, 240)
    b = k.fill("body", copper)
    scale = np.clip(bars(k.q + 0.012 * np.sin(k.v * 60), 30, 0.3) + 0.3 * k.fb, 0, 1)
    put(b, rgb(44, 26, 22), scale * 0.7)
    put(b, gold, k.m(0.18, 0.56, 0.16, 0.56, sq=0.04, sv=0.05))
    put(b, rgb(30, 22, 22), k.m(0.18, 0.56, 0.16, 0.56, sq=0.04, sv=0.05) * smoothstep(0.55, 0.8, bars(k.q, 16, 0.3) * bars(k.v, 9, 0.4)))
    put(b, rgb(196, 138, 60), k.m(0.50, 0.75, 0.6, 2, sq=0.03) * (1 - 0.6 * scale))
    put(b, rgb(132, 142, 122), k.m(0.04, 0.36, 0.60, 2, sq=0.03, sv=0.05))
    put(b, rgb(150, 70, 36), k.m(-1, 0.14, -1, 2, sq=0.03) * 0.8)
    put(b, rgb(52, 32, 26), k.m(0.1, 0.6, -1, 0.10, sq=0.05, sv=0.04))
    put(b, green, k.m(0.795, 2, -1, 2, sq=0.006))
    put(b, rgb(40, 40, 96), k.m(0.795, 0.86, -1, 2, sq=0.01) * np.clip(0.4 + k.nb, 0, 1) * 0.6)
    put(b, white, k.m(0.755, 0.795, -1, 2, sq=0.005))
    put(b, red, k.m(0.875, 0.975, 0.36, 0.74, sq=0.008, sv=0.03))
    wu = k.wing(rgb(178, 162, 136), rgb(112, 90, 66))
    put(wu, rgb(120, 96, 76), smoothstep(0.02, -0.04, k.wv - k.cl) * np.clip(0.2 + k.fw, 0, 1) * 0.6)
    put(wu, rgb(150, 76, 36), smoothstep(0.14, 0.06, k.wu) * 0.9)
    put(wu, rgb(184, 158, 118), smoothstep(-0.02, 0.04, k.wv - k.cl) * bars(k.wv, 8, 0.4) * 0.6)
    wl = k.wing(rgb(172, 156, 134), rgb(126, 108, 90))
    tu = k.tail(rgb(184, 148, 96))
    put(tu, rgb(30, 24, 22), bars(k.tv + 0.02 * k.tx, 15, 0.26, 0.15) * smoothstep(0.75, 0.5, k.tx))
    put(tu, rgb(156, 84, 48), smoothstep(0.6, 0.9, k.tx) * 0.8)
    tl = k.tail(rgb(150, 122, 84))
    put(tl, rgb(34, 28, 26), bars(k.tv + 0.02 * k.tx, 15, 0.26, 0.15) * 0.8)
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=tu, tail_lo=tl, bill=k.bill(rgb(216, 206, 172)), leg=rgb(122, 116, 110), rough=0.7,
                eye=dict(iris=rgb(236, 216, 120)))


def paint_redgrouse(k):
    # Red grouse: dark rufous-brown all over, finely barred black; a red comb over the eye; plain dark
    # brown flight feathers, a whitish underwing lining; black tail; the legs and feet feathered white.
    ruf = rgb(104, 50, 30)
    b = k.fill("body", ruf)
    fine = np.clip(bars(k.q + 0.006 * np.sin(k.v * 80) + 0.004 * k.nb, 46, 0.42, 0.3), 0, 1)
    put(b, rgb(34, 22, 20), fine * 0.8)
    put(b, rgb(124, 62, 36), k.m(0.70, 2, -1, 2) * 0.6)
    put(b, rgb(70, 40, 32), k.m(0.1, 0.6, -1, 0.3) * 0.5)
    put(b, rgb(214, 208, 198), k.m(0.1, 0.5, -1, 0.3) * np.clip(k.fb - 0.9, 0, 1))
    put(b, rgb(236, 234, 228), band(k.q, 0.90, 0.935, 0.004) * band(k.v, 0.50, 0.545, 0.01) * 0.8)
    put(b, rgb(218, 34, 28), k.m(0.888, 0.948, 0.69, 0.78, sq=0.005, sv=0.012))
    wu = k.wing(ruf, rgb(62, 48, 42))
    put(wu, rgb(34, 22, 20), smoothstep(0.03, -0.03, k.wv - k.cl) * bars(k.wv + 0.01 * k.nw, 14, 0.42) * 0.8)
    wl = k.wing(rgb(226, 222, 214), rgb(112, 98, 90))
    put(wl, rgb(120, 92, 76), smoothstep(0.1, 0.02, k.wv) * 0.7)
    tu = k.tail(rgb(30, 26, 26))
    put(tu, ruf, smoothstep(0.3, 0.0, k.tx) * bars(k.tv, 9, 0.5) * 0.7)
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=tu, tail_lo=k.tail(rgb(40, 36, 36)), bill=k.bill(rgb(40, 36, 34)),
                leg=rgb(216, 210, 198), rough=0.85, eye=dict(iris=rgb(60, 40, 28)))


def paint_greyheron(k):
    # Grey heron, adult: white head with a black stripe from over the eye to the nape; the neck greyish
    # white with black dashes down the front; blue-grey back; black "shoulders" and a black stripe along
    # the flank; the flight feathers slate black against the grey coverts; yellow dagger bill, yellow eye,
    # yellowish-brown legs.
    grey, slate, white, blk = rgb(150, 158, 170), rgb(46, 50, 60), rgb(242, 242, 240), rgb(24, 24, 30)
    b = k.fill("body", grey)
    put(b, rgb(214, 216, 218), k.m(-1, 0.72, -1, 0.34, sv=0.05))
    put(b, blk, k.m(0.50, 0.68, 0.24, 0.50, sq=0.02, sv=0.04))
    put(b, blk, k.m(0.24, 0.52, 0.16, 0.29, sq=0.03, sv=0.02))
    put(b, rgb(220, 220, 224), k.m(0.685, 2, -1, 2, sq=0.02))
    put(b, rgb(196, 198, 206), k.m(0.685, 0.84, 0.6, 2, sq=0.02) * 0.6)
    put(b, blk, k.m(0.70, 0.84, -1, 0.14, sq=0.01, sv=0.03) * bars(k.q, 40, 0.5, 0.2))
    put(b, white, k.m(0.83, 2, -1, 2, sq=0.01))
    put(b, blk, k.m(0.80, 0.935, 0.69, 0.90, sq=0.006, sv=0.02))
    wu = k.wing(grey, slate)
    put(wu, slate, smoothstep(0.50, 0.56, k.wu) * smoothstep(-0.14, -0.08, k.wv - k.cl))
    put(wu, rgb(176, 184, 194), smoothstep(0.02, -0.06, k.wv - k.cl) * smoothstep(0.2, 0.44, k.wu) * 0.6)
    put(wu, white, k.wm(0.40, 0.52, -1, 0.07, 0.015, 0.02) * 0.9)
    put(wu, blk, k.wm(0.45, 0.56, 0.07, 0.2, 0.015, 0.02) * 0.8)
    wl = k.wing(rgb(132, 138, 150), rgb(72, 76, 86))
    bill = k.bill(rgb(230, 182, 60))
    put(bill, rgb(150, 130, 70), smoothstep(0.3, 0.0, k.lv) * 0.6)
    return dict(body=b, wing_up=wu, wing_lo=wl, tail_up=k.tail(rgb(140, 147, 158)), tail_lo=k.tail(rgb(120, 126, 136)), bill=bill,
                leg=rgb(150, 136, 96), rough=0.8, eye=dict(iris=rgb(242, 222, 90)))


def slot_mask(sp, U, V):
    """Where the wing's sheet is cut away: the slots between the outer primaries' ends."""
    W = sp["wing"]
    n = len(W["prim"])
    cut = np.zeros(U.shape, np.float32)
    du = (1 - WING_SPLIT) / n
    for j in range(n - W["slots"], n):
        uc = WING_SPLIT + du * (j + 0.5)
        hw = 0.5 * du * (0.66 * smoothstep(1 - W["depth"], 1 - 0.3 * W["depth"], V) + 0.34 * smoothstep(0.9, 1.0, V))
        cut = np.maximum(cut, (np.abs(U - uc) < hw).astype(np.float32))
    return cut


def tail_mask(sp, X, V):
    if sp["tail"][1] is STREAMER:   # the swallow's streamers: the outer feather alone beyond the fork
        return ((X > 0.70) & (X < 0.90 + 0.1 * (1 - V)) & (V > 0.5 + 0.2 * (X - 0.7))).astype(np.float32) * 0 + \
               ((X > 0.69) & (X < 0.93) & (V > 0.48)).astype(np.float32)
    return np.zeros(X.shape, np.float32)


def build_textures(atlas="birds"):
    n = S * SS
    names = ATLASES[atlas]
    col = np.zeros((n, n, 3), np.float32)
    hgt = np.zeros((n, n), np.float32)
    rough = np.full((n, n), 0.8, np.float32)
    ao = np.ones((n, n), np.float32)
    mask = np.ones((n, n), np.float32)
    grid = int(math.ceil(math.sqrt(len(names))))
    cell = n // grid
    pad = SS  # painted this far beyond a region's edge, so its border texels are its own colours
    for i, name in enumerate(names):
        sp = BIRDS[name]
        rng = np.random.default_rng(4100 + list(BIRDS).index(name))
        shape, slices = {}, {}
        for key in LAYOUT:
            x0, y0, x1, y1 = (v * SS for v in region(name, key))
            x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
            w, h = x1 - x0, y1 - y0
            U = np.broadcast_to(((np.arange(w) + 0.5 - pad) / (w - 2 * pad))[None, :], (h, w)).astype(np.float32)
            V = np.broadcast_to(((np.arange(h) + 0.5 - pad) / (h - 2 * pad))[:, None], (h, w)).astype(np.float32)
            shape[key], slices[key] = (h, w, U, V), (slice(y0, y1), slice(x0, x1))
        k = K(sp, rng, shape)
        out = globals()["paint_" + name](k)
        # the cell's ground: the bird's own average, so the atlas's mean (the models' tint) is plumage
        cx, cy = (i % grid) * cell, (i // grid) * cell
        col[cy:cy + cell, cx:cx + cell] = out["body"].reshape(-1, 3).mean(0)
        rough[cy:cy + cell, cx:cx + cell] = out.get("rough", 0.8)
        # body: soft feathering, the eye
        b = out["body"] * (1 + 0.05 * k.nb + 0.035 * k.fb)[..., None]
        h, w, U, V = shape["body"]
        sref, qref = spine_ref(sp)
        ue, ve = float(np.interp(0.915, qref, sref)), 1 - 0.60
        er = sp["eye"] * sp["hr"]
        ru, rv = er / sp["blen"] * (w - 2 * pad), er / (math.pi * sp["hr"]) * (h - 2 * pad)
        dd = np.sqrt(((U - ue) * (w - 2 * pad) / ru) ** 2 + ((V - ve) * (h - 2 * pad) / rv) ** 2)
        eye = out.get("eye", {})
        if eye.get("ring") is not None:
            put(b, eye["ring"], smoothstep(1.5, 1.3, dd))
        put(b, eye["iris"] if eye.get("iris") is not None else rgb(14, 12, 12), smoothstep(1.08, 0.92, dd))
        put(b, rgb(10, 10, 10), smoothstep(0.62, 0.5, dd) if eye.get("iris") is not None else smoothstep(1.0, 0.9, dd))
        hl = np.sqrt(((U - ue) * (w - 2 * pad) / ru + 0.35) ** 2 + ((V - ve) * (h - 2 * pad) / rv + 0.35) ** 2)
        put(b, rgb(230, 230, 230), smoothstep(0.3, 0.15, hl) * 0.8)
        col[slices["body"]] = b
        hgt[slices["body"]] = 0.5 * k.nb + 0.4 * k.fb
        ao[slices["body"]] = 1 - 0.14 * smoothstep(0.3, 0.0, k.v) - 0.5 * smoothstep(1.4, 1.0, dd) * 0
        # wings: the feathers' edges and the coverts' rows
        nf = 2 * (sp["wing"]["nsec"] + len(sp["wing"]["prim"]))
        fr = (k.wu * nf) % 1.0
        fl = smoothstep(-0.02, 0.04, k.wv - k.cl)
        rows = ((k.wv / np.maximum(k.cl, 0.05)) * 3.0 + 0.12 * np.sin(k.wu * nf * 2 * np.pi)) % 1.0
        shade = 1 - 0.16 * fl * smoothstep(0.16, 0.0, fr) - 0.12 * (1 - fl) * smoothstep(0.75, 1.0, rows) + 0.04 * k.nw
        cut = slot_mask(sp, k.wu, k.wv)
        for key in ("wing_up", "wing_lo"):
            col[slices[key]] = out[key] * shade[..., None]
            hgt[slices[key]] = fl * fr * 1.6 + (1 - fl) * rows * 1.0 + 0.2 * k.fw
            mask[slices[key]] = 1 - cut
        ao[slices["wing_lo"]] = 0.92 - 0.2 * smoothstep(0.12, 0.0, k.wu)
        tfr = (k.tx * 5.5 + 0.25) % 1.0
        tshade = 1 - 0.14 * smoothstep(0.14, 0.0, tfr) + 0.04 * k.nt
        tcut = tail_mask(sp, k.tx, k.tv)
        for key in ("tail_up", "tail_lo"):
            col[slices[key]] = out[key] * tshade[..., None]
            hgt[slices[key]] = tfr * 1.4
            mask[slices[key]] = 1 - tcut
        col[slices["bill"]] = out["bill"]
        rough[slices["bill"]] = 0.45
        legc = k.fill("leg", out["leg"])
        lh, lw, LU, LV = shape["leg"]
        legc *= (1 - 0.12 * smoothstep(0.6, 1.0, (LV * 14) % 1.0) * (0 if name == "redgrouse" else 1))[..., None]   # scutes
        col[slices["leg"]] = legc
        rough[slices["leg"]] = 0.6
    hgt = bp.blur(hgt, 0.6)
    gy, gx = np.gradient(hgt)
    nrm = np.stack([-gx * 0.9, -gy * 0.9, np.ones_like(gx)], -1)   # DirectX: green = down the image
    nrm = bp.down(nrm, SS)
    save_rgb(os.path.join(TEX, atlas + "_albedo.jpg"), bp.down(col, SS), 93)
    save_rgb(os.path.join(TEX, atlas + "_normal.png"), encode_normal(nrm))
    save_rgb(os.path.join(TEX, atlas + "_rough.jpg"), bp.down(np.clip(rough, 0, 1), SS), 90)
    save_rgb(os.path.join(TEX, atlas + "_mask.png"), (bp.down(mask, SS) >= 0.5).astype(np.float32))
    save_rgb(os.path.join(TEX, atlas + "_ao.png"), bp.down(np.clip(ao, 0, 1), SS))
    print("wrote the %s atlas to %s" % (atlas, TEX))


# ----------------------------------------------------------------------------------------------
# check
# ----------------------------------------------------------------------------------------------
def read_glb(name):
    import json
    import struct
    d = open(os.path.join(MODEL_DIR, name + ".glb"), "rb").read()
    n = struct.unpack_from("<I", d, 12)[0]
    j = json.loads(d[20:20 + n])
    b = d[20 + n + 8:]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        ty = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a["componentType"]]
        return np.frombuffer(b, ty, a["count"] * k, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], k)
    return j, acc


def check(names):
    bad = []
    for atlas in sorted({atlas_of(n) for n in names}):
        for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
            p = os.path.join(TEX, atlas + suf)
            if not (os.path.exists(p) and Image.open(p).size == (S, S)):
                bad.append("texture " + suf)
                print("   FAIL: texture", atlas + suf)
    for sname in names:
        sp = BIRDS[sname]
        atlas = atlas_of(sname)
        mean = np.array(bp.atlas_mean_linear(atlas))
        x0, y0, x1, y1 = region(sname, "body")
        cell = S // int(math.ceil(math.sqrt(len(ATLASES[atlas]))))
        cx, cy = x0 // cell * cell, y0 // cell * cell
        tris, wide = {}, {}
        for pose in poses_of(sp):
            name = "bird_%s_%s" % (sname, pose)
            if not os.path.exists(os.path.join(MODEL_DIR, name + ".glb")):
                bad.append(name + ": missing")
                print("   FAIL:", name, "missing")
                continue
            j, acc = read_glb(name)

            def ok(cond, what):
                if not cond:
                    bad.append(name + ": " + what)
                    print("   FAIL:", name, what)
            ok(len(j["meshes"]) == 1 and len(j["meshes"][0]["primitives"]) == 1, "one mesh, one primitive")
            ok(len(j["nodes"]) == 1 and not any(k in j["nodes"][0] for k in ("translation", "rotation", "scale", "matrix")), "node transform")
            for k in ("images", "textures", "skins", "animations"):
                ok(not j.get(k), "no " + k)
            pr = j["meshes"][0]["primitives"][0]
            ok(sorted(pr["attributes"]) == ["NORMAL", "POSITION", "TEXCOORD_0"], "attributes")
            pos, nrm, uv = (acc(pr["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
            idx = acc(pr["indices"]).ravel().reshape(-1, 3)
            tris[pose] = len(idx)
            ok(len(idx) <= sp["budget"], "triangles %d <= %d" % (len(idx), sp["budget"]))
            ok(j["materials"][0]["name"] == "plant:" + atlas, "material name")
            bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
            ok(np.abs(bcf[:3] - mean).max() < 2e-3, "baseColorFactor")
            # inside its own cell of the atlas
            ok(uv[:, 0].min() * S >= cx and uv[:, 0].max() * S <= cx + cell and uv[:, 1].min() * S >= cy and uv[:, 1].max() * S <= cy + cell, "uv inside its cell")
            ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
            t = pos[idx]
            gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ok((np.linalg.norm(gn, axis=1) > 1e-11).all(), "no degenerate triangles")
            ok(((gn * nrm[idx].sum(1)).sum(1) > 0).all(), "normals agree with winding")
            ext = pos.max(0) - pos.min(0)
            ok(abs(pos[:, 2].max() + pos[:, 2].min()) < 1e-4, "the same either side")
            ok(pos[:, 0].max() > 0.15 * ext[0], "head towards +X")
            if pose == "stand":
                ok(abs(pos[:, 1].min()) < 1e-4, "stands at y = 0 (%g)" % pos[:, 1].min())
                ok(ext[2] < 0.45 * sp["span"], "wings folded")
            else:
                ok(pos[:, 1].min() < 0 < pos[:, 1].max() and pos[:, 0].min() < 0 < pos[:, 0].max(), "origin inside the bird")
            if pose == "glide":   # (a gliding wing is a little flexed: less than the full span, not much)
                ok(0.78 * sp["span"] < ext[2] < 1.03 * sp["span"], "span %.2f m, the species' %.2f" % (ext[2], sp["span"]))
            wide[pose] = ext[2]
        # (somewhere in the downstroke the wings are straight out)
        if max(wide.get("f%d" % i, 0) for i in range(sp["frames"])) < 0.72 * sp["span"]:
            bad.append(sname + ": the beat never spreads the wings")
            print("   FAIL:", sname, "the beat never spreads the wings")
        fl = [tris.get("f%d" % i, 0) for i in range(sp["frames"])]
        print("%-12s flap %d x %d  %s" % (sname, sp["frames"], max(fl), "  ".join("%s %d" % (p, tris[p]) for p in ("glide", "fold", "stand") if p in tris)))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def _bb():
    sys.path.insert(0, os.path.join(HERE, "..", "buildings"))
    import build_buildings as bb
    return bb


def stage(res, samples, ground=None, sky=(0.62, 0.74, 0.92)):
    """Daylight: a sky, a sun, a ground if asked for (a bird in the air has none: it is seen from below too)."""
    import bpy
    sc = bpy.context.scene
    if ground is not None:
        bpy.ops.mesh.primitive_plane_add(size=200)
        gm = bpy.data.materials.new("ground")
        gm.use_nodes = True
        gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*ground, 1)
        gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.95
        bpy.context.object.data.materials.append(gm)
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (*sky, 1)
    bg.inputs[1].default_value = 1.0
    sc.world = world
    s = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    s.data.energy = 2.6
    s.data.angle = math.radians(3)
    s.rotation_euler = (math.radians(42), 0, math.radians(-50))
    sc.collection.objects.link(s)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.seed = 1
    sc.cycles.transparent_max_bounces = 16
    try:
        sc.cycles.use_denoising = True
    except Exception:
        pass
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.image_settings.file_format = "PNG"
    return sc


def load_bird(bb, name, at=(0, 0, 0), yaw=0.0):
    """A model into the scene (Blender's axes: the bird's right is -Y, up is Z), turned by yaw about the vertical."""
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.location = at
        ob.rotation_mode = "XYZ"
        ob.rotation_euler = (ob.rotation_euler[0], ob.rotation_euler[1], math.radians(yaw))
        for mt in ob.data.materials:
            bb.atlas_material(mt, atlas_of(name.split("_")[1]))
    bpy.context.view_layer.update()
    return obs


def _label(im, xy, text, size=18):
    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size)
    except TypeError:
        font = ImageFont.load_default()
    d = ImageDraw.Draw(im)
    d.text((xy[0] + 1, xy[1] + 1), text, fill=(255, 255, 255), font=font)
    d.text(xy, text, fill=(20, 20, 20), font=font)


def render_flap(sname, quick):
    """A species' wingbeat, frame by frame, from the front (above) and from the side (below), then its held poses."""
    import bpy
    bb = _bb()
    sp = BIRDS[sname]
    poses = [p for p in poses_of(sp) if p != "stand"]
    cw = 1.12 * max(sp["span"], sp["L"])
    rh = 0.86 * sp["span"] + 0.1 * sp["L"]
    px = (150 if quick else 230) / cw
    bp.reset_scene()
    for i, pose in enumerate(poses):
        x = (i + 0.5) * cw
        load_bird(bb, "bird_%s_%s" % (sname, pose), (x, 0, 1.52 * rh), -90)
        load_bird(bb, "bird_%s_%s" % (sname, pose), (x + 0.12 * sp["L"], 0, 0.48 * rh), 0)
    W, H = len(poses) * cw, 2 * rh
    sc = stage((int(W * px), int(H * px)), 12 if quick else 40)
    bb.camera(sc, (W / 2, 0, H / 2), -90, 0, 30)
    sc.camera.data.type = "ORTHO"
    sc.camera.data.ortho_scale = max(W, H * sc.render.resolution_x / sc.render.resolution_y)
    path = os.path.join(PREV, "bird_%s_flap.png" % sname)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    im = Image.open(path).convert("RGB")
    for i, pose in enumerate(poses):
        _label(im, (int(i * cw * px) + 6, 4), pose, 14 if quick else 18)
    _label(im, (6, im.size[1] - 26), "%s: one wingbeat (f0 = top of the upstroke), from the front and from the side; span %.2f m" % (sname, sp["span"]), 14 if quick else 18)
    im.save(path, optimize=True)
    print("rendered", path)


def render_tile(bb, name, az, el, res, samples, ground=None, fill=0.8):
    """One bird, framed by its own box."""
    import bpy
    from mathutils import Vector
    bp.reset_scene()
    ob = load_bird(bb, name)[0]
    sc = stage(res, samples, ground)
    bb.camera(sc, (0, 0, 0), az, el, 10, lens=85)
    cam = sc.camera
    bpy.context.view_layer.update()
    inv = cam.matrix_world.inverted()
    pts = [inv @ (ob.matrix_world @ v.co) for v in ob.data.vertices]
    cx, cy = (max(p.x for p in pts) + min(p.x for p in pts)) / 2, (max(p.y for p in pts) + min(p.y for p in pts)) / 2
    w, h = max(p.x for p in pts) - min(p.x for p in pts), max(p.y for p in pts) - min(p.y for p in pts)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = max(w, h * res[0] / res[1]) / fill
    cam.location = cam.matrix_world @ Vector((cx, cy, 0))
    sc.render.filepath = os.path.join(PREV, "_bird_tile.png")
    bpy.ops.render.render(write_still=True)
    im = Image.open(sc.render.filepath).convert("RGB")
    os.remove(sc.render.filepath)
    return im


def render_lineup(names, quick):
    """Every species: gliding (or mid-beat) seen from above and from below, and standing (or shut-winged)."""
    bb = _bb()
    tw, th = (240, 180) if quick else (400, 300)
    smp = 12 if quick else 48
    cards = []
    for sname in names:
        sp = BIRDS[sname]
        air = "bird_%s_%s" % (sname, "glide" if sp.get("glide") else "f1")
        card = Image.new("RGB", (3 * tw, th), (255, 255, 255))
        card.paste(render_tile(bb, air, -52, 40, (tw, th), smp), (0, 0))
        card.paste(render_tile(bb, air, -60, -50, (tw, th), smp), (tw, 0))
        if sp.get("stand"):
            third = render_tile(bb, "bird_%s_stand" % sname, -72, 6, (tw, th), smp, (0.20, 0.26, 0.10), 0.74)
            what = "standing"
        else:
            third = render_tile(bb, "bird_%s_%s" % (sname, "fold" if sp.get("fold") else "f%d" % (sp["frames"] * 3 // 4)), -90, 4, (tw, th), smp, None, 0.7)
            what = "wings shut" if sp.get("fold") else "upstroke"
        card.paste(third, (2 * tw, 0))
        fs = 13 if quick else 18
        _label(card, (6, 4), "%s (%.2f m)  %s: above" % (sname, sp["span"], "gliding" if sp.get("glide") else "mid-beat"), fs)
        _label(card, (tw + 6, 4), "below", fs)
        _label(card, (2 * tw + 6, 4), what, fs)
        cards.append(card)
    cols = 2
    rows = (len(cards) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 3 * tw + (cols - 1) * 8, rows * (th + 8) - 8), (255, 255, 255))
    for i, c in enumerate(cards):
        sheet.paste(c, ((i % cols) * (3 * tw + 8), (i // cols) * (th + 8)))
    path = os.path.join(PREV, "birds_lineup.png")
    sheet.save(path, optimize=True)
    print("rendered", path)


def render(names):
    quick = bool(os.environ.get("QUICK"))
    if not os.environ.get("NOFLAP"):
        for sname in names:
            render_flap(sname, quick)
    if len(names) == len(BIRDS) or os.environ.get("LINEUP"):
        render_lineup(names, quick)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "previews", "check")] or ["textures", "models", "previews", "check"]
    names = [n for n in BIRDS if n in args] or list(BIRDS)
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    if "textures" in steps:
        for atlas in sorted({atlas_of(n) for n in names}):
            build_textures(atlas)
    if "models" in steps:
        for sname in names:
            sp = BIRDS[sname]
            for pose in poses_of(sp):
                m = build(sname, pose)
                assert len(m.tris) <= sp["budget"], "%s %s: %d triangles, over the budget of %d" % (sname, pose, len(m.tris), sp["budget"])
                bp.export_model("bird_%s_%s" % (sname, pose), atlas_of(sname), m)
    if "previews" in steps:
        render(names)
    if "check" in steps and not check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
