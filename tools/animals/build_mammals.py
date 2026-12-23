# build_mammals.py - builds the wild mammals that graze off the line, look up as the rider comes and run
# away (game/core/fauna.cpp, the roles Bolt and Dart), and their two texture atlases. Each species is a
# few held poses and one stride of its own gait as a flipbook, a model a frame, equally spaced in time:
#
#     mam_<species>_graze   feeding (or _sit: a small one sitting by the trail)
#     mam_<species>_alert   head up, looking
#     mam_<species>_r0 ..   one full stride of its run, looping: 8 frames the hoofed ones and the wallaby,
#                           6 the small ones
#
#     roedeer       roe doe in her foxy summer coat, the white rump showing: a bounding gallop, long leaps
#     reddeer       red deer hind (build_deer.py's): a transverse gallop
#     sika          sika hind (build_deer.py's), spotted, the white rump flared: bounding
#     muledeer      mule deer doe, great ears, white rump, black-tipped rope of a tail: stotting, all four
#                   feet striking and leaving the ground together, stiff-legged
#     reindeer      Lapland reindeer cow (build_reindeer.py's grey coat and antlers): a long trot
#     chamois       chamois in summer tan, a dark stripe down the back, the white face striped black from
#                   eye to muzzle, small hooked horns: bounding
#     impala        impala ewe, red-brown saddle over tan flanks over a white belly, black stripes down the
#                   buttocks and tail: a leaping run
#     gazelle       Thomson's gazelle, black flank band over a white belly, black tail: stotting (pronking)
#     dorcasgazelle the same animal painted pale sand with a faint band, for the Sahara
#     warthog       grey and nearly bare, a dark mane, warts and tusks; grazes kneeling on its wrists;
#                   trots with its tail bolt upright
#     wallaby       dama wallaby: grazes hunched on all fours, stands upright, hops on its hind legs, the
#                   tail swinging as a counterweight
#     hare          European brown hare;  mountainhare: white in winter, black ear tips;  jackrabbit:
#                   black-tailed, huge ears: the half-bound, the hind feet landing ahead of the fore feet
#     rabbit        European rabbit, the white scut showing: the same half-bound, shorter
#     greysquirrel, redsquirrel (in its greyish winter coat, ear tufts): bounds, the tail rippling behind
#     marmot        Alpine marmot (build_deer.py's): a waddling gallop
#     coati         white-nosed coati, the long ringed tail straight up: a trot
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/animals/build_mammals.py                # textures + models + previews + check
#     python3 -I tools/animals/build_mammals.py textures       # only the atlases
#     python3 -I tools/animals/build_mammals.py models         # only the .glb files
#     python3 -I tools/animals/build_mammals.py previews       # only the preview renders
#     python3 -I tools/animals/build_mammals.py quick hare     # contact sheets drawn without Blender, for
#                                                              # working on a gait (QUICK_DIR, default /tmp/mam_quick)
#     python3 -I tools/animals/build_mammals.py hare rabbit    # any step, only for these species
#     python3 -I tools/animals/build_mammals.py check          # verify the written files
#
# Output (relative to the repo root):
#     game/assets/models/mam_<species>_<pose>.glb
#     game/assets/plants/textures/mammals_*, mammals2_* {albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}  1024x1024
#     game/assets/plants/previews/mammals_lineup.png, mam_<species>_stride.png
#
# The animals use the textured plants' pipeline, exactly as the deer do (tools/animals/build_deer.py):
# Y up, metres, life size, origin on the ground under the middle of the trunk, the head towards +X; one
# mesh / one primitive per .glb with POSITION, NORMAL (smooth), TEXCOORD_0, material "plant:mammals" (the
# hoofed ones) or "plant:mammals2" (the wallaby and the small ones), no images embedded; DirectX normal
# map; baseColorFactor = the mean linear colour of the atlas's opaque texels. In the held poses the feet
# are on y = 0; in a stride's frames the ground stays at y = 0 and the body rises and falls over it.
#
# How an animal is made: as the deer are. The trunk, neck and head are one skin lofted through rings (a
# ring: its point on the back line and on the belly line in the side view, its half width and how square
# it is), the legs, tail, horns are tubes through their joints, the ears two sheets. The hoofed ones are
# build_deer.py's hind (the reindeer: build_reindeer.py's cow), resized and reproportioned ring by ring,
# and wear coats painted by those scripts' own painters (so the red deer, sika and reindeer are the
# animals already standing in the game) with each species' marks painted over; the warthog has its own
# rings in the same layout. The small ones are build_deer.py's marmot's thirteen rings redrawn.
#
# What is new here is that they move. A skin turns about joints (the neck's three; the loins, about which
# the hindquarters swing under the body and out behind; a small one's chest, neck and head), and a leg is
# a chain of three bones that folds like a pantograph (stifle and hock together, as the tendons of a real
# hind leg make them) and is placed by where its foot is: on the ground, sliding back under the body,
# while the leg is in its stance; lifted and carried forward along an arc in its swing. A gait is the
# timing of the four stances in the stride, how far ahead and behind each foot lands and leaves, and how
# the trunk rises, pitches and flexes through the stride. The timings are the real gaits':
#   transverse gallop  hind, hind, fore, fore, then a gathered flight (Muybridge, Animals in Motion, 1899;
#                      Hildebrand, "Analysis of asymmetrical gaits", J. Mammalogy 58, 1977)
#   bound / half-bound the hind feet together, a long extended flight (the leap), the fore feet one just
#                      after the other, a short gathered flight (Hildebrand 1977; Gambaryan, How Mammals
#                      Run, 1974: lagomorphs' hind feet pass outside the fore feet and land ahead of them)
#   stot (pronk)       all four feet together, the legs stiff, a high slow bounce (Caro, "The functions of
#                      stotting in Thomson's gazelles", Anim. Behav. 34, 1986; Lingle, "Escape gaits of
#                      white-tailed deer, mule deer and their hybrids", Behaviour 122, 1992)
#   trot               diagonal pairs, a moment in the air between them (Hildebrand, "Symmetrical gaits of
#                      horses", Science 150, 1965)
#   hop                the hind feet together, the tail dipping at take-off and lifting in flight
#                      (Alexander & Vernon, "The mechanics of hopping by kangaroos", J. Zool. 177, 1975)
# Budget: 1800 triangles a hoofed one, 900 the others. Everything is procedural with fixed seeds.
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
from build_plants import fbm, smoothstep, save_rgb, encode_normal, rgb  # noqa: E402
import build_deer as bd  # noqa: E402
import build_reindeer as br  # noqa: E402
from build_deer import mix, unit, hair, ring_points, rot_joint  # noqa: E402

TEX, PREV, MODEL_DIR = bp.TEX, bp.PREV, bp.MODEL_DIR
ATLASES = ("mammals", "mammals2")
S = 1024
BUDGET, SMALL_BUDGET = 1800, 900
INSET = 1.5  # texels kept clear of a region's edge
Z3 = np.array([0.0, 0.0, 1.0])

HOOFED = ["roedeer", "reddeer", "sika", "muledeer", "reindeer", "chamois", "impala", "gazelle", "dorcasgazelle", "warthog"]
SMALL = ["wallaby", "hare", "mountainhare", "jackrabbit", "rabbit", "greysquirrel", "redsquirrel", "marmot", "coati"]
SPECIES = HOOFED + SMALL
# The key of each species' regions in its atlas (the deer's and the marmot's painters name their own).
KEY = {s: s for s in SPECIES}
KEY.update(reddeer="red", reindeer="grey", redstag="red")


def _regions():
    """The atlases' regions: key -> (atlas, x0, y0, x1, y1). A body is u from the tail to the muzzle, v
    round (belly, back, belly); a leg u round (the inside on the left), v down to the foot; an ear's root
    is on the left; a tail's tip at the bottom."""
    reg = {}
    for a, names in enumerate((HOOFED, SMALL)):
        for i, s in enumerate(names):
            x0, y0 = 2 + 512 * (i % 2), 2 + 152 * (i // 2)
            reg[KEY[s]] = (a, x0, y0, x0 + 506, y0 + 146)
        legs = [s for s in names if s != "dorcasgazelle"]   # (the dorcas wears the Thomson's legs, ears and tail)
        for i, s in enumerate(legs):
            k = KEY[s]
            if s == "marmot":
                reg["m_leg"] = (a, 2 + 96 * i, 764, 46 + 96 * i, 956)
                reg["m_ear"] = (a, 50 + 96 * i, 764, 94 + 96 * i, 800)
                reg["m_tail"] = (a, 2 + 74 * i, 962, 70 + 74 * i, 1022)
                continue
            reg[k + "_fleg"] = (a, 2 + 96 * i, 764, 46 + 96 * i, 956)
            reg[k + "_hleg"] = (a, 50 + 96 * i, 764, 94 + 96 * i, 956)
            if a == 0:
                reg[k + "_tail"] = (a, 2 + 74 * i, 962, 28 + 74 * i, 1022)
                reg[k + "_ear_out"] = (a, 32 + 74 * i, 962, 72 + 74 * i, 990)
                reg[k + "_ear_in"] = (a, 32 + 74 * i, 994, 72 + 74 * i, 1022)
            else:
                reg[k + "_ear_out"] = (a, 2 + 74 * i, 962, 72 + 74 * i, 990)
                reg[k + "_ear_in"] = (a, 2 + 74 * i, 994, 72 + 74 * i, 1022)
    # the hoofed atlas's odds and ends
    reg["antler"] = (0, 868, 764, 904, 956)     # burr at the top, the worn tip at the bottom
    reg["horn"] = (0, 908, 764, 940, 956)       # ringed black horn, the base at the top
    reg["tusk"] = (0, 944, 764, 972, 956)
    reg["mane"] = (0, 976, 764, 1022, 956)      # the warthog's: the roots at the bottom
    # the small ones' tails, in the tenth body's place: the tip at the bottom
    for i, s in enumerate(["wallaby", "hare", "mountainhare", "jackrabbit", "rabbit", "greysquirrel", "redsquirrel", "coati"]):
        reg[s + "_tail"] = (1, 516 + 63 * i, 610, 575 + 63 * i, 756)
    return reg


REG = _regions()


def per(t):
    return t - math.floor(t)


def harm(mean, amp, peak, amp2=0.0, peak2=0.0):
    """A value through the stride: its mean, its swing and when it is greatest (and a second harmonic)."""
    return lambda t: mean + amp * math.cos(2 * math.pi * (t - peak)) + amp2 * math.cos(4 * math.pi * (t - peak2))


def hop(height, duty, dip, rise=0.0):
    """The trunk's rise in a stot or a hop: it sinks on the legs as they take the landing and is thrown
    up (by `rise`) as they straighten, then a parabola."""
    def f(t):
        t = per(t)
        if t < duty:
            return -dip * math.sin(math.pi * t / duty) + rise * (t / duty) ** 2
        u = (t - duty) / (1 - duty)
        return rise * (1 - u) + 4 * height * u * (1 - u)
    return f


def rot2(v, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


# ----------------------------------------------------------------------------------------------
# plans: an animal at rest
# ----------------------------------------------------------------------------------------------
class Leg:
    """A leg at rest: stations (x, y, radius fore and aft, radius across, z of the centre line), the
    stations that are its joints (the pivot on the trunk, the two joints between its three bones, the
    joint above the foot), and how far each bone turns (degrees; + = its lower end forward) when the leg
    is folded right up and when it is stretched right out."""

    def __init__(self, L, j, tuck, ext, key, slack=0.0, C=8, hoof=False, curl=-40.0, v=None, ka=1.0, kf=25.0, alim=(-30, 50), bend=-1):
        self.L = np.array(L, float)
        self.ka, self.kf, self.alim, self.bend = ka, kf, alim, bend   # (see reach)
        self.planti = False
        self.cloven = True
        self.j, self.tuck, self.ext, self.key, self.slack, self.C, self.hoof, self.curl = j, tuck, ext, key, slack, C, hoof, curl
        if v is None:
            d = np.linalg.norm(np.diff(self.L[:, :2], axis=0), axis=1)
            v = np.concatenate([[0], np.cumsum(d)]) / d.sum()
        self.v = np.asarray(v, float)
        self.fs = np.linspace(-1.0 if any(ext) else 0.0, 1.3, 47)
        self.len = np.array([np.linalg.norm(self.end(f)) for f in self.fs])
        self.len = np.minimum.accumulate(self.len)

    def bones(self, f):
        a = self.tuck if f >= 0 else self.ext
        return [abs(f) * x for x in a]

    def end(self, f):
        """From the pivot to the foot joint, the leg folded by f and not swung."""
        j0, j1, j2, j3 = self.j
        d = self.bones(f)
        L = self.L
        return rot2(L[j1, :2] - L[j0, :2], d[0]) + rot2(L[j2, :2] - L[j1, :2], d[1]) + rot2(L[j3, :2] - L[j2, :2], d[2])

    def place(self, top, side, R, f, foot, zs=1.0):
        """The stations: those down to the pivot are `top` (they ride on the trunk); the bones turned by R and
        folded by f; the foot turned by `foot` (None: as the last bone). Returns the points and the foot's turn."""
        L = self.L
        j0, j1, j2, j3 = self.j
        d = [R + x for x in self.bones(f)]
        foot = d[2] if foot is None else foot
        P = np.zeros((len(L), 3))
        P[:, 2] = side * L[:, 4] * zs
        P[:j0 + 1] = top[:j0 + 1]
        for a, b, dd in ((j0, j1, d[0]), (j1, j2, d[1]), (j2, j3, d[2]), (j3, len(L) - 1, foot)):
            for k in range(a + 1, b + 1):
                P[k, :2] = P[a, :2] + rot2(L[k, :2] - L[a, :2], dd)
        return P, foot

    def reach(self, top, side, target, foot, zs=1.0):
        """The leg placed with its foot joint at `target` (x, y). The upper bone (the thigh; the shoulder
        blade and upper arm) follows the foot's direction and lifts as the leg shortens, within its range;
        the two bones below it then meet the foot, their joint (the hock, the knee) to its own side. A
        little slack at the pivot (the shoulder blade slides on the ribs) if the foot is out of reach."""
        L = self.L
        j0, j1, j2, j3 = self.j
        top = np.array(top, float)
        target = np.asarray(target, float)
        a, b, c = L[j1, :2] - L[j0, :2], L[j2, :2] - L[j1, :2], L[j3, :2] - L[j2, :2]
        lb, lc = np.linalg.norm(b), np.linalg.norm(c)
        rest = L[j3, :2] - L[j0, :2]
        ang = lambda p, q: math.degrees(math.atan2(p[0] * q[1] - p[1] * q[0], p[0] * q[0] + p[1] * q[1]))   # from p round to q
        for _ in range(2):
            hip = top[j0, :2]
            v = target - hip
            dist = np.linalg.norm(v)
            d0 = float(np.clip(self.ka * ang(rest, v) + self.kf * (1 - dist / np.linalg.norm(rest)), self.alim[0], self.alim[1]))
            cand = sorted(np.linspace(self.alim[0] - 25, self.alim[1] + 25, 81), key=lambda x: abs(x - d0))
            dA, far = None, (1e9, 0.0)
            for x in [d0] + cand:
                d = np.linalg.norm(target - hip - rot2(a, x))
                if abs(lb - lc) + 1e-5 <= d <= lb + lc - 1e-5:
                    dA = x
                    break
                if d - (lb + lc) < far[0] and d > lb + lc:
                    far = (d - (lb + lc), x)
            if dA is not None or self.slack <= 0 or _:
                break
            top[j0, :2] += unit(v) * min(far[0] + 1e-4, self.slack)
        if dA is None:
            dA = far[1]
        k = hip + rot2(a, dA)
        w = target - k
        d = float(np.clip(np.linalg.norm(w), abs(lb - lc) + 1e-5, lb + lc - 1e-6))
        beta = math.degrees(math.acos(np.clip((lb * lb + d * d - lc * lc) / (2 * lb * d), -1, 1)))
        dirb = rot2(unit(w), self.bend * beta)
        j2p = k + lb * dirb
        dB, dC = ang(b, dirb), ang(c, k + unit(w) * d - j2p)
        if self.planti and j2p[1] < L[j2, 3] and target[1] < L[j3, 1] + 0.3 * lc:   # the heel would be in the ground
            return self.flat(top, side, ball=target, zs=zs)
        P = np.zeros((len(L), 3))
        P[:, 2] = side * L[:, 4] * zs
        P[:j0 + 1] = top[:j0 + 1]
        foot = dC if foot is None else foot
        for q, r, dd in ((j0, j1, dA), (j1, j2, dB), (j2, j3, dC), (j3, len(L) - 1, foot)):
            for i in range(q + 1, r + 1):
                P[i, :2] = P[q, :2] + rot2(L[i, :2] - L[q, :2], dd)
        return P, foot

    def strut(self, top, side, target, foot, zs=1.0):
        """A foreleg bearing weight: the two bones below the elbow are a straight column (the knee is locked),
        and the leg shortens and swings at the shoulder and elbow alone, the elbow going back. The shoulder
        blade slides on the ribs (the slack) if the foot is out of reach."""
        L = self.L
        j0, j1, j2, j3 = self.j
        top = np.array(top, float)
        target = np.asarray(target, float)
        a, bc = L[j1, :2] - L[j0, :2], L[j3, :2] - L[j1, :2]
        la, lbc = np.linalg.norm(a), np.linalg.norm(bc)
        ang = lambda p, q: math.degrees(math.atan2(p[0] * q[1] - p[1] * q[0], p[0] * q[0] + p[1] * q[1]))
        v = target - top[j0, :2]
        over = np.linalg.norm(v) - (la + lbc) + 1e-4
        if over > 0:
            top[j0, :2] += unit(v) * min(over, self.slack)
            v = target - top[j0, :2]
        hip = top[j0, :2]
        d = float(np.clip(np.linalg.norm(v), abs(la - lbc) + 1e-5, la + lbc - 1e-6))
        beta = math.degrees(math.acos(np.clip((la * la + d * d - lbc * lbc) / (2 * la * d), -1, 1)))
        dira = rot2(unit(v), -beta)
        k = hip + la * dira
        dA, dB = ang(a, dira), ang(bc, hip + unit(v) * d - k)
        P = np.zeros((len(L), 3))
        P[:, 2] = side * L[:, 4] * zs
        P[:j0 + 1] = top[:j0 + 1]
        foot = dB if foot is None else foot
        for q, r, dd in ((j0, j1, dA), (j1, j3, dB), (j3, len(L) - 1, foot)):
            for i in range(q + 1, r + 1):
                P[i, :2] = P[q, :2] + rot2(L[i, :2] - L[q, :2], dd)
        return P, foot

    def flat(self, top, side, ball=None, heel_x=None, zs=1.0):
        """A whole foot on the ground (a hare's, a wallaby's, from the heel to the toes): given where its
        ball is, or where its heel is; the thigh and shank then meet the heel, the knee forward."""
        L = self.L
        j0, j1, j2, j3 = self.j
        top = np.array(top, float)
        hip = top[j0, :2]
        a, b, c = L[j1, :2] - L[j0, :2], L[j2, :2] - L[j1, :2], L[j3, :2] - L[j2, :2]
        la, lb, lc = np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c)
        ang = lambda p, q: math.degrees(math.atan2(p[0] * q[1] - p[1] * q[0], p[0] * q[0] + p[1] * q[1]))
        hy = L[j2, 3]
        run = math.sqrt(max(lc * lc - (L[j3, 1] - hy) ** 2, 1e-9))
        heel = np.array([ball[0] - run, hy]) if ball is not None else np.array([hip[0] + heel_x, hy])
        ballp = heel + np.array([run, L[j3, 1] - hy])
        w = heel - hip
        d = float(np.clip(np.linalg.norm(w), abs(la - lb) + 1e-5, la + lb - 1e-6))
        beta = math.degrees(math.acos(np.clip((la * la + d * d - lb * lb) / (2 * la * d), -1, 1)))
        dira = rot2(unit(w), beta)        # the knee ahead of the line from hip to heel
        knee = hip + la * dira
        heel = hip + unit(w) * d
        dA, dB, dC = ang(a, dira), ang(b, heel - knee), ang(c, ballp - (hip + w))
        P = np.zeros((len(L), 3))
        P[:, 2] = side * L[:, 4] * zs
        P[:j0 + 1] = top[:j0 + 1]
        for q, r, dd in ((j0, j1, dA), (j1, j2, dB), (j2, j3, dC), (j3, len(L) - 1, dC)):
            for i in range(q + 1, r + 1):
                P[i, :2] = P[q, :2] + rot2(L[i, :2] - L[q, :2], dd)
        return P, dC

    def squat(self, top, side, heel_x=0.0):
        """Sitting: the whole foot flat on the ground, the heel under the hip."""
        return self.flat(top, side, heel_x=heel_x)


class Plan:
    pass


def _leg_y(L, ye, k, dy):
    """A leg made longer below the elbow's level by k; above it, it rides up with the trunk."""
    L = np.array(L, float)
    L[:, 1] = np.where(L[:, 1] < ye, L[:, 1] * k, L[:, 1] + dy)
    return L


HOOF_ROOT = np.array([1.0, 1.0, 0.7, 0.25] + [0.0] * 8)   # how far a leg's stations take the trunk's normals


def hoof_plan(name, B=bd, rings=None, shoulder=None, scale=None, neck=1.0, girth=1.0, hs=1.0, necklen=1.0, leglen=1.0, legthick=1.0,
              ear=(1.0, 1.0), tail=None, tail_r=1.0, fleg=None, hleg=None, head=None, joints=None, sculpt=True, extras=None,
              tweak=None):
    """A hoofed animal from the hind (B = build_deer) or the reindeer cow (B = build_reindeer): the neck's
    and the trunk's thickness, the head's size, the neck's and the legs' length on hers; `shoulder`: its
    height at the withers, metres."""
    p = Plan()
    p.name, p.kind, p.key, p.atlas, p.B = name, "hoof", KEY[name], 0, B
    R = B.kind_rings(dict(neck=neck, girth=girth, hs=hs)) if rings is None else np.array(rings, float)
    J = [np.array(j, float) for j in (B.JOINTS if joints is None else joints)]
    poll, ha, hsz = (np.array(B.POLL, float), np.array(B.HA, float), B.HS * hs) if head is None else head
    F, H = np.array(B.FLEG if fleg is None else fleg, float), np.array(B.HLEG if hleg is None else hleg, float)
    ye = 0.70
    dy = ye * (leglen - 1.0)
    R[:, 1] += dy
    R[:, 3] += dy
    poll = poll + (0, dy)
    J = [j + (0, dy) for j in J]
    F, H = _leg_y(F, ye, leglen, dy), _leg_y(H, ye, leglen, dy)
    for L in (F, H):
        L[:, 2:4] *= legthick
        L[:, 4] *= girth
    ext = (necklen - 1.0) * np.linalg.norm(poll - J[0])
    ax = unit(poll - J[0])
    R[:, 0:2] += R[:, 8:9] * ext * ax
    R[:, 2:4] += R[:, 8:9] * ext * ax
    J[1] = J[1] + 0.55 * ext * ax
    J[2] = J[2] + ext * ax
    poll = poll + ext * ax
    if tweak:
        tweak(R)
    p.R = R[:, :8]
    cx = (R[:, 0] + R[:, 2]) / 2
    lumbar = smoothstep(0.12, -0.30, cx) * (np.arange(len(R)) < 12)
    p.W = np.concatenate([R[:, 8:11], lumbar[:, None]], 1)
    back = R[6, 1]
    p.joints = [("n0", J[0], True), ("n1", J[1], True), ("n2", J[2], True), ("lumbar", np.array([-0.10, back - 0.13]), False)]
    p.neck_ax = ax
    p.root = np.array([0.0, back - 0.25])
    p.ring_u = B.RING_U
    p.sculpt = (B.sculpt if sculpt and rings is None and leglen == 1.0 and necklen == 1.0 else None)
    p.ho, p.ha, p.hn, p.hsz = poll, ha, np.array([-ha[1], ha[0]]), hsz
    p.C, p.head0 = 16, 16
    p.legs = {"F": Leg(F, (0, 2, 5, 7), (12, 48, -75), (0, 0, 0), p.key + "_fleg", slack=0.07, hoof=True, curl=-70.0, v=B.FLEG_V,
                       ka=0.75, kf=12.0, alim=(-28, 40), bend=1),
              "H": Leg(H, (0, 2, 5, 7), (35, -45, 50), (-4, 30, -8), p.key + "_hleg", slack=0.03, hoof=True, curl=-40.0, v=B.HLEG_V)}
    p.leg_root = HOOF_ROOT
    T = np.array(B.TAIL if tail is None else tail, float)
    if tail is None or tail is True:
        T[:, 1] += dy
    if tail is False:
        p.tail = None
    else:
        seg = np.diff(T[:, :2], axis=0)
        p.tail = dict(root=T[0, :2], lens=np.linalg.norm(seg, axis=1), rest=np.degrees(np.arctan2(seg[:, 1], -seg[:, 0])),
                      rf=T[:, 2] * 0.62 * tail_r, rl=T[:, 2] * tail_r, key=p.key + "_tail", C=4, cap=False)
    p.ear = dict(root=(0.034, -0.052, 0.080), len=0.185 * ear[0], hw=np.array([0.022, 0.041, 0.035, 0.007]) * ear[1], cup=0.022,
                 tt=np.array([0.0, 0.3, 0.68, 1.0]))
    p.extras = extras
    wither = R[9, 1]
    p.scale = scale if scale else shoulder / wither
    p.unit = 1.0
    p.budget = BUDGET
    return p


def small_plan(name, R, fore, hind, tail, ear, scale=1.0, key=None, extras=None, C=12, legC=6):
    """A small animal: thirteen rings as build_deer.py's marmot's (0 the rear, 2 the haunches, 4 the
    belly, 6 the shoulders, 7 the neck, 8 cheeks, 9 eyes, 12 the nose), its legs, tail and ears."""
    p = Plan()
    p.name, p.kind, p.key, p.atlas, p.B = name, "small", key or KEY[name], 1, None
    p.R = np.array(R, float)
    n = len(p.R)
    i = np.arange(n)
    c = (p.R[:, 0:2] + p.R[:, 2:4]) / 2
    up = lambda k, f=0.35: p.R[k, 0:2] + (p.R[k, 2:4] - p.R[k, 0:2]) * f   # a pivot: under the spine
    p.W = np.stack([smoothstep(4.5, 6.5, i), smoothstep(6.4, 8.0, i), smoothstep(7.5, 9.0, i),
                    smoothstep(4.0, 2.0, i), smoothstep(2.6, 1.0, i)], 1).astype(float)
    p.joints = [("chest", up(5), True), ("neck", up(7), True), ("head", up(8, 0.5), True), ("lumbar", up(3), False), ("pelvis", up(2), False)]
    p.root = c[4]
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    seg[7:] *= 1.8
    seg[0] *= 0.5
    u = np.concatenate([[0], np.cumsum(seg)])
    p.ring_u = u / u[-1]
    p.sculpt = None
    a = unit(c[12] - c[8])
    p.ho, p.ha, p.hn, p.hsz = p.R[8, 0:2].copy(), a, np.array([-a[1], a[0]]), 1.0
    p.C, p.head0 = C, 8
    p.legs = {"F": fore, "H": hind}
    fore.C = hind.C = legC
    hind.planti = True
    p.leg_root = np.array([0.5] + [0.0] * 8)
    p.tail, p.ear, p.extras, p.scale = tail, ear, extras, scale
    p.unit = (fore.L[fore.j[0], 0] - hind.L[hind.j[0], 0]) / 0.86
    p.budget = SMALL_BUDGET
    return p


def head_pt(p, d, n, z):
    q = p.ho + (p.ha * d + p.hn * n) * p.hsz
    return np.array([q[0], q[1], z * p.hsz])


def w_at(p, x):
    """The joints' weights of a point of the trunk at rest x (a leg's root, the tail's)."""
    n = 12 if p.kind == "hoof" else 8
    cx = (p.R[:n, 0] + p.R[:n, 2]) / 2
    fi = float(np.interp(x, cx, np.arange(n)))
    i0 = min(int(fi), n - 2)
    w = p.W[i0] * (1 - (fi - i0)) + p.W[i0 + 1] * (fi - i0)
    if p.kind == "hoof":
        w = w * (np.arange(len(w)) == len(w) - 1)
    return w


# ----------------------------------------------------------------------------------------------
# a pose: the skin about its joints
# ----------------------------------------------------------------------------------------------
class Pose:
    """spec: lift (the trunk up, in the plan's units), shift (forward over the feet), pitch (degrees, + = nose up), j = {joint: (pitch,
    yaw)}, reach (the neck stretched), graze (the neck base turned down until the muzzle is in the grass)."""

    def __init__(self, plan, spec):
        self.p, self.spec = plan, spec
        self.ang = {n: list(spec.get("j", {}).get(n, (0.0, 0.0))) for n, _, _ in plan.joints}
        self.lift = spec.get("lift", 0.0) * plan.unit
        self.shift = spec.get("shift", 0.0) * plan.unit     # the trunk moved forward over its feet
        self.pitch = spec.get("pitch", 0.0)
        self.R = spec["rings"] if spec.get("rings") is not None else plan.R
        if spec.get("graze"):
            j = "n0" if plan.kind == "hoof" else "neck"
            lo, hi = -150.0, 0.0
            hd = ring_points(self.R[plan.head0:], np.linspace(-math.pi, math.pi, 13))
            wts = plan.W[plan.head0:, None, :]
            for _ in range(40):
                mid = (lo + hi) / 2
                self.ang[j][0] = mid
                if self.skin(hd, wts)[..., 1].min() > spec.get("nose", 0.012) * plan.unit:
                    hi = mid
                else:
                    lo = mid

    def skin(self, P, w):
        p = self.p
        P = np.asarray(P, float)
        w = np.broadcast_to(np.asarray(w, float), P.shape[:-1] + (len(p.joints),))
        reach = self.spec.get("reach", 0.0)
        if reach and p.kind == "hoof":
            P = P + w[..., 0:1] * reach * np.array([p.neck_ax[0], p.neck_ax[1], 0.0])
        for front in (True, False):
            for k in reversed(range(len(p.joints))):
                n, piv, fr = p.joints[k]
                if fr == front and (self.ang[n][0] or self.ang[n][1]):
                    P = rot_joint(P, piv, self.ang[n][0], self.ang[n][1], w[..., k])
        if self.pitch:
            P = rot_joint(P, p.root, self.pitch, 0.0, 1.0)
        if self.lift or self.shift:
            P = P + np.array([self.shift, self.lift, 0.0])
        return P

    def head(self, P):
        return self.skin(P, getattr(self.p, "head_w", self.p.W[-1]))

    def at(self, P, x):
        return self.skin(P, w_at(self.p, x))


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def reg_uv(key, u, v):
    _, x0, y0, x1, y1 = REG[key]
    return ((x0 + INSET + np.clip(u, 0, 1) * (x1 - x0 - 2 * INSET)) / S, (y0 + INSET + np.clip(v, 0, 1) * (y1 - y0 - 2 * INSET)) / S)


class Mesh(bp.MeshBuilder):
    def grid(self, P, key, u, v, wrap=True, facing=None, swap=False, blend=None):
        """A grid of points P (rows, cols, 3) as smooth quads; round the columns if wrap. u (cols + wrap,)
        and v (rows,) are its place in the atlas region `key` (swap: the rows run across the region). A row
        drawn to a point is one vertex. The normals face away from the grid's middle, or towards `facing`.
        blend = (weight of each row, points, their normals): the rows' normals lean that much to those of
        the skin they lie on. (build_deer.py's.) Returns the points and their normals."""
        P = np.asarray(P, float)
        R, C = P.shape[:2]
        Cq = C if wrap else C - 1
        idx = np.zeros((R, C), int)
        pole = [bool(np.abs(P[i] - P[i, :1]).max() < 1e-9) for i in range(R)]
        for i in range(R):
            if pole[i]:
                idx[i, :] = self.vert(P[i, 0])
            else:
                idx[i, :] = [self.vert(P[i, j]) for j in range(C)]
        N = np.zeros((R, C, 3))
        ctr = P.reshape(-1, 3).mean(0)
        sgn = 0.0
        for i in range(R - 1):
            for j in range(Cq):
                j1 = (j + 1) % C
                fn = np.cross(P[i + 1, j1] - P[i, j], P[i + 1, j] - P[i, j1])
                for q in ((i, j), (i, j1), (i + 1, j1), (i + 1, j)):
                    N[q] += fn
                c = (P[i, j] + P[i, j1] + P[i + 1, j1] + P[i + 1, j]) / 4
                sgn += float(np.dot(fn, facing)) if facing is not None else float(np.dot(fn, c - ctr))
        for i in range(R):
            if pole[i]:
                N[i] = N[i].sum(0)
        N = unit(N)
        if sgn < 0:
            N = -N
        if blend is not None:
            bw, bP, bN = blend
            for i in range(R):
                if bw[i] > 0:
                    d2 = ((P[i][:, None, :] - bP[None, :, :]) ** 2).sum(-1)
                    near = np.argsort(d2, axis=1)[:, :4]
                    wt = 1.0 / (np.take_along_axis(d2, near, 1) + 1e-4)
                    nb = unit((bN[near] * wt[..., None]).sum(1))
                    N[i] = unit(N[i] * (1 - bw[i]) + nb * bw[i])
        for i in range(R - 1):
            for j in range(Cq):
                j1 = (j + 1) % C
                q = [(i, j, j), (i, j1, j + 1), (i + 1, j1, j + 1), (i + 1, j, j)]
                for tri in ((0, 1, 2), (0, 2, 3)):
                    c3 = [q[k] for k in tri]
                    ids = [int(idx[a, b]) for a, b, _ in c3]
                    p3 = [P[a, b] for a, b, _ in c3]
                    g = np.cross(p3[1] - p3[0], p3[2] - p3[0])
                    if len(set(ids)) < 3:      # (only what is so in every pose: the poses of a species share one topology)
                        continue
                    n3 = [N[a, b] for a, b, _ in c3]
                    if np.linalg.norm(g) < 1e-12:
                        g = n3[0] + n3[1] + n3[2]
                    gs = unit(g) * (1 if np.dot(g, n3[0] + n3[1] + n3[2]) >= 0 else -1)
                    n3 = [n if np.dot(n, gs) > 0.05 else unit(n + gs * (0.1 - np.dot(n, gs))) for n in n3]
                    t3 = [reg_uv(key, v[a], u[cu]) if swap else reg_uv(key, u[cu], v[a]) for a, _, cu in c3]
                    if np.dot(g, gs) < 0:
                        ids, n3, t3 = ids[::-1], n3[::-1], t3[::-1]
                    self.tri(ids, t3, n3)
        return P.reshape(-1, 3), N.reshape(-1, 3)


def tube(path, rf, rl, C, side=1.0, tans=None, notch=(), miter=2.2, thick=()):
    """Rings round a path that bends in the side view: radius rf in that plane (square to the path),
    rl across. The angle runs from the back (-pi) by the inside to the front (0) and round the outside.
    At a bend the ring lies in the mitre and is widened to keep the limb's thickness either side."""
    path = np.asarray(path, float)
    K = len(path)
    tan = np.zeros_like(path)
    tan[1:-1] = unit(unit(path[2:] - path[1:-1]) + unit(path[1:-1] - path[:-2]))
    tan[0], tan[-1] = unit(path[1] - path[0]), unit(path[-1] - path[-2])
    for i, t in (tans or {}).items():
        tan[i] = unit(t)
    phis = -math.pi + 2 * math.pi * np.arange(C) / C
    cq, sq = np.sign(np.cos(phis)) * np.abs(np.cos(phis)) ** 0.88, np.sign(np.sin(phis)) * np.abs(np.sin(phis)) ** 0.88
    P = np.zeros((K, C, 3))
    for i in range(K):
        f = np.cross(Z3, tan[i])
        f = unit(f) if np.linalg.norm(f) > 1e-6 else np.array([1.0, 0, 0])
        l = side * unit(np.cross(tan[i], f))
        k = 1.0
        if 0 < i < K - 1 and not (tans and i in tans):
            k = min(miter, 1.0 / max(0.2, abs(np.dot(tan[i], unit(path[i + 1] - path[i])))))
        if i in thick:      # (a thigh's: so wide that a mitre at a folded stifle stood out as a spike)
            bend = abs(np.dot(tan[i], unit(path[i + 1] - path[i])))
            k = 0.35 + 0.65 * smoothstep(0.55, 0.97, bend)
        P[i] = path[i] + np.outer(cq * rf[i] * k, f) + np.outer(sq * rl[i], l)
        if i in notch:  # the cleft of the hoof
            P[i, C // 2] = path[i] + 0.55 * (P[i, C // 2] - path[i])
    return P


# The ears: the axis (back, up, out) and where the cup opens to (forward, up, out), on the head at rest.
EARS = {
    "alert": ((-0.10, 0.90, 0.42), (1.0, 0.0, 0.35)),
    "easy": ((-0.42, 0.52, 0.80), (0.6, 0.5, 0.3)),
    "back": ((-0.80, 0.50, 0.32), (0.1, 0.4, 1.0)),
    "up": ((-0.12, 0.98, 0.14), (0.5, 0.0, 1.0)),          # a hare's, erect
    "upback": ((-0.45, 0.88, 0.16), (0.3, 0.2, 1.0)),      # held up, a little back: a hare running
    "flat": ((-0.95, 0.28, 0.14), (0.0, 1.0, 0.6)),        # laid along the back
}


def add_ears(m, plan, pose, which):
    e = plan.ear
    if e is None:
        return
    axs, opn = EARS[which] if isinstance(which, str) else which
    for s in (1, -1):
        root = head_pt(plan, e["root"][0], e["root"][1], s * e["root"][2])
        ax = unit(np.array([axs[0], axs[1], s * axs[2]]))
        o = np.array([opn[0], opn[1], s * opn[2]])
        wd = unit(np.cross(ax, o))
        back = -unit(o - np.dot(o, ax) * ax)
        for sheet, ek, cup in ((0, "_ear_out", e["cup"]), (1, "_ear_in", e["cup"] * 0.55)):
            G = np.array([[root + ax * e["len"] * t + wd * k * w + back * (cup * (1 - k * k) * (1 - 0.6 * t) + 0.25 * cup * t * t)
                           for k in (-1, 0, 1)] for t, w in zip(e["tt"], e["hw"])])
            G = pose.head(G)
            f = pose.head(root + back) - pose.head(root)
            m.grid(G, e["keys"][sheet] if "keys" in e else plan.key + ek, [0.0, 0.5, 1.0], e["tt"], wrap=False, swap=True, facing=f if sheet == 0 else -f)


def tail_path(plan, pose, ang):
    """The tail's joints: from its root on the rump, each length at its angle (degrees above straight back)."""
    t = plan.tail
    root = pose.at(np.array([t["root"][0], t["root"][1], 0.0]), t["root"][0])
    pts = [root]
    for ln, a in zip(t["lens"], ang):
        a = math.radians(a)
        pts.append(pts[-1] + ln * np.array([-math.cos(a), math.sin(a), 0.0]))
    return np.array(pts)


def tail_angles(plan, spec, pose):
    t = plan.tail
    n = len(t["lens"])
    ta = spec.get("tail")
    turn = pose.pitch + pose.ang["lumbar"][0] * 1.0   # the tail's root turns with the hindquarters
    if ta is None:
        return np.asarray(t["rest"], float) - turn
    if isinstance(ta, (int, float)):
        return np.asarray(t["rest"], float) + ta - turn
    if callable(ta):
        return np.array([ta(i / max(n - 1, 1)) for i in range(n)])
    return np.asarray(ta, float)


def leg_points(plan, pose, which, side, cmd):
    """One leg's stations for a command:
       ("stand", dx)        the foot on the ground, dx ahead of where it stands at rest
       ("rel", x, y, curl)  the foot joint at (x, y) from the pivot, x from its place at rest; the foot curled
       ("fk", R, f, curl)   swung by R degrees and folded by f
       ("squat", x)         sitting on the whole foot, the heel x ahead of the hip
       ("down", dx)         a forefoot that hangs at rest, set down on the ground
       ("at", x, y, curl)   the foot joint at (x, y) over the ground, wherever the trunk is, x from where it
                            stands at rest; curl None: the foot bearing weight, the hoof flat (and, then, a
                            fifth item True: a foreleg's knee locked, see Leg.strut)
       ("pts", stations)    drawn outright (x, y, |z|)"""
    ld = plan.legs[which]
    L = ld.L
    j0, j3 = ld.j[0], ld.j[3]
    zs = 1.0
    top = pose.at(np.stack([L[:j0 + 1, 0], L[:j0 + 1, 1], side * L[:j0 + 1, 4] * zs], -1), L[j0, 0])
    rest_dx = L[j3, 0] - L[j0, 0]
    if cmd[0] == "stand":
        return ld.reach(top, side, (top[j0, 0] + rest_dx + cmd[1] * plan.unit, L[j3, 1]), 0.0 if ld.hoof else None)
    def curl(P, foot, c):   # the foot curled back from the line of the last bone
        if c:
            foot += c
            for k in range(j3 + 1, len(L)):
                P[k, :2] = P[j3, :2] + rot2(L[k, :2] - L[j3, :2], foot)
        return P, foot
    if cmd[0] == "at":
        tg = (L[j3, 0] + cmd[1], L[j3, 1] + cmd[2])
        if cmd[3] is None:
            return (ld.strut if len(cmd) > 4 and cmd[4] else ld.reach)(top, side, tg, 0.0 if ld.hoof else None)
        return curl(*ld.reach(top, side, tg, None), cmd[3])
    if cmd[0] == "rel":
        return curl(*ld.reach(top, side, (top[j0, 0] + rest_dx + cmd[1], top[j0, 1] + cmd[2]), None), cmd[3])
    if cmd[0] == "fk":
        return curl(*ld.place(top, side, cmd[1], cmd[2], None), cmd[3] if len(cmd) > 3 else 0.0)
    if cmd[0] == "down":     # a forefoot set down on the ground, wherever it hangs at rest
        return ld.reach(top, side, (top[j0, 0] + rest_dx + cmd[1] * plan.unit, 0.012), None)
    if cmd[0] == "squat":
        return ld.squat(top, side, (cmd[1] if len(cmd) > 1 else 0.0) * plan.unit)
    if cmd[0] == "pts":
        P = np.array([(x, y, side * z) for x, y, z in cmd[1]], float)
        return P, 0.0
    raise ValueError(cmd)


def build(plan, spec, diag=None):
    """The mesh of one pose."""
    pose = Pose(plan, spec)
    m = Mesh()
    R = np.array(pose.R, float)
    if spec.get("flare"):     # the rump's hair raised
        R[1:3, 4] *= 1 + spec["flare"]
    C = plan.C
    theta = -math.pi + 2 * math.pi * np.arange(C) / C
    P = ring_points(R, theta)
    if plan.sculpt:
        P = plan.sculpt(P)
    if spec.get("rings") is None:
        P = pose.skin(P, plan.W[:, None, :])
    elif pose.lift or pose.shift:
        P = P + np.array([pose.shift, pose.lift, 0.0])
    if spec.get("floor"):
        P[..., 1] = np.maximum(P[..., 1], 0.0)
    skinP, skinN = m.grid(P, plan.key, np.arange(C + 1) / C, plan.ring_u, swap=True)
    # --- legs
    for name, cmd in spec["legs"].items():
        which, side = name[0], (1 if name[1] == "L" else -1)
        ld = plan.legs[which]
        if cmd is None:
            continue
        pts, foot = leg_points(plan, pose, which, side, cmd)
        if diag is not None:
            diag[name] = pts[ld.j[3], 1] - ld.L[ld.j[3], 1]
            diag.setdefault("bones", []).append(pts[list(ld.j) + [len(pts) - 1]] * plan.scale)
        K = len(pts)
        if spec.get("splay", {}).get(name):     # the foot carried wide (a hind foot passing outside a fore foot)
            pts[:, 2] += side * spec["splay"][name] * plan.unit * np.clip((np.arange(K) - ld.j[0]) / (ld.j[3] - ld.j[0]), 0, 1)
        rf, rl = ld.L[:K, 2], ld.L[:K, 3]
        tans = None
        if ld.hoof:
            d = rot2((0.0, -1.0), foot)
            tans = {K - 1: (d[0], d[1], 0.0), K - 2: (d[0], d[1], 0.0)}
        T = tube(pts, rf, rl, ld.C, side=side, tans=tans, notch=(K - 2, K - 1) if ld.hoof and ld.cloven else (),
                 thick=(1, 2, 3) if ld.hoof and which == "H" else ())
        v = list(ld.v[:K])
        bw = list(plan.leg_root[:K])
        if ld.hoof or rf[-1] > 0:   # the sole
            T = np.concatenate([T, np.repeat(pts[-1][None, None, :], ld.C, 1)])
            v, bw = v + [1.0], bw + [0.0]
        else:
            T[-1] = pts[-1]
        if spec.get("floor"):
            T[..., 1] = np.maximum(T[..., 1], 0.0)
        m.grid(T, ld.key, np.arange(ld.C + 1) / ld.C, v, blend=(bw, skinP, skinN))
    # --- tail
    t = plan.tail
    if t is not None:
        tp = tail_path(plan, pose, tail_angles(plan, spec, pose)) if "tail_pts" not in spec else np.array(spec["tail_pts"], float)
        if "tail_z" in spec:      # a ripple or a curl to one side
            tp[:, 2] += np.asarray(spec["tail_z"], float)[:len(tp)]
        T = tube(tp, t["rf"], t["rl"], t["C"])
        T[-1] = tp[-1]
        v = np.concatenate([[0], np.cumsum(t["lens"])]) / np.sum(t["lens"])
        if t["cap"]:
            T = np.concatenate([np.repeat(tp[0][None, None, :], t["C"], 1), T])
            v = np.concatenate([[0.0], v])
        if spec.get("floor"):
            T[..., 1] = np.maximum(T[..., 1], 0.0)
        m.grid(T, t["key"], np.arange(t["C"] + 1) / t["C"], v)
    if spec.get("ears", "alert") is not None:
        add_ears(m, plan, pose, spec.get("ears", "alert"))
    if plan.extras:
        plan.extras(m, plan, pose, spec)
    lo = min(v[1] for v in m.verts)
    if not spec.get("ground", True):   # a frame of the stride: the ground stays where it is (but nothing goes into it)
        lo = min(lo, 0.0)
    s = plan.scale
    m.verts = [(v[0] * s, (v[1] - lo) * s, v[2] * s) for v in m.verts]
    return m


# ----------------------------------------------------------------------------------------------
# the species: plans
# ----------------------------------------------------------------------------------------------
def horns(path, r, key="horn", root=(0.078, 0.006, 0.052), C=4):
    """A horn each side: points (forward, up, outward) from its root on the head at rest."""
    def f(m, plan, pose, spec):
        for s in (1, -1):
            ped = head_pt(plan, root[0], root[1], s * root[2])
            pts = np.array([ped + np.array([x, y, s * z]) for x, y, z in path])
            T = pose.head(tube(pts, r, r, C))
            T[-1] = pose.head(pts[-1])
            m.grid(T, key, np.arange(C + 1) / C, np.linspace(0.0, 1.0, len(pts)))
    return f


def antlers(m, plan, pose, spec, pair=None):
    """The reindeer cow's (build_reindeer.py's plan: each side its own beam and tines), or the pair given."""
    for s, antler in zip((1, -1), pair or br.KINDS["cow"]["antler"]):
        ped = head_pt(plan, 0.078, 0.006, s * 0.052)
        at = lambda q: ped + np.array([q[0], q[1], s * q[2]])
        beam = np.array([at(q) for q in antler["beam"]])
        r = antler["r"]
        T = pose.head(tube(beam, r, r, 4))
        T[-1] = pose.head(beam[-1])
        m.grid(T, "antler", np.arange(5) / 4, np.linspace(0.0, 1.0, len(beam)))
        for a, b, c, tr in antler["tines"]:
            tp = np.array([at(a), at(b), at(c)])
            T = pose.head(tube(tp, [tr, tr * 0.72, 0.0], [tr, tr * 0.72, 0.0], 3))
            T[-1] = pose.head(tp[-1])
            m.grid(T, "antler", np.arange(4) / 3, [0.3, 0.7, 1.0])


def stag_antlers(m, plan, pose, spec):
    """The red stag's twelve points (build_deer.py's deer_2)."""
    antlers(m, plan, pose, spec, (bd.RED_ANTLER, bd.RED_ANTLER))


def warthog_extras(m, plan, pose, spec):
    # the tusks: out of the upper lip, curving out and up
    horns([(0, 0, 0), (0.030, -0.005, 0.034), (0.052, 0.030, 0.056), (0.050, 0.085, 0.056)], [0.014, 0.012, 0.008, 0.0],
          key="tusk", root=(0.405, -0.150, 0.088))(m, plan, pose, spec)
    # the mane: a crest of long hair from the poll to the loins, longest over the withers
    R, W = plan.R, plan.W
    rows = list(range(4, 17))
    hgt = {4: 0.0, 5: 0.03, 6: 0.045, 7: 0.06, 8: 0.085, 9: 0.11, 10: 0.115, 11: 0.11, 12: 0.10, 13: 0.09, 14: 0.08, 15: 0.065, 16: 0.0}
    base, tip = [], []
    for k, i in enumerate(rows):
        b = pose.skin(np.array([R[i, 0], R[i, 1] - 0.006, 0.0]), W[i])
        c = pose.skin(np.array([(R[i, 0] + R[i, 2]) / 2, (R[i, 1] + R[i, 3]) / 2, 0.0]), W[i])
        d = unit(unit(b - c) + np.array([-0.35, 0.0, 0.0]))    # it lies back a little
        base.append(b)
        tip.append(b + d * hgt[i] * (1.0 if k % 2 else 0.8))
    for s in (1, -1):
        G = np.array([[b + np.array([0, 0, s * 0.010]), t + np.array([0, 0, s * 0.002])] for b, t in zip(base, tip)])
        m.grid(G, "mane", [1.0, 0.0], np.linspace(0, 1, len(rows)), wrap=False, swap=True, facing=(0, 0, s))


def _warthog_rings():
    T = [
        (-0.560, 0.500, -0.560, 0.500, 0.0, 0.5, 2.0, 2.0, 0, 0, 0),
        (-0.552, 0.585, -0.545, 0.400, 0.070, 0.40, 2.1, 1.9, 0, 0, 0),
        (-0.515, 0.632, -0.500, 0.330, 0.115, 0.40, 2.0, 1.8, 0, 0, 0),
        (-0.430, 0.655, -0.420, 0.300, 0.140, 0.40, 1.9, 1.9, 0, 0, 0),
        (-0.330, 0.662, -0.330, 0.285, 0.152, 0.42, 1.9, 2.0, 0, 0, 0),
        (-0.220, 0.664, -0.220, 0.275, 0.162, 0.50, 1.9, 2.1, 0, 0, 0),
        (-0.110, 0.668, -0.110, 0.268, 0.168, 0.52, 1.9, 2.1, 0, 0, 0),
        (0.000, 0.678, 0.000, 0.268, 0.168, 0.52, 1.9, 2.1, 0, 0, 0),
        (0.100, 0.694, 0.100, 0.272, 0.160, 0.50, 1.8, 2.0, 0, 0, 0),
        (0.190, 0.710, 0.195, 0.284, 0.150, 0.48, 1.8, 1.9, 0, 0, 0),      # 9  withers: the highest point
        (0.260, 0.716, 0.280, 0.300, 0.138, 0.46, 1.8, 1.8, 0.12, 0, 0),
        (0.320, 0.714, 0.350, 0.332, 0.126, 0.45, 1.9, 1.7, 0.42, 0.1, 0),
        (0.365, 0.710, 0.398, 0.372, 0.118, 0.44, 1.9, 1.7, 0.75, 0.3, 0),  # 12 the neck: short and thick
        (0.405, 0.706, 0.436, 0.408, 0.112, 0.44, 2.0, 1.8, 0.95, 0.6, 0),
        (0.438, 0.702, 0.466, 0.432, 0.108, 0.44, 2.0, 1.9, 1, 0.9, 0),
        (0.466, 0.698, 0.488, 0.448, 0.106, 0.42, 2.1, 1.9, 1, 1, 0.3),
    ]
    # the head, as the deer's rings (d along the face, n square to it) in the deer's measure, where a
    # head is 0.52 long: a broad flat forehead, the eyes high, a long snout widening to the tusks' roots
    # and the disc
    H = [
        (0.000, 0.000, 0.060, -0.300, 0.130, 0.35, 2.2, 1.9, 0.8),
        (0.070, 0.022, 0.120, -0.305, 0.156, 0.32, 2.4, 1.8, 1),
        (0.150, 0.018, 0.190, -0.285, 0.164, 0.38, 2.4, 1.8, 1),     # 18 the eyes; the warts below them
        (0.240, -0.002, 0.270, -0.245, 0.134, 0.42, 2.3, 1.9, 1),
        (0.330, -0.020, 0.340, -0.210, 0.108, 0.46, 2.3, 2.0, 1),
        (0.410, -0.034, 0.410, -0.186, 0.104, 0.52, 2.4, 2.3, 1),    # 21 the tusks' roots
        (0.470, -0.042, 0.465, -0.172, 0.104, 0.50, 2.6, 2.6, 1),
        (0.505, -0.052, 0.500, -0.158, 0.094, 0.50, 2.8, 2.8, 1),    # 23 the disc
        (0.518, -0.104, 0.518, -0.104, 0.0, 0.5, 2.0, 2.0, 1),
    ]
    poll, face, hs = np.array([0.478, 0.692]), math.radians(-30), 0.80
    ha = np.array([math.cos(face), math.sin(face)])
    hn = np.array([-ha[1], ha[0]])
    for (dt, t, db, b, w, h, eu, el, w3) in H:
        A, Bq = poll + (ha * dt + hn * t) * hs, poll + (ha * db + hn * b) * hs
        T.append((A[0], A[1], Bq[0], Bq[1], w * hs, h, eu, el, 1, 1, w3))
    return np.array(T, float), (poll, ha, hs)


def _short_leg(L, x_at, kx, ky, kr, kz):
    L = np.array(L, float)
    L[:, 0] = x_at + (L[:, 0] - L[0, 0]) * kx
    L[:, 1] *= ky
    L[:, 2:4] *= kr
    L[:, 4] *= kz
    return L


def _lago(belly=0.0, haunch=1.0):
    """A hare standing on all fours: the hindquarters high and heavy, the back arched, the head carried up."""
    R = np.array([
        (-0.270, 0.150, -0.270, 0.150, 0.0, 0.5, 2.0, 2.0),
        (-0.262, 0.215, -0.250, 0.085, 0.050, 0.50, 2.0, 2.1),
        (-0.225, 0.262, -0.205, 0.062, 0.078, 0.55, 2.0, 2.2),    # 2  haunches
        (-0.150, 0.278, -0.135, 0.066, 0.088, 0.55, 2.0, 2.3),
        (-0.060, 0.268, -0.055, 0.080, 0.082, 0.55, 2.0, 2.3),    # 4  belly
        (0.020, 0.245, 0.022, 0.090, 0.072, 0.52, 2.0, 2.2),
        (0.090, 0.225, 0.095, 0.098, 0.062, 0.50, 2.0, 2.1),      # 6  shoulders
        (0.140, 0.235, 0.150, 0.120, 0.048, 0.50, 2.0, 2.0),      # 7  neck
        (0.170, 0.268, 0.196, 0.142, 0.046, 0.48, 2.1, 2.0),      # 8  cheeks
        (0.205, 0.275, 0.228, 0.158, 0.043, 0.45, 2.2, 2.0),      # 9  eyes
        (0.245, 0.262, 0.258, 0.170, 0.034, 0.48, 2.2, 2.1),      # 10 muzzle
        (0.275, 0.240, 0.280, 0.182, 0.024, 0.50, 2.3, 2.3),
        (0.295, 0.205, 0.295, 0.205, 0.0, 0.5, 2.0, 2.0),
    ])
    R[1:7, 3] -= belly
    R[1:5, 4] *= haunch
    return R


LAGO_HIND = [(-0.170, 0.180, 0.062, 0.030, 0.050), (-0.085, 0.110, 0.050, 0.034, 0.064), (-0.200, 0.060, 0.022, 0.018, 0.060),
             (-0.105, 0.014, 0.014, 0.017, 0.058), (-0.060, 0.008, 0.0, 0.0, 0.058)]
LAGO_FORE = [(0.085, 0.150, 0.036, 0.022, 0.040), (0.070, 0.095, 0.022, 0.018, 0.046), (0.095, 0.022, 0.012, 0.012, 0.044),
             (0.125, 0.008, 0.0, 0.0, 0.044)]
SQ_RINGS = np.array([
    (-0.125, 0.055, -0.125, 0.055, 0.0, 0.5, 2.0, 2.0),
    (-0.120, 0.085, -0.114, 0.028, 0.024, 0.50, 2.0, 2.1),
    (-0.100, 0.108, -0.092, 0.016, 0.038, 0.55, 2.0, 2.2),
    (-0.060, 0.115, -0.056, 0.014, 0.042, 0.55, 2.0, 2.3),
    (-0.015, 0.108, -0.014, 0.016, 0.040, 0.55, 2.0, 2.3),
    (0.025, 0.098, 0.026, 0.020, 0.036, 0.52, 2.0, 2.2),
    (0.058, 0.090, 0.060, 0.024, 0.031, 0.50, 2.0, 2.1),
    (0.080, 0.092, 0.084, 0.034, 0.026, 0.50, 2.0, 2.0),
    (0.096, 0.104, 0.104, 0.040, 0.027, 0.48, 2.1, 2.0),
    (0.112, 0.106, 0.120, 0.046, 0.026, 0.45, 2.2, 2.0),
    (0.128, 0.098, 0.132, 0.052, 0.020, 0.48, 2.2, 2.1),
    (0.139, 0.086, 0.140, 0.058, 0.013, 0.50, 2.3, 2.3),
    (0.146, 0.070, 0.146, 0.070, 0.0, 0.5, 2.0, 2.0),
])
SQ_HIND = [(-0.085, 0.070, 0.030, 0.016, 0.026), (-0.045, 0.040, 0.023, 0.016, 0.034), (-0.095, 0.022, 0.008, 0.008, 0.034),
           (-0.050, 0.006, 0.007, 0.009, 0.034), (-0.030, 0.004, 0.0, 0.0, 0.034)]
SQ_FORE = [(0.052, 0.058, 0.018, 0.012, 0.022), (0.045, 0.034, 0.011, 0.010, 0.026), (0.058, 0.010, 0.006, 0.007, 0.026),
           (0.074, 0.004, 0.0, 0.0, 0.026)]
COATI_RINGS = np.array([
    (-0.275, 0.210, -0.275, 0.210, 0.0, 0.5, 2.0, 2.0),
    (-0.268, 0.265, -0.258, 0.150, 0.050, 0.50, 2.0, 2.1),
    (-0.235, 0.300, -0.220, 0.125, 0.074, 0.55, 2.0, 2.2),
    (-0.160, 0.310, -0.150, 0.118, 0.082, 0.55, 2.0, 2.3),
    (-0.070, 0.300, -0.066, 0.120, 0.080, 0.55, 2.0, 2.3),
    (0.015, 0.288, 0.016, 0.125, 0.074, 0.52, 2.0, 2.2),
    (0.085, 0.280, 0.090, 0.135, 0.064, 0.50, 2.0, 2.1),
    (0.135, 0.275, 0.146, 0.160, 0.050, 0.50, 2.0, 2.0),
    (0.165, 0.285, 0.186, 0.170, 0.048, 0.48, 2.1, 2.0),
    (0.200, 0.275, 0.220, 0.180, 0.042, 0.45, 2.2, 2.0),
    (0.245, 0.250, 0.255, 0.192, 0.028, 0.48, 2.2, 2.1),      # the long snout
    (0.295, 0.228, 0.298, 0.200, 0.019, 0.50, 2.3, 2.3),
    (0.325, 0.214, 0.325, 0.214, 0.0, 0.5, 2.0, 2.0),
])
COATI_HIND = [(-0.190, 0.210, 0.062, 0.030, 0.050), (-0.130, 0.130, 0.046, 0.032, 0.060), (-0.215, 0.060, 0.018, 0.016, 0.058),
              (-0.150, 0.014, 0.016, 0.018, 0.058), (-0.110, 0.008, 0.0, 0.0, 0.058)]
COATI_FORE = [(0.085, 0.200, 0.045, 0.026, 0.042), (0.060, 0.130, 0.026, 0.022, 0.050), (0.080, 0.030, 0.016, 0.016, 0.050),
              (0.125, 0.008, 0.0, 0.0, 0.050)]
WAL_RINGS = np.array([    # as it hops: the trunk leaning forward over the great haunches, the head up on its neck
    (-0.250, 0.215, -0.250, 0.215, 0.0, 0.5, 2.0, 2.0),
    (-0.225, 0.290, -0.190, 0.150, 0.062, 0.50, 2.0, 2.1),
    (-0.160, 0.350, -0.110, 0.130, 0.100, 0.58, 2.0, 2.2),    # the haunches: most of the animal
    (-0.080, 0.395, -0.020, 0.150, 0.106, 0.58, 2.0, 2.3),
    (0.000, 0.425, 0.055, 0.200, 0.092, 0.55, 2.0, 2.3),
    (0.070, 0.450, 0.120, 0.250, 0.076, 0.52, 2.0, 2.2),
    (0.130, 0.475, 0.172, 0.300, 0.060, 0.50, 2.0, 2.1),      # the shoulders: narrow
    (0.170, 0.512, 0.212, 0.362, 0.043, 0.50, 2.0, 2.0),      # the neck
    (0.190, 0.562, 0.240, 0.424, 0.041, 0.48, 2.1, 2.0),
    (0.222, 0.586, 0.268, 0.458, 0.040, 0.45, 2.2, 2.0),
    (0.265, 0.580, 0.296, 0.480, 0.030, 0.48, 2.2, 2.1),
    (0.300, 0.560, 0.318, 0.494, 0.020, 0.50, 2.3, 2.3),
    (0.335, 0.524, 0.335, 0.524, 0.0, 0.5, 2.0, 2.0),
])
WAL_HIND = [(-0.100, 0.270, 0.095, 0.040, 0.058), (0.020, 0.170, 0.062, 0.042, 0.080), (-0.130, 0.060, 0.028, 0.022, 0.078),
            (0.030, 0.016, 0.020, 0.022, 0.076), (0.090, 0.010, 0.0, 0.0, 0.076)]
WAL_FORE = [(0.150, 0.360, 0.034, 0.022, 0.040), (0.150, 0.280, 0.021, 0.017, 0.047), (0.200, 0.220, 0.013, 0.013, 0.045),
            (0.228, 0.190, 0.0, 0.0, 0.045)]
M_HIND = [(-0.150, 0.075, 0.042, 0.036, 0.094), (-0.128, 0.035, 0.028, 0.024, 0.104), (-0.085, 0.016, 0.019, 0.016, 0.108),
          (-0.040, 0.011, 0.0, 0.0, 0.108)]
M_FORE = [(0.118, 0.085, 0.034, 0.029, 0.066), (0.136, 0.045, 0.025, 0.021, 0.072), (0.158, 0.016, 0.019, 0.016, 0.074),
          (0.188, 0.010, 0.0, 0.0, 0.074)]


def _tail(root, lens, rest, rf, rl, key, C=6):
    return dict(root=np.array(root, float), lens=np.array(lens, float), rest=np.array(rest, float), rf=np.array(rf, float),
                rl=np.array(rl, float), key=key, C=C, cap=True)


def _small_legs(k, fore, hind, kf=1.0, kh=1.0):
    f, h = np.array(fore, float), np.array(hind, float)
    f[1:, 1] *= kf
    h[1:, 1] *= kh
    return (Leg(f, (0, 1, 2, 3), (-25, 65, -40), (25, -9, -45), k + "_fleg", slack=0.012, ka=0.7, kf=-20.0, alim=(-40, 55)),
            Leg(h, (0, 1, 2, 3), (25, -34, 26), (-60, 46, -74), k + "_hleg", slack=0.01, ka=0.6, kf=40.0, alim=(-60, 40)))


def _plans():
    P = {}
    P["reddeer"] = hoof_plan("reddeer", scale=1.0)
    st = bd.KINDS["red_stag"]      # (the hind's coat: the mane is in build_deer.py's atlas only)
    P["redstag"] = hoof_plan("redstag", scale=st["scale"], neck=st["neck"], girth=st["girth"], legthick=st["leg"], extras=stag_antlers)
    P["sika"] = hoof_plan("sika", scale=0.70, hs=1.05, neck=1.08, girth=1.06, legthick=1.12)
    P["roedeer"] = hoof_plan("roedeer", shoulder=0.70, hs=1.10, neck=0.92, girth=0.98, necklen=0.94, leglen=1.05, legthick=0.9,
                             ear=(1.12, 1.15), tail=False)
    P["muledeer"] = hoof_plan("muledeer", shoulder=0.95, hs=1.02, girth=1.03, ear=(1.75, 1.7), tail_r=1.0,
                              tail=[(-0.585, 1.165, 0.024), (-0.642, 1.100, 0.022), (-0.676, 1.000, 0.020), (-0.692, 0.900, 0.025),
                                    (-0.696, 0.835, 0.0)])
    P["reindeer"] = hoof_plan("reindeer", B=br, scale=0.96, neck=1.12, ear=(0.73, 1.0), extras=antlers)
    P["reindeer"].ear["root"] = (0.034, -0.052, 0.084)
    P["chamois"] = hoof_plan("chamois", shoulder=0.76, neck=1.16, girth=1.12, necklen=0.86, leglen=0.93, legthick=1.1, ear=(0.8, 0.85),
                             tail_r=0.8,
                             extras=horns([(0, 0, 0), (0.012, 0.10, 0.006), (0.004, 0.20, 0.014), (-0.028, 0.268, 0.022), (-0.074, 0.276, 0.028),
                                           (-0.102, 0.238, 0.032)], [0.017, 0.015, 0.013, 0.011, 0.008, 0.0]))
    P["impala"] = hoof_plan("impala", shoulder=0.86, hs=0.96, neck=0.85, girth=0.92, necklen=1.12, leglen=1.06, legthick=0.85)
    gz = dict(shoulder=0.64, hs=1.12, neck=0.86, girth=0.92, leglen=1.08, legthick=0.82, ear=(1.0, 0.9), tail_r=0.8,
              extras=horns([(0, 0, 0), (-0.02, 0.085, 0.004), (-0.05, 0.165, 0.010), (-0.058, 0.225, 0.014)], [0.011, 0.009, 0.007, 0.0]))
    P["gazelle"] = hoof_plan("gazelle", **gz)
    P["dorcasgazelle"] = d = hoof_plan("dorcasgazelle", **gz)
    d.legs["F"].key, d.legs["H"].key, d.tail["key"] = "gazelle_fleg", "gazelle_hleg", "gazelle_tail"
    d.ear["keys"] = ("gazelle_ear_out", "gazelle_ear_in")
    wr, wh = _warthog_rings()
    P["warthog"] = hoof_plan("warthog", rings=wr, head=wh, scale=1.0, joints=[(0.27, 0.50), (0.38, 0.56), (0.465, 0.62)],
                             fleg=_short_leg(bd.FLEG, 0.215, 0.6, 0.565, 0.74, 0.95), hleg=_short_leg(bd.HLEG, -0.365, 0.6, 0.565, 0.74, 0.95),
                             ear=(0.5, 0.62), extras=warthog_extras,
                             tail=[(-0.552, 0.605, 0.016), (-0.590, 0.500, 0.012), (-0.604, 0.380, 0.011), (-0.608, 0.270, 0.022),
                                   (-0.608, 0.215, 0.0)])
    # --- the small ones
    lag_ear = lambda ln, w=1.0: dict(root=(0.004, -0.006, 0.017), len=ln, hw=np.array([0.008, 0.019, 0.017, 0.006]) * w, cup=0.010,
                                     tt=np.array([0.0, 0.3, 0.7, 1.0]))
    lag_tail = lambda k, rest: _tail((-0.262, 0.172), [0.032, 0.034, 0.030], rest, [0.016, 0.021, 0.017, 0.0], [0.020, 0.027, 0.021, 0.0], k + "_tail")
    for k, sc, ear, rest, belly, kf, kh, hn in (("hare", 1.0, lag_ear(0.108), [-25, -40, -50], 0.0, 1.0, 1.0, 1.0),
                                                ("mountainhare", 0.93, lag_ear(0.088), [-25, -40, -50], 0.004, 1.0, 1.0, 1.04),
                                                ("jackrabbit", 0.98, lag_ear(0.150, 1.3), [-25, -40, -50], -0.006, 1.0, 1.0, 0.94),
                                                ("rabbit", 0.70, lag_ear(0.096, 1.1), [35, 65, 85], 0.016, 0.84, 0.84, 1.08)):
        f, h = _small_legs(k, LAGO_FORE, LAGO_HIND, kf, kh)
        R = _lago(belly, hn)
        if kf != 1.0:   # the rabbit: shorter in the leg, so nearer the ground
            R[:, 1] -= 0.018
            R[:, 3] -= 0.018
            f.L[0, 1] -= 0.018
            h.L[0, 1] -= 0.018
            f, h = _small_legs(k, f.L, h.L)
        P[k] = small_plan(k, R, f, h, lag_tail(k, rest), ear, scale=sc)
    for k, sc, earl in (("greysquirrel", 1.0, 0.020), ("redsquirrel", 0.84, 0.036)):
        f, h = _small_legs(k, SQ_FORE, SQ_HIND)
        P[k] = small_plan(k, SQ_RINGS, f, h,
                          _tail((-0.118, 0.072), [0.030] * 8, [20] * 8, [0.010, 0.020, 0.027, 0.030, 0.031, 0.030, 0.027, 0.020, 0.0],
                                [0.012, 0.028, 0.040, 0.046, 0.048, 0.046, 0.040, 0.028, 0.0], k + "_tail"),
                          dict(root=(0.006, -0.006, 0.015), len=earl, hw=np.array([0.007, 0.010, 0.008, 0.002]), cup=0.004,
                               tt=np.array([0.0, 0.3, 0.7, 1.0])), scale=sc, C=10)
    f, h = _small_legs("coati", COATI_FORE, COATI_HIND)
    P["coati"] = small_plan("coati", COATI_RINGS, f, h,
                            _tail((-0.268, 0.238), [0.085] * 6, [60] * 6, [0.030, 0.028, 0.026, 0.023, 0.020, 0.017, 0.0],
                                  [0.030, 0.028, 0.026, 0.023, 0.020, 0.017, 0.0], "coati_tail"),
                            dict(root=(0.006, -0.008, 0.030), len=0.034, hw=np.array([0.014, 0.018, 0.014, 0.004]), cup=0.006,
                                 tt=np.array([0.0, 0.3, 0.7, 1.0])))
    f, h = _small_legs("wallaby", WAL_FORE, WAL_HIND)
    P["wallaby"] = small_plan("wallaby", WAL_RINGS, f, h,
                              _tail((-0.225, 0.232), [0.066] * 7, [-12] * 7, [0.060, 0.052, 0.044, 0.037, 0.030, 0.024, 0.019, 0.0],
                                    [0.056, 0.048, 0.041, 0.034, 0.028, 0.022, 0.017, 0.0], "wallaby_tail", C=8),
                              dict(root=(0.004, -0.006, 0.020), len=0.074, hw=np.array([0.010, 0.022, 0.020, 0.007]), cup=0.010,
                                   tt=np.array([0.0, 0.3, 0.7, 1.0])), C=12, legC=8)
    mf = Leg(M_FORE, (0, 1, 2, 3), (-25, 50, -30), (20, -10, -30), "m_leg", slack=0.01)
    mh = Leg(M_HIND, (0, 1, 2, 3), (30, -20, 20), (-40, 20, -40), "m_leg", slack=0.01)
    P["marmot"] = small_plan("marmot", bd.M_FOURS, mf, mh,
                             _tail((-0.238, 0.110), [0.062, 0.064, 0.047], [-24, -19, -15], [0.021, 0.027, 0.0255, 0.0], bd.M_TAIL_R, "m_tail"),
                             dict(root=(0.004, -0.014, 0.046), len=0.020, hw=np.array([0.015, 0.016, 0.012, 0.004]), cup=0.004,
                                  tt=np.array([0.0, 0.3, 0.7, 1.0]), keys=("m_ear", "m_ear")), key="marmot")
    return P


PLANS = _plans()


# ----------------------------------------------------------------------------------------------
# gaits: the stride of each run
# ----------------------------------------------------------------------------------------------
# legs: when in the stride the foot lands, the share of the stride it stays down, how far ahead of
# where it stands at rest it lands and how far behind it leaves (-), how high it is lifted in its swing
# (all in the plan's units: a red hind's metres), the swing's skew (< 1: lifted early, a flick up
# behind) and, if given, how late it comes forward (> 1: it trails out behind first, as in a leap). lift, pitch, flex: the trunk's rise, its pitch (+ = nose up) and the loins' flexion (+ = the
# hindquarters under the body) through the stride. neck: the neck joints' pitches; level: how far the
# head is kept level against the trunk's pitch.
def G(base, **over):
    g = dict(base)
    g.update(over)
    return g


GALLOP = dict(legs=dict(HL=(0.00, 0.24, 0.50, -0.38, 0.40, 0.6), HR=(0.10, 0.24, 0.56, -0.32, 0.40, 0.6),
                        FL=(0.42, 0.22, 0.34, -0.36, 0.21, 1.0), FR=(0.54, 0.22, 0.40, -0.30, 0.21, 1.0)),
              lift=harm(-0.06, 0.05, 0.85), pitch=harm(-1, 5, 0.12), flex=harm(4, 14, 0.92), neck=(4, 2, -4), level=0.6, ears="back")
BOUND = dict(legs=dict(HL=(0.00, 0.22, 0.52, -0.42, 0.36, 1.5, 1.5), HR=(0.03, 0.22, 0.55, -0.40, 0.36, 1.5, 1.5),
                       FL=(0.50, 0.18, 0.28, -0.30, 0.21, 1.0), FR=(0.56, 0.18, 0.34, -0.26, 0.21, 1.0)),
             lift=harm(-0.04, 0.10, 0.34), pitch=harm(1, 12, 0.08), flex=harm(3, 18, 0.93), neck=(10, 4, -8), level=0.75, ears="back")
STOT = dict(legs=dict(HL=(0.00, 0.30, 0.10, -0.12, 0.04, 1.0), HR=(0.00, 0.30, 0.08, -0.14, 0.04, 1.0),
                      FL=(0.02, 0.30, 0.08, -0.10, 0.05, 1.0), FR=(0.02, 0.30, 0.10, -0.08, 0.05, 1.0)),
            lift=hop(0.40, 0.30, 0.07, 0.03), pitch=harm(0, 2.5, 0.30), flex=harm(1, 3, 0.65), neck=(20, 6, -14), level=0.8, ears="alert")
TROT = dict(legs=dict(FL=(0.00, 0.38, 0.26, -0.26, 0.20, 1.0), HR=(0.00, 0.38, 0.27, -0.27, 0.13, 0.8),
                      FR=(0.50, 0.38, 0.26, -0.26, 0.20, 1.0), HL=(0.50, 0.38, 0.27, -0.27, 0.13, 0.8)),
            lift=harm(-0.05, 0.0, 0.0, 0.015, 0.44), pitch=harm(0, 0, 0), flex=harm(0, 0, 0), neck=(0, 0, 0), level=0.5, ears="easy")
HALFBOUND = dict(legs=dict(HL=(0.00, 0.25, 0.75, -1.10, 0.22, 1.4, 1.4), HR=(0.03, 0.25, 0.80, -1.05, 0.22, 1.4, 1.4),
                           FL=(0.50, 0.14, 0.35, -0.40, 0.25, 1.0), FR=(0.58, 0.14, 0.45, -0.30, 0.25, 1.0)),
                 lift=harm(0.12, 0.10, 0.36), pitch=harm(2, 10, 0.10), flex=harm(8, 36, 0.94), neck=(0, 0, 0), arch=0.35, level=0.8,
                 ears="upback")


def trunk_spec(g, t):
    pitch, flex = g["pitch"](t), g["flex"](t)
    n = g["neck"]
    spec = dict(lift=g["lift"](t), pitch=pitch)
    if "lumbar" in g:          # (a wallaby: the hindquarters held under the raised trunk)
        flex += g["lumbar"]
    if g.get("small"):
        chest = n[0] - g.get("arch", 0.3) * flex
        head = n[2] - g.get("level", 0.8) * (pitch + chest + n[1])
        spec["j"] = {"lumbar": (0.6 * flex, 0), "pelvis": (0.4 * flex, 0), "chest": (chest, 0), "neck": (n[1], 0), "head": (head, 0)}
    else:
        nod = g.get("nod", (0.0, 0.0))
        spec["j"] = {"lumbar": (flex, 0), "n0": (n[0] - g.get("level", 0.6) * pitch + nod[0] * math.cos(2 * math.pi * (t - nod[1])), 0),
                     "n1": (n[1], 0), "n2": (n[2], 0)}
    return spec


def gait_leg(plan, g, name, t):
    c = g["legs"][name]
    if isinstance(c[0], str):
        return c
    td, duty, xtd, xlo, clear, k = c[:6]
    late = c[6] if len(c) > 6 else 0.8       # (> 1: the leg trails before it comes forward)
    ld = plan.legs[name[0]]
    j0, j3 = ld.j[0], ld.j[3]
    U = plan.unit
    u = per(t - td)
    if u < duty:
        return ("stand", xtd + (xlo - xtd) * u / duty)
    s = (u - duty) / (1 - duty)
    side = 1 if name[1] == "L" else -1
    root = np.array([ld.L[j0, 0], ld.L[j0, 1], 0.0])
    hy = lambda tt: Pose(plan, trunk_spec(g, tt)).at(root, root[0])[1]
    y0, y1 = ld.L[j3, 1] - hy(td + duty), ld.L[j3, 1] - hy(td)
    e = s ** late
    e = e * e * (3 - 2 * e)
    x = (xlo + (xtd - xlo) * e) * U
    y = y0 + (y1 - y0) * s + clear * U * math.sin(math.pi * s ** k)
    return ("rel", x, y, ld.curl * math.sin(math.pi * s) ** 0.8)


def run_spec(sp, t):
    g = sp["gait"]
    plan = PLANS[sp["plan"]]
    spec = trunk_spec(g, t)
    spec.update(ground=False, ears=g.get("ears", "back"), legs={n: gait_leg(plan, g, n, t) for n in ("FL", "FR", "HL", "HR")})
    for k in ("tail", "tail_z", "flare"):
        if k in g:
            spec[k] = g[k](t) if callable(g[k]) and k != "tail" else g[k]
    if "tail" in g and callable(g["tail"]):
        spec["tail"] = g["tail"](t)
    return spec


# The gallop again, the fore feet's stances shortened until all four feet pass under the body at one speed
# (so none slides): 3.67 of the plan's units a stride.
GALLOP_EVEN = G(GALLOP, legs=dict(HL=(0.00, 0.24, 0.50, -0.38, 0.40, 0.6), HR=(0.10, 0.24, 0.56, -0.32, 0.40, 0.6),
                                  FL=(0.42, 0.19, 0.34, -0.36, 0.21, 1.0), FR=(0.54, 0.19, 0.40, -0.30, 0.21, 1.0)))


def stride_of(g):
    """How far the ground goes by in a stride, in the plan's units: each foot's (the gallops' differ a little)."""
    return [(c[2] - c[3]) / c[1] for c in g["legs"].values() if not isinstance(c[0], str)]


# The walk. Four beats in lateral sequence: left hind, left fore, right hind, right fore (Hildebrand,
# "Symmetrical gaits of horses", Science 150, 1965; "The quadrupedal gaits of vertebrates", BioScience 39,
# 1989). `lag` is how long after a hind foot the fore foot of its side lands, as a share of the stride:
# a quarter in a deer, a horse or an elephant (a "singlefoot", the beats even), an eighth in a giraffe,
# whose legs of a side swing nearly together. Each foot is down for 5/8 of the stride (the duty factor
# of an easy walk is 0.6 to 0.7), so with eight frames every landing and every lifting falls on a
# frame, and between any two frames a foot on the ground is only carried straight back: a flipbook that
# blends its frames does not slide a planted foot. A foot in its stance goes back over the ground at
# one speed, stride / 1 stride; a foreleg bearing weight keeps its knee locked (Leg.strut).
# The trunk: the withers are highest as a forefoot passes under them and the croup as a hind foot does,
# twice a stride each, so the trunk pitches a little at twice the stride's rate; the head nods with it.
def walk(stride=1.20, lag=0.25, duty=0.625, fc=-0.02, hc=0.03, clear=(0.085, 0.065), skew=(0.8, 0.7), curl=(0.75, 0.9), **kw):
    """stride: its length in the plan's units; fc, hc: the middle of the fore and hind feet's stances, ahead
    of where they stand at rest; clear: how high the fore and hind feet are lifted; curl: how far the
    foot folds back in its swing (on the gallop's)."""
    h = duty * stride / 2
    legs = dict(HL=(0.0, duty, hc + h, hc - h, clear[1], skew[1], curl[1]), FL=(lag, duty, fc + h, fc - h, clear[0], skew[0], curl[0]),
                HR=(0.5, duty, hc + h, hc - h, clear[1], skew[1], curl[1]), FR=(0.5 + lag, duty, fc + h, fc - h, clear[0], skew[0], curl[0]))
    return dict(dict(legs=legs, stride=stride, sink=0.035, bob=0.006, pitch=0.7, neck=(-10, -3, 6), nod=2.5, ears="easy", tail=0.0, swish=0.03), **kw)


def walk_leg(plan, g, name, t):
    td, duty, xtd, xlo, clear, k, kc = g["legs"][name]
    ld = plan.legs[name[0]]
    U = plan.unit
    u = per(t - td + 1e-9)
    if u < duty + 2e-9:
        return ("at", (xtd + (xlo - xtd) * u / duty) * U, 0.0, None, name[0] == "F" and g.get("strut", True))
    s = (u - duty) / (1 - duty)
    e = s * s * (3 - 2 * s)
    return ("at", (xlo + (xtd - xlo) * e) * U, clear * U * math.sin(math.pi * s ** k), kc * ld.curl * math.sin(math.pi * s) ** 0.8)


def walk_spec(sp, t):
    g = sp["walk"]
    plan = PLANS[sp["plan"]]
    fl = g["legs"]["FL"]
    c2 = lambda ph=0.0: math.cos(4 * math.pi * (t - fl[0] - fl[1] / 2 - ph))     # 1 as a forefoot passes under the shoulder
    n = g["neck"]
    pitch = g["pitch"] * c2()
    nod = g["nod"] * c2(g.get("nod_lag", 0.04))
    spec = dict(lift=-g["sink"] + g["bob"] * c2(), pitch=pitch, ground=False, ears=g["ears"],
                j={"lumbar": (0, 0), "n0": (n[0] - pitch + nod, 0), "n1": (n[1] + 0.3 * nod, 0), "n2": (n[2] - 0.9 * nod, 0)},
                legs={q: walk_leg(plan, g, q, t) for q in ("FL", "FR", "HL", "HR")})
    if plan.tail is not None:
        k = len(plan.tail["lens"])
        spec["tail"] = g["tail"]
        spec["tail_z"] = [g["swish"] * plan.unit * (i / k) ** 1.5 * math.sin(2 * math.pi * (t - 0.12 * i / k)) for i in range(k + 1)]
    for key in ("flare", "splay"):
        if key in g:
            spec[key] = g[key]
    if "more" in g:        # (an elephant's trunk and ears)
        more = dict(g["more"](t))
        spec["j"].update(more.pop("j", {}))
        spec.update(more)
    return spec


# ----------------------------------------------------------------------------------------------
# between two held poses; a held pose varied
# ----------------------------------------------------------------------------------------------
def foot_x(plan, pose, name, cmd):
    """Where a standing foot is over the ground, from where it stands at rest."""
    if cmd[0] == "at":
        return cmd[1]
    assert cmd[0] == "stand", cmd
    ld = plan.legs[name[0]]
    L, j0 = ld.L, ld.j[0]
    top = pose.at(np.array([L[j0, 0], L[j0, 1], (1 if name[1] == "L" else -1) * L[j0, 4]]), L[j0, 0])
    return top[0] - L[j0, 0] + cmd[1] * plan.unit


def solved(plan, spec):
    """A held pose with everything worked out as numbers: the joints' angles (a grazing neck's), each foot's
    place on the ground, the tail's angles, the ears' axes."""
    pose = Pose(plan, spec)
    s = dict(spec)
    s.pop("graze", None)
    s["j"] = {n: tuple(pose.ang[n]) for n, _, _ in plan.joints}
    s["legs"] = {q: ("at", foot_x(plan, pose, q, c), 0.0, None) for q, c in spec["legs"].items()}
    if plan.tail is not None:
        s["tail"] = [float(a) for a in tail_angles(plan, spec, pose)]
    e = spec.get("ears", "alert")
    s["ears"] = EARS[e] if isinstance(e, str) else e
    return s


def mix_spec(plan, A, B, t):
    """The pose a share t of the way from A to B: the angles and measures between theirs (not the points:
    a head comes up along an arc). A foot that stands elsewhere in B is lifted and set down there, the
    left fore and right hind in the first half, the other two in the second."""
    A, B = solved(plan, A), solved(plan, B)
    lerp = lambda a, b: a + (b - a) * t
    s = dict(A if t < 0.5 else B)
    for k in ("lift", "shift", "pitch", "reach", "flare"):
        if k in A or k in B:
            s[k] = lerp(A.get(k, 0.0), B.get(k, 0.0))
    s["j"] = {n: tuple(lerp(np.array(A["j"][n]), np.array(B["j"][n]))) for n in A["j"]}
    for k in ("tail", "tail_z"):
        if plan.tail is not None and (k in A or k in B):
            a, b = (np.asarray(X.get(k, 0.0), float) for X in (A, B))
            s[k] = lerp(a, b) * np.ones(len(plan.tail["lens"]) + (k == "tail_z"))
    if A["ears"] is not None and B["ears"] is not None:
        s["ears"] = tuple(tuple(lerp(np.array(a), np.array(b))) for a, b in zip(A["ears"], B["ears"]))
    if "x" in A or "x" in B:     # (a species' own measures: an elephant's ears)
        s["x"] = {k: lerp(A.get("x", {}).get(k, 0.0), B.get("x", {}).get(k, 0.0)) for k in set(A.get("x", {})) | set(B.get("x", {}))}
    legs = {}
    for q in A["legs"]:
        xa, xb = A["legs"][q][1], B["legs"][q][1]
        t0 = 0.0 if q in ("FL", "HR") else 0.5
        u = min(1.0, max(0.0, (t - t0) / 0.5))
        far = abs(xb - xa)
        up = min(0.05 * plan.unit, 0.4 * far) * math.sin(math.pi * u) if far > 0.01 * plan.unit else 0.0
        legs[q] = ("at", xa + (xb - xa) * u * u * (3 - 2 * u), up, None)
    s["legs"] = legs
    return s


def graze_var(plan, base, yaw=0.0, reach=0.0, shift=0.0, pitch=0.0, tail=0.0, swish=0.0, **kw):
    """A grazing pose varied, the feet where they are: the head swung to a side (yaw, degrees: + = to its
    left) and reached out, the weight shifted forward, the tail elsewhere."""
    s = dict(base)
    j = {n: tuple(v) for n, v in base["j"].items()}
    for n, k in (("n0", 0.4), ("n1", 1.0), ("n2", 0.6)):
        j[n] = (j[n][0], j[n][1] - k * yaw)
    s.update(j=j, reach=base.get("reach", 0.0) + reach, shift=shift, pitch=base.get("pitch", 0.0) + pitch, legs=solved(plan, base)["legs"])
    if plan.tail is not None:
        k = len(plan.tail["lens"])
        bt = base.get("tail")
        s["tail"] = (bt + tail) if isinstance(bt, (int, float)) else tail if bt is None else bt
        s["tail_z"] = [swish * plan.unit * (i / k) ** 1.5 for i in range(k + 1)]
    s.update(kw)
    return s


GRAZE_VARS = (dict(yaw=9, reach=0.035, shift=0.025, pitch=-0.6, tail=28, swish=0.035, ears="alert"),
              dict(yaw=-8, reach=-0.02, shift=-0.015, pitch=0.4, tail=-6, swish=-0.03, ears="back"))


# ----------------------------------------------------------------------------------------------
# the species: held poses and gaits
# ----------------------------------------------------------------------------------------------
def _legs(fl, fr, hl, hr):
    return dict(FL=("stand", fl), FR=("stand", fr), HL=("stand", hl), HR=("stand", hr))


def hoof_graze(reach=0.06, n1=-22, n2=70, **kw):
    return dict(dict(j=dict(n0=(-80, 0), n1=(n1, 3), n2=(n2, 4)), graze=True, reach=reach, legs=_legs(0.10, -0.07, -0.03, 0.05), ears="easy"), **kw)


def hoof_alert(neck=(26, 8, -14), yaw=1.0, **kw):
    return dict(dict(j=dict(n0=(neck[0], -6 * yaw), n1=(neck[1], -9 * yaw), n2=(neck[2], -12 * yaw)), legs=_legs(0.02, -0.03, 0.03, -0.03),
                     ears="alert", tail=20), **kw)


def wave(base, amp, t, lag, rise=0.0):
    """A tail's angles along its length (0 root .. 1 tip): a ripple running down it."""
    return lambda s: base + rise * s + amp * (0.35 + 0.65 * s) * math.sin(2 * math.pi * (t - lag * s))


SMALLGAIT = dict(small=True)
SP = {
    "roedeer": dict(frames=8, gait=G(BOUND, lift=harm(-0.03, 0.13, 0.34), neck=(14, 5, -10), flare=0.12),
                    graze=hoof_graze(reach=0.12, n1=-12, n2=42, pitch=-5, legs=_legs(0.20, -0.14, -0.03, 0.05)), alert=hoof_alert(flare=0.10),
                    walk=walk(neck=(-8, -2, 5))),
    "reddeer": dict(frames=8, gait=GALLOP, graze=hoof_graze(), alert=hoof_alert(), walk=walk()),
    "redstag": dict(frames=8, gait=G(GALLOP_EVEN, neck=(8, 3, -6)), graze=hoof_graze(), alert=hoof_alert(neck=(20, 6, -12), yaw=-0.8),
                    walk=walk(neck=(-6, -2, 4))),
    "sika": dict(frames=8, gait=G(BOUND, lift=harm(-0.04, 0.09, 0.34), flare=0.22, tail=95), graze=hoof_graze(), alert=hoof_alert(flare=0.18, tail=60),
                 walk=walk(tail=10)),
    "muledeer": dict(frames=8, gait=STOT, graze=hoof_graze(), alert=hoof_alert(neck=(28, 8, -16)), walk=walk(tail=6)),
    "reindeer": dict(frames=8, gait=G(TROT, legs=dict(FL=(0.00, 0.38, 0.28, -0.28, 0.20, 1.0), HR=(0.00, 0.38, 0.29, -0.29, 0.13, 0.8),
                                                      FR=(0.50, 0.38, 0.28, -0.28, 0.20, 1.0), HL=(0.50, 0.38, 0.29, -0.29, 0.13, 0.8)),
                                      neck=(-4, 0, 12), tail=75, ears=((-0.4, 0.42, 0.9), (0.6, 0.5, 0.3))),
                     graze=hoof_graze(reach=0.04, ears=((-0.4, 0.42, 0.9), (0.6, 0.5, 0.3))),
                     alert=hoof_alert(neck=(18, 6, -10), ears=((-0.1, 0.8, 0.6), (1.0, 0.0, 0.35)), tail=50),
                     walk=walk(neck=(-16, -2, 12), nod=2.0, ears=((-0.4, 0.42, 0.9), (0.6, 0.5, 0.3)), tail=20)),
    "chamois": dict(frames=8, gait=G(BOUND, lift=harm(-0.04, 0.08, 0.34), pitch=harm(1, 14, 0.08), neck=(8, 3, -6)),
                    graze=hoof_graze(reach=0.14, n1=-12, n2=42, pitch=-7, legs=_legs(0.20, -0.14, -0.03, 0.05)), alert=hoof_alert(neck=(22, 6, -12)),
                    walk=walk(stride=1.10, neck=(-14, -3, 8))),
    "impala": dict(frames=8, gait=G(BOUND, lift=harm(-0.01, 0.16, 0.34), pitch=harm(1, 13, 0.08), neck=(6, 3, -6),
                                    legs=dict(HL=(0.00, 0.20, 0.54, -0.46, 0.30, 1.7, 1.7), HR=(0.03, 0.20, 0.57, -0.44, 0.30, 1.7, 1.7),
                                              FL=(0.52, 0.17, 0.28, -0.30, 0.36, 1.1), FR=(0.58, 0.17, 0.34, -0.26, 0.36, 1.1))),
                   graze=hoof_graze(), alert=hoof_alert(), walk=walk(neck=(-6, -2, 4))),
    "gazelle": dict(frames=8, gait=G(STOT, lift=hop(0.70, 0.30, 0.07, 0.03), flex=harm(5, 3, 0.65), neck=(16, 5, -10), tail=100),
                    graze=hoof_graze(reach=0.08, n1=-12, n2=42, pitch=-5, legs=_legs(0.20, -0.14, -0.03, 0.05)), alert=hoof_alert(tail=40),
                    walk=walk(neck=(-8, -2, 5), tail=15, swish=0.06)),
    "warthog": dict(frames=8, gait=G(TROT, legs=dict(FL=(0.00, 0.40, 0.15, -0.15, 0.09, 1.0), HR=(0.00, 0.40, 0.15, -0.15, 0.07, 0.8),
                                                     FR=(0.50, 0.40, 0.15, -0.15, 0.09, 1.0), HL=(0.50, 0.40, 0.15, -0.15, 0.07, 0.8)),
                                     lift=harm(-0.02, 0.0, 0.0, 0.010, 0.44), neck=(10, 4, -4), tail=[84, 90, 92, 90], ears="alert"),
                    graze=dict(j=dict(n0=(-14, 0), n1=(-4, 0), n2=(8, 0)), graze=True, nose=0.0, pitch=-21,
                               legs=dict(FL=("fk", 4, 1.22, -12), FR=("fk", -4, 1.2, -12), HL=("stand", -0.03), HR=("stand", 0.05)),
                               settle=True, ears="easy"),
                    alert=hoof_alert(neck=(14, 5, -6), tail=None)),
}
# The small ones. Units: the plan's (its trunk, from hip to shoulder, is 0.86).
_SQ = lambda: dict(FL=("stand", 0.0), FR=("stand", 0.0), HL=("squat",), HR=("squat",))
HARE_RUN = G(HALFBOUND, small=True)
SP.update({
    "hare": dict(frames=6, gait=G(HARE_RUN, tail=-10),
                 graze=dict(lift=-0.16, pitch=-6, j=dict(chest=(-6, 0), neck=(-28, 0), head=(-18, 0), lumbar=(14, 0)), legs=_SQ(), ears="upback", floor=True),
                 alert=dict(lift=-0.02, pitch=52, j=dict(lumbar=(-30, 0), pelvis=(-22, 0), neck=(-22, 0), head=(-30, 0)),
                            legs=dict(FL=("fk", 20, 0.25), FR=("fk", 14, 0.2), HL=("squat",), HR=("squat",)), ears="up", floor=True)),
    "rabbit": dict(frames=6, gait=G(HARE_RUN, lift=harm(0.10, 0.14, 0.36), flex=harm(8, 30, 0.94), tail=30,
                                    legs=dict(HL=(0.00, 0.26, 0.62, -0.85, 0.20, 1.3, 1.3), HR=(0.03, 0.26, 0.66, -0.80, 0.20, 1.3, 1.3),
                                              FL=(0.50, 0.15, 0.30, -0.34, 0.22, 1.0), FR=(0.58, 0.15, 0.38, -0.26, 0.22, 1.0))),
                   sit=dict(lift=-0.12, pitch=-4, j=dict(chest=(-4, 0), neck=(-6, 0), head=(-6, 0), lumbar=(16, 0)), legs=_SQ(), ears="flat", floor=True),
                   alert=dict(lift=-0.03, pitch=50, j=dict(lumbar=(-30, 0), pelvis=(-20, 0), neck=(-22, 0), head=(-28, 0)),
                              legs=dict(FL=("fk", 20, 0.25), FR=("fk", 14, 0.2), HL=("squat",), HR=("squat",)), ears="up", floor=True)),
})
SP["mountainhare"] = dict(SP["hare"])
SP["jackrabbit"] = dict(SP["hare"], gait=G(HARE_RUN, tail=-10, ears="up"))
_sqtail = lambda t: wave(8, 26, t, 0.8, 18)
SQ_RUN = dict(small=True, legs=dict(HL=(0.00, 0.25, 0.62, -0.85, 0.18, 1.4, 1.4), HR=(0.02, 0.25, 0.66, -0.82, 0.18, 1.4, 1.4),
                                    FL=(0.50, 0.20, 0.40, -0.40, 0.25, 1.0), FR=(0.53, 0.20, 0.44, -0.36, 0.25, 1.0)),
              lift=harm(0.14, 0.18, 0.36), pitch=harm(4, 14, 0.10), flex=harm(8, 30, 0.94), neck=(0, 0, 0), arch=0.35, level=0.8,
              ears="alert", tail=_sqtail)
_sq_sit = dict(lift=-0.05, pitch=58, j=dict(lumbar=(-34, 0), pelvis=(-24, 0), neck=(-20, 0), head=(-34, 0)),
               legs=dict(FL=("fk", 30, 0.5), FR=("fk", 24, 0.45), HL=("squat",), HR=("squat",)), ears="alert", floor=True,
               tail=lambda s: 95 + 30 * s - 150 * max(0.0, s - 0.72))
_sq_alert = dict(lift=0.10, pitch=76, j=dict(lumbar=(-40, 0), pelvis=(-30, 0), neck=(-24, 0), head=(-46, 0)),
                 legs=dict(FL=("fk", 40, 0.6), FR=("fk", 34, 0.55), HL=("squat",), HR=("squat",)), ears="alert", floor=True,
                 tail=lambda s: 20 + 110 * s)
for _k in ("greysquirrel", "redsquirrel"):
    SP[_k] = dict(frames=6, gait=SQ_RUN, sit=_sq_sit, alert=_sq_alert)
SP["marmot"] = dict(frames=6, gait=dict(small=True, legs=dict(HL=(0.00, 0.30, 0.42, -0.50, 0.14, 0.8), HR=(0.03, 0.30, 0.44, -0.48, 0.14, 0.8),
                                                              FL=(0.50, 0.26, 0.28, -0.30, 0.12, 1.0), FR=(0.56, 0.26, 0.32, -0.26, 0.12, 1.0)),
                                        lift=harm(0.08, 0.10, 0.36), pitch=harm(0, 11, 0.10), flex=harm(5, 24, 0.94), neck=(0, 0, 0), arch=0.35, level=0.8,
                                        ears="alert", tail=lambda t: wave(-10, 14, t, 0.5)),
                    sit=dict(legs=dict(FL=("stand", 0.0), FR=("stand", 0.0), HL=("stand", 0.0), HR=("stand", 0.0)), ears="alert", floor=True),
                    alert=dict(rings=bd.M_UP, floor=True, ears=None,
                               legs={k + s: ("pts", bd.M_POSES["marmot_0"][w][0]) for k, w in (("F", "fore"), ("H", "hind")) for s in "LR"},
                               tail_pts=bd.M_POSES["marmot_0"]["tail"]))
SP["coati"] = dict(frames=6, gait=dict(small=True, legs=dict(FL=(0.00, 0.40, 0.30, -0.30, 0.16, 1.0), HR=(0.00, 0.40, 0.30, -0.30, 0.12, 0.8),
                                                             FR=(0.50, 0.40, 0.30, -0.30, 0.16, 1.0), HL=(0.50, 0.40, 0.30, -0.30, 0.12, 0.8)),
                                       lift=harm(-0.03, 0.0, 0.0, 0.015, 0.44), pitch=harm(0, 0, 0), flex=harm(0, 0, 0), neck=(0, 4, 0), level=0.5,
                                       ears="alert", tail=lambda t: wave(84, 5, t, 0.6, 6)),
                   graze=dict(pitch=-7, j=dict(chest=(-8, 0), neck=(-22, 0), head=(-12, 0)), legs=dict(FL=("stand", 0.1), FR=("stand", -0.06), HL=("stand", -0.05), HR=("stand", 0.08)),
                              ears="alert", tail=lambda s: 78 + 10 * s, floor=True),
                   alert=dict(pitch=5, j=dict(chest=(6, 0), neck=(14, -8), head=(-6, -10)), legs=dict(FL=("stand", 0.0), FR=("stand", 0.0), HL=("stand", 0.0), HR=("stand", 0.0)),
                              ears="alert", tail=lambda s: 86 + 4 * s))
SP["wallaby"] = dict(frames=8, gait=dict(small=True, legs=dict(HL=(0.00, 0.30, 0.50, -0.80, 0.26, 1.2, 1.2), HR=(0.00, 0.30, 0.52, -0.78, 0.26, 1.2, 1.2),
                                                               FL=("fk", 0, 0.1), FR=("fk", -6, 0.0)),
                                         lift=hop(0.40, 0.30, 0.10, 0.20), pitch=harm(-4, 6, 0.95), flex=harm(0, 9, 0.95), neck=(0, 0, 0), arch=0.0,
                                         level=0.9, ears="alert", tail=lambda t: wave(-10 + 16 * math.cos(2 * math.pi * (t - 0.72)), 4, t, 0.3, 10)),
                     graze=dict(lift=-0.24, pitch=-40, j=dict(chest=(-12, 0), neck=(-30, 0), head=(-14, 0), lumbar=(22, 0), pelvis=(14, 0)),
                                legs=dict(FL=("down", 0.22), FR=("down", 0.12), HL=("squat", 0.1), HR=("squat", 0.1)), ears="easy", floor=True,
                                tail=lambda s: -30 + 34 * min(1.0, 2.2 * s)),
                     alert=dict(lift=-0.03, pitch=30, j=dict(lumbar=(-22, 0), pelvis=(-14, 0), neck=(-8, 6), head=(-22, 8)),
                                legs=dict(FL=("fk", 8, 0.1), FR=("fk", 0, 0.0), HL=("squat", 0.0), HR=("squat", 0.0)), ears="alert", floor=True,
                                tail=lambda s: -62 + 62 * min(1.0, 2.0 * s)))
SP["dorcasgazelle"] = dict(SP["gazelle"])
del SP["dorcasgazelle"]["walk"]
for _k in SP:
    SP[_k]["plan"] = _k
    if "walk" in SP[_k]:
        # (the short-necked ones' muzzles only just reach the ground: the neck isn't drawn in)
        for _i, _v in enumerate((GRAZE_VARS[0], dict(GRAZE_VARS[1], reach=0.03, shift=0.0, pitch=0.0)) if _k in ("gazelle", "roedeer", "chamois") else GRAZE_VARS):
            SP[_k]["graze%d" % (_i + 1)] = graze_var(PLANS[_k], SP[_k]["graze"], **_v)


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
UPS, WALK_FRAMES = 3, 8


def pose_names(s):
    """graze (graze1, graze2: the head and the weight shifted, to and fro) or sit; up0..: from grazing to
    alert, equally spaced; alert; w0..: one stride of the walk; r0..: one of the run."""
    sp = SP[s]
    if "walk" not in sp:
        return [k for k in ("graze", "sit", "alert") if k in sp] + ["r%d" % i for i in range(sp["frames"])]
    return (["graze", "graze1", "graze2"] + ["up%d" % i for i in range(UPS)] + ["alert"] + ["w%d" % i for i in range(WALK_FRAMES)]
            + ["r%d" % i for i in range(sp["frames"])])


def strides(s):
    """How far a stride of the walk and of the run carries it, metres (fauna.cpp's kGaits): the ground's speed."""
    sp, plan = SP[s], PLANS[SP[s]["plan"]]
    k = plan.unit * plan.scale
    r = stride_of(sp["gait"]) if sp.get("gait") else [0.0]
    return (sp["walk"]["stride"] * k if "walk" in sp else 0.0), sum(r) / len(r) * k


def cycles(s):
    """The pairs of poses the game blends between."""
    n = pose_names(s)
    pairs = []
    for k, cnt in (("w", WALK_FRAMES if "walk" in SP[s] else 0), ("r", SP[s]["frames"])):
        pairs += [("%s%d" % (k, i), "%s%d" % (k, (i + 1) % cnt)) for i in range(cnt)]
    if "graze1" in n:
        chain = ["graze"] + ["up%d" % i for i in range(UPS)] + ["alert"]
        pairs += [("graze", "graze1"), ("graze", "graze2")] + list(zip(chain, chain[1:]))
    return pairs


def model_name(s, pose):
    return "mam_%s_%s" % (s, pose)


def make(s, pose, diag=None):
    sp = SP[s]
    plan = PLANS[sp["plan"]]
    if pose[0] == "r" and pose[1:].isdigit():
        return build(plan, run_spec(sp, int(pose[1:]) / sp["frames"]), diag)
    if pose[0] == "w" and pose[1:].isdigit():
        return build(plan, walk_spec(sp, int(pose[1:]) / WALK_FRAMES), diag)
    if pose[:2] == "up":
        return build(plan, mix_spec(plan, sp["graze"], sp["alert"], (int(pose[2:]) + 1) / (UPS + 1)), diag)
    spec = dict(sp[pose])
    if spec.get("settle"):   # a kneeling leg: the trunk lowered until it rests on the ground
        lo, hi = -0.6, 0.4
        for _ in range(12):
            spec["lift"] = (lo + hi) / 2
            if min(v[1] for v in build(plan, dict(spec, ground=False)).verts) < -0.003:
                lo = spec["lift"]
            else:
                hi = spec["lift"]
        spec["lift"] = hi
    return build(plan, spec, diag)


# ----------------------------------------------------------------------------------------------
# the files: every pose of a species on one topology
# ----------------------------------------------------------------------------------------------
# The game blends a species' poses vertex by vertex, so all its files hold the same vertices in the same
# order with the same texture coordinates and the same index buffer; only the positions and normals
# differ. (Blender's exporter splits a vertex wherever two corners' normals differ, which they do in one
# pose and not in the next, so the files are written here.) A vertex is a point of the mesh with one
# texture coordinate; its normal is the mean of its corners'. The triangles and their winding are those
# of the species' alert pose.
def atlas_of(plan):
    return getattr(plan, "atlas_name", None) or ATLASES[plan.atlas]


class Topo:
    def __init__(self, m):
        self.tris = [tuple(t) for t in m.tris]
        key, self.src, self.corner, uv = {}, [], [], []
        for t, uvs in zip(m.tris, m.uvs):
            for a, q in zip(t, uvs):
                k = (a, round(q[0] * 65536), round(q[1] * 65536))
                if k not in key:
                    key[k] = len(self.src)
                    self.src.append(a)
                    uv.append(q)
                self.corner.append(key[k])
        self.uv = np.array(uv, np.float32)
        self.idx = np.array(self.corner, np.uint16)
        assert len(self.src) < 65536

    def fit(self, m):
        """A pose's positions and normals on this topology; None if the pose is not of it."""
        if len(m.tris) != len(self.tris) or any(sorted(a) != sorted(b) for a, b in zip(m.tris, self.tris)):
            return None
        pos = np.array(m.verts, np.float32)[self.src]
        nrm = np.zeros((len(self.src), 3))
        for k, (t, t0, ns) in enumerate(zip(m.tris, self.tris, m.nrm)):
            for a, n in zip(t, ns):
                nrm[self.corner[3 * k + t0.index(a)]] += n
        return pos, unit(nrm).astype(np.float32)


_MEAN = {}


def write_glb(name, atlas, pos, nrm, uv, idx):
    import json
    import struct
    if atlas not in _MEAN:
        _MEAN[atlas] = [float(np.float32(x)) for x in bp.atlas_mean_linear(atlas)]
    blobs, views = [], []
    off = 0
    for a, target in ((pos, 34962), (nrm, 34962), (uv, 34962), (idx, 34963)):
        b = a.tobytes()
        views.append({"buffer": 0, "byteLength": len(b), "byteOffset": off, "target": target})
        b += b"\0" * (-len(b) % 4)
        blobs.append(b)
        off += len(b)
    binary = b"".join(blobs)
    j = {"asset": {"generator": "cycle-trainer tools/animals/build_mammals.py", "version": "2.0"}, "scene": 0,
         "scenes": [{"name": "Scene", "nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
         "materials": [{"doubleSided": True, "name": "plant:" + atlas,
                        "pbrMetallicRoughness": {"baseColorFactor": _MEAN[atlas] + [1], "metallicFactor": 0, "roughnessFactor": 0.699999988079071}}],
         "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
         "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(pos), "max": [float(x) for x in pos.max(0)],
                        "min": [float(x) for x in pos.min(0)], "type": "VEC3"},
                       {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
                       {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
                       {"bufferView": 3, "componentType": 5123, "count": len(idx), "type": "SCALAR"}],
         "bufferViews": views, "buffers": [{"byteLength": len(binary)}]}
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    path = os.path.join(MODEL_DIR, name + ".glb")
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(binary)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    return path


def write_models(names):
    for s in names:
        plan = PLANS[SP[s]["plan"]]
        poses = pose_names(s)
        ms = {q: make(s, q) for q in poses}
        topo = Topo(ms["alert"])
        for q in poses:
            m = ms[q]
            assert len(m.tris) <= plan.budget, "%s %s: %d triangles, over the budget of %d" % (s, q, len(m.tris), plan.budget)
            fit = topo.fit(m)
            own = fit is None        # (the marmot standing up is drawn from rings of its own)
            t = Topo(m) if own else topo
            pos, nrm = t.fit(m)
            write_glb(model_name(s, q), atlas_of(plan), pos, nrm, t.uv, t.idx)
            if own:
                print("   note: %s is not on the topology of %s" % (model_name(s, q), model_name(s, "alert")))
        print("wrote %-14s %2d models, %d vertices, %d triangles; strides %.2f m walk, %.2f m run" % ((s, len(poses), len(topo.src), len(topo.tris)) + strides(s)))


# ----------------------------------------------------------------------------------------------
# contact sheets without Blender: for working on a gait
# ----------------------------------------------------------------------------------------------
def soft_draw(im, m, atlas, x0, y0, px, view="side"):
    """The mesh drawn flat-shaded from its left side (or from above), each triangle in its texel's colour."""
    V = np.array(m.verts)
    dr = ImageDraw.Draw(im)
    light = unit(np.array([0.35, 0.65, 0.7]))
    tris = []
    turn = lambda P: P
    if view == "front":     # from ahead and to its left, a little above
        ya, el = math.radians(42), math.radians(10)
        My = np.array([[math.cos(ya), 0, -math.sin(ya)], [0, 1, 0], [math.sin(ya), 0, math.cos(ya)]])
        Mx = np.array([[1, 0, 0], [0, math.cos(el), -math.sin(el)], [0, math.sin(el), math.cos(el)]])
        turn = lambda P: np.asarray(P) @ (Mx @ My).T
        V = turn(V)
    for t, uv, nr in zip(m.tris, m.uvs, m.nrm):
        p = V[list(t)]
        n = unit(turn(np.sum(np.array(nr), 0)))
        g = np.cross(p[1] - p[0], p[2] - p[0])
        if view != "top" and np.dot(g, n) < 0:    # (the winding may be another pose's)
            g = -g
        if view != "top":
            if g[2] < 0:
                continue
            depth = p[:, 2].mean()
            xy = [(x0 + q[0] * px, y0 - q[1] * px) for q in p]
        elif view == "side":
            if n[2] < -0.05:
                continue
            depth = p[:, 2].mean()
            xy = [(x0 + q[0] * px, y0 - q[1] * px) for q in p]
        else:
            if n[1] < -0.05:
                continue
            depth = p[:, 1].mean()
            xy = [(x0 + q[0] * px, y0 + q[2] * px) for q in p]
        u, v = np.mean([a[0] for a in uv]), np.mean([a[1] for a in uv])
        c = atlas[min(S - 1, int(v * S)), min(S - 1, int(u * S))] if atlas is not None else np.array([150, 130, 110.0])
        sh = 0.5 + 0.5 * max(0.0, float(np.dot(n, light)))
        tris.append((depth, xy, tuple(int(min(255, x * sh)) for x in c)))
    for _, xy, c in sorted(tris, key=lambda a: a[0]):
        dr.polygon(xy, fill=c)


def quick(names):
    out = os.environ.get("QUICK_DIR", "/tmp/mam_quick")
    os.makedirs(out, exist_ok=True)
    for s in names:
        plan = PLANS[SP[s]["plan"]]
        p = os.path.join(TEX, ATLASES[plan.atlas] + "_albedo.jpg")
        atlas = np.asarray(Image.open(p).convert("RGB"), float) if os.path.exists(p) else None
        poses = pose_names(s)
        ms, dg = [], []
        for q in poses:
            d = {}
            dg.append(d)
            ms.append(make(s, q, d))
            if q[0] == "r" and os.environ.get("DIAG"):
                lo = min(v[1] for v in ms[-1].verts)
                print("%s %s  lowest %.3f  feet off the ground:" % (s, q, lo), " ".join("%s %+.3f" % (k, v * plan.scale) for k, v in d.items() if k != "bones" and abs(v) > 0.004))
        V = np.concatenate([np.array(m.verts) for m in ms])
        w, h = V[:, 0].max() - V[:, 0].min(), V[:, 1].max() + 0.02
        px = float(os.environ.get("QUICK_PX", 250)) / max(w, h * 1.2)
        cw, ch = int(w * px * 1.12), int(h * px + 30)
        cols = 5 if len(poses) > 8 else 4
        rows = (len(poses) + cols - 1) // cols
        im = Image.new("RGB", (cols * cw, rows * ch), (214, 222, 228))
        dr = ImageDraw.Draw(im)
        for i, (q, m) in enumerate(zip(poses, ms)):
            ox, oy = (i % cols) * cw, (i // cols) * ch
            gy = oy + ch - 14
            dr.rectangle([ox, gy, ox + cw, oy + ch], fill=(120, 140, 96))
            soft_draw(im, m, atlas, ox + cw / 2 - (V[:, 0].max() + V[:, 0].min()) / 2 * px, gy, px, os.environ.get("QUICK_VIEW", "side"))
            dr.text((ox + 4, oy + 2), q, fill=(0, 0, 0))
            if os.environ.get("BONES"):
                x0 = ox + cw / 2 - (V[:, 0].max() + V[:, 0].min()) / 2 * px
                for bn, lname in zip(dg[i]["bones"], SP[s][q]["legs"] if q in SP[s] else ("FL", "FR", "HL", "HR")):
                    dr.line([(x0 + b[0] * px, gy - b[1] * px) for b in bn], fill=(220, 30, 30) if lname[1] == "L" else (30, 60, 220), width=2)
        im.save(os.path.join(out, s + ".png"))
        print("drew", os.path.join(out, s + ".png"), "tris", max(len(m.tris) for m in ms))


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
class Paint:
    """The two atlases; build_deer.py's and build_reindeer.py's painters paint into it as into their own."""

    def __init__(self):
        n = len(ATLASES)
        self.col = [np.zeros((S, S, 3), np.float32) for _ in range(n)]
        self.hgt = [np.zeros((S, S), np.float32) for _ in range(n)]
        self.rough = [np.full((S, S), 0.84, np.float32) for _ in range(n)]
        self.ao = [np.ones((S, S), np.float32) for _ in range(n)]
        self.nrm = [np.zeros((S, S, 3), np.float32) for _ in range(n)]
        for a in self.nrm:
            a[..., 2] = 1

    def region(self, key):
        a, x0, y0, x1, y1 = REG[key]
        w, h = x1 - x0, y1 - y0
        U = np.broadcast_to(((np.arange(w) + 0.5) / w)[None, :], (h, w)).astype(np.float32)
        Vv = np.broadcast_to(((np.arange(h) + 0.5) / h)[:, None], (h, w)).astype(np.float32)
        return (a, slice(y0, y1), slice(x0, x1)), U, Vv

    def put(self, key, col, hgt=None, rough=None, ao=None):
        a, sy, sx = self.region(key)[0]
        self.col[a][sy, sx] = np.clip(col, 0, 1)
        if hgt is not None:
            self.hgt[a][sy, sx] = hgt
            gy, gx = np.gradient(np.asarray(hgt, np.float32))
            n = np.stack([-gx, -gy, np.ones_like(gx)], -1)  # DirectX: green = down the image
            self.nrm[a][sy, sx] = n / np.linalg.norm(n, axis=-1, keepdims=True)
        if rough is not None:
            self.rough[a][sy, sx] = rough
        if ao is not None:
            self.ao[a][sy, sx] = ao

    def get(self, key):
        a, sy, sx = self.region(key)[0]
        return self.col[a][sy, sx].copy()

    def over(self, key, col):
        a, sy, sx = self.region(key)[0]
        self.col[a][sy, sx] = np.clip(col, 0, 1)


class Fields:
    pass


def hoof_fields(pt, key):
    """Where each texel of a hoofed body's region lies on build_deer.py's hind at rest (the painters'
    own measure): X, Y, Z; FR the ring; top (1 on the spine, -1 under the belly), side; drop (0 on the
    back line, 1 on the belly line); d, n along and square to the face; hm the head."""
    _, U, Vv = pt.region(key)
    h, w = U.shape
    fr = np.interp(U[0], bd.RING_U, np.arange(bd.NR))
    i0 = np.clip(np.floor(fr).astype(int), 0, bd.NR - 2)
    f = (fr - i0)[:, None]
    par = bd.RINGS[i0] * (1 - f) + bd.RINGS[i0 + 1] * f
    theta = -math.pi + 2 * math.pi * Vv[:, 0]
    P = bd.sculpt(ring_points(par, theta)).transpose(1, 0, 2).astype(np.float32)
    F = Fields()
    F.X, F.Y, F.Z = P[..., 0], P[..., 1], P[..., 2]
    F.FR = np.broadcast_to(fr[None, :], (h, w))
    TH = np.broadcast_to(theta[:, None], (h, w))
    F.side, F.top = np.abs(np.sin(TH)), np.cos(TH)
    back_y = np.interp(F.X, bd.RINGS[:16, 0], bd.RINGS[:16, 1])
    belly_y = np.interp(F.X, bd.RINGS[:16, 2], bd.RINGS[:16, 3])
    F.drop = (back_y - F.Y) / np.maximum(back_y - belly_y, 1e-3)
    F.d = ((F.X - bd.POLL[0]) * bd.HA[0] + (F.Y - bd.POLL[1]) * bd.HA[1]) / bd.HS
    F.n = ((F.X - bd.POLL[0]) * bd.HN[0] + (F.Y - bd.POLL[1]) * bd.HN[1]) / bd.HS
    F.hm = smoothstep(15.0, 16.5, F.FR)
    F.trunk = smoothstep(0.72, 0.52, F.X)
    F.neck = smoothstep(11.0, 12.5, F.FR) * smoothstep(16.5, 15.0, F.FR)
    return F


BLACK, WHITE = rgb(26, 22, 20), rgb(240, 236, 226)
# The coats build_deer.py's painter takes: the ground colour, its dark and pale, the face, the rump
# patch, the muzzle's pale band, the legs, how strong the stripe down the spine is.
ROE = dict(key="roedeer", base=rgb(176, 106, 54), dark=rgb(104, 66, 44), pale=rgb(216, 182, 140), face=rgb(132, 108, 90),
           rump=rgb(244, 238, 222), cream=rgb(206, 196, 178), leg=rgb(156, 102, 60), dorsal=0.16, spots=False)
MULE = dict(key="muledeer", base=rgb(150, 122, 92), dark=rgb(72, 58, 50), pale=rgb(210, 194, 168), face=rgb(168, 154, 138),
            rump=rgb(244, 240, 230), cream=rgb(232, 226, 214), leg=rgb(160, 130, 96), dorsal=0.30, spots=False)
CHAMOIS = dict(key="chamois", base=rgb(156, 116, 72), dark=rgb(50, 38, 32), pale=rgb(204, 176, 132), face=rgb(236, 226, 204),
               rump=rgb(222, 204, 166), cream=rgb(236, 228, 210), leg=rgb(58, 46, 40), dorsal=0.92, spots=False)
IMPALA = dict(key="impala", base=rgb(164, 96, 48), dark=rgb(70, 46, 32), pale=rgb(238, 230, 214), face=rgb(172, 114, 66),
              rump=rgb(242, 236, 222), cream=rgb(232, 222, 204), leg=rgb(200, 152, 100), dorsal=0.12, spots=False)
GAZ = dict(key="gazelle", base=rgb(198, 146, 88), dark=rgb(60, 44, 34), pale=rgb(240, 234, 222), face=rgb(196, 140, 86),
           rump=rgb(244, 240, 230), cream=rgb(236, 228, 212), leg=rgb(204, 156, 100), dorsal=0.10, spots=False)
DORCAS = dict(GAZ, key="dorcasgazelle", base=rgb(216, 184, 136), face=rgb(214, 180, 134), leg=rgb(220, 190, 144))
HOG = dict(key="warthog", base=rgb(118, 106, 98), dark=rgb(60, 52, 48), pale=rgb(138, 126, 116), face=rgb(108, 98, 90),
           rump=rgb(116, 104, 96), cream=rgb(132, 120, 110), leg=rgb(92, 82, 76), dorsal=0.45, spots=False)


def over_roe(F, col):
    lip = F.hm * smoothstep(0.395, 0.425, F.d) * smoothstep(0.462, 0.44, F.d) * smoothstep(-0.125, -0.105, F.n)
    return mix(col, BLACK, 0.7 * lip)      # the black moustache over the white chin


def over_mule(F, col):
    col = mix(col, rgb(58, 46, 40), 0.8 * F.hm * smoothstep(0.45, 0.85, F.top) * smoothstep(0.02, 0.08, F.d) * smoothstep(0.27, 0.19, F.d))   # the dark brow
    col = mix(col, WHITE, 0.75 * F.hm * smoothstep(0.34, 0.38, F.d) * smoothstep(0.46, 0.44, F.d))                 # the white muzzle
    col = mix(col, WHITE, 0.8 * smoothstep(13.2, 14.2, F.FR) * smoothstep(16.3, 15.6, F.FR) * smoothstep(-0.35, -0.75, F.top))   # the throat patch
    return col


def over_chamois(F, col):
    cap = F.hm * smoothstep(0.55, 0.85, F.top) * smoothstep(0.30, 0.20, F.d)
    col = mix(col, CHAMOIS["base"] * 0.9, 0.8 * cap)                                   # the crown, between the horns
    line = -0.046 - 0.21 * (F.d - 0.172)
    stripe = F.hm * np.exp(-((F.n - line) / 0.024) ** 2) * smoothstep(0.03, 0.08, F.d) * smoothstep(0.475, 0.43, F.d) * (F.side > 0.25)
    col = mix(col, rgb(38, 28, 24), 0.95 * np.clip(stripe * 1.4, 0, 1))                # from the ear through the eye to the muzzle
    col = mix(col, CHAMOIS["face"], 0.85 * smoothstep(13.8, 14.8, F.FR) * smoothstep(16.5, 15.5, F.FR) * smoothstep(-0.3, -0.75, F.top))   # the throat
    col = mix(col, CHAMOIS["dark"], 0.35 * F.trunk * smoothstep(0.50, 0.72, F.drop) * smoothstep(0.92, 0.78, F.drop))   # darker low on the flank
    return col


def over_impala(F, col):
    body = smoothstep(16.3, 15.3, F.FR)
    tan = rgb(202, 156, 104)
    col = mix(col, tan, 0.92 * body * smoothstep(0.37, 0.43, F.drop))                  # the flanks, under the saddle's sharp edge
    col = mix(col, WHITE, body * F.trunk * smoothstep(0.74, 0.80, F.drop))             # the belly
    col = mix(col, WHITE, 0.8 * F.neck * smoothstep(-0.55, -0.85, F.top) * smoothstep(13.5, 14.5, F.FR))   # the throat
    st = smoothstep(0.75, 1.1, F.FR) * smoothstep(2.9, 2.4, F.FR) * np.exp(-((F.top - 0.56) / 0.10) ** 2)
    col = mix(col, BLACK, 0.95 * np.clip(st * 1.3, 0, 1))                              # a black stripe down each buttock
    col = mix(col, WHITE, 0.6 * F.hm * np.exp(-(((F.d - 0.172) / 0.06) ** 2 + ((F.n + 0.03) / 0.04) ** 2)) * (F.side > 0.3))   # round the eye
    col = mix(col, rgb(70, 46, 34), 0.5 * F.hm * smoothstep(0.6, 0.9, F.top) * smoothstep(0.08, 0.14, F.d) * smoothstep(0.30, 0.22, F.d))
    return col


def over_gazelle(band_col, band, rufous):
    def f(F, col):
        body = smoothstep(11.6, 10.8, F.FR)
        db = 0.64 - 0.07 * smoothstep(0.15, -0.40, F.X)                                # the band rises to the thigh
        span = smoothstep(-0.44, -0.36, F.X) * smoothstep(0.46, 0.38, F.X)
        col = mix(col, rgb(170, 108, 60), rufous * body * smoothstep(0.35, 0.75, F.top))            # redder along the back
        col = mix(col, rgb(226, 194, 144), 0.7 * body * span * smoothstep(db - 0.20, db - 0.09, F.drop))   # a buff band above
        col = mix(col, WHITE, body * smoothstep(db + 0.02, db + 0.06, F.drop) * smoothstep(-0.56, -0.48, F.X))   # the white belly
        col = mix(col, band_col, band * body * span * smoothstep(0.082, 0.055, np.abs(F.drop - db)))          # the flank band
        edge = smoothstep(0.9, 1.3, F.FR) * smoothstep(2.9, 2.5, F.FR) * np.exp(-((F.top - 0.50) / 0.09) ** 2)
        col = mix(col, band_col, band * np.clip(edge * 1.2, 0, 1))                     # the rump's dark edge
        line = -0.046 - 0.21 * (F.d - 0.172)
        sd = F.hm * smoothstep(0.16, 0.20, F.d) * smoothstep(0.46, 0.42, F.d) * (F.side > 0.25)
        col = mix(col, band_col, 0.85 * band * sd * np.exp(-((F.n - line + 0.012) / 0.016) ** 2))   # from the eye to the nose: dark
        col = mix(col, WHITE, 0.85 * sd * np.exp(-((F.n - line - 0.026) / 0.018) ** 2))             # under a white stripe
        col = mix(col, WHITE, 0.8 * F.hm * np.exp(-(((F.d - 0.172) / 0.05) ** 2 + ((F.n + 0.046) / 0.034) ** 2)) * (F.side > 0.3) * (1 - 0)) * 1.0
        col = mix(col, rgb(160, 96, 52), 0.6 * rufous * F.hm * smoothstep(0.6, 0.9, F.top) * smoothstep(0.05, 0.10, F.d) * smoothstep(0.42, 0.30, F.d))
        return col
    return f


def over_hog(rng):
    def f(F, col):
        h, w = F.X.shape
        dust = fbm(rng, h, w, 2.0, 1.5)
        g = col.mean(-1, keepdims=True)
        col = g + (col - g) * 0.7                                                       # bare grey hide
        col = mix(col, rgb(142, 112, 86), np.clip(0.22 + 0.16 * dust, 0, 1) * smoothstep(-0.2, -0.9, F.top) * (1 - F.hm))   # the red earth it wallows in
        wart = F.hm * (F.side > 0.3) * (np.exp(-(((F.d - 0.215) / 0.04) ** 2 + ((F.n + 0.135) / 0.035) ** 2))
                                       + 0.8 * np.exp(-(((F.d - 0.385) / 0.03) ** 2 + ((F.n + 0.10) / 0.03) ** 2)))
        col = mix(col, rgb(64, 56, 52), 0.7 * np.clip(wart, 0, 1))                     # the warts: under the eye, by the tusk
        whisk = F.hm * (F.side > 0.2) * np.exp(-((F.n + 0.215) / 0.035) ** 2) * smoothstep(0.10, 0.16, F.d) * smoothstep(0.38, 0.30, F.d)
        col = mix(col, rgb(222, 214, 196), 0.75 * whisk)                               # white whiskers along the jaw
        return col
    return f


def paint_ear(pt, rng, key, outer, rim, inner, tip=None, tipfrac=0.25):
    """The back of an ear in the coat's colour with a dark rim; the inside pale and long-haired; a black tip."""
    for part in ("_ear_out", "_ear_in"):
        _, U, Vv = pt.region(key + part)
        h, w = U.shape
        hs, mott = hair(rng, h, w, True, 0.6)
        edge = np.clip(smoothstep(0.30, 0.48, np.abs(Vv - 0.5)) + smoothstep(0.85, 1.0, U), 0, 1)
        if part == "_ear_out":
            col = mix(outer, rim, 0.55 * edge)
        else:
            col = mix(inner, mix(inner, rim, 0.5), 0.55 * smoothstep(0.30, 0.05, np.abs(Vv - 0.5)) * smoothstep(0.7, 0.1, U))
            col = mix(col, rim, 0.8 * smoothstep(0.38, 0.48, np.abs(Vv - 0.5)))
        if tip is not None:
            col = mix(col, tip, smoothstep(1 - tipfrac - 0.06, 1 - tipfrac + 0.04, U))
        col = col * (1 + 0.06 * hs + 0.04 * mott)[..., None]
        pt.put(key + part, col, 0.6 * hs, np.full((h, w), 0.86, np.float32), None if part == "_ear_out" else 1 - 0.3 * smoothstep(0.6, 0.0, U))


def paint_tail(pt, rng, key, above, below, tip=None, tipfrac=0.3, rings=None, fringe=None, bushy=0.6):
    """A tail: v down to the tip; the underside is the middle of u. rings: (colour, how many) across it;
    fringe: the colour of the long hairs' ends at its sides (a squirrel's halo)."""
    _, U, Vv = pt.region(key)
    h, w = U.shape
    hs, mott = hair(rng, h, w, False, 0.7)
    under = smoothstep(0.30, 0.16, np.abs(U - 0.5))
    col = mix(above, below, under)
    if rings:
        col = mix(col, rings[0], 0.8 * smoothstep(-0.2, 0.3, np.sin(Vv * 2 * math.pi * rings[1] + 1.0 + 0.4 * mott)))
    if fringe is not None:
        col = mix(col, fringe, 0.8 * smoothstep(0.72, 0.98, np.abs(np.sin(2 * math.pi * U)) + 0.1 * mott))
    if tip is not None:
        col = mix(col, tip, smoothstep(1 - tipfrac - 0.08, 1 - tipfrac + 0.05, Vv + 0.03 * mott))
    col = col * (1 + 0.09 * hs + 0.05 * mott)[..., None]
    pt.put(key, col, (0.6 + bushy) * hs, np.full((h, w), 0.88, np.float32), 1 - 0.12 * (1 - Vv))


def paint_small_leg(pt, rng, key, top, foot, inner=None):
    _, U, Vv = pt.region(key)
    h, w = U.shape
    hs, mott = hair(rng, h, w, False)
    col = mix(top, foot, smoothstep(0.45, 0.85, Vv))
    if inner is not None:
        col = mix(col, inner, 0.6 * smoothstep(0.05, -0.75, np.sin((U - 0.5) * 2 * math.pi)) * smoothstep(0.9, 0.5, Vv))
    col = col * (1 + 0.05 * hs + 0.05 * mott)[..., None]
    pt.put(key, col, 0.4 * hs, np.full((h, w), 0.88, np.float32), 1 - 0.3 * smoothstep(0.4, 0.0, Vv))


def paint_small_body(pt, rng, plan, c):
    """A small animal's skin, by ring and angle (as build_deer.py's marmot): the grizzled back, flanks,
    belly; the head's cap, cheeks, muzzle, nose, mouth and eyes; then the species' own marks."""
    _, U, Vv = pt.region(plan.key)
    h, w = U.shape
    F = Fields()
    F.FR = np.broadcast_to(np.interp(U[0], plan.ring_u, np.arange(len(plan.R)))[None, :], (h, w))
    F.TH = np.broadcast_to((-math.pi + 2 * math.pi * Vv[:, 0])[:, None], (h, w))
    F.top, F.side = np.cos(F.TH), np.abs(np.sin(F.TH))
    hs, mott = hair(rng, h, w, True)
    F.mott = mott
    grizzle = fbm(rng, h, w, 0.4, 16.0)
    col = mix(c["back"], c.get("back2", c["back"] * 0.8), 0.5 + 0.25 * mott) * (1 + c.get("griz", 0.07) * grizzle[..., None])
    body = smoothstep(8.4, 7.2, F.FR)
    col = mix(col, c["flank"], 0.9 * smoothstep(c.get("f0", 0.25), c.get("f1", -0.35), F.top) * body)
    col = mix(col, c["belly"], smoothstep(c.get("b0", -0.55), c.get("b1", -0.85), F.top) * smoothstep(9.6, 8.6, F.FR))
    hgt = 0.22 * hs + 0.10 * grizzle
    rough = np.full((h, w), 0.88, np.float32)
    ao = 1 - 0.35 * smoothstep(-0.5, -0.98, F.top) * smoothstep(8.0, 6.0, F.FR)
    hm = smoothstep(7.2, 8.2, F.FR)
    F.hm = hm
    col = mix(col, c.get("cheek", c["flank"]), c.get("cheek_amt", 0.6) * hm * smoothstep(0.55, 0.1, F.top))
    col = mix(col, c.get("cap", c["back"]), c.get("cap_amt", 0.5) * hm * smoothstep(0.45, 0.85, F.top) * smoothstep(11.6, 10.6, F.FR))
    col = mix(col, c.get("muzzle", c["belly"]), 0.8 * smoothstep(9.9, 10.7, F.FR) * smoothstep(0.6, 0.2, F.top))
    col = mix(col, c["belly"], 0.9 * hm * smoothstep(-0.55, -0.85, F.top))
    if "extra" in c:
        col = c["extra"](F, col)
    nose = smoothstep(11.35, 11.6, F.FR) * smoothstep(-0.5, -0.1, F.top)
    col = mix(col, c.get("nose", rgb(36, 30, 30)), nose)
    rough = mix(rough, 0.4, nose)
    mouth = np.exp(-((F.top + 0.62) / 0.07) ** 2) * smoothstep(10.2, 10.8, F.FR)
    col = mix(col, rgb(60, 44, 38), 0.7 * mouth)
    er, et, sr, stt = c.get("eye", (9.0, 0.92, 0.30, 0.17))
    e = np.sqrt(((F.FR - er) / sr) ** 2 + ((np.abs(F.TH) - et) / stt) ** 2)
    col = mix(col, c.get("eyering", rgb(196, 182, 156)), c.get("ring_amt", 0.5) * smoothstep(2.0, 1.3, e))
    ball = smoothstep(1.1, 0.85, e)
    col = mix(col, rgb(14, 10, 9), ball)
    col = mix(col, rgb(205, 210, 220), 0.8 * np.exp(-(((F.FR - er - 0.08) / 0.07) ** 2 + ((np.abs(F.TH) - et + 0.05) / 0.04) ** 2)))
    rough = mix(rough, 0.15, ball)
    hgt += 2.5 * smoothstep(1.5, 0.3, e)
    col *= (1 + 0.035 * hs * (1 - ball))[..., None]
    pt.put(plan.key, col, hgt, rough, ao)


def _nape(colour, amt=0.7):
    return lambda F, col: mix(col, colour, amt * smoothstep(5.6, 6.6, F.FR) * smoothstep(8.2, 7.4, F.FR) * smoothstep(0.3, 0.8, F.top))


def _coati_marks(F, col):
    col = mix(col, rgb(168, 150, 120), 0.55 * smoothstep(4.4, 5.6, F.FR) * smoothstep(7.8, 6.8, F.FR) * smoothstep(-0.2, 0.5, F.top) * (0.6 + 0.4 * F.mott))  # frosted shoulders
    col = mix(col, rgb(236, 230, 216), 0.9 * smoothstep(9.9, 10.5, F.FR))                                 # the white snout
    col = mix(col, rgb(40, 30, 26), 0.75 * F.hm * smoothstep(9.9, 9.5, F.FR) * smoothstep(8.3, 8.8, F.FR) * smoothstep(0.0, 0.5, F.top))   # the dark mask
    spot = np.exp(-(((F.FR - 9.0) / 0.28) ** 2 + ((np.abs(F.TH) - 0.55) / 0.16) ** 2)) + np.exp(-(((F.FR - 8.9) / 0.25) ** 2 + ((np.abs(F.TH) - 1.32) / 0.14) ** 2))
    return mix(col, rgb(236, 230, 216), 0.9 * np.clip(spot, 0, 1))                                         # white spots over and under the eye


def _wallaby_marks(F, col):
    col = mix(col, rgb(158, 106, 70), 0.6 * smoothstep(4.6, 5.8, F.FR) * smoothstep(8.2, 7.2, F.FR) * smoothstep(-0.5, 0.2, F.top))   # rufous shoulders
    stripe = F.hm * np.exp(-((np.abs(F.TH) - 1.45) / 0.16) ** 2) * smoothstep(8.6, 9.2, F.FR) * smoothstep(11.2, 10.4, F.FR)
    return mix(col, rgb(214, 204, 186), 0.7 * stripe)                                                      # the pale cheek stripe


def _redsq_marks(F, col):
    return mix(col, rgb(150, 86, 50), 0.55 * smoothstep(0.55, 0.9, F.top) * smoothstep(10.5, 9.5, F.FR))    # the rusty stripe down the grey back


def _greysq_marks(F, col):
    col = mix(col, rgb(160, 122, 84), 0.4 * smoothstep(0.1, -0.3, F.top) * smoothstep(-0.6, -0.35, F.top) * smoothstep(8.0, 7.0, F.FR))   # a tawny line on the flank
    return mix(col, rgb(160, 122, 84), 0.4 * F.hm * smoothstep(0.7, 0.2, F.top) * smoothstep(-0.4, 0.0, F.top))


SMALL_COATS = {
    "hare": dict(nose=rgb(104, 76, 68), back=rgb(150, 114, 70), back2=rgb(84, 62, 44), griz=0.12, flank=rgb(184, 138, 86), belly=rgb(236, 230, 216), cheek=rgb(176, 130, 84),
                 cap=rgb(120, 92, 62), muzzle=rgb(200, 170, 130), eye=(9.0, 1.12, 0.34, 0.20), eyering=rgb(220, 196, 160), extra=_nape(rgb(176, 120, 72), 0.5),
                 ear=(rgb(150, 122, 88), rgb(70, 54, 42), rgb(214, 190, 164), BLACK, 0.22), tail=(BLACK, WHITE, None), leg=(rgb(176, 128, 78), rgb(196, 160, 116))),
    "mountainhare": dict(nose=rgb(104, 76, 68), back=rgb(238, 236, 230), back2=rgb(214, 214, 212), griz=0.03, flank=rgb(240, 238, 232), belly=rgb(244, 242, 238), cheek=rgb(236, 234, 228),
                         cap=rgb(226, 222, 214), cap_amt=0.4, muzzle=rgb(232, 226, 216), eye=(9.0, 1.12, 0.34, 0.20), eyering=rgb(210, 200, 186),
                         ear=(rgb(232, 228, 220), rgb(190, 184, 176), rgb(226, 214, 204), BLACK, 0.16), tail=(WHITE, WHITE, None), leg=(rgb(236, 234, 228), rgb(226, 222, 212))),
    "jackrabbit": dict(nose=rgb(104, 76, 68), back=rgb(150, 134, 106), back2=rgb(70, 60, 50), griz=0.14, flank=rgb(176, 164, 140), belly=rgb(238, 232, 220), cheek=rgb(170, 154, 128),
                       cap=rgb(128, 112, 90), muzzle=rgb(196, 180, 154), eye=(9.0, 1.12, 0.34, 0.20), eyering=rgb(224, 210, 186),
                       ear=(rgb(168, 150, 122), rgb(90, 76, 62), rgb(222, 200, 176), BLACK, 0.16), tail=(BLACK, rgb(214, 206, 190), None),
                       leg=(rgb(170, 152, 122), rgb(204, 190, 164))),
    "rabbit": dict(nose=rgb(104, 76, 68), back=rgb(128, 112, 90), back2=rgb(78, 66, 54), griz=0.12, flank=rgb(150, 134, 112), belly=rgb(222, 216, 204), cheek=rgb(140, 124, 102),
                   cap=rgb(112, 96, 78), muzzle=rgb(170, 152, 130), eye=(9.0, 1.12, 0.32, 0.19), eyering=rgb(206, 190, 164), extra=_nape(rgb(176, 122, 76)),
                   ear=(rgb(124, 106, 86), rgb(62, 50, 42), rgb(206, 180, 160), None, 0.0), tail=(rgb(70, 60, 52), WHITE, None), leg=(rgb(128, 112, 92), rgb(176, 158, 130))),
    "greysquirrel": dict(nose=rgb(104, 76, 68), back=rgb(134, 130, 124), back2=rgb(84, 80, 76), griz=0.12, flank=rgb(150, 146, 138), belly=rgb(240, 238, 232), b0=-0.45, b1=-0.7,
                         cheek=rgb(160, 150, 136), cap=rgb(126, 114, 100), muzzle=rgb(200, 190, 176), eye=(9.0, 1.0, 0.30, 0.18), eyering=rgb(232, 226, 214),
                         ring_amt=0.8, extra=_greysq_marks, ear=(rgb(140, 124, 106), rgb(90, 80, 70), rgb(206, 186, 166), None, 0.0),
                         tail=(rgb(96, 90, 84), rgb(120, 112, 102), None), fringe=rgb(232, 230, 224), leg=(rgb(140, 134, 126), rgb(170, 160, 146))),
    "redsquirrel": dict(nose=rgb(104, 76, 68), back=rgb(146, 122, 106), back2=rgb(100, 84, 76), griz=0.10, flank=rgb(156, 148, 140), belly=rgb(244, 240, 230), b0=-0.45, b1=-0.7,
                        cheek=rgb(170, 130, 100), cap=rgb(150, 92, 56), cap_amt=0.7, muzzle=rgb(206, 170, 136), eye=(9.0, 1.0, 0.30, 0.18), eyering=rgb(230, 214, 190),
                        ring_amt=0.7, extra=_redsq_marks, ear=(rgb(140, 84, 50), rgb(64, 40, 30), rgb(200, 160, 130), rgb(54, 34, 26), 0.5),
                        tail=(rgb(98, 58, 38), rgb(120, 76, 50), None), fringe=rgb(70, 44, 32), leg=(rgb(156, 104, 70), rgb(170, 116, 78))),
    "coati": dict(back=rgb(98, 72, 52), back2=rgb(58, 44, 36), griz=0.14, flank=rgb(120, 92, 66), belly=rgb(168, 140, 104), cheek=rgb(110, 84, 62),
                  cap=rgb(84, 62, 48), muzzle=rgb(236, 230, 216), eye=(9.0, 0.95, 0.26, 0.15), ring_amt=0.0, extra=_coati_marks,
                  ear=(rgb(90, 66, 50), rgb(226, 218, 200), rgb(200, 180, 156), None, 0.0), tail=(rgb(86, 62, 46), rgb(100, 74, 54), rgb(40, 30, 26)),
                  rings=(rgb(150, 124, 92), 7), leg=(rgb(84, 62, 46), rgb(36, 28, 26))),
    "wallaby": dict(back=rgb(124, 110, 96), back2=rgb(82, 72, 64), griz=0.10, flank=rgb(150, 136, 118), belly=rgb(204, 194, 176), b0=-0.35, b1=-0.7,
                    cheek=rgb(150, 132, 112), cap=rgb(110, 96, 84), muzzle=rgb(150, 132, 114), eye=(9.0, 1.0, 0.28, 0.17), extra=_wallaby_marks,
                    ear=(rgb(120, 104, 90), rgb(60, 50, 44), rgb(214, 196, 178), None, 0.0), tail=(rgb(128, 114, 100), rgb(160, 148, 130), rgb(60, 52, 46)),
                    leg=(rgb(126, 112, 98), rgb(92, 80, 70))),
}


def paint_misc(pt, rng):
    # antler (build_reindeer.py's): hard, pale brown bone, grooved, darker at the burr, the tips worn paler
    _, U, Vv = pt.region("antler")
    h, w = U.shape
    g = fbm(rng, h, w, 1.2, 4.0, 1.0, 0.08)
    pearl = fbm(rng, h, w, 0.8, 14.0)
    col = mix(br.ANTLER, br.ANTLER * 0.7, 0.5 + 0.35 * g)
    col = mix(col, br.ANTLER * 0.5, 0.6 * smoothstep(0.10, 0.0, Vv))
    col = mix(col, rgb(222, 210, 186), smoothstep(0.80, 0.97, Vv + 0.04 * g))
    pt.put("antler", col * (1 + 0.06 * pearl)[..., None], (1.0 * g + 0.5 * pearl) * smoothstep(0.95, 0.7, Vv), mix(0.6, 0.42, smoothstep(0.8, 0.97, Vv)) + 0 * U)
    # horn: black, ringed towards the base, the tip smooth
    _, U, Vv = pt.region("horn")
    h, w = U.shape
    g = fbm(rng, h, w, 1.2, 4.0, 1.0, 0.1)
    rings = np.sin(Vv * 2 * math.pi * 14) * smoothstep(0.75, 0.3, Vv)
    col = mix(rgb(44, 38, 34), rgb(20, 18, 17), 0.5 + 0.3 * g + 0.2 * rings)
    pt.put("horn", col, 1.6 * rings + 0.3 * g, np.full((h, w), 0.42, np.float32))
    # tusk: ivory, stained at the root
    _, U, Vv = pt.region("tusk")
    h, w = U.shape
    g = fbm(rng, h, w, 1.5, 3.0, 1.0, 0.1)
    col = mix(rgb(196, 176, 140), rgb(238, 230, 208), smoothstep(0.0, 0.5, Vv + 0.1 * g))
    pt.put("tusk", col, 0.3 * g, np.full((h, w), 0.35, np.float32))
    # the warthog's mane: long coarse hair, dark with tawny ends (the roots at the bottom)
    _, U, Vv = pt.region("mane")
    h, w = U.shape
    hs = fbm(rng, h, w, 1.0, 8.0, 1.0, 0.08)
    col = mix(rgb(150, 116, 80), rgb(52, 40, 34), smoothstep(0.05, 0.6, Vv + 0.12 * hs))
    pt.put("mane", col * (1 + 0.14 * hs)[..., None], 1.5 * hs, np.full((h, w), 0.9, np.float32))


def build_textures():
    rng = np.random.default_rng(20267)
    pt = Paint()
    # what no region covers is plain coat, so the mean colour (the far tint) is an animal's
    for a, c in enumerate((rgb(150, 112, 78), rgb(150, 132, 108))):
        hs, mott = hair(rng, S, S, True)
        pt.col[a] = (c * (1 + 0.05 * hs + 0.04 * mott)[..., None]).astype(np.float32)
    # --- the hoofed ones: build_deer.py's painter (the reindeer: build_reindeer.py's), then each one's marks
    red = dict(bd.RED)
    for st, marks in ((red, None), (bd.SIKA, None), (ROE, over_roe), (MULE, over_mule), (CHAMOIS, over_chamois), (IMPALA, over_impala),
                      (GAZ, over_gazelle(BLACK, 0.95, 0.5)), (DORCAS, over_gazelle(rgb(150, 104, 66), 0.5, 0.15)), (HOG, over_hog(rng))):
        k = st["key"]
        bd.paint_body(pt, rng, k, st)
        if marks:
            pt.over(k, marks(hoof_fields(pt, k), pt.get(k)))
        if k == "dorcasgazelle":
            continue
        bd.paint_leg(pt, rng, st, False)
        bd.paint_leg(pt, rng, st, True)
    br.paint_body(pt, rng, br.GREY)
    br.paint_leg(pt, rng, br.GREY, False)
    br.paint_leg(pt, rng, br.GREY, True)
    # the impala's black tufts over the hind hooves
    _, U, Vv = pt.region("impala_hleg")
    y = np.interp(Vv, bd.HLEG_V, bd.HLEG[:, 1])
    pt.over("impala_hleg", mix(pt.get("impala_hleg"), BLACK, 0.9 * smoothstep(0.09, 0.115, y) * smoothstep(0.20, 0.16, y) * smoothstep(0.1, -0.4, np.cos((U - 0.5) * 2 * math.pi))))
    for k, st, tail, tip in (("red", bd.RED, (bd.RED["base"] * 0.9, bd.RED["rump"], None), None), ("sika", bd.SIKA, (rgb(40, 30, 26), WHITE, None), None),
                             ("roedeer", ROE, None, None), ("muledeer", MULE, (WHITE, WHITE, BLACK), None),
                             ("grey", br.GREY, (br.GREY["base"], br.GREY["rump"], None), None), ("chamois", CHAMOIS, (rgb(44, 34, 30), rgb(60, 46, 40), None), None),
                             ("impala", IMPALA, (BLACK, WHITE, None), BLACK), ("gazelle", GAZ, (BLACK, BLACK, None), None),
                             ("warthog", HOG, (HOG["leg"], HOG["leg"], rgb(40, 32, 30)), None)):
        paint_ear(pt, rng, k, mix(st["face"], st["base"], 0.5) * 0.95, st["dark"] * 0.8, rgb(226, 216, 198), tip, 0.2)
        if tail:
            paint_tail(pt, rng, k + "_tail", tail[0], tail[1], tail[2], bushy=0.3)
    paint_misc(pt, rng)
    # --- the small ones
    bd.paint_marmot(pt, rng)
    for k, c in SMALL_COATS.items():
        paint_small_body(pt, rng, PLANS[k], c)
        paint_ear(pt, rng, k, *c["ear"])
        paint_tail(pt, rng, k + "_tail", c["tail"][0], c["tail"][1], c["tail"][2], rings=c.get("rings"), fringe=c.get("fringe"),
                   bushy=1.2 if "squirrel" in k else 0.6)
        paint_small_leg(pt, rng, k + "_fleg", c["leg"][0], c["leg"][1], c["belly"])
        paint_small_leg(pt, rng, k + "_hleg", c["leg"][0], c["leg"][1], c["belly"])
    for a, name in enumerate(ATLASES):
        save_rgb(os.path.join(TEX, name + "_albedo.jpg"), pt.col[a], 92)
        save_rgb(os.path.join(TEX, name + "_normal.png"), encode_normal(pt.nrm[a]))
        save_rgb(os.path.join(TEX, name + "_rough.jpg"), np.clip(pt.rough[a], 0, 1), 90)
        save_rgb(os.path.join(TEX, name + "_mask.png"), np.ones((S, S), np.float32))
        save_rgb(os.path.join(TEX, name + "_ao.png"), np.clip(pt.ao[a], 0, 1))
        print("wrote the %s atlas to %s" % (name, TEX))


# ----------------------------------------------------------------------------------------------
# check
# ----------------------------------------------------------------------------------------------
def glb_arrays(name):
    j, acc = bd.read_glb(name)
    pr = j["meshes"][0]["primitives"][0]
    return tuple(acc(pr["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0")) + (acc(pr["indices"]).ravel().reshape(-1, 3),)


def check(names):
    bad = []
    means = [np.array(bp.atlas_mean_linear(a)) for a in ATLASES]
    for a in ATLASES:
        for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
            q = os.path.join(TEX, a + suf)
            if not (os.path.exists(q) and Image.open(q).size == (S, S)):
                bad.append("texture " + a + suf)
                print("   FAIL: texture", a + suf)
    for s in names:
        plan = PLANS[SP[s]["plan"]]
        lows, most = [], 0
        for pose in pose_names(s):
            name = model_name(s, pose)
            j, acc = bd.read_glb(name)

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
            most = max(most, len(idx))
            ok(len(idx) <= plan.budget, "triangles %d <= %d" % (len(idx), plan.budget))
            ok(j["materials"][0]["name"] == "plant:" + ATLASES[plan.atlas], "material name")
            bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
            ok(np.abs(bcf[:3] - means[plan.atlas]).max() < 2e-3, "baseColorFactor")
            lo = float(pos[:, 1].min())
            if pose[0] == "r":      # a frame of the stride: over the ground, never in it
                lows.append(lo)
                ok(-0.03 < lo < 0.8, "over the ground (%g)" % lo)
            else:
                ok(abs(lo) < 1e-4, "base at y = 0 (%g)" % lo)
            ok(uv.min() >= 0 and uv.max() <= 1, "uv range")
            ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
            t = pos[idx]
            gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ok((np.linalg.norm(gn, axis=1) > 1e-12).all(), "no degenerate triangles")
            # (The winding is one pose's for all of them: in the others a few slivers in a fold may turn over.)
            turned = (gn * nrm[idx].sum(1)).sum(1) <= 0
            ok(np.linalg.norm(gn[turned], axis=1).sum() < 0.02 * np.linalg.norm(gn, axis=1).sum(), "normals agree with winding")
            ext = pos.max(0) - pos.min(0)
            ok(abs(pos[:, 2].max() + pos[:, 2].min()) < 0.5 * ext[2] + 0.05, "centred across")
            ok(abs(pos[:, 0].max() + pos[:, 0].min()) < 1.3 * ext[0], "about the origin")
        ok(not lows or min(lows) < 0.02, "a foot on the ground somewhere in the stride")
        # One topology, and nothing flips between one pose and the next the game blends it with: the triangles
        # hold their area halfway between (a limb that turned over would collapse).
        g = {q: glb_arrays(model_name(s, q)) for q in pose_names(s)}
        for q, (_, _, uv, idx) in g.items():
            if not (np.array_equal(uv, g["alert"][2]) and np.array_equal(idx, g["alert"][3])):
                if s != "marmot":
                    bad.append("%s %s: not on the species' topology" % (s, q))
                    print("   FAIL:", bad[-1])
        area = lambda P, I: np.linalg.norm(np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]), axis=1).sum()
        for a, b in cycles(s):
            I = g[a][3]
            if not np.array_equal(I, g[b][3]):
                continue
            k = area((g[a][0] + g[b][0]) / 2, I) / (0.5 * (area(g[a][0], I) + area(g[b][0], I)))
            if k < 0.93:
                bad.append("%s %s -> %s: shrinks to %.2f halfway" % (s, a, b, k))
                print("   FAIL:", bad[-1])
        print("%-14s %2d models  most triangles %4d  stride's lowest points %s" % (s, len(pose_names(s)), most, " ".join("%.2f" % x for x in lows)))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def load_animal(bb, name, atlas, x=0.0, y=0.0, yaw=0.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.location.x += x
        ob.location.y += y
        ob.rotation_mode = "XYZ"
        ob.rotation_euler = (ob.rotation_euler[0], ob.rotation_euler[1], math.radians(yaw))
        for mt in ob.data.materials:
            bb.atlas_material(mt, atlas)
    bpy.context.view_layer.update()
    return obs


def _label(im, xy, text, size):
    from PIL import ImageFont
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        font = ImageFont.load_default()
    d = ImageDraw.Draw(im)
    d.text((xy[0] + 1, xy[1] + 1), text, fill=(0, 0, 0), font=font)
    d.text(xy, text, fill=(255, 255, 255), font=font)


def _extent(s, poses):
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for q in poses:
        j, acc = bd.read_glb(model_name(s, q))
        pos = acc(j["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
        lo, hi = np.minimum(lo, pos.min(0)), np.maximum(hi, pos.max(0))
    return lo, hi


def _shot(bb, s, poses, az, el, cell, path, labels, caption, quick):
    """The poses side by side over the meadow, through a camera without perspective."""
    import bpy
    atlas = ATLASES[PLANS[SP[s]["plan"]].atlas]
    lo, hi = _extent(s, poses)
    cw = 1.25 * (hi[0] - lo[0]) + 0.3 * (hi[2] - lo[2]) * abs(math.cos(math.radians(az)))
    H = 1.22 * hi[1] + 0.22 * cw
    bp.reset_scene()
    for i, q in enumerate(poses):
        load_animal(bb, model_name(s, q), atlas, (i + 0.5) * cw - (hi[0] + lo[0]) / 2)
    W = len(poses) * cw
    px = cell / cw
    sc = bd.pasture(bb, (int(W * px), int(H * px)), 12 if quick else 40)
    bb.camera(sc, (W / 2, 0, H / 2 - 0.15 * cw), az, el, 40)
    sc.camera.data.type = "ORTHO"
    sc.camera.data.ortho_scale = max(W, H * sc.render.resolution_x / sc.render.resolution_y)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    im = Image.open(path).convert("RGB")
    fs = 12 if quick else 16
    for i, q in enumerate(labels):
        _label(im, (int(i * cw * px) + 6, 4), q, fs)
    if caption:
        _label(im, (6, im.size[1] - fs - 8), caption, fs)
    im.save(path, optimize=True)
    return im


GAIT_NAME = {"roedeer": "bounding gallop", "reddeer": "transverse gallop", "sika": "bounding gallop", "muledeer": "stotting", "reindeer": "trot",
             "chamois": "bounding gallop", "impala": "leaping run", "gazelle": "stotting", "dorcasgazelle": "stotting", "warthog": "trot, tail up",
             "wallaby": "hop", "hare": "half-bound", "mountainhare": "half-bound", "jackrabbit": "half-bound", "rabbit": "half-bound",
             "greysquirrel": "bound", "redsquirrel": "bound", "marmot": "waddling gallop", "coati": "trot, tail up"}


def render(names):
    bb = bd._bb()
    quick_ = bool(os.environ.get("QUICK"))
    for s in names:
        runs = [q for q in pose_names(s) if q[0] == "r"]
        lo, hi = _extent(s, runs)
        path = os.path.join(PREV, "mam_%s_stride.png" % s)
        _shot(bb, s, runs, -90, 2, 200 if quick_ else 330, path, runs,
              "%s: one stride of its %s, frames equally spaced in time; %.2f m long" % (s, GAIT_NAME[s], hi[0] - lo[0]), quick_)
        print("rendered", path)
    if len(names) == len(SP) or os.environ.get("LINEUP"):
        cards = []
        for s in names:
            stills = [q for q in pose_names(s) if q[0] != "r"]
            poses = stills + ["r2"]
            path = os.path.join(PREV, "_mam_card.png")
            cards.append(_shot(bb, s, poses, -72, 7, 190 if quick_ else 300, path, [s + ": " + stills[0]] + stills[1:] + ["running"], None, quick_))
            os.remove(path)
        cols = 3
        cw = max(c.size[0] for c in cards)
        cards = [c.resize((cw, int(c.size[1] * cw / c.size[0]))) for c in cards]
        rows = [cards[i:i + cols] for i in range(0, len(cards), cols)]
        hs = [max(c.size[1] for c in r) for r in rows]
        sheet = Image.new("RGB", (cols * (cw + 8) - 8, sum(hs) + 8 * (len(rows) - 1)), (255, 255, 255))
        y = 0
        for r, h in zip(rows, hs):
            for i, c in enumerate(r):
                sheet.paste(c, (i * (cw + 8), y + h - c.size[1]))
            y += h + 8
        path = os.path.join(PREV, "mammals_lineup.png")
        sheet.save(path, optimize=True)
        print("rendered", path)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "previews", "check", "quick")] or ["textures", "models", "previews", "check"]
    names = [n for n in SP if n in args] or list(SP)
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    if "textures" in steps:
        build_textures()
    if "quick" in steps:
        quick(names)
    if "models" in steps:
        write_models(names)
    if "previews" in steps:
        render(names)
    if "check" in steps and not check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
