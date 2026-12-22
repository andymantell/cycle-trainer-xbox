# build_companions.py - builds the two animals that run with the rider, 3 to 10 m from the camera for
# minutes at a time, and their texture atlas "companions". Each is a few held poses and one stride of each
# of its gaits as a flipbook, a model a frame, equally spaced in time:
#
#     mam_<species>_stand    standing
#     mam_<species>_sit      sitting
#     mam_<species>_look     standing, the head turned back over its shoulder towards the rider
#     mam_<species>_w0 ..    one stride of its walk    (12 frames)
#     mam_<species>_t0 ..    one stride of its trot    (10 frames)
#     mam_<species>_r0 ..    one stride of its gallop  (12 frames)
#
#     collie     a working Border collie, black and white: medium-long coat, white collar, blaze, chest,
#                socks and tail tip, semi-pricked ears, feathered legs and tail
#     trailcat   Bobby, a real cat, painted from photographs of him: a long-legged shorthair, black and white. A
#                black mask and saddle, white blaze, muzzle, collar, chest and legs, a black bushy tail, a pink
#                nose, pale green eyes. (Only his left side was photographed: both sides wear it.)
#
# Run (Blender 5.x as the Python module `bpy` for the previews only; numpy and Pillow for the rest):
#
#     python3 -I tools/animals/build_companions.py textures models check     # the atlas, the .glb files, the checks
#     python3 -I tools/animals/build_companions.py check                     # verify the written files; prints each
#                                                                            # cycle's frames, stride (m) and speed (m/s)
#     python3 -I tools/animals/build_companions.py sheet collie pose=stand,r0,r3 view=0,4 cell=480x360
#                                                                            # a contact sheet (/tmp/dev/sheet_<species>.png)
#     python3 -I tools/animals/build_companions.py turntable run still preview=<folder>
#                                                                            # <folder>/collie-turntable.mp4, collie-run.mp4,
#                                                                            # collie.png and the cat's (needs ffmpeg)
#     ... collie | trailcat                                                  # any step, only for that species
#     ... <path>                                                             # write under that root, not the repo's
#
# Output (relative to the repo root):
#     game/assets/models/mam_<species>_<pose>.glb
#     game/assets/plants/textures/companions_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#
# The conventions are build_mammals.py's: Y up, metres, life size, the origin on the ground under the
# middle of the trunk, the head towards +X; one mesh / one primitive per .glb with POSITION, NORMAL
# (smooth), TEXCOORD_0, material "plant:companions", no images embedded; DirectX normal map;
# baseColorFactor = the mean linear colour of the atlas's opaque texels. In the held poses the feet are on
# y = 0; in a stride's frames the ground stays at y = 0 and the body rises and falls over it. Every frame
# of a species has the same vertices in the same order (only POSITION and NORMAL differ), so that the game
# may blend one frame into the next.
#
# Sizes, from life:
#   Border collie  53 cm at the withers (FCI standard no. 297, Border Collie: "ideal height: dogs 53 cm,
#                  bitches slightly less"; the American Kennel Club's standard: dogs 19-22 in, bitches
#                  18-21 in), the body a little longer than tall; 14-20 kg (AKC: 30-55 lb). This one is a
#                  dog of 53.5 cm, 60 cm from the point of the shoulder to the buttock, about 18 kg.
#   domestic cat   23-25 cm at the shoulder, head and body 46 cm, tail 30 cm, 4-5 kg (Wikipedia, "Cat",
#                  from Sunquist & Sunquist, Wild Cats of the World, 2002, and Mattern & McLennan,
#                  "Phylogeny and speciation of felids", Cladistics 16, 2000). This one is a rangy cat at the
#                  top of that: 28 cm at the withers, head and body 46 cm, tail 29 cm, about 5 kg.
#
# Round 2 (the coat): the skin is the coat's outer surface, drawn from photographs of the animals (looked
# at, not copied), and the coat itself is locks of hair: cards cut out by the atlas's mask (`coat`,
# `make_cards`, `strands`), each a fan of thin hairs with no straight edge, rooted under the skin, lying
# along the hair's flow, turned 20-45 degrees about its own length (a card flat on the skin is edge-on at
# every outline), lit with the normal of the skin it grows from and wearing the colour of the coat there
# (`collie_white`, `cat_tone`: the same marks the painters paint). The skin's own mesh is coarser than
# round 1's to pay for them. Every frame still has the same vertices and cards in the same order.
#
# How an animal is made: as build_mammals.py's are, with more of everything. The trunk, neck and head are
# one skin lofted through rings (a ring: its point on the back line and on the belly line in the side
# view, its half width, where it is widest and how square it is above and below); the legs, the tail, the
# lower jaw and the tongue are tubes through their stations; the ears are cupped shells with a wall (round 3); the eyes domed
# patches lying on the skin; the collie's ruff, breeches, feathering and brush, and the cat's whiskers,
# are cards cut out by the atlas's mask. The skin turns about joints (the loins' two, the chest, the neck's
# two, the head, the jaw, the tail's six, the ears), and a leg is a chain of bones (shoulder blade, upper
# arm, forearm, pastern, paw; thigh, shin, hock, paw) that folds together as a real one does and is placed
# by where its paw is.
#
# The gaits. A leg's paw is on the ground, going back under the body by exactly the stride's length a
# stride, while it is in its stance (so it stays where it is on the ground as the animal goes forward:
# `check` measures that in the written files); it is lifted, curled and carried forward in its swing.
#   walk    lateral sequence, each foot a quarter of the stride after the last (the cat's forefoot a fifth
#           after the hind foot of its side), each down for 62 % of the stride: two or three feet on the
#           ground at any time (Hildebrand, "Symmetrical gaits of dogs in relation to body build",
#           J. Morphology 124, 1968; the cat: Goslow, Reinking & Stuart, "The cat step cycle",
#           J. Morphology 141, 1973)
#   trot    diagonal pairs, each down for about 40 %, a moment in the air between them (Hildebrand 1968;
#           Maes, Herbin, Hackert, Bels & Abourachid, "Steady locomotion in dogs: temporal and associated
#           spatial coordination patterns and the effect of speed", J. Exp. Biol. 211, 2008)
#   gallop  rotary: left hind, right hind, the stretched leap, right fore, left fore, the gathered leap,
#           the back flexing and extending (Muybridge, Animals in Motion, 1899; Hildebrand, "Motions of the
#           running cheetah and horse", J. Mammalogy 40, 1959, and "Analysis of asymmetrical gaits",
#           J. Mammalogy 58, 1977)
# The speeds are a dog's and a cat's at those gaits (Maes et al. 2008: dogs walk to about 1.3 m/s, trot
# to about 3.5 m/s; Goslow et al. 1973: cats walk below 1 m/s, trot to about 2.5 m/s, gallop above); the
# game is to play a cycle at speed / stride strides a second, or scale the animal's speed to the cycle.
# Budget: 6000 triangles a model. Everything is procedural with fixed seeds; no photograph is used.
import json
import math
import os
import struct
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ATLAS = "companions"
S = 1024
BUDGET = 8000
INSET = 1.5
SPECIES = ("collie", "trailcat")
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
TEX = MODEL_DIR = PREV = None


def set_root(root):
    global ROOT, TEX, MODEL_DIR, PREV
    ROOT = os.path.abspath(root)
    TEX = os.path.join(ROOT, "game", "assets", "plants", "textures")
    MODEL_DIR = os.path.join(ROOT, "game", "assets", "models")
    PREV = os.path.join(ROOT, "game", "assets", "plants", "previews")


set_root(ROOT)


# ----------------------------------------------------------------------------------------------
# small things
# ----------------------------------------------------------------------------------------------
def rgb(r, g, b):
    return np.array([r, g, b], np.float32) / 255.0


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def mix(a, b, t):
    t = np.asarray(t, np.float32)
    if t.ndim and np.ndim(a) + np.ndim(b) > 0 and (np.ndim(a) == 1 or np.ndim(b) == 1 or np.ndim(a) == t.ndim + 1):
        t = t[..., None]
    return a * (1 - t) + b * t


def per(t):
    return t - math.floor(t)


def rot2(v, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    v = np.asarray(v, float)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def ang2(p, q):
    """Degrees from p round to q (anticlockwise seen from +z: a limb's lower end going forward)."""
    return math.degrees(math.atan2(p[0] * q[1] - p[1] * q[0], p[0] * q[0] + p[1] * q[1]))


def harm(mean, amp, peak, amp2=0.0, peak2=0.0):
    """A value through the stride: its mean, its swing and when it is greatest (and a second harmonic)."""
    return lambda t: mean + amp * math.cos(2 * math.pi * (t - peak)) + amp2 * math.cos(4 * math.pi * (t - peak2))


def spline(K, s):
    """Catmull-Rom through the rows of K at the parameters s (0 .. len(K) - 1)."""
    K = np.asarray(K, float)
    s = np.clip(np.asarray(s, float), 0, len(K) - 1)
    i = np.minimum(s.astype(int), len(K) - 2)
    t = (s - i)[:, None]
    p0, p1, p2, p3 = K[np.maximum(i - 1, 0)], K[i], K[i + 1], K[np.minimum(i + 2, len(K) - 1)]
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)


def fbm(rng, h, w, beta=2.0, fmin=1.0, sx=1.0, sy=1.0):
    """Tileable fractal noise (zero mean, unit std) from a random-phase 1/f spectrum (tools/plants/build_plants.py's)."""
    fy = np.fft.fftfreq(h)[:, None] * h * sy
    fx = np.fft.rfftfreq(w)[None, :] * w * sx
    f = np.sqrt(fx * fx + fy * fy)
    amp = np.where(f >= fmin, np.maximum(f, 1e-6) ** (-beta / 2.0), 0.0)
    amp[0, 0] = 0.0
    spec = amp * np.exp(2j * np.pi * rng.random((h, w // 2 + 1)))
    n = np.fft.irfft2(spec, s=(h, w))
    n -= n.mean()
    n /= n.std() + 1e-9
    return n.astype(np.float32)


def save_img(path, a, quality=None):
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    if quality:
        im.save(path, quality=quality, subsampling=0)
    else:
        im.save(path, optimize=True)


# ----------------------------------------------------------------------------------------------
# the skeleton: joints, each turning what hangs from it by a share (a vertex's weight) of its angle
# ----------------------------------------------------------------------------------------------
class Rig:
    def __init__(self):
        self.names, self.piv, self.parent = [], [], []

    def add(self, name, pivot, parent=None):
        self.names.append(name)
        self.piv.append(np.array([pivot[0], pivot[1], pivot[2] if len(pivot) > 2 else 0.0], float))
        self.parent.append(self.names.index(parent) if parent else -1)
        return len(self.names) - 1

    def i(self, name):
        return self.names.index(name)

    def chain(self, name):
        """A joint and all it hangs from."""
        out, k = [], self.i(name)
        while k >= 0:
            out.append(k)
            k = self.parent[k]
        return out

    def w(self, *names, **part):
        """A weight row: 1 for these joints and all they hang from; part = {joint: weight} besides."""
        w = np.zeros(len(self.names))
        for n in names:
            w[self.chain(n)] = 1.0
        for n, x in part.items():
            w[self.i(n)] = x
        return w


def turn(P, piv, a, w):
    """P turned about piv by w times a = (pitch about z: + is nose up; yaw about y: + is the nose to +z;
    roll about x), in that order roll, pitch, yaw."""
    Q = P - piv
    w = np.asarray(w, float)
    if a[2]:
        r = np.radians(a[2]) * w
        c, s = np.cos(r), np.sin(r)
        Q = np.stack([Q[:, 0], c * Q[:, 1] - s * Q[:, 2], s * Q[:, 1] + c * Q[:, 2]], 1)
    if a[0]:
        r = np.radians(a[0]) * w
        c, s = np.cos(r), np.sin(r)
        Q = np.stack([c * Q[:, 0] - s * Q[:, 1], s * Q[:, 0] + c * Q[:, 1], Q[:, 2]], 1)
    if a[1]:
        r = np.radians(a[1]) * w
        c, s = np.cos(r), np.sin(r)
        Q = np.stack([c * Q[:, 0] - s * Q[:, 2], Q[:, 1], s * Q[:, 0] + c * Q[:, 2]], 1)
    return Q + piv


def pose_points(rig, P, W, ang, root=None):
    """The points P (weights W, a row a point) with the joints at the angles ang = {joint: (pitch, yaw,
    roll)}; then the whole animal by root = (pivot, pitch, lift)."""
    P = np.array(P, float)
    for j in reversed(range(len(rig.names))):
        a = ang.get(rig.names[j])
        if a is None or not any(a):
            continue
        a = tuple(a) + (0.0,) * (3 - len(a))
        m = W[:, j] > 0
        if m.any():
            P[m] = turn(P[m], rig.piv[j], a, W[m, j])
    if root is not None:
        piv, pitch, lift = root
        if pitch:
            P = turn(P, np.array([piv[0], piv[1], 0.0]), (pitch, 0, 0), np.ones(len(P)))
        P[:, 1] += lift
    return P


# ----------------------------------------------------------------------------------------------
# meshes
# ----------------------------------------------------------------------------------------------
REG = {}


def reg_uv(key, u, v):
    x0, y0, x1, y1 = REG[key]
    return np.stack([(x0 + INSET + np.clip(u, 0, 1) * (x1 - x0 - 2 * INSET)) / S,
                     (y0 + INSET + np.clip(v, 0, 1) * (y1 - y0 - 2 * INSET)) / S], -1)


class Part:
    """Vertices at rest, their texture coordinates and joints' weights, triangles; `weld`: vertices that
    are one point of the skin share a number (and so a normal); `host`: a card's vertices take the
    normal of that vertex of the skin they grow from."""

    def __init__(self, name):
        self.name = name
        self.P, self.uv, self.W, self.tris, self.weld, self.attr = [], [], [], [], [], []
        self.host = None      # (n,) global vertex index, -1 for none
        self.lean = None      # (n, 3) what a card's normal leans to, at rest
        self.blend = None     # (n,) how far the normal leans to the trunk's nearest
        self.sheet = False

    def done(self):
        self.P, self.uv, self.W = np.array(self.P, float), np.array(self.uv, float), np.array(self.W, float)
        self.tris, self.weld = np.array(self.tris, int).reshape(-1, 3), np.array(self.weld, int)
        self.attr = np.array(self.attr, float).reshape(-1, 2) if len(self.attr) else np.zeros((len(self.P), 2))
        return self


def grid_part(name, P, uv, W, wrap, cap0=False, cap1=False, seam=False, flip=None, attr=None):
    """A grid of points P (rows, cols, 3) with uv (rows, cols + seam, 2) and weights W (rows, cols, J) or
    (rows, J). wrap: closed round the columns; seam: the first column is written again at the end, for
    its own texture coordinates; cap0 / cap1: the first / last row is closed with a fan."""
    P = np.asarray(P, float)
    R, C = P.shape[:2]
    W = np.asarray(W, float)
    if W.ndim == 2:
        W = np.repeat(W[:, None, :], C, 1)
    pt = Part(name)
    Cu = C + (1 if seam else 0)
    idx = np.arange(R * Cu).reshape(R, Cu)
    for i in range(R):
        for j in range(Cu):
            jj = j % C
            pt.P.append(P[i, jj])
            pt.uv.append(uv[i, j])
            pt.W.append(W[i, jj])
            pt.attr.append(attr[i, j] if attr is not None else (0.0, 0.0))
            pt.weld.append(i * C + jj)
    nq = Cu - 1 if (seam or not wrap) else C
    tris = []
    for i in range(R - 1):
        for j in range(nq):
            j1 = (j + 1) % Cu
            a, b, c, d = idx[i, j], idx[i, j1], idx[i + 1, j1], idx[i + 1, j]
            # the shorter diagonal
            if np.linalg.norm(pt.P[a] - pt.P[c]) <= np.linalg.norm(pt.P[b] - pt.P[d]):
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, b, d), (b, c, d)]
    nw = R * C
    for cap, row in ((cap0, 0), (cap1, R - 1)):
        if not cap:
            continue
        k = len(pt.P)
        pt.P.append(P[row].mean(0))
        pt.uv.append(np.mean(uv[row, :C], 0))
        pt.W.append(W[row].mean(0))
        pt.attr.append(np.mean(attr[row, :C], 0) if attr is not None else (0.0, 0.0))
        pt.weld.append(nw)
        nw += 1
        for j in range(nq):
            j1 = (j + 1) % Cu
            tris.append((k, idx[row, j1], idx[row, j]) if row == 0 else (k, idx[row, j], idx[row, j1]))
    pt.done()
    T = np.array(tris, int)
    # no slivers, and the winding outward
    p = pt.P[T]
    g = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    T = T[np.linalg.norm(g, axis=1) > 1e-10]
    p = pt.P[T]
    g = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    out = ((p.mean(1) - pt.P.mean(0)) * g).sum() if flip is None else (g * np.asarray(flip, float)).sum()
    if out < 0:
        T = T[:, ::-1]
    pt.tris = T
    return pt


def ring_points(R, theta):
    """A skin's rings: each (x, y of its point on the back line, x, y on the belly line, half width, the
    height of its widest part as a share from the belly, squareness above and below). theta: 0 on the
    back line, +-pi on the belly line."""
    R = np.asarray(R, float)
    c, s = np.cos(theta)[None, :], np.sin(theta)[None, :]
    T, B, w, wy = R[:, None, 0:2], R[:, None, 2:4], R[:, 4:5], R[:, 5:6]
    n = np.where(c > 0, R[:, 6:7], R[:, 7:8])
    cy = np.sign(c) * np.abs(c) ** (2.0 / n)
    sz = np.sign(s) * np.abs(s) ** (2.0 / n)
    f = wy + np.where(c > 0, (1 - wy) * cy, wy * cy)
    xy = B + (T - B) * f[..., None]
    return np.concatenate([xy, (w * sz)[..., None]], -1)


def tube(path, rf, rb, rl, C, side=1.0, n=2.3, tans=None):
    """Rings round a path that bends in the side view: radius rf ahead of the path (0), rb behind it
    (+-pi), rl across. At a bend the ring lies in the mitre."""
    path = np.asarray(path, float)
    K = len(path)
    tan = np.zeros((K, 2))
    d = unit(np.diff(path[:, :2], axis=0))
    tan[1:-1] = unit(d[1:] + d[:-1])
    tan[0], tan[-1] = d[0], d[-1]
    for i, t in (tans or {}).items():
        tan[i] = unit(t)
    phis = -math.pi + 2 * math.pi * np.arange(C) / C
    cq = np.sign(np.cos(phis)) * np.abs(np.cos(phis)) ** (2.0 / n)
    sq = np.sign(np.sin(phis)) * np.abs(np.sin(phis)) ** (2.0 / n)
    P = np.zeros((K, C, 3))
    for i in range(K):
        f = np.array([-tan[i, 1], tan[i, 0]])
        k = 1.0
        if 0 < i < K - 1:
            k = min(1.6, 1.0 / max(0.3, abs(float(np.dot(tan[i], d[i])))))
        r = np.where(cq > 0, rf[i], rb[i]) * cq * k
        P[i, :, 0] = path[i, 0] + r * f[0]
        P[i, :, 1] = path[i, 1] + r * f[1]
        P[i, :, 2] = path[i, 2] + side * sq * rl[i]
    return P


class Model:
    """An animal at rest: its parts as one mesh."""

    def __init__(self, rig, parts):
        self.rig = rig
        self.parts = parts
        off, woff = 0, 0
        P, uv, W, T, weld, host, lean, blend, sheet, attr = [], [], [], [], [], [], [], [], [], []
        self.span = {}
        for p in parts:
            n = len(p.P)
            self.span[p.name] = (off, off + n)
            P.append(p.P), uv.append(p.uv), W.append(p.W), T.append(p.tris + off)
            weld.append(p.weld + woff)
            woff += int(p.weld.max()) + 1
            host.append(p.host if p.host is not None else np.full(n, -1))
            lean.append(p.lean if p.lean is not None else np.zeros((n, 3)))
            blend.append(p.blend if p.blend is not None else np.zeros(n))
            sheet.append(np.full(n, p.sheet))
            attr.append(p.attr)
            off += n
        self.P, self.uv, self.W, self.T = np.concatenate(P), np.concatenate(uv), np.concatenate(W), np.concatenate(T)
        self.weld, self.host, self.lean, self.blend = np.concatenate(weld), np.concatenate(host), np.concatenate(lean), np.concatenate(blend)
        self.sheet = np.concatenate(sheet)
        self.attr = np.concatenate(attr)
        # where a leg's upper end takes the trunk's normals: its nearest of the body's vertices at rest
        b0, b1 = self.span["body"]
        self.near = np.zeros((len(self.P), 4), int)
        self.nearw = np.zeros((len(self.P), 4))
        for v in np.nonzero(self.blend > 0)[0]:
            d2 = ((self.P[b0:b1] - self.P[v]) ** 2).sum(1)
            k = np.argsort(d2)[:4]
            self.near[v], self.nearw[v] = k + b0, 1.0 / (d2[k] + 1e-5)
        self.N0 = self.normals(self.P)
        # a card's triangles are wound the way its normals face
        t = self.P[self.T]
        g = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        back = self.sheet[self.T[:, 0]] & ((g * self.N0[self.T].sum(1)).sum(1) < 0)
        self.T[back] = self.T[back][:, ::-1]

    def normals(self, P):
        t = P[self.T]
        g = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        acc = np.zeros((int(self.weld.max()) + 1, 3))
        for k in range(3):
            np.add.at(acc, self.weld[self.T[:, k]], g)
        N = unit(acc[self.weld])
        m = self.blend > 0
        if m.any():
            nb = unit((N[self.near[m]] * self.nearw[m][..., None]).sum(1))
            N[m] = unit(N[m] * (1 - self.blend[m, None]) + nb * self.blend[m, None])
        h = self.host >= 0
        if h.any():
            N[h] = unit(N[self.host[h]] + self.lean_posed[h]) if hasattr(self, "lean_posed") else N[self.host[h]]
        # a normal never faces away from its own triangle (a thin fold of the skin)
        return N

    def posed(self, ang, root=None):
        P = pose_points(self.rig, self.P, self.W, ang, root)
        h = self.host >= 0
        if h.any():
            Q = pose_points(self.rig, self.P + self.lean * 0.01, self.W, ang, root)
            self.lean_posed = (Q - P) / 0.01
        N = self.normals(P)
        # the winding agrees with the normals (a card's, a sheet's: whichever way it was drawn)
        return P, N


def write_glb(path, name, P, N, uv, T, colour):
    """One mesh, one primitive, as the Blender exporter writes the other animals."""
    P, N, uv = P.astype(np.float32), N.astype(np.float32), uv.astype(np.float32)
    idx = T.astype(np.uint16 if len(P) < 65536 else np.uint32).ravel()
    blobs = [P.tobytes(), N.tobytes(), uv.tobytes(), idx.tobytes()]
    views, off = [], 0
    for i, b in enumerate(blobs):
        pad = (-len(b)) % 4
        views.append({"buffer": 0, "byteLength": len(b), "byteOffset": off, "target": 34963 if i == 3 else 34962})
        blobs[i] = b + b"\0" * pad
        off += len(blobs[i])
    j = {"asset": {"generator": "build_companions.py", "version": "2.0"}, "scene": 0, "scenes": [{"name": "Scene", "nodes": [0]}],
         "nodes": [{"mesh": 0, "name": name}],
         "materials": [{"doubleSided": True, "name": "plant:" + ATLAS,
                        "pbrMetallicRoughness": {"baseColorFactor": [float(c) for c in colour] + [1], "metallicFactor": 0, "roughnessFactor": 0.7}}],
         "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
         "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(P), "max": [float(x) for x in P.max(0)], "min": [float(x) for x in P.min(0)], "type": "VEC3"},
                       {"bufferView": 1, "componentType": 5126, "count": len(P), "type": "VEC3"},
                       {"bufferView": 2, "componentType": 5126, "count": len(P), "type": "VEC2"},
                       {"bufferView": 3, "componentType": 5123 if idx.dtype == np.uint16 else 5125, "count": len(idx), "type": "SCALAR"}],
         "bufferViews": views, "buffers": [{"byteLength": off}]}
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    bin_ = b"".join(blobs)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(bin_)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(bin_), b"BIN\0") + bin_)


def read_glb(path):
    d = open(path, "rb").read()
    n = struct.unpack_from("<I", d, 12)[0]
    j = json.loads(d[20:20 + n])
    b = d[20 + n + 8:]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        ty = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
        return np.frombuffer(b, ty, a["count"] * k, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], k)
    return j, acc


# ----------------------------------------------------------------------------------------------
# an animal at rest, from its plan
# ----------------------------------------------------------------------------------------------
LEG_SS = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 8.5, 9, 9.5, 10, 10.5, 11]


class Leg:
    """A leg: its joints at rest in the side view (the pivot on the trunk .. the knuckles the paw turns
    about), how far each bone turns (degrees; + = its lower end forward) with the leg folded right up
    (tuck) and stretched right out (ext), the stations of its skin (x, y, radius ahead, behind, across,
    z of the middle, and where along the bones: 0 the pivot, 1 the next joint ..), the trunk joint it
    rides on."""

    def __init__(self, which, J, tuck, ext, stations, z, rides, key, C=8):
        self.which, self.J, self.tuck, self.ext = which, np.array(J, float), np.array(tuck, float), np.array(ext, float)
        self.st, self.z, self.rides, self.key, self.C = np.array(stations, float), z, rides, key, C
        self.nb = len(self.J) - 1
        self.bones = np.diff(self.J, axis=0)
        self.fs = np.linspace(-1.0, 1.25, 91)

    def fold(self, f, extra=None):
        d = (f * self.tuck if f >= 0 else -f * self.ext)
        return d + (0 if extra is None else np.asarray(extra, float))

    def end(self, f, extra=None):
        d = self.fold(f, extra)
        return sum(rot2(b, a) for b, a in zip(self.bones, d))

    def reach(self, v, extra=None):
        """The bones' turns that put the knuckles at v from the pivot (the leg's own frame); and how far
        short it falls (0 if it reaches)."""
        dist = float(np.linalg.norm(v))
        ln = np.array([np.linalg.norm(self.end(f, extra)) for f in self.fs])
        ln = np.minimum.accumulate(ln)
        if dist >= ln[0]:
            f, miss = self.fs[0], dist - ln[0]
        elif dist <= ln[-1]:
            f, miss = self.fs[-1], dist - ln[-1]
        else:
            k = int(np.searchsorted(-ln, -dist))
            a, b = ln[k - 1], ln[k]
            f = self.fs[k - 1] + (self.fs[k] - self.fs[k - 1]) * ((a - dist) / (a - b) if a > b else 0.0)
            miss = 0.0
        d = self.fold(f, extra)
        e = sum(rot2(b, a) for b, a in zip(self.bones, d))
        return d + ang2(e, v), miss


def build_model(pl):
    """The parts of an animal from its plan (a dict; see collie_plan)."""
    rig = Rig()
    for n, piv, par in pl["joints"]:
        rig.add(n, piv, par)
    legs = {}
    for which, L in pl["legs"].items():
        for side, sn in ((1, "L"), (-1, "R")):
            nm = which + sn
            par = L.rides
            for k in range(L.nb + 1):
                rig.add("%s%d" % (nm, k), (L.J[k, 0], L.J[k, 1], side * L.z), par)
                par = "%s%d" % (nm, k)
            legs[nm] = (L, side)
    tl = pl["tail"]
    par = tl["rides"]
    for k in range(len(tl["path"]) - 1):
        rig.add("tail%d" % k, tl["path"][k][:2], par)
        par = "tail%d" % k
    for side, sn in ((1, "L"), (-1, "R")):
        e = pl["ear"]
        rig.add("ear" + sn, (e["root"][0], e["root"][1], side * e["root"][2]), "head")
    rig.add("jaw", pl["jaw"]["hinge"], "head")
    rig.add("tongue", (pl["jaw"]["hinge"][0], pl["jaw"]["hinge"][1] - 0.30 * pl.get("size", 1.0)), "jaw")
    J = len(rig.names)
    parts = []

    # --- the skin of the trunk, neck and head
    K = np.array(pl["rings"], float)
    ss = np.array(pl["ss"], float)
    R = spline(K, ss)
    C = pl["C"]
    theta = -math.pi + 2 * math.pi * np.arange(C) / C
    P = ring_points(R, theta)
    if pl.get("sculpt"):
        P = pl["sculpt"](P, ss, theta)
    ctr = (R[:, 0:2] + R[:, 2:4]) / 2
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ctr, axis=0), axis=1))])
    ih = int(np.argmin(np.abs(ss - pl["s_head"])))
    Wr = np.zeros((len(ss), J))
    for n, f in pl["weights"].items():
        Wr[:, rig.i(n)] = f(ss)
    rows, uvs, Ws, welds, ats = [], [], [], [], []
    v = np.abs(theta) / math.pi
    for i in range(len(ss)):
        for key, on in (("body", i <= ih), ("head", i >= ih)):
            if on:
                a0, a1 = (arc[0], arc[ih]) if key == "body" else (arc[ih], arc[-1])
                rows.append(P[i])
                u_ = (ss[i] - ss[ih]) / (ss[-1] - ss[ih]) if key == "head" and pl.get("sculpt") else (arc[i] - a0) / (a1 - a0)
                uvs.append(reg_uv(pl["key"] + "_" + key, np.full(C, u_), v))
                Ws.append(Wr[i])
                welds.append(i)
                ats.append(np.stack([np.full(C, ss[i]), v], 1))
    body = grid_part("body", np.array(rows), np.array(uvs), np.array(Ws), wrap=True, cap0=True, cap1=True, attr=np.array(ats))
    w0 = np.array(welds)
    body.weld = np.where(np.arange(len(body.P)) < len(rows) * C, w0[np.minimum(np.arange(len(body.P)) // C, len(rows) - 1)] * C + np.arange(len(body.P)) % C, body.weld + 0)
    parts.append(body)
    pl["_skin"] = (R, ss, arc, ih, Wr)

    # --- legs
    for nm, (L, side) in legs.items():
        st = L.st
        sp = np.array(pl.get("leg_ss", LEG_SS))
        Q = spline(st, sp)
        path = np.stack([Q[:, 0], Q[:, 1], side * Q[:, 5]], 1)
        T = tube(path, Q[:, 2], Q[:, 3], Q[:, 4], L.C, side=side, n=pl.get("leg_n", 2.4))
        if pl.get("paw"):
            T = pl["paw"](T, Q, L, side)
        b = Q[:, 6]
        W = np.zeros((len(sp), J))
        W[:] = rig.w(L.rides)
        W[:, rig.i(nm + "0")] = 1.0
        hb = pl.get("leg_blend", 0.22)
        for k in range(1, L.nb + 1):
            W[:, rig.i("%s%d" % (nm, k))] = smoothstep(k - hb, k + hb, b)
        arcl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q[:, :2], axis=0), axis=1))])
        u = np.arange(L.C + 1) / L.C
        uv = np.stack([reg_uv(L.key, u, np.full(L.C + 1, a / arcl[-1])) for a in arcl])
        p = grid_part(nm, T, uv, W, wrap=True, seam=True, cap0=False, cap1=True, attr=np.stack([np.stack([np.full(L.C + 1, bb), u], 1) for bb in b]))
        p.blend = np.zeros(len(p.P))
        nr = len(sp) * (L.C + 1)
        p.blend[:nr] = np.repeat(smoothstep(pl["leg_root"][L.which][1], pl["leg_root"][L.which][0], b), L.C + 1)
        parts.append(p)

    # --- tail
    tp = np.array(tl["path"], float)
    sp = np.array(tl["sp"], float) if "sp" in tl else np.arange(0, len(tp) - 1 + 1e-9, tl.get("step", 0.5))
    Q = spline(tp, sp)
    if tl.get("round"):         # (a blunt, rounded tip over the last `round` of the path, not a spike)
        Q[:, 2:5] *= np.sqrt(1 - 0.93 * np.clip((sp - (len(tp) - 1 - tl["round"])) / tl["round"], 0, 1) ** 2)[:, None]
    T = tube(np.stack([Q[:, 0], Q[:, 1], 0 * Q[:, 0]], 1), Q[:, 2], Q[:, 3], Q[:, 4], tl["C"], n=2.0)
    W = np.zeros((len(sp), J))
    W[:] = rig.w(tl["rides"])
    for k in range(len(tp) - 1):
        W[:, rig.i("tail%d" % k)] = smoothstep(k - 0.5, k + 0.5, sp) if k else 1.0
    arcl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q[:, :2], axis=0), axis=1))])
    u = np.arange(tl["C"] + 1) / tl["C"]
    uv = np.stack([reg_uv(pl["key"] + "_tail", u, np.full(tl["C"] + 1, a / arcl[-1])) for a in arcl])
    p = grid_part("tail", T, uv, W, wrap=True, seam=True, cap1=True, attr=np.stack([np.stack([np.full(tl["C"] + 1, a), u], 1) for a in sp]))
    if tl.get("blend"):         # (the root is lit as the croup it grows from)
        p.blend = 0.8 * smoothstep(tl["blend"], 0.0, p.attr[:, 0])
    parts.append(p)

    # --- ears: a shell with a wall to it. Its back is a convex, furred surface, thick at the base where the
    # ear grows out of the skull (the first row is under the skin, and the lower rows are lit as the skull
    # is); its face is hollowed into a cup behind a rolled rim; it ends in a rounded tip.
    e = pl["ear"]
    EU = (0.62, 0.2, -0.2, -0.62)
    for side, sn in ((1, "L"), (-1, "R")):
        root = np.array([e["root"][0], e["root"][1], side * e["root"][2]])
        ax = unit(np.array([e["axis"][0], e["axis"][1], side * e["axis"][2]]))
        opn = np.array([e["open"][0], e["open"][1], side * e["open"][2]])
        opn = unit(opn - np.dot(opn, ax) * ax)
        turn = -1.0 if e.get("mirror") and side < 0 else 1.0      # (mirrored: the two ears wear the same picture, inner edge to inner edge)
        wd = np.cross(ax, opn) * turn
        rowsP, rowsUV, rowsA = [], [], []
        tt = np.array(e["tt"], float)
        c = root + ax * e["len"] * tt[0]
        d = ax.copy()
        uu = np.arange(11) / 10.0
        for k, t in enumerate(tt):
            if k:
                f0, f1 = e.get("fold_at", 0.6) - 0.15, e.get("fold_end", 1.0)
                bend = math.radians(e.get("fold", 0.0)) * (smoothstep(f0, f1, t) - smoothstep(f0, f1, tt[k - 1]))
                d = unit(d * math.cos(bend) + opn * math.sin(bend))
                c = c + d * e["len"] * (t - tt[k - 1])
            o = np.cross(wd, d) * turn      # the inside's facing here
            hw, rim, wall = e["hw"][k], e["rim"] * (1 - 0.4 * max(t, 0.0)), e["wall"][k]
            cup = e["cup"] * hw * (1 - 0.5 * max(t, 0.0))
            lean = e.get("lean", 0.0) * hw      # (the outer edge set further back than the inner: the ear opens forwards and outwards)
            inner = lambda u: c + wd * hw * u + o * (-cup * (1 - u * u) - lean * u)
            outer = lambda u: c + wd * hw * u * 0.97 + o * (-cup * (1 - u * u) - lean * u - rim - (wall - rim) * (1 - u * u) ** 0.8)
            edge = lambda u: c + wd * hw * u + o * (-lean * u - 0.5 * rim)
            rowsP.append([edge(1.0)] + [inner(u) for u in EU] + [edge(-1.0)] + [outer(-u) for u in EU])
            v = (t - tt[0]) / (tt[-1] - tt[0])
            rowsUV.append(reg_uv(pl["key"] + "_ear", uu, np.full(11, v)))
            rowsA.append(np.stack([np.full(11, t), uu], 1))
        W = np.tile(rig.w("ear" + sn), (len(tt), 1))
        p = grid_part("ear" + sn, np.array(rowsP), np.array(rowsUV), W, wrap=True, seam=True, cap1=True, attr=np.array(rowsA))
        if turn < 0:
            p.tris = p.tris[:, ::-1]
        p.blend = 0.85 * smoothstep(e.get("blend", 0.30), 0.0, p.attr[:, 0])
        parts.append(p)

    # --- the lower jaw and the tongue
    if "path" in pl["jaw"]:      # (else: a mouth sculpted shut with the head)
        jw = pl["jaw"]
        jp = np.array(jw["path"], float)
        sp = np.arange(0, len(jp) - 1 + 1e-9, 0.5)
        Q = spline(jp, sp)
        T = tube(np.stack([Q[:, 0], Q[:, 1], 0 * Q[:, 0]], 1), Q[:, 2], Q[:, 3], Q[:, 4], 8, n=2.6)
        W = np.tile(rig.w("jaw"), (len(sp), 1))
        u = np.arange(9) / 8
        uv = np.stack([reg_uv(pl["key"] + "_jaw", u * 0.72, np.full(9, a)) for a in np.linspace(0, 1, len(sp))])
        parts.append(grid_part("jaw", T, uv, W, wrap=True, seam=True, cap1=True))
        tg = np.array(jw["tongue"], float)
        sp = np.arange(0, len(tg) - 1 + 1e-9, 0.5)
        Q = spline(tg, sp)
        T = tube(np.stack([Q[:, 0], Q[:, 1], 0 * Q[:, 0]], 1), Q[:, 2], Q[:, 3], Q[:, 4], 6, n=2.0)
        W = np.tile(rig.w("tongue"), (len(sp), 1))
        W[:, rig.i("tongue")] = 1.0
        u = np.arange(7) / 6
        uv = np.stack([reg_uv(pl["key"] + "_jaw", 0.76 + u * 0.24, np.full(7, a)) for a in np.linspace(0, 1, len(sp))])
        parts.append(grid_part("tongue", T, uv, W, wrap=True, seam=True, cap1=True))

    m0 = Model(rig, parts)
    # --- eyes: a domed patch lying on the skin of the head
    extra = []
    b0, b1 = m0.span["body"]
    bt = m0.T[(m0.T[:, 0] >= b0) & (m0.T[:, 0] < b1)]
    for side, sn in ((1, "L"), (-1, "R")):
        ey = pl["eye"]
        c = np.array([ey["at"][0], ey["at"][1], side * ey["at"][2]])
        look = unit(np.array([ey["look"][0], ey["look"][1], side * ey["look"][2]]))
        up0 = np.array([ey["up"][0], ey["up"][1], side * ey["up"][2]])
        upv = unit(up0 - np.dot(up0, look) * look)
        rt = np.cross(upv, look) * side
        n_r, n_a = 3, 14 if "ball" in ey else 8
        pts, uvs = [], []
        hitc = ray_hit(m0.P, bt, c + look * 0.2, -look)
        for ir in range(n_r + 1):
            rr = ir / n_r
            for ia in range(n_a if ir else 1):
                a = 2 * math.pi * ia / n_a
                du, dv = rr * math.cos(a), rr * math.sin(a)
                o = c + rt * du * ey["hw"] + upv * dv * ey["hh"]
                h = ray_hit(m0.P, bt, o + look * 0.2, -look)
                if h is None:
                    h = hitc
                dome = ey["dome"] * (1 - rr * rr) + ey["off"] * (1.0 if ir < n_r else -0.6)
                pts.append(h + look * dome)
                uvs.append(reg_uv(pl["key"] + "_eye", 0.5 + 0.5 * du, 0.5 - 0.5 * dv * (0.84 if "ball" in ey else 1.0)))
        p = Part("eye" + sn)
        p.P, p.uv = pts, uvs
        p.W = [rig.w("head")] * len(pts)
        p.weld = list(range(len(pts)))
        tr = []
        ring = lambda ir, ia: 0 if ir == 0 else 1 + (ir - 1) * n_a + ia % n_a
        for ia in range(n_a):
            tr.append((0, ring(1, ia), ring(1, ia + 1)))
            for ir in range(1, n_r):
                tr += [(ring(ir, ia), ring(ir + 1, ia), ring(ir + 1, ia + 1)), (ring(ir, ia), ring(ir + 1, ia + 1), ring(ir, ia + 1))]
        p.tris = tr
        p.done()
        p.sheet = True
        if "ball" in ey:        # (an eyeball in its socket, not a patch on the skin)
            k_ = 0
            for ir in range(n_r + 1):
                for ia in range(n_a if ir else 1):
                    a = 2 * math.pi * ia / n_a
                    du, dv = ir / n_r * math.cos(a) * ey["hw"], ir / n_r * math.sin(a) * ey["hh"]
                    sink = 0.0010 if ir == n_r else 0.0      # (its rim well under the lids)
                    p.P[k_] = c + rt * du + upv * dv * 0.84 + look * (-sink + math.sqrt(max(ey["ball"] ** 2 - du * du - dv * dv, 0)) - ey["ball"])
                    k_ += 1
            extra.append(eye_lids(pl, rig, m0, bt, c, look, upv, rt, "lid" + sn))
        g = np.cross(p.P[p.tris[:, 1]] - p.P[p.tris[:, 0]], p.P[p.tris[:, 2]] - p.P[p.tris[:, 0]])
        if (g * look).sum() < 0:
            p.tris = p.tris[:, ::-1]
        extra.append(p)
    parts += extra
    if pl.get("cards"):
        m1 = Model(rig, parts)
        m1.pl = pl
        parts += pl["cards"](pl, rig, m1)
    m = Model(rig, parts)
    m.legs, m.pl = legs, pl
    fur = [p for p in parts if p.name == "fur"]
    m.card = fur[0].weld if fur else None      # (a lock's vertices: numbered by the quad strip they belong to, below)
    if fur:
        a, b = m.span["fur"]
        T = m.T[(m.T[:, 0] >= a) & (m.T[:, 0] < b)] - a
        lab = np.arange(b - a)
        for _ in range(4):
            for t in T:
                lab[t] = lab[t].min()
        m.card = np.unique(lab, return_inverse=True)[1]
    return m


def eye_lids(pl, rig, m0, bt, c, look, upv, rt, name):
    """The lids: a rim round an almond opening, from just off the eyeball out over the skin. The opening's
    inner corner is drawn down towards the nose."""
    ey, n = pl["eye"], 18
    rows = [[], [], [], []]
    for i in range(n):
        a = 2 * math.pi * i / n
        x, y = math.cos(a), math.sin(a)          # (x: +1 outwards)
        open_ = (0.50 if y > 0 else 0.68) * abs(y) ** 1.25 * (1 if y > 0 else -1)
        tilt = 0.24 * x - (0.12 if x < -0.8 else 0.0)
        for k, (g, lift) in enumerate(((0.95, 0.0003), (1.01, 0.0010), (1.14, 0.0004), (1.34, -0.0016))):
            du, dv = x * ey["hw"] * g, (open_ + tilt) * ey["hh"] * g + (g - 0.93) * y * ey["hh"] * 0.5
            o = c + rt * du + upv * dv
            on_ball = o + look * (math.sqrt(max(ey["ball"] ** 2 - min(du * du + dv * dv, 0.95 * ey["ball"] ** 2), 0)) - ey["ball"])
            h = ray_hit(m0.P, bt, o + look * 0.2, -look)
            h = on_ball if h is None else h
            t = (0.0, 0.20, 1.0, 1.0)[k]
            rows[k].append(on_ball * (1 - t) + h * t + look * lift)
    P = np.array(rows)
    uv = np.tile(reg_uv(pl["key"] + "_eye", 0.03, 0.03), (4, n, 1))
    p = grid_part(name, P, uv, np.tile(rig.w("head"), (4, 1)), wrap=True, flip=look)
    p.blend = np.repeat([0.0, 0.35, 0.90, 1.0], n)       # (lit as the face they lie on)
    return p


def ray_hit(P, T, o, d):
    """Where the ray from o along d first meets the triangles T of P (None if it misses)."""
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    e1, e2 = b - a, c - a
    h = np.cross(d, e2)
    det = (e1 * h).sum(1)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - a
    u = (s * h).sum(1) * inv
    q = np.cross(s, e1)
    v = (q * d).sum(1) * inv
    t = (e2 * q).sum(1) * inv
    hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0)
    if not hit.any():
        return None
    return o + d * t[hit].min()


# ----------------------------------------------------------------------------------------------
# a pose
# ----------------------------------------------------------------------------------------------
def solve(m, spec, diag=None):
    """The joints' angles and the root's place for a pose: spec = dict(lift, pitch, j = {joint: (pitch,
    yaw, roll)}, legs = {FL, FR, HL, HR: command}); a leg's command:
       ("stand", dx)                 the paw flat on the ground, dx ahead of where it stands at rest
       ("air", dx, dy, curl, extra)  the knuckles dx ahead of and dy above where they are at rest, the
                                     paw curled back by curl; extra: turns added to the bones
       ("fk", turns, paw)            the bones turned outright (degrees from rest), the paw's own turn"""
    pl, rig = m.pl, m.rig
    ang = {k: tuple(v) for k, v in spec.get("j", {}).items()}
    root = (pl["root"], spec.get("pitch", 0.0), spec.get("lift", 0.0))
    for nm, (L, side) in m.legs.items():
        cmd = spec["legs"][nm]
        piv = np.array([[L.J[0, 0], L.J[0, 1], side * L.z], [L.J[0, 0] + 1, L.J[0, 1], side * L.z]])
        q = pose_points(rig, piv, np.tile(rig.w(L.rides), (2, 1)), ang, root)
        alpha = math.degrees(math.atan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0]))
        kn = L.J[-1]
        if cmd[0] == "fk":
            d = np.asarray(cmd[1], float)
            paw = cmd[2] if len(cmd) > 2 else 0.0
            miss = 0.0
        else:
            if cmd[0] == "stand":
                tgt, extra, flat = np.array([kn[0] + cmd[1], kn[1]]), (cmd[2] if len(cmd) > 2 else None), True
            else:
                tgt, extra, flat = np.array([kn[0] + cmd[1], kn[1] + cmd[2]]), (cmd[4] if len(cmd) > 4 else None), False
            v = rot2(tgt - q[0, :2], -alpha)
            d, miss = L.reach(v, extra)
            lie = -alpha - d[-1]            # the paw's turn that lays it flat on the ground
            if flat:
                paw = lie + (cmd[3] if len(cmd) > 3 else 0.0)
            else:
                curl, wgt = cmd[3]
                paw = lie * (1 - wgt) + curl * wgt
        if diag is not None:
            diag[nm] = miss
        prev = 0.0
        for k in range(L.nb):
            ang["%s%d" % (nm, k)] = (d[k] - prev, 0.0, spec.get("splay", {}).get(nm, 0.0) if k == 0 else 0.0)
            prev = d[k]
        ang["%s%d" % (nm, L.nb)] = (paw, 0.0, 0.0)
    return ang, root


def pose_model(m, spec, diag=None):
    if spec.get("settle"):      # sitting: the trunk let down until the hindquarters rest on the ground
        spec = dict(spec, lift=0.0)
        ang, root = solve(m, spec)
        P = pose_points(m.rig, m.P, m.W, ang, root)
        hind = np.ones(len(P), bool)
        for n in ("FL", "FR"):
            hind[m.span[n][0]:m.span[n][1]] = False
        hind[m.span["tail"][0]:] = False
        spec["lift"] = -float(P[hind, 1].min())
    ang, root = solve(m, spec, diag)
    P, N = m.posed(ang, root)
    def locks_up(P):         # (a lock that would lie in the ground is lifted whole)
        if "fur" in m.span:
            a, b = m.span["fur"]
            low = np.full(int(m.card.max()) + 1, np.inf)
            np.minimum.at(low, m.card, P[a:b, 1])
            P[a:b, 1] += np.maximum(0.0015 - low, 0.0)[m.card]
    if spec.get("floor"):
        locks_up(P)
        P[:, 1] = np.maximum(P[:, 1], 0.0015)
    if not spec.get("ground", True):        # a stride's frame: the toes press flat as the paw rolls off them, and go no lower
        for n in m.legs:
            a, b = m.span[n]
            P[a:b, 1] = np.maximum(P[a:b, 1], 0.0)
        locks_up(P)
    if spec.get("ground", True):
        a = m.span["fur"][0] if "fur" in m.span else len(P)
        P = P - np.array([0.0, P[:a, 1].min(), 0.0])
        locks_up(P)
    return P, N


# ----------------------------------------------------------------------------------------------
# the atlas's regions (x0, y0, x1, y1). A body, a head: u from the rear to the front, v from the back
# line (top) round one side to the belly line (both sides wear the same picture); a leg, a tail: u round
# (behind, inside, ahead, outside), v down to the tip; an ear: the inside on the left half, the root at
# the top; a jaw: its skin on the left 72 %, the tongue on the right; tufts: the roots at the top.
# ----------------------------------------------------------------------------------------------
REG.update({
    "collie_body": (0, 0, 600, 270), "collie_head": (600, 0, 850, 270), "collie_F": (850, 0, 934, 300), "collie_H": (934, 0, 1024, 300),
    "tuftL_black": (0, 270, 360, 440), "tuftL_white": (360, 270, 720, 440),
    "collie_tail": (720, 270, 790, 440), "collie_eye": (790, 270, 850, 330), "collie_jaw": (790, 330, 850, 440),
    "collie_ear": (850, 300, 960, 410),
    "tuftS_black": (0, 440, 300, 560), "tuftS_white": (300, 440, 600, 560), "whisker": (600, 440, 896, 520),
    "trailcat_body": (0, 560, 520, 780), "trailcat_head": (520, 560, 1016, 828),
    "trailcat_F": (440, 850, 540, 1014), "trailcat_H": (544, 850, 664, 1014), "trailcat_tail": (668, 850, 796, 1014),
    "tuft_catblack": (0, 780, 250, 880),
    "tuft_catwhite": (0, 880, 250, 980), "trailcat_ear": (800, 850, 1012, 1012), "trailcat_jaw": (350, 880, 430, 960),
    "trailcat_eye": (252, 882, 346, 976),
})
TUFT_VARIANTS = {"tuftL_black": 6, "tuftL_white": 6, "tuftS_black": 6, "tuftS_white": 6,
                 "tuft_catblack": 5, "tuft_catwhite": 5}


# ----------------------------------------------------------------------------------------------
# the Border collie
# ----------------------------------------------------------------------------------------------
class HeadFrame:
    """A head is drawn in its own frame: d forward along the muzzle from the poll, n up from it; k: its
    size (everything given in the frame is multiplied by it)."""

    def __init__(self, poll, tilt, k=1.0):
        self.o = np.array(poll, float)
        self.a = rot2(np.array([1.0, 0.0]), tilt)
        self.n = np.array([-self.a[1], self.a[0]])
        self.k = k

    def __call__(self, d, n, z=None):
        p = self.o + (self.a * d + self.n * n) * self.k
        return (float(p[0]), float(p[1])) if z is None else (float(p[0]), float(p[1]), z * self.k)

    def v(self, d, n, z):
        """A direction."""
        p = self.a * d + self.n * n
        return (float(p[0]), float(p[1]), z)

    def ring(self, dt, nt, db, nb, w, *rest):
        return self(dt, nt) + self(db, nb) + (w * self.k,) + tuple(rest)

    def st(self, d, n, *rest):
        return self(d, n) + tuple(r * self.k for r in rest)

    def local(self, X, Y):
        """Where a point is in the frame: (forward, up)."""
        return (((X - self.o[0]) * self.a[0] + (Y - self.o[1]) * self.a[1]) / self.k, ((X - self.o[0]) * self.n[0] + (Y - self.o[1]) * self.n[1]) / self.k)


def collie_plan():
    pl = dict(key="collie", C=20, size=1.0, root=(0.0, 0.40))
    hf = pl["hf"] = HeadFrame((0.352, 0.652), -17.0)
    # (the skin is the coat's outside, not the dog's: a rough-coated collie is a third deeper through the
    #  neck and chest than the dog under it)
    #               back line      belly line     half   widest  square
    #               x       y      x       y      width  at      above below
    pl["rings"] = [
        (-0.338, 0.418, -0.336, 0.380, 0.018, 0.50, 2.0, 2.0),   # 0  under the tail
        (-0.337, 0.468, -0.328, 0.300, 0.070, 0.55, 2.2, 2.2),   # 1
        (-0.302, 0.503, -0.288, 0.268, 0.096, 0.55, 2.3, 2.3),   # 2  croup
        (-0.240, 0.518, -0.225, 0.292, 0.106, 0.57, 2.3, 2.2),   # 3  hips
        (-0.160, 0.519, -0.150, 0.300, 0.098, 0.58, 2.3, 2.1),   # 4  loin
        (-0.070, 0.519, -0.070, 0.276, 0.110, 0.57, 2.3, 2.1),   # 5
        (0.020, 0.521, 0.020, 0.244, 0.122, 0.57, 2.3, 2.0),     # 6  ribs
        (0.100, 0.528, 0.110, 0.222, 0.126, 0.57, 2.3, 1.9),     # 7  the deep of the chest
        (0.170, 0.543, 0.215, 0.222, 0.120, 0.57, 2.2, 1.9),     # 8  withers
        (0.210, 0.566, 0.300, 0.262, 0.116, 0.55, 2.2, 2.0),     # 9  neck base, forechest
        (0.243, 0.598, 0.352, 0.335, 0.110, 0.52, 2.1, 2.0),     # 10 the ruff
        (0.278, 0.634, 0.384, 0.412, 0.100, 0.50, 2.0, 2.0),     # 11 neck
        (0.310, 0.664, 0.398, 0.482, 0.088, 0.50, 2.0, 2.0),     # 12
        hf.ring(-0.014, 0.040, 0.026, -0.100, 0.078, 0.50, 2.0, 2.0),    # 13 throat
        hf.ring(0.012, 0.050, 0.042, -0.092, 0.076, 0.50, 2.1, 2.0),     # 14 occiput
        hf.ring(0.042, 0.058, 0.060, -0.084, 0.077, 0.52, 2.8, 2.0),     # 15 between the ears
        hf.ring(0.074, 0.056, 0.080, -0.076, 0.072, 0.54, 2.8, 2.1),     # 16 brow
        hf.ring(0.100, 0.044, 0.098, -0.066, 0.060, 0.54, 2.4, 2.3),     # 17 eyes
        hf.ring(0.118, 0.022, 0.115, -0.050, 0.047, 0.50, 2.5, 2.8),     # 18 stop
        hf.ring(0.132, 0.014, 0.130, -0.040, 0.042, 0.45, 2.6, 3.2),     # 19 muzzle
        hf.ring(0.156, 0.010, 0.156, -0.038, 0.039, 0.45, 2.6, 3.2),     # 20
        hf.ring(0.180, 0.006, 0.180, -0.036, 0.035, 0.45, 2.6, 3.0),     # 21
        hf.ring(0.196, 0.002, 0.196, -0.033, 0.031, 0.48, 2.6, 2.8),     # 22 nose
        hf.ring(0.206, -0.003, 0.206, -0.026, 0.019, 0.50, 2.3, 2.3),    # 23
    ]
    pl["ss"] = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5, 13, 13.5,
                14, 14.5, 15, 15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19, 19.5, 20, 21, 22, 22.5, 23]
    pl["s_head"] = 13.5
    pl["joints"] = [("lum1", (-0.06, 0.47), None), ("lum2", (-0.18, 0.47), "lum1"), ("thx", (0.04, 0.46), None),
                    ("nk0", (0.21, 0.47), "thx"), ("nk1", (0.29, 0.55), "nk0"), ("head", hf(0.015, -0.02), "nk1")]
    pl["weights"] = {"lum1": lambda s: smoothstep(5.8, 4.4, s), "lum2": lambda s: smoothstep(4.6, 3.2, s),
                     "thx": lambda s: smoothstep(5.6, 7.4, s), "nk0": lambda s: smoothstep(8.3, 10.3, s),
                     "nk1": lambda s: smoothstep(10.4, 12.4, s), "head": lambda s: smoothstep(12.2, 13.8, s)}
    F = Leg("F", [(0.165, 0.475), (0.262, 0.350), (0.150, 0.265), (0.165, 0.100), (0.178, 0.036)],
            tuck=(8, -22, 55, -40), ext=(-12, 40, -6, 12), z=0.072, rides="thx", key="collie_F",
            # (round 3: the point of the elbow, a forearm that is muscle above and bone and sinew below, the
            #  knob of the wrist with its pad behind, a slighter sloping pastern)
            stations=[(0.200, 0.445, 0.030, 0.030, 0.020, 0.064, 0.30), (0.215, 0.385, 0.058, 0.058, 0.036, 0.074, 0.75),
                      (0.200, 0.320, 0.060, 0.066, 0.038, 0.080, 1.40), (0.170, 0.268, 0.038, 0.054, 0.031, 0.082, 2.00),
                      (0.166, 0.238, 0.031, 0.036, 0.026, 0.081, 2.16), (0.165, 0.200, 0.026, 0.028, 0.022, 0.080, 2.39),
                      (0.165, 0.150, 0.020, 0.021, 0.018, 0.079, 2.70), (0.165, 0.120, 0.0175, 0.018, 0.0165, 0.078, 2.88),
                      (0.166, 0.100, 0.020, 0.022, 0.019, 0.078, 3.00), (0.169, 0.082, 0.017, 0.021, 0.0175, 0.078, 3.28),
                      (0.174, 0.058, 0.016, 0.0165, 0.0175, 0.078, 3.65),
                      (0.180, 0.037, 0.018, 0.020, 0.021, 0.078, 4.00), (0.198, 0.023, 0.020, 0.023, 0.028, 0.078, 4.40),
                      (0.220, 0.017, 0.016, 0.017, 0.026, 0.078, 4.75), (0.236, 0.012, 0.008, 0.011, 0.015, 0.078, 5.00)])
    H = Leg("H", [(-0.255, 0.400), (-0.185, 0.255), (-0.345, 0.130), (-0.332, 0.036)],
            tuck=(30, -45, 45), ext=(-22, 42, -16), z=0.066, rides="lum2", key="collie_H",
            stations=[(-0.250, 0.455, 0.040, 0.040, 0.020, 0.052, 0.00), (-0.240, 0.385, 0.078, 0.084, 0.042, 0.062, 0.30),
                      # (round 3: the stifle forward, the second thigh narrowing to the hamstring, the point of the
                      #  hock standing back of it, a straight slight cannon under it)
                      (-0.228, 0.315, 0.076, 0.082, 0.045, 0.068, 0.62), (-0.218, 0.256, 0.058, 0.068, 0.038, 0.072, 1.00),
                      (-0.240, 0.228, 0.046, 0.050, 0.034, 0.073, 1.20), (-0.268, 0.198, 0.036, 0.038, 0.029, 0.074, 1.45),
                      (-0.298, 0.168, 0.027, 0.027, 0.022, 0.074, 1.70), (-0.322, 0.146, 0.021, 0.022, 0.016, 0.074, 1.88),
                      (-0.336, 0.128, 0.021, 0.030, 0.019, 0.074, 2.00), (-0.337, 0.108, 0.018, 0.021, 0.017, 0.074, 2.22),
                      (-0.336, 0.075, 0.016, 0.017, 0.016, 0.074, 2.60),
                      (-0.333, 0.038, 0.019, 0.021, 0.022, 0.074, 3.00), (-0.314, 0.024, 0.021, 0.024, 0.029, 0.074, 3.40),
                      (-0.291, 0.018, 0.017, 0.018, 0.027, 0.074, 3.75), (-0.274, 0.013, 0.009, 0.012, 0.015, 0.074, 4.00)])
    for L, b0 in ((F, 2.2), (H, 1.7)):          # (below the elbow and the hock: bone, sinew and a short dense coat)
        k = 1 + 0.30 * smoothstep(b0 - 0.6, b0 + 0.4, L.st[:, 6]) * smoothstep(L.nb + 0.2, L.nb - 0.3, L.st[:, 6])
        paw = L.st[:, 6] >= L.nb - 1e-6         # (round 3: the leg above the paw is drawn at its own size)
        L.st[:, 2:5] *= np.where(paw, k, 1.0)[:, None]
        L.st[paw, 2] *= 1.18                    # (the paw: a compact oval, deeper and broader than the pastern)
        L.st[paw, 4] *= 1.16
    pl["leg_ss"] = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10, 11, 11.5, 12, 12.5, 13, 13.5, 14]
    pl["legs"] = {"F": F, "H": H}
    pl["leg_root"] = {"F": (0.4, 2.0), "H": (0.1, 1.0)}     # the normals are the trunk's above the first, the leg's own below the second
    pl["tail"] = dict(rides="lum2", C=6, step=1.0, path=[(-0.322, 0.460, 0.028, 0.028, 0.026), (-0.364, 0.398, 0.034, 0.040, 0.030),
                                                         (-0.386, 0.320, 0.036, 0.046, 0.032), (-0.394, 0.240, 0.034, 0.046, 0.030),
                                                         (-0.388, 0.178, 0.028, 0.040, 0.026), (-0.372, 0.132, 0.016, 0.024, 0.016),
                                                         (-0.356, 0.112, 0.004, 0.004, 0.004)])
    # the ears: set wide on the corners of the skull, pricked, the top third tipped over forwards
    pl["ear"] = dict(root=hf(0.026, 0.030, 0.054), axis=hf.v(-0.20, 0.82, 0.50), open=hf.v(0.90, 0.12, 0.42), len=0.098,
                     tt=[-0.10, 0, 0.15, 0.32, 0.48, 0.60, 0.70, 0.80, 0.91, 1.0], hw=[0.043, 0.042, 0.040, 0.036, 0.032, 0.0290, 0.0260, 0.022, 0.015, 0.006],
                     wall=[0.016, 0.015, 0.012, 0.009, 0.007, 0.006, 0.005, 0.004, 0.003, 0.0025], rim=0.0022, cup=0.24, lean=0.15,
                     fold=158.0, fold_at=0.57, fold_end=0.80)
    pl["jaw"] = dict(hinge=hf(0.072, -0.032),
                     path=[hf.st(0.082, -0.054, 0.010, 0.024, 0.038), hf.st(0.110, -0.051, 0.010, 0.022, 0.036), hf.st(0.140, -0.048, 0.008, 0.019, 0.032),
                           hf.st(0.168, -0.045, 0.007, 0.015, 0.027), hf.st(0.187, -0.043, 0.004, 0.008, 0.016)],
                     tongue=[hf.st(0.105, -0.038, 0.003, 0.003, 0.017), hf.st(0.135, -0.037, 0.003, 0.003, 0.019), hf.st(0.165, -0.036, 0.003, 0.003, 0.018),
                             hf.st(0.182, -0.036, 0.002, 0.002, 0.011)])
    pl["cards"] = collie_cards
    pl["eye"] = dict(at=hf(0.104, 0.018, 0.040), look=hf.v(0.72, 0.22, 0.66), up=hf.v(-0.15, 1.0, 0.0), hw=0.0135, hh=0.0100, dome=0.0025, off=0.0012)
    pl["nostril"] = hf(0.200, -0.008, 0.012)
    return pl


# The cat's tail at rest (x, y, radius ahead, behind, across): it leaves the croup going back and down, hangs
# in an arc and lifts again in its last third; thick with fur where it grows from, a little slighter to the end.
CAT_TAIL = [(-0.188, 0.268, 0.0270, 0.0270, 0.0270), (-0.232, 0.250, 0.0245, 0.0245, 0.0245), (-0.274, 0.220, 0.0230, 0.0230, 0.0230),
            (-0.312, 0.184, 0.0220, 0.0220, 0.0220), (-0.350, 0.152, 0.0205, 0.0205, 0.0205), (-0.394, 0.134, 0.0180, 0.0180, 0.0180),
            (-0.436, 0.140, 0.0130, 0.0130, 0.0130)]


def tail_pitch(path, elev):
    """The tail's joints' pitches that lay its bones at the elevations elev (degrees above the horizontal,
    pointing back), whatever its shape at rest."""
    d = np.diff(np.asarray(path, float)[:, :2], axis=0)
    tot = np.degrees(np.arctan2(d[:, 1], -d[:, 0])) - np.asarray(elev, float)
    return [float(v) for v in np.diff(np.concatenate([[0.0], tot]))]


def ell(p, c, r):
    """A signed distance (near enough, close to its skin) to an ellipsoid."""
    q = (p - np.asarray(c, float)) / np.asarray(r, float)
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / np.asarray(r, float), axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def cone(p, a, b, ra, rb):
    """... to a round-ended cone from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    h = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - a - h[..., None] * (b - a), axis=-1) - (ra + (rb - ra) * h)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def cat_face(p):
    """The cat's head, sculpted: p (d forward, n up, z to the side; the head frame's own units, metres
    before its scale). Returns the signed distances to the whole and to what the painter must find on it."""
    p = np.array(p, float)
    p[..., 2] = np.abs(p[..., 2])
    # (the muzzle was sculpted short: below the eyes, all that lies ahead of them is drawn out by 9 mm)
    out_ = 0.777 + 0.223 * smoothstep(-0.007, 0.009, p[..., 1])
    p[..., 0] = np.where(p[..., 0] > 0.058, 0.058 + (p[..., 0] - 0.058) * out_, p[..., 0])
    # the skull, the cheeks' muscles and fur, the throat, the neck going back from it
    d = ell(p, (0.020, 0.002, 0.0), (0.045, 0.038, 0.044))
    d = smin(d, ell(p, (0.008, 0.0140, 0.0), (0.038, 0.0250, 0.0465)), 0.020)       # (flat across the crown: the ears stand on its corners)
    d = smin(d, ell(p, (0.034, -0.012, 0.0270), (0.028, 0.027, 0.0250)), 0.016)
    d = smin(d, ell(p, (0.024, -0.026, 0.0), (0.038, 0.026, 0.034)), 0.014)
    d = smin(d, ell(p, (-0.010, -0.016, 0.0), (0.034, 0.040, 0.045)), 0.014)
    # the face's plane between the eyes, the temples behind them, the brows over them
    d = smin(d, ell(p, (0.046, 0.010, 0.0), (0.0185, 0.028, 0.028)), 0.012)
    d = smin(d, ell(p, (0.040, 0.010, 0.0250), (0.0190, 0.0230, 0.0190)), 0.012)
    d = smin(d, ell(p, (0.0540, 0.0205, 0.0190), (0.0090, 0.0060, 0.0130)), 0.010)
    # the cheek runs into the muzzle in one full line: flesh from the cheekbone to the whisker pads
    d = smin(d, cone(p, (0.0420, -0.0150, 0.0230), (0.0690, -0.0215, 0.0110), 0.0190, 0.0125), 0.012)
    # the bridge of the nose, broad and nearly straight from the brow, with a slight stop
    d = smin(d, cone(p, (0.0560, 0.0120, 0.0), (0.0830, -0.0118, 0.0), 0.0112, 0.0080), 0.0110)
    # the muzzle: a body to it, a pad each side of the lip's cleft
    d = smin(d, ell(p, (0.0670, -0.0205, 0.0), (0.0170, 0.0150, 0.0230)), 0.010)
    pads = ell(p, (0.0765, -0.0245, 0.0094), (0.0125, 0.0100, 0.0128))
    chin = ell(p, (0.0735, -0.0385, 0.0), (0.0130, 0.0092, 0.0145))
    lower = smin(d, chin, 0.0100)
    d = smin(lower, pads, 0.0040)
    # the sockets, let into it no deeper than the lids need
    d = smax(d, -ell(p, (0.0712, 0.0050, 0.0242), (0.0092, 0.0112, 0.0168)), 0.0035)
    # the nose's leather: broad above, narrowing to the cleft; the nostrils curl into its sides
    nw = np.interp(p[..., 1], [-0.0245, -0.0200, -0.0160, -0.0120], [0.0018, 0.0052, 0.0080, 0.0068])
    q = p.copy()
    q[..., 2] = q[..., 2] * 0.0070 / nw
    nose = ell(q, (0.0862, -0.0170, 0.0), (0.0058, 0.0064, 0.0070))
    d = smin(d, nose, 0.0016)
    nostril = ell(p, (0.0914, -0.0184, 0.0043), (0.0036, 0.0010, 0.0014))
    nostril = np.minimum(nostril, ell(p, (0.0892, -0.0172, 0.0066), (0.0036, 0.0008, 0.0018)))
    d = smax(d, -nostril, 0.0010)
    return dict(all=d, pads=pads, chin=chin, nose=nose, nostril=nostril)


# the sculpted head is laid out round a centre inside it: a row of the skin at each angle from the pole,
# which comes out at the tip of the nose, so that the skin is finest where the face is
FACE_C, FACE_POLE = np.array([0.042, -0.007]), np.array([0.1012, -0.0170])
FACE_PHI = [118, 110, 101, 92, 84, 76, 69, 62, 56, 50.5, 45.5, 41, 37, 33.5, 30, 27, 24, 21, 18.3, 15.8, 13.5, 11.4, 9.6, 8.0, 6.6, 5.3, 4.1, 3.0, 1.9, 0.8]
FACE_S = [13.5 + 7.5 * (1 - f / 118.0) for f in FACE_PHI]


def cat_sculpt(hf):
    a = unit(FACE_POLE - FACE_C)
    b = np.array([-a[1], a[0]])

    def f(P, ss, theta):
        P = P.copy()
        i0 = int(np.argmin(np.abs(ss - 13.5)))
        back = 1.10 + 0.20 * np.cos(theta)              # (the first row leans as the neck's rings do)
        for i in range(i0, len(ss)):
            phi = np.radians((1 - (ss[i] - 13.5) / 7.5) * 118.0) * (1 + (back - 1) * smoothstep(60, 118, (1 - (ss[i] - 13.5) / 7.5) * 118.0))
            dn = np.cos(phi)[:, None] * a + (np.sin(phi) * np.cos(theta))[:, None] * b
            D = np.stack([dn[:, 0], dn[:, 1], np.sin(phi) * np.sin(theta)], -1)
            t = np.linspace(0.115, 0.005, 840)
            O = np.array([FACE_C[0], FACE_C[1], 0.0])
            v = cat_face(O + t[:, None, None] * D[None])["all"]
            k = np.maximum((v < 0).argmax(0), 1)
            j = np.arange(len(theta))
            v0, v1 = v[k - 1, j], v[k, j]
            tt = t[k - 1] + (t[k] - t[k - 1]) * v0 / (v0 - v1)
            q = O + tt[:, None] * D
            xy = np.array([hf(float(d_), float(n_)) for d_, n_ in q[:, :2]])
            P[i, :, 0], P[i, :, 1], P[i, :, 2] = xy[:, 0], xy[:, 1], q[:, 2] * hf.k
        return P
    return f


def cat_plan():
    pl = dict(key="trailcat", C=36, size=0.45, root=(0.0, 0.22), leg_n=2.0)
    hf = pl["hf"] = HeadFrame((0.156, 0.311), 5.0, 1.17)
    hk = hf.k
    pl["rings"] = [
        (-0.200, 0.250, -0.198, 0.222, 0.012, 0.50, 2.0, 2.0),   # 0  under the tail
        (-0.196, 0.272, -0.184, 0.196, 0.036, 0.55, 2.1, 2.1),   # 1
        (-0.170, 0.293, -0.158, 0.164, 0.053, 0.56, 2.2, 2.2),   # 2  croup
        (-0.128, 0.302, -0.122, 0.142, 0.060, 0.58, 2.2, 2.1),   # 3  hips: higher than the shoulders
        (-0.080, 0.300, -0.078, 0.138, 0.056, 0.60, 2.2, 2.0),   # 4  loin, the loose skin of the belly
        (-0.030, 0.297, -0.030, 0.132, 0.060, 0.58, 2.2, 2.0),   # 5
        (0.020, 0.294, 0.022, 0.124, 0.064, 0.56, 2.2, 2.0),     # 6  ribs
        (0.065, 0.294, 0.072, 0.120, 0.065, 0.55, 2.2, 1.9),     # 7
        (0.098, 0.299, 0.122, 0.126, 0.062, 0.54, 2.1, 1.9),     # 8  withers: the shoulder blades' tops
        (0.116, 0.307, 0.153, 0.150, 0.059, 0.52, 2.1, 2.0),     # 9  neck base
        (0.128, 0.317, 0.164, 0.182, 0.057, 0.50, 2.0, 2.0),     # 10
        (0.137, 0.327, 0.167, 0.208, 0.055, 0.50, 2.0, 2.0),     # 11
        (0.144, 0.336, 0.166, 0.228, 0.053, 0.50, 2.0, 2.0),     # 12 (round 3: the nape and the throat each one line into the skull)
        hf.ring(-0.008, 0.025, 0.014, -0.055, 0.045, 0.50, 2.0, 2.0),    # 13 throat
        hf.ring(0.008, 0.032, 0.021, -0.052, 0.049, 0.50, 2.1, 2.0),     # 14 occiput
        hf.ring(0.027, 0.038, 0.034, -0.051, 0.053, 0.48, 2.3, 2.0),     # 15 between the ears
        hf.ring(0.046, 0.036, 0.050, -0.047, 0.053, 0.45, 2.3, 2.1),     # 16 brow, cheeks
        hf.ring(0.060, 0.029, 0.061, -0.041, 0.047, 0.45, 2.2, 2.2),     # 17 eyes
        hf.ring(0.070, 0.017, 0.070, -0.031, 0.034, 0.40, 2.2, 2.6),     # 18 stop
        hf.ring(0.077, 0.008, 0.078, -0.026, 0.026, 0.36, 2.2, 2.8),     # 19 whisker pads
        hf.ring(0.084, 0.001, 0.084, -0.021, 0.018, 0.42, 2.2, 2.6),     # 20 nose
        hf.ring(0.087, -0.005, 0.087, -0.013, 0.006, 0.50, 2.0, 2.0),    # 21
    ]
    pl["ss"] = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5] + FACE_S
    pl["sculpt"] = cat_sculpt(hf)
    pl["s_head"] = 13.5
    # (nky: the neck's twist, an even turn of each ring on the last from the withers to the skull about the
    #  neck's own middle: the cat looks back over its shoulder without its skin folding)
    pl["joints"] = [("lum1", (-0.03, 0.25), None), ("lum2", (-0.09, 0.25), "lum1"), ("thx", (0.03, 0.245), None), ("nky", (0.140, 0.265), "thx"),
                    ("nk0", (0.122, 0.25), "nky"), ("nk1", (0.144, 0.287), "nk0"), ("head", hf(0.008, -0.008), "nk1")]
    pl["weights"] = {"lum1": lambda s: smoothstep(5.8, 4.4, s), "lum2": lambda s: smoothstep(4.6, 3.2, s),
                     "thx": lambda s: smoothstep(5.6, 7.4, s), "nky": lambda s: np.clip((s - 8.2) / 5.8, 0.0, 1.0), "nk0": lambda s: smoothstep(8.3, 10.3, s),
                     "nk1": lambda s: smoothstep(10.4, 12.4, s), "head": lambda s: smoothstep(11.8, 14.0, s)}
    F = Leg("F", [(0.095, 0.245), (0.135, 0.185), (0.085, 0.150), (0.095, 0.045), (0.100, 0.016)],
            tuck=(8, -22, 55, -40), ext=(-12, 40, -6, 12), z=0.033, rides="thx", key="trailcat_F",
            stations=[(0.110, 0.235, 0.016, 0.016, 0.010, 0.030, 0.30), (0.118, 0.205, 0.028, 0.028, 0.017, 0.036, 0.75),
                      (0.110, 0.175, 0.028, 0.030, 0.018, 0.038, 1.40), (0.094, 0.150, 0.019, 0.023, 0.015, 0.038, 2.00),
                      (0.092, 0.120, 0.014, 0.016, 0.013, 0.037, 2.30), (0.094, 0.085, 0.011, 0.012, 0.011, 0.036, 2.67),
                      (0.096, 0.048, 0.010, 0.011, 0.011, 0.036, 3.00), (0.098, 0.030, 0.009, 0.010, 0.011, 0.036, 3.55),
                      (0.102, 0.017, 0.010, 0.012, 0.013, 0.036, 4.00), (0.112, 0.011, 0.010, 0.011, 0.016, 0.036, 4.40),
                      (0.124, 0.008, 0.008, 0.008, 0.015, 0.036, 4.75), (0.133, 0.006, 0.004, 0.006, 0.008, 0.036, 5.00)])
    H = Leg("H", [(-0.135, 0.225), (-0.085, 0.150), (-0.185, 0.080), (-0.175, 0.016)],
            tuck=(30, -45, 45), ext=(-22, 42, -16), z=0.036, rides="lum2", key="trailcat_H",
            stations=[(-0.135, 0.262, 0.020, 0.020, 0.010, 0.028, 0.00), (-0.128, 0.225, 0.040, 0.042, 0.020, 0.034, 0.30),
                      (-0.120, 0.185, 0.038, 0.042, 0.022, 0.038, 0.62), (-0.108, 0.150, 0.026, 0.036, 0.019, 0.040, 1.00),
                      (-0.135, 0.120, 0.018, 0.022, 0.015, 0.040, 1.40), (-0.161, 0.097, 0.013, 0.013, 0.012, 0.040, 1.75),
                      (-0.175, 0.078, 0.012, 0.010, 0.011, 0.040, 2.00), (-0.178, 0.050, 0.009, 0.010, 0.010, 0.040, 2.50),
                      (-0.176, 0.018, 0.010, 0.012, 0.013, 0.040, 3.00), (-0.165, 0.011, 0.010, 0.011, 0.016, 0.040, 3.40),
                      (-0.153, 0.008, 0.008, 0.008, 0.015, 0.040, 3.75), (-0.144, 0.006, 0.004, 0.006, 0.008, 0.040, 4.00)])
    # (a cat's legs are thick under their fur: the forearm 3 cm through, the thigh a broad flat mass lying on the flank)
    pl["rings"] = [r[:6] + (min(r[6], 2.0), min(r[7], 1.9)) if i < 13 else r for i, r in enumerate(pl["rings"])]     # (a round barrel, not a box)
    F.st[:, 2:5] *= (1.02 + 0.36 * smoothstep(1.2, 2.4, F.st[:, 6]) - 0.14 * smoothstep(3.8, 4.1, F.st[:, 6]))[:, None]
    H.st[:, 2:5] *= (1.08 + 0.36 * smoothstep(1.0, 1.8, H.st[:, 6]) - 0.12 * smoothstep(2.8, 3.1, H.st[:, 6]))[:, None]
    H.st[1:4, 2] += np.array([0.022, 0.018, 0.007])
    H.st[1:4, 3] += np.array([0.006, 0.006, 0.003])
    H.st[2:6, 2] += np.array([0.004, 0.012, 0.011, 0.004])      # (the back of the thigh carries down into the shank)
    H.st[1:4, 4] += np.array([0.007, 0.006, 0.003])
    F.st[1:4, 2:4] += np.array([0.006, 0.007, 0.004])[:, None]
    F.st[1:4, 4] += np.array([0.003, 0.004, 0.002])
    pl["legs"] = {"F": F, "H": H}
    pl["leg_root"] = {"F": (0.4, 2.0), "H": (0.1, 1.0)}
    pl["tail"] = dict(rides="lum2", C=8, path=CAT_TAIL, round=0.9, blend=0.9,
                      sp=[0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.4, 5.7, 5.9, 6])
    pl["ear"] = dict(root=hf(0.010, 0.0265, 0.0350), axis=hf.v(-0.12, 0.88, 0.36), open=hf.v(0.86, 0.05, 0.50), mirror=True, len=0.055,
                     tt=[-0.16, 0, 0.18, 0.38, 0.58, 0.76, 0.91, 1.0], hw=[0.017, 0.0235, 0.0270, 0.0262, 0.0222, 0.0170, 0.0106, 0.0040],
                     wall=[0.013, 0.012, 0.009, 0.006, 0.004, 0.003, 0.0024, 0.002], rim=0.0018, cup=0.62, lean=0.25)
    pl["jaw"] = dict(hinge=hf(0.045, -0.024))
    pl["cards"] = cat_cards
    pl["eye"] = dict(at=hf(0.0654, 0.0046, 0.0240), look=hf.v(0.92, 0.08, 0.36), up=hf.v(-0.15, 1.0, -0.18), hw=0.0152 * hk, hh=0.0122 * hk, dome=0.0, off=0.0, ball=0.0290 * hk)
    return pl


PLANS = {"collie": collie_plan, "trailcat": cat_plan}
_MODELS = {}


def model(s):
    if s not in _MODELS:
        _MODELS[s] = build_model(PLANS[s]())
    return _MODELS[s]


def _legs(fl=0.0, fr=0.0, hl=0.0, hr=0.0):
    return dict(FL=("stand", fl), FR=("stand", fr), HL=("stand", hl), HR=("stand", hr))


# ----------------------------------------------------------------------------------------------
# gaits. A leg: when in the stride its paw lands, the share of the stride it stays down, where the
# middle of its stance is (metres ahead of where the paw stands at rest), how high the paw is carried
# in its swing, how far it curls back, and (a foreleg) how far the wrist folds. While it is down the
# paw goes back under the animal by exactly the stride's length a stride, so it stays where it is on
# the ground as the animal goes forward by that length; in the swing it leaves and lands at that speed.
# lift, pitch: the trunk's rise (metres) and pitch (+ = nose up); flex: the loins' (+ = the
# hindquarters under the body), chest: the forehand's (+ = the forehand down, the back arched).
# ----------------------------------------------------------------------------------------------
def gait_leg(g, name, t):
    td, duty, xc, clear, curl = g["legs"][name][:5]
    wrist = g["legs"][name][5] if len(g["legs"][name]) > 5 else 0.0
    skew = g["legs"][name][6] if len(g["legs"][name]) > 6 else 1.0
    S_ = g["stride"]
    x_td, x_lo = xc + duty * S_ / 2, xc - duty * S_ / 2
    u = per(t - td)
    if u < duty:
        # (the heel rises off the ground as the paw is about to leave it)
        return ("stand", x_td + (x_lo - x_td) * u / duty)
    q = (u - duty) / (1 - duty)
    mv = -0.3 * S_ * (1 - duty)
    h00, h10, h01, h11 = 2 * q ** 3 - 3 * q ** 2 + 1, q ** 3 - 2 * q ** 2 + q, -2 * q ** 3 + 3 * q ** 2, q ** 3 - q ** 2
    x = h00 * x_lo + h10 * mv + h01 * x_td + h11 * mv
    w = math.sin(math.pi * q ** skew)
    y = clear * w ** 1.2
    extra = None
    if wrist:
        extra = [0.0] * (4 if name[0] == "F" else 3)
        extra[-1] = -wrist * math.sin(math.pi * q ** 0.8) ** 1.2
    return ("air", x, y, (curl, min(1.0, 1.6 * math.sin(math.pi * q) ** 0.6)), extra)


def gait_spec(s, name, t):
    g = GAITS[s][name]
    f = lambda k, d=0.0: (g[k](t) if callable(g.get(k)) else g.get(k, d))
    pitch, flex, chest = f("pitch"), f("flex"), f("chest")
    nk = g.get("neck", (0.0, 0.0, 0.0))
    nod = f("nod")
    level = g.get("level", 0.8)
    yaw = f("sway")
    j = {"lum1": (0.5 * flex, 0, 0), "lum2": (0.5 * flex, 0, 0), "thx": (-chest, 0, 0),
         "nk0": (nk[0] + nod - level * (pitch - chest), 0.3 * yaw, 0), "nk1": (nk[1], 0.3 * yaw, 0), "head": (nk[2] - 0.5 * nod, 0.4 * yaw, 0),
         "jaw": (-f("jaw"), 0, 0), "tongue": (-f("tongue"), 0, 0)}
    tl = g.get("tail")
    if tl:
        for k, a in enumerate(tl(t)):
            j["tail%d" % k] = a
    e = g.get("ears")
    if e:
        j["earL"], j["earR"] = (e[0], e[1], e[2]), (e[0], -e[1], -e[2])
    return dict(lift=f("lift"), pitch=pitch, j=j, ground=False, legs={n: gait_leg(g, n, t) for n in ("FL", "FR", "HL", "HR")})


def tail_wave(base, amp, lag, side=0.0):
    """A tail's joints through the stride: base = each joint's pitch; a wave runs down it (amp degrees,
    each joint lag of a stride behind the one before), and it swings from side to side."""
    def f(t):
        return [(b + amp * (0.4 + 0.2 * k) * math.sin(2 * math.pi * (t - lag * k)), side * (0.5 + 0.2 * k) * math.sin(2 * math.pi * (t - 0.12 * k)), 0.0)
                for k, b in enumerate(base)]
    return f


EARS_BACK = (-55.0, 0.0, 0.0)
POSES = {"collie": {
    "stand": dict(legs=_legs(), j={"jaw": (-7, 0, 0), "tongue": (-2.5, 0, 0), "tail1": (6, 0, 0)}),
    "look": dict(legs=_legs(0.01, -0.01), j={"thx": (0, 7, 0), "nk0": (-6, 42, 0), "nk1": (0, 46, 0), "head": (4, 48, -8),
                                             "jaw": (-9, 0, 0), "tongue": (-3, 0, 0), "tail0": (-8, 0, 0), "tail2": (0, 10, 0)}),
    "sit": dict(pitch=36.0, settle=True, floor=True, splay={"HL": -14.0, "HR": 14.0},
                j={"lum1": (13, 0, 0), "lum2": (13, 0, 0), "thx": (-6, 0, 0), "nk0": (-12, 0, 0), "nk1": (-6, 0, 0), "head": (-16, 0, 0),
                   "jaw": (-8, 0, 0), "tongue": (-3, 0, 0),
                   "tail0": (-78, 0, 0), "tail1": (-22, 6, 0), "tail2": (-12, 10, 0), "tail3": (0, 14, 0), "tail4": (10, 14, 0)},
                legs=dict(FL=("stand", -0.075), FR=("stand", -0.085), HL=("fk", (-14, -72, 14), -79), HR=("fk", (-14, -72, 14), -79))),
}}
_RUN_TAIL = [-28, -16, -10, -4, 4, 8]
GAITS = {"collie": {
    # lateral sequence: left hind, left fore, right hind, right fore, each a quarter of the stride after the last
    "walk": dict(frames=12, stride=0.78, speed=1.15,
                 legs=dict(HL=(0.00, 0.62, 0.035, 0.040, -35), FL=(0.25, 0.62, 0.000, 0.045, -30, 35.0),
                           HR=(0.50, 0.62, 0.035, 0.040, -35), FR=(0.75, 0.62, 0.000, 0.045, -30, 35.0)),
                 lift=harm(-0.012, 0.0, 0.0, 0.005, 0.20), pitch=harm(0.0, 0.6, 0.1), flex=0.0, chest=0.0,
                 neck=(-22.0, -4.0, 18.0), nod=harm(0.0, 0.0, 0.0, 2.0, 0.05), level=0.8, jaw=9.0, tongue=3.5,
                 tail=tail_wave([-6, 2, 4, 4, 2, 0], 3.0, 0.1, side=7.0)),
    # diagonal pairs, a moment in the air between them
    "trot": dict(frames=10, stride=1.30, speed=2.9,
                 legs=dict(FL=(0.00, 0.40, 0.010, 0.055, -45, 55.0), HR=(0.00, 0.40, 0.050, 0.050, -45),
                           FR=(0.50, 0.40, 0.010, 0.055, -45, 55.0), HL=(0.50, 0.40, 0.050, 0.050, -45)),
                 lift=harm(-0.022, 0.0, 0.0, 0.010, 0.42), pitch=0.0, flex=2.0, chest=0.0,
                 neck=(-26.0, -4.0, 20.0), level=0.8, jaw=14.0, tongue=5.0,
                 tail=tail_wave(_RUN_TAIL, 4.0, 0.12, side=5.0)),
    # rotary gallop: left hind, right hind, the stretched leap, right fore, left fore, the gathered leap
    "gallop": dict(frames=12, stride=2.40, speed=8.0,
                   legs=dict(HL=(0.00, 0.21, 0.090, 0.10, -60, 0.0, 1.5), HR=(0.08, 0.21, 0.110, 0.10, -60, 0.0, 1.5),
                             FR=(0.47, 0.20, 0.025, 0.11, -60, 80.0, 0.8), FL=(0.56, 0.20, 0.045, 0.11, -60, 80.0, 0.8)),
                   lift=harm(-0.045, 0.015, 0.40), pitch=harm(-1.0, 4.0, 0.28), flex=harm(6.0, 17.0, 0.93), chest=harm(2.0, 6.0, 0.90),
                   neck=(-30.0, -4.0, 22.0), level=0.7, jaw=17.0, tongue=6.5, ears=EARS_BACK,
                   tail=tail_wave([-34, -18, -8, -2, 4, 6], 6.0, 0.10)),
}}
_CAT_GREET = tail_pitch(CAT_TAIL, [34, 40, 42, 41, 38, 34])
CAT_JAW = 7.0        # (the mouth shut)
POSES["trailcat"] = {
    "stand": dict(legs=_legs(0.010, -0.006, 0.012, 0.028), lift=0.006, ground=True,
                  j={"nk0": (-10, 0, 0), "nk1": (-4, 0, 0), "head": (4, 0, 0), "jaw": (CAT_JAW, 0, 0),
                     **{"tail%d" % k: (a, 0, 0) for k, a in enumerate(_CAT_GREET)}}),      # (his tail up behind him, as in the photographs)
    "look": dict(legs=_legs(0.005, -0.005), lift=-0.016, j={"thx": (0, 10, 0), "nky": (0, 104, 0), "nk0": (-10, 0, 0), "head": (4, 24, -6),
                                               **{"tail%d" % k: (a, 4, 0) for k, a in enumerate(_CAT_GREET)},
                                               "jaw": (CAT_JAW, 0, 0)}),
    "sit": dict(pitch=40.0, settle=True, floor=True, splay={"HL": -12.0, "HR": 12.0},
                j={"lum1": (13, 0, 0), "lum2": (13, 0, 0), "thx": (-8, 0, 0), "nk0": (-14, 0, 0), "nk1": (-8, 0, 0), "head": (-14, 0, 0), "jaw": (CAT_JAW, 0, 0),
                   **{"tail%d" % k: (a, y, 0) for k, (a, y) in enumerate(zip(tail_pitch(CAT_TAIL, [38, 37, 38, 40, 44, 50]), (0, 30, 45, 45, 40, 30)))}},
                legs=dict(FL=("stand", -0.040), FR=("stand", -0.046), HL=("fk", (-18, -74, 14), -79), HR=("fk", (-18, -74, 14), -79))),
}
# the tail carried upright, its tip hooked over: a cat going along with its people; lower and trailing at the
# trot; streaming out behind in the gallop, where it swings against the back's bending
_CAT_UP = tail_pitch(CAT_TAIL, [46, 70, 90, 100, 92, 58])
_CAT_TROT = tail_pitch(CAT_TAIL, [30, 54, 74, 86, 80, 52])
_CAT_RUN = tail_pitch(CAT_TAIL, [-22, -12, 2, 14, 20, 12])
GAITS["trailcat"] = {
    # lateral sequence, each forefoot a fifth of the stride after the hind foot of its side
    "walk": dict(frames=12, stride=0.50, speed=0.72,
                 legs=dict(HL=(0.00, 0.62, 0.020, 0.018, -30), FL=(0.20, 0.62, -0.006, 0.022, -40, 45.0),
                           HR=(0.50, 0.62, 0.020, 0.018, -30), FR=(0.70, 0.62, -0.006, 0.022, -40, 45.0)),
                 lift=harm(-0.016, 0.0, 0.0, 0.0025, 0.20), pitch=0.0, flex=0.0, chest=0.0,
                 neck=(-12.0, 0.0, 8.0), nod=harm(0.0, 0.0, 0.0, 1.5, 0.05), level=0.8, jaw=-CAT_JAW,
                 tail=tail_wave(_CAT_UP, 5.0, 0.10, side=9.0)),
    "trot": dict(frames=10, stride=0.72, speed=1.9,
                 legs=dict(FL=(0.00, 0.42, -0.010, 0.028, -50, 60.0), HR=(0.00, 0.42, 0.025, 0.026, -45),
                           FR=(0.50, 0.42, -0.010, 0.028, -50, 60.0), HL=(0.50, 0.42, 0.025, 0.026, -45)),
                 lift=harm(-0.024, 0.0, 0.0, 0.005, 0.42), pitch=0.0, flex=2.0, chest=0.0,
                 neck=(-14.0, 0.0, 10.0), level=0.8, jaw=-CAT_JAW,
                 tail=tail_wave(_CAT_TROT, 6.0, 0.12, side=7.0)),
    # the gallop: the hind feet nearly together, a long stretched leap, the forefeet one after the other, the back
    # bent double as the hind feet come past them
    "gallop": dict(frames=12, stride=1.35, speed=6.0,
                   legs=dict(HL=(0.00, 0.20, 0.050, 0.050, -60, 0.0, 1.5), HR=(0.05, 0.20, 0.060, 0.050, -60, 0.0, 1.5),
                             FR=(0.49, 0.18, 0.000, 0.055, -60, 85.0, 0.8), FL=(0.57, 0.18, 0.012, 0.055, -60, 85.0, 0.8)),
                   lift=harm(-0.024, 0.012, 0.36), pitch=harm(0.0, 5.0, 0.28), flex=harm(9.0, 23.0, 0.93), chest=harm(3.0, 8.0, 0.90),
                   neck=(-16.0, 0.0, 12.0), level=0.75, jaw=-CAT_JAW, ears=(-35.0, 0.0, 0.0),
                   tail=tail_wave(_CAT_RUN, 10.0, 0.11, side=3.0)),
}
GAIT_KEYS = (("w", "walk"), ("t", "trot"), ("r", "gallop"))


def pose_names(s):
    out = [k for k in ("stand", "sit", "look") if k in POSES[s]]
    for g, n in GAIT_KEYS:
        if n in GAITS[s]:
            out += ["%s%d" % (g, i) for i in range(GAITS[s][n]["frames"])]
    return out


def pose_spec(s, pose, t=None):
    for g, n in GAIT_KEYS:
        if pose[0] == g and pose[1:].isdigit() and n in GAITS[s]:
            return gait_spec(s, n, int(pose[1:]) / GAITS[s][n]["frames"] if t is None else t)
    return POSES[s][pose]


def make(s, pose, diag=None, t=None):
    return pose_model(model(s), pose_spec(s, pose, t), diag)


# ----------------------------------------------------------------------------------------------
# fur that stands off the skin: cards, cut out by the atlas's mask
# ----------------------------------------------------------------------------------------------
def surface_samples(m, parts, n, rng):
    """n points scattered over the parts' skin at rest: the point, its normal, its nearest vertex, the
    vertex's attributes."""
    sel = np.zeros(len(m.T), bool)
    for p in parts:
        a, b = m.span[p]
        sel |= (m.T[:, 0] >= a) & (m.T[:, 0] < b)
    T = m.T[sel]
    t = m.P[T]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    k = rng.choice(len(T), n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    bc = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    P = (m.P[T[k]] * bc[..., None]).sum(1)
    N = unit((m.N0[T[k]] * bc[..., None]).sum(1))
    A = (m.attr[T[k]] * bc[..., None]).sum(1)
    v = T[k, np.argmax(bc, 1)]
    return P, N, v, A


def make_cards(m, name, picks, rng):
    """Locks of hair as cards. A pick: dict(pt, n, hv = the skin's point, normal and vertex it grows from,
    flow = the way the hair lies, L, W = length and width, lift = degrees off the skin, twist = degrees
    the card is turned about its own length (so that it is never edge-on from every side at once),
    seg = 1 or 2 quads, droop = how far the second half falls, sink = how deep the root is buried,
    key = the atlas's region). A card's normals are its host's, so that it is lit as the coat it lies on."""
    p = Part(name)
    host, lean = [], []
    for c in picks:
        pt, n, hv = c["pt"], c["n"], c["hv"]
        flow = np.asarray(c["flow"], float)
        d = flow - np.dot(flow, n) * n
        if np.linalg.norm(d) < 0.05:
            d = np.array([0.0, -1.0, 0.0]) - n * (-n[1])
            if np.linalg.norm(d) < 0.05:
                d = np.array([-1.0, 0.0, 0.0]) - n * (-n[0])
        d = unit(d)
        ac0 = unit(np.cross(n, d))
        tw = math.radians(c.get("twist", 0.0))
        ac = (ac0 * math.cos(tw) + n * math.sin(tw)) * c["W"] / 2
        seg, L = c.get("seg", 1), c["L"]
        a1 = math.radians(c["lift"])
        dr = d * math.cos(a1) + n * math.sin(a1)
        sink = c.get("sink", 0.005)
        r = pt - n * sink - dr * sink
        rows = [(r, 0.0)]
        for k in range(seg):
            if k:
                dr = unit(dr + np.array([0.0, -c.get("droop", 0.3), 0.0]) - n * 0.25 * math.sin(a1))
            r = r + dr * (L + sink) / seg
            rows.append((r, (k + 1.0) / seg))
        vcount = TUFT_VARIANTS[c["key"]]
        var = int(rng.integers(vcount))
        u0, u1 = (var + 0.03) / vcount, (var + 0.97) / vcount
        if rng.random() < 0.5:
            u0, u1 = u1, u0
        k = len(p.P)
        for r, v in rows:
            for sgn, u in ((-1, u0), (1, u1)):
                p.P.append(r + sgn * ac * (0.8 if v == 0 else 1.0))
                p.uv.append(reg_uv(c["key"], u, v))
                p.W.append(m.W[hv])
                p.weld.append(len(p.weld))
                host.append(hv)
                lean.append(d * 0.10 * v)
        for q in range(seg):
            b = k + 2 * q
            p.tris += [(b, b + 1, b + 3), (b, b + 3, b + 2)]
    p.done()
    p.host, p.lean, p.sheet = np.array(host, int), np.array(lean, float), True
    return p


def coat(m, rng, picks, parts, n, score, most, gap, L, W, lift, flow, key, seg=1, twist=45.0, droop=0.3, sink=0.005, vary=0.4):
    """Scatter locks over the parts' skin where score(P, N, A) > 0.3, none nearer than gap to another:
    flow(P, N, A) or a vector: the way the hair lies; key(vertex, P) or a name: the region it wears."""
    P, N, V, A = surface_samples(m, parts, n, rng)
    sc = score(P, N, A)
    got = spaced(P, sc * (0.5 + rng.random(len(P))) * (sc > 0.3), np.full(len(P), gap), rng, most)
    for i in got:
        fl = flow(P[i], N[i], A[i]) if callable(flow) else np.asarray(flow, float)
        tw = twist * (0.45 + 0.55 * rng.random()) * (1 if rng.random() < 0.5 else -1)
        picks.append(dict(pt=P[i], n=N[i], hv=V[i], flow=fl, L=L * (1 - vary / 2 + vary * rng.random()), W=W * (0.85 + 0.3 * rng.random()),
                          lift=lift * (0.7 + 0.6 * rng.random()), twist=tw, seg=seg, droop=droop, sink=sink,
                          key=key(V[i], P[i]) if callable(key) else key))
    return len(got)


def spaced(P, score, gap, rng, most):
    """Pick points in the order of their score, none within gap of one picked already."""
    order = np.argsort(-score)
    out = []
    for i in order:
        if score[i] <= 0 or len(out) >= most:
            break
        if all(np.linalg.norm(P[i] - P[j]) > (gap[i] + gap[j]) / 2 for j in out):
            out.append(int(i))
    return out


# ----------------------------------------------------------------------------------------------
# painting: every texel knows where on the animal at rest it lies
# ----------------------------------------------------------------------------------------------
def raster(m):
    """The atlas's texels' place on the animal: (S, S, k) of the vertices' attributes (x, y, z at rest,
    then m.attr), and which part each belongs to (-1: none)."""
    V = np.concatenate([m.P, m.attr], 1)
    out = np.zeros((S, S, V.shape[1]), np.float32)
    pid = np.full((S, S), -1, np.int16)
    names = list(m.span)
    part_of = np.zeros(len(m.P), int)
    for i, n in enumerate(names):
        part_of[m.span[n][0]:m.span[n][1]] = i
    uv = m.uv * S - 0.5
    for t in m.T:
        if m.sheet[t[0]]:
            continue
        p = uv[t]
        x0, x1 = int(math.floor(p[:, 0].min())) - 1, int(math.ceil(p[:, 0].max())) + 1
        y0, y1 = int(math.floor(p[:, 1].min())) - 1, int(math.ceil(p[:, 1].max())) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, S - 1), min(y1, S - 1)
        if x1 < x0 or y1 < y0:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-9:
            continue
        a = ((p[1, 1] - p[2, 1]) * (xx - p[2, 0]) + (p[2, 0] - p[1, 0]) * (yy - p[2, 1])) / d
        b = ((p[2, 1] - p[0, 1]) * (xx - p[2, 0]) + (p[0, 0] - p[2, 0]) * (yy - p[2, 1])) / d
        c = 1 - a - b
        e = 1.2 / max(1.0, math.sqrt(abs(d)))      # a texel and a bit over the edge, so the seams are painted
        ins = (a >= -e) & (b >= -e) & (c >= -e)
        if not ins.any():
            continue
        val = a[ins][:, None] * V[t[0]] + b[ins][:, None] * V[t[1]] + c[ins][:, None] * V[t[2]]
        out[yy[ins], xx[ins]] = val
        pid[yy[ins], xx[ins]] = part_of[t[0]]
    return out, pid, names


def fur_noise(rng, n=S):
    """Hair lying along x: fine strands, locks, and a broad mottling (each zero mean, unit std)."""
    return (fbm(rng, n, n, 1.0, 5.0, 1.0, 0.05), fbm(rng, n, n, 1.8, 2.0, 1.0, 0.10), fbm(rng, n, n, 2.4, 1.0))


class Canvas:
    def __init__(self):
        self.col = np.zeros((S, S, 3), np.float32)
        self.hgt = np.zeros((S, S), np.float32)
        self.rough = np.full((S, S), 0.8, np.float32)
        self.ao = np.ones((S, S), np.float32)
        self.mask = np.ones((S, S), np.float32)
        self.done = np.zeros((S, S), bool)

    def box(self, key):
        x0, y0, x1, y1 = REG[key]
        return slice(y0, y1), slice(x0, x1)


def strands(rng, w, h, n, colour, dark, tip=None, fan=0.85, wave=0.18, ss=4, core=0.20, thick=1.5, lo=0.5):
    """A lock of hair: n hairs from the middle of the top edge fanning out and down, each drawn to a
    point; nothing at the top corners or the sides, so a card shows no straight edge. Returns the colour
    (h, w, 3), the alpha and the hairs' relief."""
    from PIL import ImageDraw
    W, H = w * ss, h * ss
    al = Image.new("L", (W, H), 0)
    sh = Image.new("L", (W, H), 118)
    da, ds = ImageDraw.Draw(al), ImageDraw.Draw(sh)
    da.ellipse([W * (0.5 - core), -H * 0.22, W * (0.5 + core), H * 0.22], fill=255)
    for i in range(n):
        sp = (i + rng.random()) / n - 0.5 if i % 2 else rng.random() - 0.5
        x0 = (0.5 + sp * core * 1.5 + (rng.random() - 0.5) * 0.06) * W
        x1 = (0.5 + sp * fan + (rng.random() - 0.5) * 0.10) * W
        ln = H * (lo + (1 - lo) * rng.random() ** 0.6) * (1 - 0.30 * abs(2 * sp) ** 2) * 0.985
        cu = (rng.random() - 0.5) * wave * W
        wd = thick * ss * (0.6 + 0.9 * rng.random())
        tone = int(np.clip(128 + rng.normal() * 30, 40, 235))
        left, right = [], []
        for k in range(13):
            t = k / 12
            x = x0 + (x1 - x0) * t + cu * math.sin(math.pi * t) * t
            hw = wd * (1 - t) ** 0.55 + 0.20 * ss
            left.append((x - hw, t * ln))
            right.append((x + hw, t * ln))
        da.polygon(left + right[::-1], fill=255)
        ds.polygon(left + right[::-1], fill=tone)
        ds.line([(0.5 * (a[0] + b[0]) + 0.4 * wd, a[1]) for a, b in zip(left, right)], fill=max(20, tone - 38), width=max(1, ss // 2))
    al = np.asarray(al.resize((w, h), Image.LANCZOS), np.float32) / 255
    sh = np.asarray(sh.resize((w, h), Image.LANCZOS), np.float32) / 255
    v = np.linspace(0, 1, h)[:, None]
    col = mix(dark, colour, np.clip(sh * (0.80 + 0.20 * smoothstep(0.0, 0.5, v)), 0, 1))
    if tip is not None:
        col = mix(col, tip, smoothstep(0.45, 1.0, v) * 0.55 * np.ones((1, w)))
    al[:, :1] = 0
    al[:, -1:] = 0
    al[-1:, :] = 0
    return col.astype(np.float32), al, sh


def paint_tufts(cv, rng, key, colour, dark, n=40, **kw):
    variants = TUFT_VARIANTS[key]
    sy, sx = cv.box(key)
    w, h = (sx.stop - sx.start) // variants, sy.stop - sy.start
    base = mix(dark, colour, 0.5)
    cv.col[sy, sx] = base
    cv.mask[sy, sx] = 0
    for i in range(variants):
        c, a, sh = strands(rng, w, h, n, colour, dark, **kw)
        x0 = sx.start + i * w
        cv.col[sy, x0:x0 + w] = mix(base, c, np.clip(a * 3, 0, 1))
        cv.mask[sy, x0:x0 + w] = a
        cv.hgt[sy, x0:x0 + w] = sh * 0.5
    cv.rough[sy, sx] = 0.66
    cv.done[sy, sx] = True


def finish(cv):
    """Unpainted texels take their nearest painted neighbours' colour (so nothing bleeds in at a seam or
    in the small mips); the normal map from the height."""
    col, done = cv.col.copy(), cv.done.copy()
    for _ in range(24):
        if done.all():
            break
        acc = np.zeros_like(col)
        cnt = np.zeros((S, S), np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            acc += np.roll(col * done[..., None], (dy, dx), (0, 1))
            cnt += np.roll(done, (dy, dx), (0, 1))
        new = ~done & (cnt > 0)
        col[new] = acc[new] / cnt[new][:, None]
        done |= new
    col[~done] = col[done].mean(0)
    cv.col = col
    gy, gx = np.gradient(cv.hgt)
    n = np.stack([-1.6 * gx, -1.6 * gy, np.ones_like(gx)], -1)      # DirectX: green = down the image
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    save_img(os.path.join(TEX, ATLAS + "_albedo.jpg"), cv.col, 93)
    save_img(os.path.join(TEX, ATLAS + "_normal.png"), n * 0.5 + 0.5)
    save_img(os.path.join(TEX, ATLAS + "_rough.jpg"), cv.rough, 90)
    save_img(os.path.join(TEX, ATLAS + "_mask.png"), np.where(cv.mask >= 0.5, 1.0, 0.0).astype(np.float32) if False else cv.mask)
    save_img(os.path.join(TEX, ATLAS + "_ao.png"), cv.ao)


def paint_eye(cv, key, iris, iris_dark, pupil, lid, rng, lidded=0.14):
    """An eye: the lids' dark rims, the iris, the pupil (pupil = (half width, half height) of the eye's
    half width), a catchlight up and to the front."""
    sy, sx = cv.box(key)
    h, w = sy.stop - sy.start, sx.stop - sx.start
    yy, xx = np.mgrid[0:h, 0:w]
    u, v = (xx + 0.5) / w * 2 - 1, (yy + 0.5) / h * 2 - 1
    r = np.sqrt(u * u + v * v)
    col = np.zeros((h, w, 3), np.float32) + lid
    a = np.arctan2(v, u)
    fib = 0.85 + 0.15 * np.sin(a * 23 + 3 * r) * np.sin(a * 7)
    ir = mix(iris, iris_dark, smoothstep(0.25, 0.62, r))[...] * fib[..., None]
    open_ = smoothstep(0.78, 0.70, np.abs(v + lidded) / np.sqrt(np.clip(1 - (u * 0.92) ** 2, 1e-3, 1)) / (1 - lidded))     # between the lids: an almond
    col = mix(col, ir, open_ * smoothstep(0.66, 0.60, r))
    col = mix(col, np.array([0.02, 0.02, 0.02], np.float32), open_ * smoothstep(0.66, 0.60, r) * smoothstep(0.52, 0.60, r) * 0.8)
    pu = smoothstep(1.0, 0.8, np.sqrt((u / pupil[0]) ** 2 + (v / pupil[1]) ** 2))
    col = mix(col, np.array([0.01, 0.01, 0.012], np.float32), pu * open_)
    hl = smoothstep(0.13, 0.05, np.sqrt((u - 0.2) ** 2 + (v + 0.27) ** 2))
    col = mix(col, np.array([0.95, 0.97, 1.0], np.float32), hl * open_ * 0.9)
    cv.col[sy, sx] = col
    cv.rough[sy, sx] = 0.36 + 0.4 * (1 - open_)
    cv.hgt[sy, sx] = 0
    cv.done[sy, sx] = True


def aniso(F, x, y, slope):
    """The hair noise F sampled so that its streaks run along x and fall by slope (texels a texel)."""
    return F[(np.asarray(y) - (np.asarray(x) * slope).astype(int)) % S, np.asarray(x) % S]


def paint_collie(cv, rng, m):
    A, pid, names = raster(m)
    X, Y, Z, Sx, Th = (A[..., i] for i in range(5))
    Z = np.abs(Z)
    yy, xx = np.mgrid[0:S, 0:S]
    fine, lock, mott = fur_noise(rng)
    part = lambda *n: np.isin(pid, [names.index(k) for k in n if k in names])
    BLACK, BLACK_HI = rgb(20, 19, 20), rgb(74, 70, 68)
    WHITE, WHITE_LO = rgb(238, 234, 226), rgb(168, 160, 146)
    col = np.zeros((S, S, 3), np.float32)
    white = np.zeros((S, S), np.float32)
    f = np.zeros((S, S), np.float32)
    lk = np.zeros((S, S), np.float32)
    # --- the trunk, neck and head: the hair lies back along the body and falls down the flanks
    b = part("body")
    reg_b = np.zeros((S, S), bool)
    for key, slope in (("collie_body", 0.30), ("collie_head", 0.12)):
        sy, sx = cv.box(key)
        reg_b[sy, sx] = True
        sl = -slope
        f[sy, sx] = fine[(yy[sy, sx] - (xx[sy, sx] * sl).astype(int)) % S, xx[sy, sx]]
        lk[sy, sx] = lock[(yy[sy, sx] - (xx[sy, sx] * sl).astype(int)) % S, xx[sy, sx]]
    edge = 0.05 * lk + 0.025 * f       # the hairs of one colour lying over the other at a mark's edge
    s = Sx
    collar = smoothstep(0.0, 0.25, 1.0 - np.abs(s - (10.3 + 0.6 * Th)) / (1.05 + 1.5 * Th ** 2) + edge * 4)
    chest = smoothstep(0.0, 0.08, Th - (0.80 - 0.40 * smoothstep(7.4, 8.8, s) + 0.14 * smoothstep(6.5, 3.5, s)) + edge) * smoothstep(2.5, 4.0, s) * smoothstep(13.0, 11.0, s)
    blaze = smoothstep(0.0, 0.006, (0.009 + 0.004 * np.sin(s * 2.1) + 0.030 * smoothstep(17.6, 19.4, s)) - Z + edge * 0.08) * smoothstep(14.4, 15.4, s)
    muzzle = smoothstep(18.6, 19.5, s + edge * 3)
    white = np.where(b, np.clip(np.maximum.reduce([collar * smoothstep(14.0, 12.8, s), chest, blaze, muzzle]), 0, 1), 0)
    # --- legs, tail: the hair runs down
    for key, pn in (("collie_F", "FL"), ("collie_H", "HL"), ("collie_tail", "tail")):
        sy, sx = cv.box(key)
        f[sy, sx] = fine.T[yy[sy, sx], xx[sy, sx]]
        lk[sy, sx] = lock.T[yy[sy, sx], xx[sy, sx]]
    e2 = 0.03 * lk + 0.012 * f
    fl, hl, tl = part("FL", "FR"), part("HL", "HR"), part("tail")
    white = np.where(fl, np.maximum(smoothstep(1.35, 1.75, s + e2 * 5), smoothstep(0.180, 0.205, X + e2 * 0.3)), white)
    front = smoothstep(0.0, 0.25, np.cos((Th - 0.5) * 2 * math.pi))      # (a leg's Th: its u round)
    white = np.where(hl, np.maximum(smoothstep(1.75, 2.1, s + e2 * 4), front * smoothstep(1.1, 1.6, s + e2 * 4)), white)
    white = np.where(tl, smoothstep(4.0, 4.6, s + e2 * 6), white)
    # --- colour
    mottle = 0.5 + 0.5 * np.tanh(0.7 * mott)
    blk = mix(BLACK, BLACK_HI, np.clip(0.30 + 0.18 * f + 0.24 * lk, 0, 1) ** 1.5)
    blk = blk * (0.9 + 0.2 * mottle)[..., None]
    blk = mix(blk, blk * rgb(255, 228, 200), 0.35 * mottle)     # a rusty cast where the sun has had it
    wht = mix(WHITE_LO, WHITE, np.clip(0.78 + 0.10 * f + 0.14 * lk, 0, 1))
    col = mix(blk, wht, white)
    hgt = 0.20 * f + mix(0.14, 0.22, white) * lk
    rough = mix(0.62, 0.80, white) + 0.05 * f
    ao = np.ones((S, S), np.float32)
    # under the body and between the legs
    under = np.where(b, smoothstep(0.80, 1.0, Th) * smoothstep(1.5, 3.5, s) * smoothstep(9.5, 8.0, s), 0)
    inner = np.where(fl | hl, smoothstep(0.1, 0.25, Th) * smoothstep(0.4, 0.25, Th) * smoothstep(3.0, 1.0, s), 0)
    ao = 1 - 0.45 * under - 0.35 * inner
    # --- the face
    nose = b & (s > 21.3) & ((s > 22.0) | (Th < 0.62))
    nose_w = np.where(b, smoothstep(21.75, 22.0, s + 0.6 * smoothstep(0.75, 0.45, Th) - 0.5), 0)
    grain = fbm(rng, S, S, 0.2, 40.0)
    col = mix(col, rgb(22, 20, 21) * (0.8 + 0.25 * grain)[..., None], nose_w)
    rough = mix(rough, 0.38, nose_w)
    hgt = mix(hgt, 1.2 * grain, nose_w)
    nostril = np.where(b, smoothstep(0.012, 0.006, np.sqrt((X - m.pl['nostril'][0]) ** 2 + (Y - m.pl['nostril'][1]) ** 2 + (Z - m.pl['nostril'][2]) ** 2 * 1.5)), 0)
    col = mix(col, rgb(4, 4, 4), nostril)
    lips = np.where(b, smoothstep(0.88, 0.95, Th) * smoothstep(17.8, 18.6, s) * smoothstep(22.2, 21.6, s), 0)
    col = mix(col, rgb(26, 22, 24), lips)
    roof = np.where(b, smoothstep(0.965, 0.99, Th) * smoothstep(18.0, 18.8, s), 0)
    col = mix(col, rgb(70, 34, 38), roof)
    eye = np.where(b, smoothstep(0.019, 0.010, np.sqrt((X - m.pl['eye']['at'][0]) ** 2 + (Y - m.pl['eye']['at'][1]) ** 2 + (Z - m.pl['eye']['at'][2]) ** 2)), 0)
    col = mix(col, rgb(12, 11, 12), eye)
    # the legs: the short hair greyer behind and inside, the toes parted, dark nails and pads
    lg = fl | hl
    zc = np.where(fl, 0.078, 0.074)
    shade = np.where(lg, 0.30 * smoothstep(0.2, 0.9, np.cos(Th * 2 * math.pi)) + 0.22 * smoothstep(0.3, 0.9, np.cos((Th - 0.25) * 2 * math.pi)), 0) * white
    col = mix(col, col * rgb(196, 188, 176), shade)
    fwd = smoothstep(0.1, 0.8, np.cos((Th - 0.5) * 2 * math.pi))
    toes = np.where(lg, smoothstep(0.034, 0.016, Y) * smoothstep(0.80, 0.97, np.cos(2 * math.pi * (Z - zc) / 0.0140) * 0.5 + 0.5) * fwd, 0)
    col = mix(col, col * 0.42, toes)
    hgt = hgt - 1.5 * toes
    nails = np.where(lg, smoothstep(0.012, 0.006, Y) * smoothstep(0.35, 0.05, np.cos(2 * math.pi * (Z - zc) / 0.0140) * 0.5 + 0.5) * smoothstep(0.75, 0.98, np.cos((Th - 0.5) * 2 * math.pi)), 0)
    col = mix(col, rgb(34, 30, 28), 0.85 * nails)
    col = mix(col, rgb(38, 32, 30), np.where(lg, smoothstep(0.005, 0.0, Y), 0))
    # the eye's rim: the lids' bare skin catching the light, so that the eye is found in the black of the face
    de = np.sqrt((X - m.pl['eye']['at'][0]) ** 2 + (Y - m.pl['eye']['at'][1]) ** 2 + (Z - m.pl['eye']['at'][2]) ** 2)
    col = mix(col, rgb(64, 56, 52), np.where(b, smoothstep(0.003, 0.0, np.abs(de - 0.0135)) * 0.6, 0))
    cv.col = np.where((pid >= 0)[..., None], col, cv.col)
    cv.hgt = np.where(pid >= 0, hgt, cv.hgt)
    cv.rough = np.where(pid >= 0, np.clip(rough, 0.3, 1), cv.rough)
    cv.ao = np.where(pid >= 0, ao, cv.ao)
    cv.done |= pid >= 0
    # --- ears: black hair outside; inside, bare dark skin under long black and pale hairs
    sy, sx = cv.box("collie_ear")
    u = (xx[sy, sx] - sx.start) / (sx.stop - sx.start)
    v = (yy[sy, sx] - sy.start) / (sy.stop - sy.start)
    hair_ = fine.T[yy[sy, sx], xx[sy, sx]]
    outer = mix(BLACK, BLACK_HI, np.clip(0.3 + 0.3 * hair_, 0, 1) ** 1.5)
    inner_ = mix(rgb(58, 44, 46), rgb(30, 26, 27), np.clip(0.5 + 0.5 * hair_, 0, 1))
    inner_ = mix(inner_, rgb(150, 140, 128), smoothstep(0.9, 1.6, hair_) * smoothstep(0.7, 0.2, v))
    cv.col[sy, sx] = mix(outer, inner_, smoothstep(0.52, 0.46, u) * smoothstep(0.02, 0.10, u))
    cv.hgt[sy, sx] = hair_
    cv.rough[sy, sx] = 0.6
    cv.done[sy, sx] = True
    # --- the jaw: black lips, white chin; the mouth's floor; the tongue
    sy, sx = cv.box("collie_jaw")
    u = (xx[sy, sx] - sx.start) / (sx.stop - sx.start)
    v = (yy[sy, sx] - sy.start) / (sy.stop - sy.start)
    hair_ = fine.T[yy[sy, sx], xx[sy, sx]]
    uj = u / 0.72                      # round the jaw: 0 and 1 beneath, 0.5 on top
    top = smoothstep(0.30, 0.36, uj) * smoothstep(0.70, 0.64, uj)
    lip = smoothstep(0.20, 0.27, uj) * smoothstep(0.80, 0.73, uj)
    skin = mix(mix(WHITE_LO, WHITE, np.clip(0.7 + 0.25 * hair_, 0, 1)), rgb(24, 21, 22), lip)
    skin = mix(skin, rgb(96, 40, 46), top)
    teeth = top * smoothstep(0.045, 0.02, np.minimum(np.abs(uj - 0.36), np.abs(uj - 0.64))) * (0.5 + 0.5 * np.sign(np.sin(v * 46))) * smoothstep(0.25, 0.4, v)
    skin = mix(skin, rgb(226, 220, 200), teeth)
    tongue = mix(rgb(214, 112, 122), rgb(176, 78, 92), smoothstep(0.03, 0.0, np.abs(u - 0.88)) * 0.6)
    cv.col[sy, sx] = np.where((u > 0.74)[..., None], tongue, skin)
    cv.rough[sy, sx] = np.where(u > 0.74, 0.4, mix(0.75, 0.45, top))
    cv.hgt[sy, sx] = np.where(u > 0.74, 0, hair_ * (1 - top))
    cv.done[sy, sx] = True
    paint_eye(cv, "collie_eye", rgb(104, 62, 28), rgb(48, 26, 12), (0.28, 0.28), rgb(14, 12, 13), rng)
    kb, kw_ = (mix(BLACK, BLACK_HI, 0.36), mix(BLACK, BLACK_HI, 0.02)), (WHITE, mix(WHITE_LO, WHITE, 0.30))
    paint_tufts(cv, rng, "tuftL_black", *kb, n=80, tip=rgb(58, 48, 42), wave=0.34, lo=0.25, thick=0.95, fan=0.7)
    paint_tufts(cv, rng, "tuftL_white", *kw_, n=80, wave=0.34, lo=0.25, thick=0.95, fan=0.7)
    paint_tufts(cv, rng, "tuftS_black", *kb, n=60, tip=rgb(52, 46, 42), wave=0.18, lo=0.30, thick=1.0, fan=0.6)
    paint_tufts(cv, rng, "tuftS_white", *kw_, n=60, wave=0.18, lo=0.30, thick=1.0, fan=0.6)
    m.white = white      # (the cards take the colour of the coat they grow from)


def collie_white(m, hv):
    """Whether the coat is white at a vertex: the marks of paint_collie, by the vertex's attributes."""
    a = m.attr[hv]
    s, th = a[0], a[1]
    z = abs(m.P[hv, 2])
    for n in ("FL", "FR"):
        if m.span[n][0] <= hv < m.span[n][1]:
            return s > 1.55 or m.P[hv, 0] > 0.19
    for n in ("HL", "HR"):
        if m.span[n][0] <= hv < m.span[n][1]:
            return s > 1.95
    if m.span["tail"][0] <= hv < m.span["tail"][1]:
        return s > 4.3
    collar = abs(s - 0.7 - (10.3 + 0.6 * th)) < 0.95 + 1.5 * th * th and s < 13.4      # (where the lock lies, a ring behind its root)
    chest = th > (0.82 - 0.40 * float(smoothstep(7.4, 8.8, s)) + 0.14 * float(smoothstep(6.5, 3.5, s))) and 3.2 < s < 12
    return bool(collar or chest)


def collie_cards(pl, rig, m):
    rng = np.random.default_rng(77)
    picks = []
    kL = lambda v, P: "tuftL_" + ("white" if collie_white(m, v) else "black")
    kS = lambda v, P: "tuftS_" + ("white" if collie_white(m, v) else "black")
    sgn = lambda P: (1.0 if P[2] >= 0 else -1.0)
    back = lambda P, N, A: (-0.85, -0.10 - 0.80 * A[1], 0.12 * sgn(P))      # along the body, and down the flanks
    s_, t_ = (lambda A: A[:, 0]), (lambda A: A[:, 1])
    B = ["body"]
    # the saddle and flanks: a medium coat lying back, lifting a little everywhere
    coat(m, rng, picks, B, 9000, lambda P, N, A: smoothstep(1.2, 2.0, s_(A)) * smoothstep(9.6, 8.6, s_(A)) * smoothstep(0.84, 0.70, t_(A)),
         400, 0.026, 0.100, 0.036, 4, back, kS, twist=22.0, sink=0.007)
    # the mane down the back of the neck, the ruff round its sides, the apron of the chest
    coat(m, rng, picks, B, 6000, lambda P, N, A: smoothstep(8.8, 9.6, s_(A)) * smoothstep(13.5, 12.8, s_(A)) * smoothstep(0.34, 0.20, t_(A)),
         60, 0.028, 0.085, 0.038, 6, back, kS, twist=25.0, sink=0.007)
    coat(m, rng, picks, B, 5000, lambda P, N, A: smoothstep(13.4, 14.0, s_(A)) * smoothstep(17.2, 16.4, s_(A)) * smoothstep(0.62, 0.45, t_(A)),
         36, 0.022, 0.034, 0.030, 9, lambda P, N, A: (-0.9, -0.3, 0.3 * sgn(P)), "tuftS_black", twist=25.0, sink=0.003)
    coat(m, rng, picks, B, 9000, lambda P, N, A: smoothstep(8.6, 9.4, s_(A)) * smoothstep(13.6, 13.0, s_(A)) * smoothstep(0.18, 0.32, t_(A)) * smoothstep(0.86, 0.74, t_(A)),
         110, 0.034, 0.095, 0.062, 20, lambda P, N, A: (-0.45, -0.90, 0.20 * sgn(P)), kL, seg=2, droop=0.35)
    coat(m, rng, picks, B, 9000, lambda P, N, A: smoothstep(7.8, 8.5, s_(A)) * smoothstep(13.4, 12.6, s_(A)) * smoothstep(0.72, 0.84, t_(A)),
         80, 0.034, 0.105, 0.064, 24, lambda P, N, A: (0.05, -1.0, 0.25 * sgn(P)), kL, seg=2, droop=0.45)
    # the fringe under the chest and belly
    coat(m, rng, picks, B, 6000, lambda P, N, A: smoothstep(2.8, 3.6, s_(A)) * smoothstep(8.4, 7.6, s_(A)) * smoothstep(0.78, 0.9, t_(A)),
         56, 0.034, 0.075, 0.058, 50, lambda P, N, A: (-0.5, -0.9, 0.0), kL, seg=2, droop=0.6)
    # the breeches: off the rump and down the backs of the thighs
    coat(m, rng, picks, B, 6000, lambda P, N, A: smoothstep(2.6, 1.7, s_(A)) * smoothstep(0.2, 0.7, s_(A)) * smoothstep(0.25, 0.5, t_(A)),
         44, 0.034, 0.095, 0.062, 22, lambda P, N, A: (-0.5, -0.85, 0.15 * sgn(P)), kL, seg=2, droop=0.4)
    coat(m, rng, picks, B, 4000, lambda P, N, A: smoothstep(13.2, 13.8, s_(A)) * smoothstep(15.6, 15.0, s_(A)) * smoothstep(0.36, 0.5, t_(A)) * smoothstep(0.95, 0.8, t_(A)),
         26, 0.022, 0.048, 0.040, 22, lambda P, N, A: (-0.8, -0.55, 0.3 * sgn(P)), kS)
    behind = lambda A: smoothstep(0.35, 0.9, np.cos(A[:, 1] * 2 * math.pi))
    for nm in ("HL", "HR"):
        coat(m, rng, picks, [nm], 3000, lambda P, N, A: behind(A) * smoothstep(0.1, 0.35, s_(A)) * smoothstep(1.85, 1.5, s_(A)),
             26, 0.030, 0.095, 0.060, 24, lambda P, N, A: (-0.55, -0.85, 0.15 * sgn(P)), kL, seg=2, droop=0.4)
        coat(m, rng, picks, [nm], 3000, lambda P, N, A: (1 - behind(A)) * smoothstep(0.1, 0.4, s_(A)) * smoothstep(1.6, 1.2, s_(A)),
             16, 0.036, 0.055, 0.050, 16, lambda P, N, A: (-0.6, -0.8, 0.0), kS)
        coat(m, rng, picks, [nm], 2000, lambda P, N, A: behind(A) * smoothstep(1.9, 2.1, s_(A)) * smoothstep(3.0, 2.8, s_(A)),
             8, 0.020, 0.034, 0.028, 22, lambda P, N, A: (-0.6, -0.8, 0.0), kS)
    for nm in ("FL", "FR"):
        coat(m, rng, picks, [nm], 4000, lambda P, N, A: behind(A) * smoothstep(1.8, 2.0, s_(A)) * smoothstep(3.05, 2.8, s_(A)),
             22, 0.017, 0.070, 0.042, 30, lambda P, N, A: (-0.75, -0.65, 0.1 * sgn(P)), kL, seg=2, droop=0.5)
        coat(m, rng, picks, [nm], 3000, lambda P, N, A: smoothstep(0.5, 0.8, s_(A)) * smoothstep(2.0, 1.6, s_(A)) * (1 - 0.5 * behind(A)),
             14, 0.036, 0.055, 0.050, 16, lambda P, N, A: (-0.5, -0.85, 0.0), kS)
    # the tail's brush: long hair all round it, hanging behind and below
    coat(m, rng, picks, ["tail"], 5000, lambda P, N, A: smoothstep(0.1, 0.6, s_(A)) * (0.5 + 0.5 * smoothstep(-0.2, 0.9, np.cos(A[:, 1] * 2 * math.pi))),
         78, 0.030, 0.125, 0.066, 26, lambda P, N, A: unit(np.array([-0.3, -1.0, 0.0]) + 0.8 * N), kL, seg=2, droop=0.35)
    return [make_cards(m, "fur", picks, rng)]


def wob3(X, Y, Z, k=1.0):
    """A wobble over the animal's own space (so that the paint and the locks of hair agree on it)."""
    return (0.6 * np.sin(k * (X * 61 + Y * 37) + 1.3) + 0.5 * np.sin(k * (Y * 83 - X * 29 + Z * 47) + 0.4)
            + 0.45 * np.sin(k * (X * 140 + Z * 90 + Y * 55) + 2.1) + 0.35 * np.sin(k * (X * 230 - Y * 170 + Z * 60) + 0.7))


def cat_fields(pl, b, fl, hl, tl, X, Y, Z, s, Th, f=0.0, lock=0.0):
    """Bobby's coat where the skin is: (how white, how much a white hair shows through the black), each
    0 .. 1. b, fl, hl, tl: of the trunk and head, a foreleg, a hind leg, the tail."""
    hfr = pl["hf"]
    w = 0.6 * wob3(X, Y, Z) + 0.35 * f + 0.25 * lock      # (a coat's edges are hairs, not lines)
    wb = 0.6 * wob3(X, Y, Z) + 1.0 * f + 0.7 * lock       # (on the body, longer ones)
    edge = lambda d, soft: smoothstep(-soft, soft, d)
    # the saddle: from the nape back; its front edge runs from behind the ears down and back to the elbow
    front = np.interp(Th, [0.0, 0.07, 0.13, 0.22, 0.34, 0.50, 0.66, 0.80, 1.0], [13.4, 13.1, 11.9, 11.0, 9.9, 8.9, 8.0, 7.3, 7.0])
    trunk = np.maximum(edge(s - front - 0.20 * wb, 0.16), edge(Th - (0.85 + 0.02 * w) + 0.10 * smoothstep(5.0, 7.0, s), 0.03) * smoothstep(1.2, 2.4, s))
    # the front of the thigh: a white wedge, its point high on the hip, the black behind it running down to the hock
    back_ = np.interp(Y, [0.10, 0.15, 0.20, 0.25], [-0.152, -0.141, -0.127, -0.108])
    ahead = np.interp(Y, [0.10, 0.15, 0.20, 0.25], [-0.034, -0.046, -0.064, -0.082])
    wedge = edge(X - back_ - 0.0065 * wb, 0.004) * edge(ahead - X - 0.004 * wb, 0.004) * smoothstep(0.262, 0.240, Y + 0.004 * wb)
    trunk = np.maximum(trunk, wedge * smoothstep(0.35, 0.45, Th))
    behind = np.cos(Th * 2 * math.pi)       # (round a leg: 1 behind it, -1 ahead)
    hind = 1 - edge(behind - (0.12 + 0.17 * wb), 0.20) * smoothstep(0.040, 0.054, Y + 0.005 * wb)
    hind = mix(hind, wedge, smoothstep(0.125, 0.155, Y))
    # the head: a black mask over the ears, eyes and cheeks; a white blaze widening into the muzzle; white below
    hx, hn = hfr.local(X, Y)
    Zh = Z / hfr.k
    wide = np.interp(hn, [-0.014, -0.006, 0.003, 0.010, 0.018, 0.026, 0.034, 0.041], [0.0300, 0.0190, 0.0130, 0.0124, 0.0150, 0.0164, 0.0125, -0.004])
    ragged = smoothstep(0.020, 0.036, hn)       # (its top is a soft fringe of hairs)
    blaze = edge(wide - Zh + (0.0018 + 0.0022 * ragged) * w, 0.0011 + 0.0012 * ragged) * smoothstep(0.030, 0.038, hx)
    low = np.interp(Zh, [0.010, 0.016, 0.024, 0.034, 0.046], [0.0010, -0.0060, -0.0135, -0.0205, -0.0290])
    head = np.maximum(blaze, edge(low - hn + 0.0022 * w, 0.0016))
    eye_ = np.sqrt((hx - 0.0635) ** 2 + (1.15 * (hn - 0.0046)) ** 2 + (Zh - 0.0240) ** 2)
    head = head * smoothstep(0.0172, 0.0190, np.sqrt(eye_ ** 2 - (hx - 0.0635) ** 2 * 0.75) + 0.0006 * w)      # (the lids are black all round)
    collar = edge((13.75 + 0.12 * w) - s, 0.18) * smoothstep(0.08, 0.15, Th)
    head = np.maximum(head, collar)
    wh = np.where(b, mix(trunk, head, smoothstep(13.2, 13.5, s)), np.where(fl, 1.0, np.where(hl, hind, 0.0)))
    # two thin arcs of white hairs down the flank, and a few by themselves anywhere in the black
    arc = lambda x0, k: smoothstep(0.019, 0.0, np.abs(X - x0 - k * (Y - 0.215) ** 2 + 0.15 * (0.24 - Y) + 0.0015 * w)) * smoothstep(0.150, 0.170, Y) * smoothstep(0.285, 0.262, Y)
    streak = np.where(b & (s < 9), np.maximum.reduce([arc(0.040, 8.0), 0.85 * arc(-0.012, 6.0), 0.55 * smoothstep(0.045, 0.0, np.hypot(X + 0.112, 1.3 * (Y - 0.262)))]), 0.0)
    return np.clip(wh, 0, 1), np.clip(streak, 0, 1)


def cat_tone(m, hv, P):
    """The region a lock of the cat's hair wears, by the coat where it grows."""
    in_ = lambda *n: np.array([any(m.span[k][0] <= hv < m.span[k][1] for k in n)])
    a = m.attr[hv]
    wh, _ = cat_fields(m.pl, in_("body"), in_("FL", "FR"), in_("HL", "HR"), in_("tail"), np.array([P[0]]), np.array([P[1]]), np.array([abs(P[2])]),
                       np.array([a[0]]), np.array([a[1]]))
    return "tuft_catwhite" if wh[0] > 0.5 else "tuft_catblack"


def paint_cat(cv, rng, m):
    A, pid, names = raster(m)
    X, Y, Z, Sx, Th = (A[..., i] for i in range(5))
    Z = np.abs(Z)
    yy, xx = np.mgrid[0:S, 0:S]
    fine, lock, mott = fur_noise(rng)
    tick = fbm(rng, S, S, 0.3, 30.0)
    part = lambda *n: np.isin(pid, [names.index(k) for k in n if k in names])
    pl = m.pl
    DARK, WHITE, PINK = rgb(20, 19, 20), rgb(242, 239, 233), rgb(234, 174, 164)
    b, fl, hl, tl = part("body"), part("FL", "FR"), part("HL", "HR"), part("tail")
    f = np.where(b, fine, fine.T)
    lk = np.where(b, lock, lock.T)
    s = Sx
    wh, streak = cat_fields(pl, b, fl, hl, tl, X, Y, Z, s, Th, f, lock)
    hd = b & (s >= 13.0)
    hx, hn = pl["hf"].local(X, Y)
    hk = pl["hf"].k
    Zh = Z / hk
    # --- black, a little brown where the light has been at it, and white
    col = DARK * np.clip(1 + 0.16 * tick + 0.34 * f + 0.14 * lk + 0.08 * np.tanh(mott) + 0.9 * smoothstep(1.7, 2.6, f), 0.4, 3)[..., None]
    col = mix(col, WHITE * 0.80, np.clip(1.5 * (streak + 0.42 * f + 0.22 * lk - 0.72), 0, 0.92) * (streak > 0.02))
    col = mix(col, WHITE * (0.92 + 0.05 * f + 0.04 * lk)[..., None], wh)
    # the nose's leather, its nostrils, the lips' line and cleft, from the sculpt itself
    face = {k: np.full((S, S), 1.0) for k in ("nose", "nostril", "pads", "chin")}
    near = hd & (hx > 0.05)
    for k, v_ in cat_face(np.stack([hx[near], hn[near], Zh[near]], -1)).items():
        if k in face:
            face[k][near] = v_
    nose = smoothstep(0.0011, 0.0003, face["nose"]) * near
    muz = near & (hn < -0.0205)
    col = mix(col, PINK, near * smoothstep(0.0055, 0.0015, face["nose"]) * 0.45)     # (pink skin through the short hair round it)
    col = mix(col, PINK * 0.97, nose)
    col = mix(col, rgb(176, 108, 104), smoothstep(0.0006, -0.0001, face["nostril"]) * near)
    lip = np.maximum(smoothstep(0.0011, 0.0002, np.abs(face["pads"] - face["chin"])) * smoothstep(0.0050, 0.0030, face["pads"]) * smoothstep(0.0125, 0.0060, Zh),
                     smoothstep(0.0010, 0.0003, Zh) * smoothstep(-0.0210, -0.0225, hn) * smoothstep(-0.0365, -0.0345, hn) * (hx > 0.076)) * muz
    col = mix(col, rgb(206, 158, 150), lip * 0.70)
    dots = smoothstep(0.55, 0.85, np.sin(hn * 1900 + 0.6) * np.sin(hx * 1700)) * smoothstep(0.0012, 0.0004, face["pads"]) * smoothstep(0.004, 0.007, Zh) * near
    col = mix(col, col * 0.80, dots * 0.5)       # (where the whiskers root)
    paws = np.where(fl | hl, smoothstep(0.004, 0.0, Y), 0)
    col = mix(col, rgb(206, 146, 136), paws)
    toes = np.where(fl | hl, smoothstep(0.016, 0.008, Y) * smoothstep(0.80, 0.96, np.cos(2 * math.pi * (Z - 0.036) / 0.0085) * 0.5 + 0.5) * smoothstep(0.3, 0.9, np.cos((Th - 0.5) * 2 * math.pi)), 0)
    col = mix(col, col * 0.72, toes)
    hgt = (0.085 * f + 0.010 * lk + 0.010 * tick)      # (a sleek coat: it lies flat)
    rough = np.full((S, S), 0.62, np.float32) + 0.06 * f
    rough = mix(rough, 0.40, nose)
    ao = 1 - 0.35 * lip - 0.40 * np.where(b, smoothstep(0.82, 1.0, Th) * smoothstep(1.5, 3.5, s) * smoothstep(9.0, 7.8, s), 0) \
           - 0.30 * np.where(fl | hl, smoothstep(0.1, 0.25, Th) * smoothstep(0.4, 0.25, Th) * smoothstep(3.0, 1.0, s), 0)
    ok = (pid >= 0) & (b | fl | hl | tl)
    cv.col = np.where(ok[..., None], col, cv.col)
    cv.hgt = np.where(ok, hgt, cv.hgt)
    cv.rough = np.where(ok, np.clip(rough, 0.3, 1), cv.rough)
    cv.ao = np.where(ok, ao, cv.ao)
    cv.done |= ok
    # --- ears
    sy, sx = cv.box("trailcat_ear")
    u = (xx[sy, sx] - sx.start) / (sx.stop - sx.start)
    v = (yy[sy, sx] - sy.start) / (sy.stop - sy.start)
    h_ = fine.T[yy[sy, sx], xx[sy, sx]]
    # (black behind; inside, pink skin along the outer edge under long white hairs)
    outer = mix(DARK, rgb(44, 36, 34), smoothstep(0.32, 0.92, v))[...] * (1 + 0.08 * h_ + 0.14 * tick[yy[sy, sx], xx[sy, sx]])[..., None]
    l_ = lock.T[yy[sy, sx], xx[sy, sx]]
    t_ = np.clip(u / 0.5, 0, 1)      # 0 the inner edge, 1 the outer
    hair = fine[(yy[sy, sx] * 0.75 + xx[sy, sx] * 0.62).astype(int) % S, (xx[sy, sx] * 0.75 - yy[sy, sx] * 0.62).astype(int) % S]
    inner_ = mix(rgb(206, 156, 150), rgb(236, 194, 187), v)
    inner_ = mix(inner_, rgb(84, 64, 64), smoothstep(0.85, 0.30, t_) * smoothstep(0.95, 0.3, v) * 0.85)      # (the hollow is darker under the hair)
    inner_ = mix(inner_, rgb(250, 248, 244), np.clip(0.42 + 0.60 * hair, 0, 1) * smoothstep(0.92, 0.55, t_ + 0.12 * hair) * smoothstep(0.16, 0.34, v))
    inner_ = mix(inner_, rgb(250, 247, 243), smoothstep(0.80, 0.97, v) * 0.7 + smoothstep(0.93, 0.98, t_) * 0.6 * smoothstep(0.3, 0.5, v))      # (the white down of the rim)
    inner_ = mix(inner_, DARK * 1.2, np.clip(smoothstep(0.40, 0.20, v + 0.06 * hair) + smoothstep(0.10, 0.02, t_ + 0.04 * hair) * smoothstep(1.0, 0.7, v), 0, 1))
    cv.col[sy, sx] = mix(outer, inner_, smoothstep(0.50, 0.47, u) * smoothstep(0.0, 0.03, u))
    cv.hgt[sy, sx] = 0.05 * h_
    cv.rough[sy, sx] = 0.7
    cv.done[sy, sx] = True
    # --- the jaw: white chin; the tongue
    sy, sx = cv.box("trailcat_jaw")
    u = (xx[sy, sx] - sx.start) / (sx.stop - sx.start)
    uj = u / 0.72
    top = smoothstep(0.30, 0.36, uj) * smoothstep(0.70, 0.64, uj)
    skin = mix(WHITE * 0.95, rgb(110, 50, 54), top)
    cv.col[sy, sx] = np.where((u > 0.74)[..., None], rgb(214, 118, 126), skin)
    cv.rough[sy, sx] = 0.6
    cv.hgt[sy, sx] = 0
    cv.done[sy, sx] = True
    # --- the eye: all iris but for its dark rim (the lids are modelled), pale at the edge, a slit
    sy, sx = cv.box("trailcat_eye")
    n = sy.stop - sy.start
    v, u = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    v = v * (0.0122 / 0.0150)
    r_ = np.hypot(u, v)
    a = np.arctan2(v, u)
    iris = mix(rgb(198, 200, 118), rgb(228, 228, 164), smoothstep(0.15, 0.70, r_)) * (0.95 + 0.05 * np.sin(a * 31 + 4 * r_) * np.sin(a * 13))[..., None]
    iris = mix(iris, rgb(104, 104, 58), smoothstep(0.60, 0.88, r_) * 0.9)
    iris = iris * (1 - 0.55 * smoothstep(-0.10, -0.42, v))[..., None]      # (the upper lid's shadow)
    iris = mix(iris, rgb(14, 12, 12), smoothstep(0.93, 0.98, r_))
    iris = mix(iris, rgb(8, 8, 10), smoothstep(1.0, 0.82, np.sqrt((u / (0.045 * np.sqrt(np.clip(1 - (v / 0.62) ** 2, 0, 1)) + 1e-4)) ** 2)) * (np.abs(v) < 0.62))
    iris = mix(iris, rgb(250, 252, 255), smoothstep(0.075, 0.035, np.hypot(u - 0.17, v + 0.24)))
    cv.col[sy, sx] = iris
    cv.rough[sy, sx] = np.where(r_ < 0.97, 0.30, 0.75)
    cv.hgt[sy, sx] = 0
    cv.done[sy, sx] = True
    # --- whiskers: white hairs fanning from the pad (on the left of the card)
    from PIL import ImageDraw
    sy, sx = cv.box("whisker")
    w, h, ss_ = sx.stop - sx.start, sy.stop - sy.start, 4
    al = Image.new("L", (w * ss_, h * ss_), 0)
    d = ImageDraw.Draw(al)
    for k in range(7):
        a0 = (k - 3) * 0.085 + (rng.random() - 0.5) * 0.03
        ln = (0.72 + 0.26 * rng.random()) * w * ss_
        pts = [(t * ln, h * ss_ * (0.5 + math.tan(a0) * t * ln / (h * ss_) + 0.06 * t * t * (1 if k % 2 else -1))) for t in np.linspace(0, 1, 12)]
        for q in range(11):
            d.line([pts[q], pts[q + 1]], fill=255, width=max(2, int(round(ss_ * 1.7 * (1 - 0.55 * q / 11)))))
    al = np.asarray(al.resize((w, h), Image.LANCZOS), np.float32) / 255
    cv.col[sy, sx] = rgb(244, 242, 236)
    cv.mask[sy, sx] = np.clip(al * 1.6, 0, 1)
    cv.rough[sy, sx] = 0.5
    cv.hgt[sy, sx] = 0
    cv.done[sy, sx] = True
    # --- the locks of the coat: short, black and white
    kw = dict(n=46, wave=0.12, lo=0.35, thick=1.0, fan=0.62, core=0.24)
    paint_tufts(cv, rng, "tuft_catblack", DARK * 1.4, DARK * 0.8, **kw)
    paint_tufts(cv, rng, "tuft_catwhite", WHITE, WHITE * 0.74, **kw)


def cat_cards(pl, rig, m):
    """The coat's locks (short: they break the outline and no more), and the whiskers: a fan each side of
    the muzzle, a few hairs over each eye."""
    hf = pl["hf"]
    rng = np.random.default_rng(78)
    picks = []
    key = lambda v, P: cat_tone(m, v, P)
    sgn = lambda P: (1.0 if P[2] >= 0 else -1.0)
    s_, t_ = (lambda A: A[:, 0]), (lambda A: A[:, 1])
    back = lambda P, N, A: (-0.85, -0.10 - 0.75 * A[1], 0.10 * sgn(P))
    B = ["body"]
    sk = dict(sink=0.003, twist=22.0)
    coat(m, rng, picks, B, 9000, lambda P, N, A: smoothstep(0.8, 1.6, s_(A)) * smoothstep(9.8, 9.0, s_(A)) * smoothstep(0.86, 0.74, t_(A)),
         280, 0.016, 0.026, 0.022, 4, back, key, **sk)
    coat(m, rng, picks, B, 6000, lambda P, N, A: smoothstep(2.2, 3.0, s_(A)) * smoothstep(8.6, 7.8, s_(A)) * smoothstep(0.78, 0.9, t_(A)),
         44, 0.018, 0.024, 0.024, 22, lambda P, N, A: (-0.7, -0.7, 0.0), key, **sk)
    coat(m, rng, picks, B, 6000, lambda P, N, A: smoothstep(9.0, 9.8, s_(A)) * smoothstep(13.5, 12.8, s_(A)) * smoothstep(0.62, 0.50, t_(A)),
         44, 0.016, 0.024, 0.022, 3, back, key, **sk)
    coat(m, rng, picks, B, 6000, lambda P, N, A: smoothstep(8.2, 9.0, s_(A)) * smoothstep(13.6, 13.0, s_(A)) * smoothstep(0.50, 0.62, t_(A)),
         56, 0.016, 0.026, 0.024, 12, lambda P, N, A: (-0.25, -1.0, 0.25 * sgn(P)), key, **sk)
    coat(m, rng, picks, B, 5000, lambda P, N, A: smoothstep(13.3, 13.8, s_(A)) * smoothstep(17.0, 16.2, s_(A)) * smoothstep(0.38, 0.5, t_(A)) * smoothstep(0.96, 0.84, t_(A)),
         26, 0.013, 0.015, 0.014, 3, lambda P, N, A: (-0.9, -0.3, 0.10 * sgn(P)), key, **sk)
    coat(m, rng, picks, B, 4000, lambda P, N, A: smoothstep(13.3, 13.8, s_(A)) * smoothstep(16.6, 16.0, s_(A)) * smoothstep(0.45, 0.32, t_(A)) * smoothstep(0.14, 0.20, t_(A)),
         18, 0.014, 0.018, 0.018, 10, lambda P, N, A: (-0.9, -0.2, 0.3 * sgn(P)), key, sink=0.002, twist=25.0)
    behind = lambda A: smoothstep(0.35, 0.9, np.cos(A[:, 1] * 2 * math.pi))
    for nm in ("HL", "HR"):
        coat(m, rng, picks, [nm], 3000, lambda P, N, A: behind(A) * smoothstep(0.1, 0.3, s_(A)) * smoothstep(2.0, 1.7, s_(A)),
             16, 0.016, 0.026, 0.024, 14, lambda P, N, A: (-0.5, -0.85, 0.1 * sgn(P)), key, **sk)
        coat(m, rng, picks, [nm], 3000, lambda P, N, A: (1 - behind(A)) * smoothstep(0.1, 0.3, s_(A)) * smoothstep(1.7, 1.3, s_(A)),
             14, 0.020, 0.024, 0.022, 5, lambda P, N, A: (-0.6, -0.8, 0.0), key, **sk)
    for nm in ("FL", "FR"):
        coat(m, rng, picks, [nm], 3000, lambda P, N, A: smoothstep(0.5, 0.8, s_(A)) * smoothstep(2.6, 2.1, s_(A)),
             14, 0.020, 0.022, 0.020, 5, lambda P, N, A: (-0.5, -0.85, 0.0), key, **sk)
    tp = np.array(CAT_TAIL)[:, :2]

    def along_tail(P, N, A):        # (the hair lies along the tail wherever it bends, and a little down)
        d = unit(tp[min(int(A[0]), 5) + 1] - tp[min(int(A[0]), 5)])
        return (d[0], d[1] - 0.12, 0.0)
    coat(m, rng, picks, ["tail"], 5000, lambda P, N, A: smoothstep(0.0, 0.4, s_(A)) * smoothstep(5.9, 5.6, s_(A)),
         96, 0.020, 0.046, 0.026, 12, along_tail, key, sink=0.003, twist=30.0)
    p = make_cards(m, "fur", picks, rng)
    P_, uv_, W_, weld_, tris_ = list(p.P), list(p.uv), list(p.W), list(p.weld), list(p.tris)
    host, lean = list(p.host), list(p.lean)
    b0, b1 = m.span["body"]

    def card(root, along, across, length, width, flip, sheet="whisker", w=None, seg=1, droop=0.0):
        hv = b0 + int(np.argmin(((m.P[b0:b1] - root) ** 2).sum(1)))
        k = len(P_)
        for t in np.linspace(0.0, 1.0, seg + 1):       # (a long one bends down under its own weight)
            for sg, v in ((-1, 0.0), (1, 1.0)):
                P_.append(root + along * length * t - np.array([0.25, 1.0, 0.0]) * length * droop * t * t + across * width * sg * (0.25 + 0.75 * t))
                uv_.append(reg_uv(sheet, t, v if not flip else 1 - v))
                W_.append(m.W[hv] if w is None else w)
                weld_.append(len(weld_))
                host.append(hv)
                lean.append(np.zeros(3))
        for q in range(k, k + 2 * seg, 2):
            tris_.extend([(q, q + 1, q + 3), (q, q + 3, q + 2)])
    for side in (1, -1):
        root = np.array(hf(0.0815, -0.0240, side * 0.0190))
        for tilt, back_ in ((0.10, -0.25), (-0.22, -0.10)):
            along = unit(np.array(hf.v(back_, tilt, side * 1.0)))
            across = unit(np.cross(along, np.array([0.3, 0.0, side * -0.2]) + np.array(hf.v(1.0, 0.0, 0.0))))
            card(root, along, across, 0.088, 0.017, side < 0, seg=6, droop=0.42)
        root = np.array(hf(0.0600, 0.0225, side * 0.0190))
        along = unit(np.array(hf.v(-0.20, 0.75, side * 0.65)))
        card(root, along, unit(np.cross(along, np.array(hf.v(1.0, 0.0, 0.0)))), 0.060, 0.0105, side < 0, seg=6, droop=0.25)
    q = Part("fur")
    q.P, q.uv, q.W, q.weld, q.tris = P_, uv_, W_, weld_, tris_
    q.done()
    q.host, q.lean, q.sheet = np.array(host, int), np.array(lean, float), True
    return [q]


PAINTERS = {"collie": paint_collie, "trailcat": paint_cat}


def build_textures(names=None):
    rng = np.random.default_rng(20267)
    cv = Canvas()
    for s in PLANS:
        PAINTERS[s](cv, rng, model(s))
    finish(cv)
    print("wrote the %s atlas to %s" % (ATLAS, TEX))


def atlas_mean_linear():
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64) / 255.0
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
    return [float(v) for v in lin[mask].mean(axis=0)]


def write_models(names, only=None):
    mean = atlas_mean_linear()
    for s in names:
        m = model(s)
        for pose in pose_names(s):
            if only and pose not in only:
                continue
            diag = {}
            P, N = make(s, pose, diag)
            if max(diag.values()) > 5e-4:
                print('   %s %s: out of reach by' % (s, pose), {k: round(v, 3) for k, v in diag.items() if v > 5e-4})
            assert len(m.T) <= BUDGET, "%s: %d triangles, over the budget of %d" % (s, len(m.T), BUDGET)
            write_glb(os.path.join(MODEL_DIR, "mam_%s_%s.glb" % (s, pose)), "mam_%s_%s" % (s, pose), P, N, m.uv, m.T, mean)
        print("%s: %d triangles, %d vertices a model" % (s, len(m.T), len(m.P)))


def check(names):
    """Verify the written files, and print each cycle's frames, stride length and speed."""
    ok = True

    def bad(msg):
        nonlocal ok
        ok = False
        print("   FAIL", msg)
    for suffix in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
        im = Image.open(os.path.join(TEX, ATLAS + suffix))
        if im.size != (S, S):
            bad("%s%s is %s" % (ATLAS, suffix, im.size))
    for s in names:
        m = model(s)
        base = None
        frames = {}
        for pose in pose_names(s):
            path = os.path.join(MODEL_DIR, "mam_%s_%s.glb" % (s, pose))
            if not os.path.exists(path):
                bad(path + " is missing")
                continue
            j, acc = read_glb(path)
            prim = j["meshes"][0]["primitives"][0]
            P, N, uv, T = tuple(acc(prim["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0")) + (acc(prim["indices"]).reshape(-1, 3),)
            if len(j["meshes"]) != 1 or len(j["meshes"][0]["primitives"]) != 1 or j["materials"][0]["name"] != "plant:" + ATLAS or "images" in j:
                bad("%s: not one primitive of plant:%s without images" % (pose, ATLAS))
            if len(T) > BUDGET:
                bad("%s: %d triangles" % (pose, len(T)))
            if abs(np.linalg.norm(N, axis=1) - 1).max() > 1e-3 or not np.isfinite(P).all():
                bad("%s: its normals or points are bad" % pose)
            if uv.min() < 0 or uv.max() > 1:
                bad("%s: uv outside the atlas" % pose)
            if base is None:
                base = (uv.copy(), T.copy())
            elif uv.shape != base[0].shape or T.shape != base[1].shape or np.abs(uv - base[0]).max() > 0 or (T != base[1]).any():
                bad("%s: not the same vertices as the other frames" % pose)
            lo = float(P[:, 1].min())
            held = pose in ("stand", "sit", "look")
            if (held and abs(lo) > 2e-3) or lo < -2e-3 or lo > 0.12:
                bad("%s: its lowest point is at %.3f m" % (pose, lo))
            frames[pose] = P
        ext = m.P.max(0) - m.P.min(0)
        print("%s: %d triangles, %d vertices a model, %d models; standing %.2f m long, %.2f m tall" % (s, len(m.T), len(m.P), len(frames), ext[0], ext[1]))
        for g, name in GAIT_KEYS:
            G = GAITS[s][name]
            n, S_ = G["frames"], G["stride"]
            slip = lift = 0.0
            for nm in m.legs:
                a, b = m.span[nm]
                idx = a + np.argsort(m.P[a:b, 1])[:10]       # the paw's sole
                td, duty = G["legs"][nm][:2]
                xs = []
                for i in range(n):
                    u = per(i / n - td)
                    if 0.03 < u < duty - 0.10 and "%s%d" % (g, i) in frames:        # (flat on the ground, the heel not yet rising)
                        Pf = frames["%s%d" % (g, i)]
                        xs.append(Pf[idx, 0].mean() + S_ * u)
                        lift = max(lift, float(Pf[idx, 1].min()))
                if len(xs) > 1:
                    slip = max(slip, float(np.ptp(xs)))
            print("   %-6s %2d frames, stride %.2f m, %.2f m/s (%.2f strides a second); a paw in its stance slips %.1f mm, floats %.1f mm"
                  % (name, n, S_, G["speed"], G["speed"] / S_, slip * 1000, lift * 1000))
            if slip > 0.004 or lift > 0.004:
                bad("%s %s: the paws slide" % (s, name))
    print("check:", "ok" if ok else "FAILED")
    return ok


# ----------------------------------------------------------------------------------------------
# previews (Blender as the Python module bpy)
# ----------------------------------------------------------------------------------------------
def bl_reset(res, samples):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 3
    sc.cycles.use_adaptive_sampling = False
    sc.render.threads_mode = "FIXED"
    sc.render.threads = int(os.environ.get("THREADS", "3"))
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    try:
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    return sc


_IMG = {}


def bl_material(mat):
    """The atlas on a material, as the game draws it: albedo, the cut-out, roughness, the DirectX normal map."""
    import bpy
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    def tex(suffix, srgb):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(os.path.join(TEX, ATLAS + suffix), check_existing=True)
        if not srgb:
            n.image.colorspace_settings.name = "Non-Color"
        return n
    nt.links.new(tex("_albedo.jpg", True).outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex("_rough.jpg", False).outputs["Color"], bsdf.inputs["Roughness"])
    cut = nt.nodes.new("ShaderNodeMath")
    cut.operation = "GREATER_THAN"
    cut.inputs[1].default_value = 0.5
    nt.links.new(tex("_mask.png", False).outputs["Color"], cut.inputs[0])
    nt.links.new(cut.outputs[0], bsdf.inputs["Alpha"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(tex("_normal.png", False).outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs[0], comb.inputs[0])
    nt.links.new(sep.outputs[1], inv.inputs[1])
    nt.links.new(inv.outputs[0], comb.inputs[1])
    nt.links.new(sep.outputs[2], comb.inputs[2])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(comb.outputs[0], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    try:
        mat.surface_render_method = "DITHERED"
    except Exception:
        pass


def bl_load(name, x=0.0, yaw=0.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.location.x += x
        ob.rotation_mode = "XYZ"
        ob.rotation_euler = (ob.rotation_euler[0], ob.rotation_euler[1], math.radians(yaw))
        for mt in ob.data.materials:
            bl_material(mt)
    return obs


def bl_stage(sc, ground=(0.16, 0.20, 0.07), sun=(48, -40), size=60.0, strength=3.2, pebbles=False):
    """Plain ground in daylight: a sun, a sky, the ground mottled so that a foot can be seen to stay put."""
    import bpy
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.55, 0.70, 1.0, 1)
    bg.inputs["Strength"].default_value = 0.9
    sd = bpy.data.lights.new("sun", "SUN")
    sd.energy, sd.angle = strength, math.radians(3.0)
    so = bpy.data.objects.new("sun", sd)
    sc.collection.objects.link(so)
    el, az = math.radians(sun[0]), math.radians(sun[1])
    so.rotation_euler = (math.pi / 2 - el, 0, az + math.pi / 2)
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, 0))
    g = bpy.context.active_object
    gm = bpy.data.materials.new("ground")
    gm.use_nodes = True
    nt = gm.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.95
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 9.0
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = 0.35, tuple(0.55 * c for c in ground) + (1,)
    ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = 0.70, tuple(1.3 * c for c in ground) + (1,)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    if pebbles:     # pale flecks, so that the ground can be seen going by
        vo = nt.nodes.new("ShaderNodeTexVoronoi")
        vo.inputs["Scale"].default_value = 7.0
        nt.links.new(mp.outputs["Vector"], vo.inputs["Vector"])
        lt = nt.nodes.new("ShaderNodeMath")
        lt.operation = "LESS_THAN"
        lt.inputs[1].default_value = 0.10
        nt.links.new(vo.outputs["Distance"], lt.inputs[0])
        mx = nt.nodes.new("ShaderNodeMixRGB")
        mx.inputs[2].default_value = (0.42, 0.40, 0.32, 1)
        nt.links.new(lt.outputs[0], mx.inputs[0])
        nt.links.new(ramp.outputs["Color"], mx.inputs[1])
        nt.links.new(mx.outputs[0], b.inputs["Base Color"])
    g.data.materials.append(gm)
    return g, mp


def bl_camera(sc, target, az, el, dist, fov=30.0, ortho=None):
    """A camera looking at target (x forward, y up, z across: the model's axes) from azimuth az (0 =
    from +z, the animal's side, its head to the right; 90 = from ahead), elevation el."""
    import bpy
    from mathutils import Vector
    cam = sc.camera
    if cam is None:
        cd = bpy.data.cameras.new("cam")
        cam = bpy.data.objects.new("cam", cd)
        sc.collection.objects.link(cam)
        sc.camera = cam
    a, e = math.radians(az), math.radians(el)
    t = Vector((target[0], -target[2], target[1]))
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    cam.location = t + d * dist
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    if ortho:
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = ortho
    else:
        cam.data.type = "PERSP"
        cam.data.angle = math.radians(fov)
    cam.data.clip_start, cam.data.clip_end = 0.05, 500
    return cam


def sheet(s, poses, path, views=((0, 4), (50, 10), (90, 4), (215, 12)), cell=(640, 520), samples=12, dist=None, cols=4, at=None):
    """Contact sheet: each pose (a row) from each view; with one view, the poses in rows of `cols`."""
    import bpy
    m = model(s)
    ext = m.P.max(0) - m.P.min(0)
    mid = (m.P.max(0) + m.P.min(0)) / 2
    dist = dist or 2.25 * max(ext[0], ext[1])
    one = len(views) == 1
    nc = min(cols, len(poses)) if one else len(views)
    nr = (len(poses) + nc - 1) // nc if one else len(poses)
    out = Image.new("RGB", (cell[0] * nc, cell[1] * nr))
    for r, pose in enumerate(poses):
        sc = bl_reset(cell, samples)
        bl_load("mam_%s_%s" % (s, pose))
        bl_stage(sc)
        for c, (az, el) in enumerate(views):
            bl_camera(sc, (mid[0], mid[1] * 0.95, 0) if at is None else at, az, el, dist)
            sc.render.filepath = "/tmp/dev/_cell.png"
            bpy.ops.render.render(write_still=True)
            out.paste(Image.open("/tmp/dev/_cell.png").convert("RGB"), ((r % nc) * cell[0], (r // nc) * cell[1]) if one else (c * cell[0], r * cell[1]))
    out.save(path)
    print("wrote", path)

def bl_animal(s):
    """The animal as one Blender mesh (the model's own arrays: what the .glb files hold), to be re-posed."""
    import bpy
    m = model(s)
    me = bpy.data.meshes.new(s)
    P, _ = make(s, "stand")
    me.from_pydata([(p[0], -p[2], p[1]) for p in P], [], [tuple(int(i) for i in t) for t in m.T])
    uvl = me.uv_layers.new(name="UVMap")
    li = np.array([l.vertex_index for l in me.loops])
    uvl.data.foreach_set("uv", np.stack([m.uv[li, 0], 1 - m.uv[li, 1]], 1).ravel().astype(np.float32))
    mat = bpy.data.materials.new("plant:" + ATLAS)
    bl_material(mat)
    me.materials.append(mat)
    ob = bpy.data.objects.new(s, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def bl_pose(ob, P, N):
    me = ob.data
    me.vertices.foreach_set("co", np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1).ravel().astype(np.float32))
    n = unit(np.stack([N[:, 0], -N[:, 2], N[:, 1]], 1))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.normals_split_custom_set_from_vertices([tuple(float(c) for c in v) for v in n])
    me.update()


def _ffmpeg(pattern, out, fps=30, text=None):
    import subprocess
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    print("wrote", out, os.path.getsize(out) // 1024, "kB")


def _view(s):
    m = model(s)
    ext = m.P.max(0) - m.P.min(0)
    return (m.P.max(0) + m.P.min(0)) / 2, max(ext[0], ext[1])


def turntable(s, out, frames=120, res=(960, 720), samples=10):
    """A full turn, standing on plain ground in daylight."""
    import bpy
    sc = bl_reset(res, samples)
    ob = bl_animal(s)
    bl_pose(ob, *make(s, "stand"))
    bl_stage(sc)
    mid, big = _view(s)
    bl_camera(sc, (0, mid[1] * 1.0, 0), 0, 9, 3.3 * big, fov=28.0)
    d = "/tmp/dev/tt_%s" % s
    os.makedirs(d, exist_ok=True)
    for i in range(frames):
        ob.rotation_euler = (0, 0, math.radians(-25 - 360.0 * i / frames))
        sc.render.filepath = "%s/%04d.png" % (d, i)
        bpy.ops.render.render(write_still=True)
    _ffmpeg(d + "/%04d.png", out)


def still(s, out, res=(1920, 1080), samples=48):
    """The animal standing, in daylight: three-quarter front from 3 m (left), from the side at 5 m and from
    behind and above at 6 m, where the rider's eyes are (right)."""
    import bpy
    W, H = res
    mid, big = _view(s)
    panels = [((0, 0, W // 2, H), (38, 9, 3.0), 26.0 * big / 1.06 + 1.0, (mid[0] + 0.03, mid[1] * 0.95, 0)),
              ((W // 2, 0, W - W // 2, H // 2), (0, 4, 5.0), 17.0 * big / 1.06 + 1.0, (mid[0], mid[1] * 0.95, 0)),
              ((W // 2, H // 2, W - W // 2, H - H // 2), (258, 12, 6.0), 19.0 * big / 1.06 + 1.0, (mid[0] + 0.05, mid[1] * 1.0, 0))]
    img = Image.new("RGB", (W, H))
    for (x, y, w, h), (az, el, dist), fov, tgt in panels:
        sc = bl_reset((w, h), samples)
        ob = bl_animal(s)
        bl_pose(ob, *make(s, "stand"))
        bl_stage(sc)
        cam = bl_camera(sc, tgt, az, el, dist, fov=fov)
        cam.data.sensor_fit = "HORIZONTAL"
        sc.render.filepath = "/tmp/dev/_still_%s.png" % s
        bpy.ops.render.render(write_still=True)
        img.paste(Image.open("/tmp/dev/_still_%s.png" % s).convert("RGB"), (x, y))
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    d.line([(W // 2, 0), (W // 2, H)], fill=(20, 24, 30), width=2)
    d.line([(W // 2, H // 2), (W, H // 2)], fill=(20, 24, 30), width=2)
    for (x, y, w, h), (az, el, dist), fov, tgt in panels:
        d.text((x + 16, y + 12), "%s, from %.0f m" % ("three-quarter front" if az == 38 else "side" if az == 0 else "from behind", dist), fill=(20, 24, 30), font_size=22)
    img.save(out)
    print("wrote", out)


def gait_frames(s, name):
    g = GAITS[s][name]
    return [make(s, "x", t=i / g["frames"]) if False else pose_model(model(s), gait_spec(s, name, i / g["frames"])) for i in range(g["frames"])]


def runvideo(s, out, secs=2.0, fps=30, res=(960, 412), samples=6):
    """Walk, trot and gallop from the side at their real speeds over ground that goes by at that speed. The
    poses are the flipbook's frames, each blended into the next in a straight line (as the game may do)."""
    import bpy
    sc = bl_reset(res, samples)
    ob = bl_animal(s)
    g0, mp = bl_stage(sc, pebbles=True)
    mid, big = _view(s)
    bl_camera(sc, (mid[0], mid[1] * 0.9, 0), 0, 5, 3.6 * big, fov=28.0)
    d = "/tmp/dev/run_%s" % s
    os.makedirs(d, exist_ok=True)
    if not os.environ.get("RESUME"):       # (RESUME=1: keep the frames a run that was cut short has rendered)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
    k = 0
    for _, name in GAIT_KEYS:
        g = GAITS[s][name]
        F = gait_frames(s, name)
        period = g["stride"] / g["speed"]
        n = max(1, round(secs / period))
        nf = int(round(n * period * fps))
        for i in range(nf):
            if os.path.exists("%s/%04d.png" % (d, k)):
                k += 1
                continue
            tt = i / fps
            ph = per(tt / period) * len(F)
            a = int(ph) % len(F)
            b = (a + 1) % len(F)
            w = ph - int(ph)
            bl_pose(ob, F[a][0] * (1 - w) + F[b][0] * w, F[a][1] * (1 - w) + F[b][1] * w)
            mp.inputs["Location"].default_value = (g["speed"] * tt, 0, 0)
            sc.render.filepath = "%s/%04d.png" % (d, k)
            bpy.ops.render.render(write_still=True)
            from PIL import ImageDraw
            im = Image.open(sc.render.filepath).convert("RGB")
            ImageDraw.Draw(im).text((24, 20), "%s  %.2f m/s  stride %.2f m" % (name, g["speed"], g["stride"]), fill=(20, 24, 30), font_size=26)
            im.save(sc.render.filepath)
            k += 1
    _ffmpeg(d + "/%04d.png", out, fps)


def main():
    args = sys.argv[1:]
    roots = [a for a in args if "=" not in a and (os.sep in a or a == ".")]
    if roots:
        set_root(roots[0])
    steps = [a for a in args if a in ("textures", "models", "check", "sheet", "turntable", "run", "still")]
    names = [n for n in SPECIES if n in args and n in PLANS] or list(PLANS)
    for d in (TEX, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    if "textures" in steps:
        build_textures()
    if "models" in steps:
        write_models(names)
    if "check" in steps and not check(names):
        sys.exit(1)
    if "sheet" in steps:
        poses = [a[5:].split(",") for a in args if a.startswith("pose=")]
        views = [tuple(float(x) for x in a[5:].split(",")) for a in args if a.startswith("view=")]
        cell = [tuple(int(x) for x in a[5:].split("x")) for a in args if a.startswith("cell=")]
        dist = [float(a[5:]) for a in args if a.startswith("dist=")]
        out = [a[4:] for a in args if a.startswith("out=")]
        for s in names:
            kw = {}
            if views:
                kw["views"] = views
            if cell:
                kw["cell"] = cell[0]
            if dist:
                kw["dist"] = dist[0]
            for a in args:
                if a.startswith("at="):
                    kw["at"] = tuple(float(x) for x in a[3:].split(","))
            sheet(s, poses[0] if poses else ["stand"], out[0] if out else "/tmp/dev/sheet_%s.png" % s, **kw)

    pv = ([a[8:] for a in args if a.startswith("preview=")] or ["/tmp/dev"])[0]
    short = {"collie": "collie", "trailcat": "cat"}
    for st_, fn, sfx in (("still", still, ".png"), ("turntable", turntable, "-turntable.mp4"), ("run", runvideo, "-run.mp4")):
        if st_ in steps:
            for s in names:
                fn(s, os.path.join(pv, short[s] + sfx))

if __name__ == "__main__":
    main()
