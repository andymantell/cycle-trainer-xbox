# build_ruins.py - the named routes' landmarks (they were the first game's flat-coloured models, game/blender/routes.py;
# a course sets each down by name, so each keeps its name, origin, facing and, near enough, its footprint):
#
#     natural_arch    an Entrada sandstone arch astride the trail, 26 m across along Z, the trail along X through it:
#                     what the old one left open (CLEAR) is left open. Two fins thinning to a span, beds cut back
#                     and standing proud, blocks and scree about the feet. It runs on 1.6 m below y = 0.
#     castle_ruin     a border tower house on a moor: an 8 m square of rubble walls 1.5 m thick, its front fallen
#                     (towards +Z), slits splayed inwards, a fireplace, joist sockets, a garderobe in the +X wall and
#                     its chute; from its front corner a barmkin wall runs to x = 13 with a round-headed gate. Ivy.
#     inn             a drovers' inn, 15 x 6.2 m along X, limewashed rubble under slates, a stone porch towards +Z,
#                     sashes, two stacks, casks, a bench, a mounting block; a ram's head on a sign out in front, turned
#                     45 degrees so that it is seen from the road both ways.
#     stone_circle    twelve granite stones 15 m across, 0.8 to 2.2 m high, two fallen; each runs on 0.8 m down.
#     lost_temple     a small Maya pyramid, five tiers, a steep stair towards +Z, a room and its roof comb on top,
#                     black with algae, its corners down, a strangler fig's roots, creepers and ferns over it.
#     fox             an Inari shrine's fox seated on a stepped plinth, looking to +Z, a red bib at its neck.
#
# One atlas, "ruins", every surface painted here (nothing from a photograph: photographs of the real things were looked
# at for how they are built and weather, no more). Every model has a "_mid" twin (a quarter of its triangles at most)
# and a "_far" twin (100 at most) on the same atlas.
# The rock, the ruins, the stones and the fox are solids: a signed distance worked out on a grid (Grid), its skin taken
# (skin_of) and thinned to a budget (thin), then laid on the atlas, cut where a region repeats (dress, lay). The inn, the
# stairs, roots, plants and dressed stones are built face by face, with build_buildings.py's kit and the helpers of
# build_trailprops.py and build_farmprops.py, and the same conventions: Y up, metres, origin at the base centre on the
# ground; one mesh / one primitive per .glb with POSITION, NORMAL, TEXCOORD_0, material "plant:ruins", no images
# embedded; DirectX normal maps; baseColorFactor = the mean linear colour of the atlas.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed; the lot takes three minutes):
#
#     python3 -I tools/buildings/build_ruins.py              # textures + models + check
#     python3 -I tools/buildings/build_ruins.py textures     # only the atlas (then the models too: they carry its mean colour)
#     python3 -I tools/buildings/build_ruins.py models       # only the .glb files
#     python3 -I tools/buildings/build_ruins.py check        # verify the written files
#     python3 -I tools/buildings/build_ruins.py lineup [out.jpg]   # daylight views at eye height, labelled
#     python3 -I tools/buildings/build_ruins.py inn ...      # any step, only for those models (or those views)
#
# Output (relative to the repo root):
#     game/assets/models/{natural_arch,castle_ruin,inn,stone_circle,lost_temple,fox}{,_mid,_far}.glb
#     game/assets/plants/textures/ruins_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#
# Everything is procedural with fixed seeds, so the build is deterministic.
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
import build_buildings as bb  # noqa: E402
import build_farmprops as fp  # noqa: E402
import build_med as med  # noqa: E402
import build_trailprops as tp  # noqa: E402
from build_buildings import Atlas, Layer, Mesh, V, mix  # noqa: E402
from build_farmprops import card, into, lump, rot_x, rot_y, rot_z  # noqa: E402
from build_plants import blur, rgb, smoothstep, unit  # noqa: E402
from build_trailprops import ONE, UP, bar, cap, colonies, font, loft, poly_mask, read_glb, ref_post, softwood, tube  # noqa: E402

TEX, MODEL_DIR, S = bp.TEX, bp.MODEL_DIR, bb.S
ATLAS = "ruins"
T_ = math.radians


# ----------------------------------------------------------------------------------------------
# solids: a signed distance on a grid (negative inside), its skin, the skin thinned to a budget
# ----------------------------------------------------------------------------------------------
class Grid:
    """A block of space from lo to hi in cells of h metres. F: the distance at its points, filled in by a model."""

    def __init__(self, lo, hi, h, seed):
        self.lo, self.h = np.asarray(lo, float), float(h)
        self.n = np.ceil((np.asarray(hi, float) - self.lo) / h).astype(int) + 1
        ax = [(self.lo[a] + np.arange(self.n[a]) * h).astype(np.float32) for a in range(3)]
        self.ax = ax
        self.X, self.Y, self.Z = np.meshgrid(*ax, indexing="ij", sparse=True)
        self.rng = np.random.default_rng(seed)

    def noise(self, fx, fy=None, fz=None, beta=3.0):
        """Fractal noise in space, zero mean and unit spread, its largest features fx by fy by fz metres."""
        f = (fx, fy or fx, fz or fx)
        n = [int(math.ceil(k * 1.15 / 4) * 4) for k in self.n]
        k = [np.fft.fftfreq(n[0])[:, None, None], np.fft.fftfreq(n[1])[None, :, None], np.fft.rfftfreq(n[2])[None, None, :]]
        r = np.sqrt(sum((k[a] * f[a] / self.h) ** 2 for a in range(3))).astype(np.float32)
        amp = np.where(r >= 1.0, np.maximum(r, 1e-6) ** (-beta / 2 - 0.5), 0.0).astype(np.float32)
        s = np.fft.irfftn(amp * np.exp(2j * np.pi * self.rng.random(amp.shape, np.float32)).astype(np.complex64), s=n, axes=(0, 1, 2)).astype(np.float32)
        s = s[:self.n[0], :self.n[1], :self.n[2]]
        return (s - s.mean()) / (s.std() + 1e-9)

    def box(self, c, half, r=0.0, R=None):
        """The distance to a box about c, its edges rounded by r, turned by the matrix R."""
        P = [self.X - c[0], self.Y - c[1], self.Z - c[2]]
        if R is not None:
            P = [R[0, a] * P[0] + R[1, a] * P[1] + R[2, a] * P[2] for a in range(3)]
        q = [np.abs(P[a]) - (half[a] - r) for a in range(3)]
        out = np.sqrt(sum(np.maximum(k, 0) ** 2 for k in q))
        return (out + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - r).astype(np.float32)

    def ball(self, c, rad, R=None):
        """(near enough) the distance to an ellipsoid about c."""
        P = [self.X - c[0], self.Y - c[1], self.Z - c[2]]
        if R is not None:
            P = [R[0, a] * P[0] + R[1, a] * P[1] + R[2, a] * P[2] for a in range(3)]
        k0 = np.sqrt(sum((P[a] / rad[a]) ** 2 for a in range(3)))
        k1 = np.sqrt(sum((P[a] / rad[a] ** 2) ** 2 for a in range(3)))
        return (k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)).astype(np.float32)

    def limb(self, a, b, ra, rb):
        """A round limb from a to b, its radius going from ra to rb."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        t = np.clip(((self.X - a[0]) * d[0] + (self.Y - a[1]) * d[1] + (self.Z - a[2]) * d[2]) / max(float(d @ d), 1e-9), 0, 1)
        return (np.sqrt((self.X - a[0] - t * d[0]) ** 2 + (self.Y - a[1] - t * d[1]) ** 2 + (self.Z - a[2] - t * d[2]) ** 2) - (ra + (rb - ra) * t)).astype(np.float32)


def settle(F, times=1):
    """The field with its roughness under a cell's size taken off."""
    for _ in range(times):
        for a in range(3):
            q = np.concatenate([F.take([0], a), F, F.take([-1], a)], a)
            n = F.shape[a]
            F = 0.25 * q.take(range(0, n), a) + 0.5 * F + 0.25 * q.take(range(2, n + 2), a)
    return F


def smin(a, b, k):
    """The two together, run into each other over k metres."""
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


def skin_of(G, F):
    """The surface F = 0, by marching tetrahedra (so it closes on itself whatever its shape): points, triangles.
    Open where it runs out of the grid's foot."""
    F = np.where(np.abs(F) < 1e-5, 1e-5, F).astype(np.float32)
    for e in (np.s_[0], np.s_[-1], np.s_[:, -1], np.s_[:, :, 0], np.s_[:, :, -1]):
        F[e] = np.maximum(F[e], 0.3 * G.h)
    n = np.array(F.shape)
    ins = F < 0
    c = ins.astype(np.int8)
    k = c[:-1, :-1, :-1] + c[1:, :-1, :-1] + c[:-1, 1:, :-1] + c[:-1, :-1, 1:] + c[1:, 1:, :-1] + c[1:, :-1, 1:] + c[:-1, 1:, 1:] + c[1:, 1:, 1:]
    at = np.argwhere((k > 0) & (k < 8))
    st = np.array([n[1] * n[2], n[2], 1])
    base, fl, il = at @ st, F.ravel(), ins.ravel()
    pos = lambda i: np.stack(np.unravel_index(i, tuple(n)), -1).astype(np.float64)  # noqa: E731
    A, B, tri = [], [], []

    def edge(p, q):
        A.append(np.minimum(p, q))
        B.append(np.maximum(p, q))
        return len(A) - 1
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        off = np.cumsum([0] + [st[a] for a in perm])
        t = base[:, None] + off[None, :]
        i = il[t]
        cnt = i.sum(1)
        t = np.take_along_axis(t, np.argsort(~i, axis=1, kind="stable"), 1)  # those inside first
        for want, es, fs in ((1, ((0, 1), (0, 2), (0, 3)), ((0, 1, 2),)), (3, ((3, 0), (3, 1), (3, 2)), ((0, 1, 2),)), (2, ((0, 2), (0, 3), (1, 3), (1, 2)), ((0, 1, 2), (0, 2, 3)))):
            q = t[cnt == want]
            if not len(q):
                continue
            e = [edge(q[:, x], q[:, y]) for x, y in es]
            d = pos(q[:, want:].ravel()).reshape(len(q), -1, 3).mean(1) - pos(q[:, :want].ravel()).reshape(len(q), -1, 3).mean(1)
            for f in fs:
                tri.append(([e[x] for x in f], d))
    start = np.concatenate([[0], np.cumsum([len(a) for a in A])])
    A, B = np.concatenate(A), np.concatenate(B)
    uq, inv = np.unique(A.astype(np.int64) * int(n.prod()) + B, return_inverse=True)
    a, b = uq // int(n.prod()), uq % int(n.prod())
    w = np.clip(fl[a] / (fl[a] - fl[b]), 0.02, 0.98)[:, None]
    P = pos(a) * (1 - w) + pos(b) * w
    out = []
    for es, d in tri:
        t = np.stack([inv[start[e]:start[e] + len(d)] for e in es], 1)
        nn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
        fl_ = (nn * d).sum(1) < 0
        t[fl_] = t[fl_][:, ::-1]
        out.append(t)
    return G.lo + P * G.h, np.concatenate(out)


def pieces_over(P, T, least):
    """Only the triangles of the pieces with `least` triangles or more (no crumbs hanging in the air)."""
    lab = np.arange(len(P))
    while True:
        lo = lab[T].min(1)
        new = lab.copy()
        for k in range(3):
            np.minimum.at(new, T[:, k], lo)
        new = new[new]
        if (new == lab).all():
            break
        lab = new
    cnt = np.bincount(lab[T[:, 0]], minlength=len(P))
    return T[cnt[lab[T[:, 0]]] >= least]


SQUEEZE = 1.0  # what the build takes off every skin's triangles until the model is within its budget


def thin(P, T, target, exact=False):
    """The same surface in about `target` triangles (quadric collapse; more kept where it is rough)."""
    import bpy
    bp.reset_scene()
    me = bpy.data.meshes.new("t")
    used = np.unique(T)
    re = np.full(len(P), -1)
    re[used] = np.arange(len(used))
    P, T = P[used], re[T]
    me.from_pydata(P.tolist(), [], T.tolist())
    ob = bpy.data.objects.new("t", me)
    bpy.context.scene.collection.objects.link(ob)
    md = ob.modifiers.new("d", "DECIMATE")
    md.ratio = min(1.0, target * (1.0 if exact else SQUEEZE) / len(T))
    md.use_collapse_triangulate = True
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    P2 = np.array([v.co[:] for v in ev.vertices], float)
    T2 = np.array([p.vertices[:] for p in ev.polygons], int)
    return P2, T2


def facing(P, T):
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    ar = np.linalg.norm(n, axis=1)
    return n / np.maximum(ar, 1e-12)[:, None], ar


def corner_normals(P, T, angle):
    """Each corner's normal: the mean of the faces about its point that turn less than `angle` from its own."""
    n, ar = facing(P, T)
    star = [[] for _ in range(len(P))]
    for f, t in enumerate(T):
        for k in range(3):
            a, b = P[t[(k + 1) % 3]] - P[t[k]], P[t[(k + 2) % 3]] - P[t[k]]
            w = math.acos(max(-1, min(1, float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))))
            star[t[k]].append((f, w))
    c = math.cos(math.radians(angle))
    N = np.zeros((len(T), 3, 3))
    for f, t in enumerate(T):
        for k in range(3):
            s = np.zeros(3)
            for g, w in star[t[k]]:
                if n[g] @ n[f] > c:
                    s += n[g] * w
            N[f, k] = unit(s) if s @ n[f] > 1e-6 else n[f]
    return N


def cut(poly, i, lim, keep_less):
    """The part of a polygon (rows of attributes) with column i below (above) lim."""
    out = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        a, b = (lim - p[i], lim - q[i]) if keep_less else (p[i] - lim, q[i] - lim)
        if a >= 0:
            out.append(p)
        if (a > 1e-9 and b < -1e-9) or (a < -1e-9 and b > 1e-9):
            out.append(p + (q - p) * (a / (a - b)))
    return out


def lay(m, reg, pts, uv, nrm=None, out=None, shift=None, whole=False, slack=0.06):
    """A polygon on a region that repeats: (u, v) in metres go on past the region's edges, and the polygon is cut
    where they do. shift(row): how far each repeat upwards is slid along. whole: not cut, but drawn in to fit
    (the far twins). slack: how much of the region a polygon may overhang and be squeezed in instead."""
    pts, uv = [np.asarray(p, float) for p in pts], np.asarray(uv, float)
    if nrm is None:
        n = sum(np.cross(a, b) for a, b in zip(pts, pts[1:] + pts[:1]))
        if out is not None and n @ np.asarray(out, float) < 0:
            pts, uv, n = pts[::-1], uv[::-1], -n
        nrm = [unit(n)] * len(pts)
    W, H = reg.wm, reg.hm
    if whole:
        ext = uv.max(0) - uv.min(0)
        k = min(1.0, W / max(ext[0], 1e-9), H / max(ext[1], 1e-9)) * 0.999
        lo = uv.min(0) * k
        uv = uv * k - np.array([W * math.floor(lo[0] / W), H * math.floor(lo[1] / H)])
        uv -= np.maximum(uv.max(0) - (W, H), 0)
        m.poly(pts, [reg.uv(*q) for q in uv], sum(nrm), list(nrm))
        return
    rows = [np.concatenate([p, n, q]) for p, n, q in zip(pts, nrm, uv)]

    def span(lo, hi, L):
        a, b = math.floor(lo / L), math.ceil(hi / L) - 1
        s_ = min(slack * L, (0.25 if slack < 0.3 else 0.45) * (hi - lo))
        while b > a and lo > (a + 1) * L - s_:
            a += 1
        while b > a and hi < b * L + s_:
            b -= 1
        return a, b
    a, b = span(uv[:, 1].min(), uv[:, 1].max(), H)
    for r in range(a, b + 1):
        pr = rows
        if r > a:
            pr = cut(pr, 7, r * H, False)
        if r < b and pr:
            pr = cut(pr, 7, (r + 1) * H, True)
        if len(pr) < 3:
            continue
        s = shift(r) if shift else 0.0
        us = [q[6] + s for q in pr]
        c, d = span(min(us), max(us), W)
        for i in range(c, d + 1):
            pc = pr
            if i > c:
                pc = cut(pc, 6, i * W - s, False)
            if i < d and pc:
                pc = cut(pc, 6, (i + 1) * W - s, True)
            if len(pc) < 3:
                continue
            m.poly([q[:3] for q in pc], [reg.uv(min(max(q[6] + s - i * W, 0), W), min(max(q[7] - r * H, 0), H)) for q in pc],
                   sum(q[3:6] for q in pc), [unit(q[3:6]) for q in pc])


def dress(m, P, T, N, pick, far=False, slack=0.06):
    """Lay a thinned skin on the atlas. pick(middle, face normal) -> (region, f(point) -> (u, v), shift)."""
    n, _ = facing(P, T)
    for t, fn, cn in zip(T, n, N):
        p = P[t]
        reg, f, sh = pick(p.mean(0), fn)
        lay(m, reg, list(p), [f(q) for q in p], list(cn), shift=sh, whole=far, slack=slack)


def ripple(m, amp, wave, seed):
    """Nothing in it quite straight: every point moved by a smooth field (amp metres, over `wave` metres), the
    normals turned with it. Points at one place stay at one place."""
    rng = np.random.default_rng(seed)
    K = rng.normal(0, 1, (3, 7, 3))
    K *= (2 * math.pi / wave) * rng.uniform(0.6, 1.5, (3, 7, 1)) / np.linalg.norm(K, axis=2, keepdims=True)
    K[1, :, 1] *= 0.3
    ph, w = rng.uniform(0, 6.3, (3, 7)), np.array([amp, amp * 0.45, amp]) * math.sqrt(2 / 7)
    P = np.array(m.verts)
    A = np.einsum("aks,ns->nak", K, P) + ph
    m.verts = [tuple(q) for q in P + w * np.sin(A).sum(2)]
    J = np.einsum("nak,aks->nas", np.cos(A), K) * w[:, None]  # d(move)/d(place)
    m.nrm = [[tuple(unit(np.array(n) - J[i].T @ np.array(n))) for i, n in zip(t, ns)] for t, ns in zip(m.tris, m.nrm)]


def tidy(m):
    """Slivers thrown out, and any corner whose normal has come to look away from its own face put right."""
    P = np.array(m.verts, np.float32).astype(float)
    tr, uv, nm = [], [], []
    for t, u, n in zip(m.tris, m.uvs, m.nrm):
        g = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
        if np.linalg.norm(g) < 2e-6:
            continue
        g = unit(g)
        tr.append(t)
        uv.append(u)
        nm.append([tuple(k) if np.dot(k, g) > 0.03 else tuple(unit(np.array(k) + g * 1.3)) for k in n])
    m.tris, m.uvs, m.nrm = tr, uv, nm


def slide(L, seed):
    """A shift for each repeat of a region upwards."""
    return lambda r: L * float(np.random.default_rng((seed, r + 50)).uniform(0, 1))


def sides(p, n):
    """An upright face's u: along x or along z, whichever it faces less."""
    return (lambda q: q[0] * (1 if n[2] > 0 else -1)) if abs(n[2]) >= abs(n[0]) else (lambda q: -q[2] * (1 if n[0] > 0 else -1))


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def Lay(wm, hm, ppm, seed):
    return Layer(wm, hm, ppm, seed)


# The sandstone's beds, foot to top of the 6 m that repeat: (height, how proud it stands 0..1, colour, dip of its
# cross-beds). The arch's own ledges are cut to them, so the picture's partings lie in the rock's.
ROCK = dict(wm=8.0, hm=6.0, ppm=64)
BEDS = [(0.62, 0.25, (180, 106, 76), 0.0), (0.95, 0.9, (200, 128, 90), 0.22), (0.24, 0.1, (158, 88, 64), 0.0), (1.25, 1.0, (206, 138, 98), -0.30),
        (0.38, 0.35, (182, 108, 78), 0.0), (0.74, 0.8, (198, 124, 86), 0.26), (0.18, 0.05, (152, 84, 62), 0.0), (1.02, 0.95, (210, 146, 106), -0.18), (0.62, 0.55, (190, 114, 80), 0.12)]
BED_Y = np.concatenate([[0.0], np.cumsum([b[0] for b in BEDS])])
assert abs(BED_Y[-1] - ROCK["hm"]) < 1e-6


def bed_out(v, soft=0.12):
    """How proud the rock stands at the height v of the beds, 0..1, each bed's shoulders rounded."""
    v = np.mod(v, ROCK["hm"])
    out = np.zeros_like(v)
    for (h, k, _, _), y0 in zip(BEDS, BED_Y):
        d = np.minimum(v - y0, y0 + h - v)
        out = np.where(d >= 0, k * (0.55 + 0.45 * np.sqrt(np.clip(d / (0.5 * h), 0, 1))) * smoothstep(0, soft, d), out)
    return out


def table(L, n, beta=1.2):
    """A line of noise that closes on itself."""
    k = np.fft.rfftfreq(n) * n
    a = np.where(k > 0, np.maximum(k, 1) ** (-beta / 2), 0)
    s = np.fft.irfft(a * np.exp(2j * np.pi * L.rng.random(len(k))), n)
    return (s / s.std()).astype(np.float32)


def paint_rock(L):
    """Entrada sandstone: beds of dune sand, their laminae at a slant, soft partings weathered back between them,
    desert varnish run down from the ledges, scabs fallen off to fresh orange, pits."""
    big, mid, fine, grit = L.noise(2.5, beta=3.4), L.noise(0.5, beta=3.2), L.noise(0.07, beta=2.2), L.noise(0.02, beta=0.6)
    yy = np.mod(L.Y + 0.05 * L.noise(2.0, 1.0, 3.8) + 0.012 * L.noise(0.4, beta=3.4), L.hm)
    col, hgt = np.zeros_like(L.col), np.zeros_like(L.hgt)
    for i, ((h, k, c, dip), y0) in enumerate(zip(BEDS, BED_Y)):
        on = (yy >= y0) & (yy < y0 + h)
        per = abs(dip) * L.wm / 2 if dip else 1.0  # the laminae meet themselves across the region
        f = (yy - y0) / h
        s_ = yy - dip * (L.X - 0.55 * h / max(abs(dip), 0.1) * 0.5 * np.sign(dip) * (1 - f) ** 2) + 0.012 * mid
        look = lambda n, beta: table(L, n, beta)[(np.mod(s_ / per, 1.0) * n).astype(int) % n]  # noqa: E731
        lam, lam2 = look(int(per * 64), 0.7), look(int(per * 16), 1.0)
        cc = np.array(c, np.float32) / 255 * (1 + 0.05 * lam + 0.07 * lam2)[..., None]
        cc = mix(cc, rgb(222, 170, 130), 0.30 * smoothstep(0.5, 1.8, lam2 + 0.4 * lam))
        cc = mix(cc, rgb(140, 72, 50), 0.38 * smoothstep(0.7, 1.9, -lam2 - 0.4 * lam))
        col[on] = cc[on]
        hgt[on] = (0.005 * lam + 0.014 * lam2)[on] * (0.5 + 0.5 * k)
    L.put(ONE(L), col * (1 + 0.06 * big + 0.05 * mid + 0.035 * fine + 0.03 * grit)[..., None], blur(hgt, 0.7) + 0.10 * bed_out(yy, 0.05) + 0.03 * mid + 0.004 * fine + 0.0005 * grit, 0.9, 1.0)
    L.tint(smoothstep(0.2, 1.8, big), rgb(168, 96, 72), 0.3)
    # the partings: dark undercut lines, broken along their length
    for y0 in BED_Y[:-1]:
        d = np.abs(np.mod(yy - y0 + L.hm / 2, L.hm) - L.hm / 2)
        w = 0.25 + 0.75 * smoothstep(-0.6, 0.9, L.noise(1.6, 0.4, 3.0))
        L.shade(smoothstep(0.05, 0.0, d) * w, 0.6, 0.6)
        L.shade(smoothstep(0.20, 0.02, np.where(yy < y0, y0 - yy, 9)) * w, 0.2, 0.25)
    for _ in range(30):  # lesser cracks along the bedding
        x, y, ln, th = L.rng.uniform(0, L.wm), L.rng.uniform(0.1, L.hm - 0.1), L.rng.uniform(0.4, 2.2), L.rng.uniform(0, 6)
        q = [(x + ln * t, y + 0.04 * math.sin(5 * t + th) + 0.02 * math.sin(17 * t + 2 * th)) for t in np.linspace(0, 1, 14)]
        ck = L.lines([(a, b) for a, b in zip(q, q[1:]) if b[0] < L.wm], L.rng.uniform(0.012, 0.03), 0.6)
        L.shade(ck, 0.5, 0.5)
        L.hgt = L.hgt - 0.03 * ck
    # scabs come away: fresh and orange, an edge of shadow above them
    sc = L.noise(1.3, 0.8, 3.4)
    on = smoothstep(1.05, 1.12, sc)
    L.tint(on, rgb(212, 128, 82), 0.45)
    L.hgt = L.hgt - 0.035 * on
    L.shade(np.clip(on - np.roll(on, 3, 0), 0, 1), 0.4, 0.3)
    # desert varnish: blue-black and brown, in curtains and single runs
    run = 0.75 * L.noise(0.5, 7.0, 3.0) + 0.75 * L.noise(2.6, 2.6, 3.2)
    vm = smoothstep(0.55, 1.6, run + 0.12 * L.noise(0.12, 6.0, 2.0))
    L.tint(vm, rgb(92, 54, 46), 0.62)
    L.tint(smoothstep(1.2, 2.2, run), rgb(52, 38, 40), 0.55)
    L.rough = np.clip(L.rough - 0.2 * vm, 0, 1)
    L.tint(smoothstep(0.9, 2.2, 0.8 * L.noise(0.4, 7.0, 3.0) - 0.5 * big), rgb(228, 196, 164), 0.32)  # lime and washed sand, pale
    pit = smoothstep(2.6, 3.0, 0.8 * L.noise(0.22, 0.12, 3.4) + 1.1 * L.noise(1.3, 0.7, 3.2))
    L.shade(pit, 0.5, 0.45)
    L.hgt = L.hgt - 0.03 * pit


def paint_rockflat(L):
    """The same rock seen on its bedding: a ledge's top, sand blown on it, or a roof the beds have fallen from."""
    big, mid, fine, grit = L.noise(1.8, beta=3.4), L.noise(0.5, beta=3.0), L.noise(0.07, beta=2.0), L.noise(0.02, beta=0.5)
    st = 2.6 * L.noise(1.8, beta=4.0) + 0.06 * mid
    k = np.floor(st)
    f = st - k
    r = np.modf(np.abs(np.sin(k * 12.9898) * 43758.5))[0]
    c = mix(rgb(184, 112, 78), rgb(206, 140, 102), np.clip(r, 0, 1)) * (1 + 0.07 * big + 0.05 * mid + 0.04 * fine + 0.03 * grit)[..., None]
    L.put(ONE(L), c, 0.03 * smoothstep(0.0, 0.12, f) + 0.02 * mid + 0.004 * fine, 0.92, 1.0)
    L.shade(smoothstep(0.05, 0.0, f), 0.4, 0.35)
    L.tint(smoothstep(0.3, 1.8, L.noise(1.2, beta=3.0)), rgb(104, 62, 50), 0.4)
    L.tint(smoothstep(0.5, 1.8, L.noise(0.9, beta=3.0)), rgb(218, 166, 126), 0.35)


# --- the border tower
SANDSTONE = [rgb(146, 134, 114), rgb(128, 118, 102), rgb(160, 148, 126), rgb(112, 106, 94), rgb(150, 130, 104), rgb(136, 130, 116), rgb(120, 108, 90)]
LICHEN, LICHEN_W, MOSSY = rgb(160, 166, 142), rgb(196, 196, 182), rgb(84, 92, 46)


def weathered(L, stone, green=0.4, dark=0.5, lichen=0.6):
    """What the weather does to a north-country wall: a black-grey skin, rain's runs, green damp, lichen."""
    L.tint(smoothstep(-0.4, 1.6, L.noise(1.4, beta=3.0)) * stone, rgb(84, 82, 76), 0.55 * dark)
    L.tint(smoothstep(0.5, 1.9, L.noise(0.3, 3.0, 2.4) + 0.3 * L.noise(0.06, 1.0, 1.8)), rgb(54, 52, 48), 0.6 * dark)
    L.tint(smoothstep(0.4, 1.9, L.noise(0.9, beta=2.8)), rgb(96, 104, 66), 0.6 * green)
    fp.crusts(L, lichen)
    L.tint(smoothstep(0.9, 1.7, L.noise(0.35, beta=2.6)) * stone, LICHEN_W, 0.3 * lichen)


def paint_rubble(L):
    """Border rubble: sandstone brought to rough courses, small stones pinning the big, lime mortar weathered back."""
    stone = fp.drystone(L, 0.215, 0.37, SANDSTONE, rgb(92, 84, 70), joint=0.016, r=0.05, bulge=0.026, jh=0.55, jw=0.65, wob=0.014, tone=0.16, deep=0.035)
    chip = smoothstep(0.7, 1.4, L.noise(0.16, beta=2.4))
    L.hgt = L.hgt - 0.010 * chip * stone
    weathered(L, stone)


def paint_core(L):
    """A wall's heart where the face has gone: small stones every way in crumbling lime, holes, grass taking hold."""
    L.put(ONE(L), rgb(132, 120, 98) * (1 + 0.10 * L.noise(0.3, beta=2.4) + 0.08 * L.noise(0.03, beta=1.2))[..., None], 0.01 * L.noise(0.08, beta=2.0), 0.95, 0.75)
    n = int(L.wm * L.hm * 78)
    for i in range(n):  # the stones, the lower first, each a tilted lump
        r = L.rng.uniform(0.045, 0.15) * (1.15 - 0.4 * i / n)
        cx, cy, a, sq = L.rng.uniform(0, L.wm), L.rng.uniform(0, L.hm), L.rng.uniform(-0.6, 0.6), L.rng.uniform(0.45, 0.85)
        dx = np.mod(L.X - cx + L.wm / 2, L.wm) - L.wm / 2
        dy = np.mod(L.Y - cy + L.hm / 2, L.hm) - L.hm / 2
        u, v = (dx * math.cos(a) + dy * math.sin(a)) / r, (-dx * math.sin(a) + dy * math.cos(a)) / (r * sq)
        d = (np.abs(u) ** 3 + np.abs(v) ** 3) ** (1 / 3)
        on = smoothstep(1.06, 0.94, d)
        L.shade(smoothstep(1.35, 1.0, d) * (1 - on), 0.5, 0.5)
        c = SANDSTONE[L.rng.integers(len(SANDSTONE))] * L.rng.uniform(0.75, 1.12)
        L.put(on, c * (1 + 0.10 * v * 0.8)[..., None], 0.03 * (1 - d.clip(0, 1) ** 4) + 0.012 * (u * L.rng.uniform(-1, 1) + v * L.rng.uniform(-1, 1)) + 0.02 * i / n, 0.9, 1.0)
    L.col = L.col * (1 + 0.06 * L.noise(0.03, beta=1.4))[..., None]
    weathered(L, ONE(L), 0.7, 0.35, 0.5)
    g = smoothstep(0.75, 1.3, L.noise(0.5, beta=2.6) + 0.25 * L.noise(0.05, beta=1.4))
    L.put(g, mix(rgb(70, 78, 36), rgb(116, 118, 58), smoothstep(-1.5, 1.5, L.noise(0.03, beta=1.0))), L.hgt + 0.01, 0.95, 0.9)


def paint_quoin(L):
    """Dressed sandstone, droved by hand and four hundred winters worn."""
    big, mid, fine = L.noise(0.6, beta=2.8), L.noise(0.15, beta=2.2), L.noise(0.02, beta=1.0)
    L.put(ONE(L), mix(rgb(134, 124, 106), rgb(166, 154, 130), np.clip(0.5 + 0.3 * big, 0, 1)) * (1 + 0.05 * mid + 0.04 * fine)[..., None], 0.006 * mid + 0.001 * fine + 0.0015 * L.noise(0.016, 0.3, 1.2), 0.88, 1.0)
    weathered(L, ONE(L), 0.25, 0.5, 0.9)


def paint_ivy(L):
    """Old ivy on its card: dark leaves, the young ones paler, thick in the middle, ragged at its edges."""
    def dens(x, y):
        dx, dy = abs(x / L.wm - 0.5) * 2, abs(y / L.hm - 0.48) * 2
        return max(0.0, 1.25 - (dx ** 3 + dy ** 3) * 1.15 - 0.35 * math.sin(9 * x + 4) * math.sin(7 * y + 1))
    stems = []
    for _ in range(8):
        p, a = np.array([L.wm * L.rng.uniform(0.3, 0.7), 0.0]), L.rng.uniform(1.1, 2.0)
        for _ in range(26):
            a += L.rng.normal(0, 0.22)
            q = p + 0.065 * np.array([math.cos(a), math.sin(a)])
            stems.append((tuple(p), tuple(q)))
            p = q
    cols = [rgb(56, 76, 30), rgb(70, 92, 36), rgb(80, 104, 42), rgb(48, 66, 28), rgb(98, 118, 52), rgb(70, 86, 40), rgb(120, 130, 66)]
    med.leaf_card(L, 1300, cols, (0.03, 0.055), dens, 1.5, stems)


def paint_grass(L):
    """A tuft of moor grass on a card, bleached at the tips."""
    L.a[:] = 0
    L.col[:] = rgb(110, 112, 58)
    for i, c in enumerate((rgb(70, 82, 36), rgb(98, 106, 48), rgb(134, 132, 72), rgb(178, 166, 104))):
        segs = []
        for _ in range(60):
            x, a, ln = L.wm * np.clip(L.rng.normal(0.5, 0.16), 0.12, 0.88), math.pi / 2 + L.rng.normal(0, 0.36), L.rng.uniform(0.35, 0.95) * L.hm
            q = [(x, -0.01), (x + 0.5 * ln * math.cos(a), 0.55 * ln * math.sin(a)), (x + 1.1 * ln * math.cos(a) * 1.1, 0.96 * ln * math.sin(a))]
            segs += [(q[0], q[1]), (q[1], q[2])]
        mk = L.lines(segs, 0.011, 0.3)
        L.put(np.clip(mk * 1.5, 0, 1), c, 0.002 * i, 0.85)
        L.a = np.maximum(L.a, np.clip(mk * 1.7, 0, 1))
    L.col = L.col * (0.6 + 0.4 * smoothstep(0, 0.5 * L.hm, L.Y))[..., None]
    e = np.minimum(L.X, L.wm - L.X)
    L.a = L.a * smoothstep(0.0, 0.03, e)


def paint_moorturf(L):
    fp.paint_turf(L)
    L.col = mix(L.col, rgb(112, 104, 62) * (L.col.mean(-1, keepdims=True) / 0.36), 0.55)


# --- the inn
def paint_wash(L, foot_):
    """Rubble under a century of limewash: the stones' shapes soft beneath it, rain-streaked, scaling; foot_: the
    bottom of the wall (the ground 0.7 m up the region), mud-splashed and green, the wash gone in places."""
    fp.drystone(L, 0.21, 0.36, [rgb(120, 114, 104), rgb(104, 100, 94), rgb(136, 126, 110)], rgb(116, 108, 94), joint=0.034, r=0.07, bulge=0.030, jh=0.7, jw=0.7, wob=0.034, tone=0.15, deep=0.010)
    sc, sh = L.col.copy(), blur(L.hgt, 1.1)
    big, mid, fine = L.noise(1.6, beta=2.8), L.noise(0.3, beta=2.4), L.noise(0.03, beta=1.2)
    dip = np.clip((0.012 - sh) / 0.03, 0, 1)
    c = mix(rgb(214, 210, 198), rgb(232, 229, 219), np.clip(0.55 + 0.3 * big + 0.15 * mid, 0, 1)) * (1 + 0.02 * fine)[..., None]
    c = mix(c, rgb(178, 172, 158), 0.30 * dip * (0.4 + 0.6 * smoothstep(-0.8, 0.8, mid))) * (1 + (sh - np.roll(sh, 2, 0)).clip(-0.02, 0.02) * -3.0)[..., None]  # lit from above
    L.put(ONE(L), c, sh * 0.62 + 0.002 * mid + 0.0006 * fine, 0.9, 1 - 0.3 * dip)
    L.tint(smoothstep(0.6, 2.0, L.noise(0.12, 2.2, 2.2) + 0.5 * big), rgb(142, 140, 124), 0.42)  # the rain's runs
    L.tint(smoothstep(0.8, 2.0, L.noise(0.8, beta=2.6)), rgb(182, 176, 150), 0.35)
    bare = 0.7 * smoothstep(1.75, 1.95, 1.0 * L.noise(1.0, beta=3.6) + 0.22 * mid + (1.5 * smoothstep(1.15, 0.65, L.Y) if foot_ else -0.35))
    L.shade(np.clip(blur(bare, 1.2) - bare, 0, 1), 0.3)
    L.put(bare, mix(sc, rgb(176, 168, 150), 0.4), sh * 0.7 - 0.004, 0.92)
    if foot_:
        n = 0.5 * L.noise(0.6, beta=2.6) + 0.2 * L.noise(0.1, beta=2.0)
        L.tint(smoothstep(0.62 * (1 + 0.6 * n), 0.0, L.Y - 0.7), rgb(120, 108, 84), 0.62)
        L.tint(smoothstep(0.5 * (1 + 0.8 * n), 0.0, L.Y - 0.7) * smoothstep(-0.4, 1.0, L.noise(0.4, beta=2.4)), rgb(88, 98, 58), 0.6)
        L.ao = L.ao * (1 - 0.35 * smoothstep(0.25, 0.0, L.Y - 0.7))


def paint_slate(L):
    """Westmorland slates in diminishing dignity: grey-green and blue-grey, slipped and patched, lichen in rounds."""
    cid, dl, dr, db, dt = fp.cells(L, 0.215, 0.30, 0.10, 0.35)
    rnd = bb.per_cell(L, cid, 4)
    h = db + dt
    f = np.clip((db + 0.012 * (rnd[..., 2] - 0.5)) / h, 0, 1)
    big, fine = L.noise(1.0, beta=2.6), L.noise(0.03, beta=1.2)
    cols = [rgb(92, 98, 98), rgb(80, 86, 92), rgb(104, 108, 104), rgb(86, 94, 90), rgb(98, 98, 100), rgb(74, 80, 86)]
    col = bb.palette(cols, rnd[..., 0]) * (1 + 0.22 * (rnd[..., 1] - 0.5) + 0.05 * big + 0.05 * fine)[..., None]
    side = smoothstep(0.009, 0.003, np.minimum(dl, dr))
    L.put(ONE(L), col * (1 - 0.5 * smoothstep(0.86, 1.0, f))[..., None] * (1 - 0.6 * side)[..., None] * (1 + 0.14 * smoothstep(0.12, 0.0, f))[..., None],
          0.022 * (1 - f) + 0.006 * (rnd[..., 1] - 0.5) + 0.001 * fine - 0.010 * side, 0.68, 1 - 0.3 * side)
    L.shade(smoothstep(0.016, 0.0, db), 0.35, 0.3)
    L.tint(smoothstep(0.2, 1.8, L.noise(0.5, 2.0, 2.4)), rgb(62, 66, 64), 0.4)
    L.tint(smoothstep(0.8, 1.9, L.noise(0.6, beta=2.6)), rgb(98, 104, 66), 0.45)  # moss in the damp
    fp.crusts(L, 0.45)


def paint_sash(L, nx, ny, warm, seed):
    """A sash window filling its region: white-painted sashes, the top one outside, old glass."""
    L.put(ONE(L), rgb(214, 212, 202), 0.0, 0.6, 1.0)
    w, h, b = L.wm, L.hm, 0.055
    mid = h * 0.5
    for y0, y1, z in ((b * 0.6, mid + 0.02, -0.03), (mid - 0.02, h - b * 0.6, -0.012)):
        G = Layer(w, h, L.ppm, seed)
        bb.window(G, b * 0.7, y0, w - b * 0.7, y1, rgb(222, 219, 208), 0.045, nx, ny, 0.022, rgb(196, 188, 170) if z > -0.02 else None, 0.8, warm)
        m_ = L.rect(b * 0.7, y0, w - b * 0.7, y1, 0.6)
        L.put(m_, G.col, G.hgt + z, G.rough, G.ao)
        L.shade(m_ * smoothstep(0.10, 0.0, y1 - L.Y), 0.35, 0.2)
    fr = 1 - L.rect(b * 0.7, b * 0.6, w - b * 0.7, h - b * 0.6, 0.6)
    L.put(fr, rgb(216, 213, 202) * (1 + 0.04 * L.noise(0.1, beta=2.0))[..., None], 0.02, 0.6, 1.0)
    L.tint(smoothstep(0.12, 0.0, L.Y) * smoothstep(-0.5, 1.2, L.noise(0.06, beta=1.8)), rgb(120, 112, 92), 0.5)
    L.tint(smoothstep(0.7, 1.9, L.noise(0.03, 0.3, 1.8)), rgb(150, 144, 126), 0.3)


def paint_inndoor(L):
    """The inn's door: bottle-green planks under a plain frame, iron, a worn foot."""
    fp.painted(L, rgb(38, 66, 52), False, 0.22, 0.35, low=0.8)
    for x in np.arange(0.09, L.wm, 0.165):
        d = np.abs(L.X - x)
        L.shade(smoothstep(0.009, 0.002, d), 0.6, 0.5)
        L.hgt = L.hgt - 0.005 * smoothstep(0.01, 0.0, d)
    for y in (0.42, 1.62):
        iron = L.rect(0.10, y - 0.022, 0.86, y + 0.022, 0.6)
        L.put(iron, rgb(34, 32, 30), L.hgt + 0.006, 0.5)
    L.put(L.discs([(L.wm - 0.2, 1.02, 0.04)]), rgb(150, 122, 62), 0.02, 0.35)
    L.put(L.rect(L.wm / 2 - 0.14, 1.18, L.wm / 2 + 0.14, 1.235, 0.6), rgb(140, 116, 62), 0.01, 0.4)
    fr = 1 - L.rect(0.075, -1, L.wm - 0.075, L.hm - 0.075, 0.6)
    L.shade(blur(fr, 2.0) * (1 - fr), 0.6, 0.4)
    L.put(fr, rgb(208, 204, 192), 0.03, 0.6)
    L.tint(smoothstep(0.25, 0.0, L.Y), rgb(96, 88, 70), 0.55)


def paint_ram(L):
    """The sign: a ram's head, horns and all, painted on a dark board in a gilt frame by a hand with some practice.
    No words."""
    fp.painted(L, rgb(38, 58, 62), False, 0.12, 0.2)
    w, h = L.wm, L.hm
    cx, cy = w / 2, h * 0.50
    L.tint(smoothstep(0.62, 0.1, np.hypot((L.X - cx) / 1.0, L.Y - cy)), rgb(96, 118, 112), 0.5)
    hill = smoothstep(0.004, -0.004, L.Y - (0.27 + 0.045 * np.sin(5 * L.X + 0.7)))
    L.put(hill, mix(rgb(78, 88, 48), rgb(104, 82, 84), smoothstep(-1, 1, L.noise(0.12, beta=2.2))), 0.0005, 0.6)
    ink, cream, horn = rgb(30, 26, 24), rgb(222, 212, 188), rgb(168, 134, 84)
    P = lambda pts, s_=1: poly_mask(L, [(cx + s_ * x, cy + y) for x, y in pts], 0.5)  # noqa: E731
    body = P([(-0.24, -0.45), (-0.21, -0.24), (-0.13, -0.10), (0.13, -0.10), (0.21, -0.24), (0.24, -0.45)])
    fl = L.noise(0.035, beta=1.8)
    L.put(body, mix(rgb(176, 164, 138), cream, smoothstep(-1, 1, fl)), 0.002, 0.6)  # the fleece
    for s_ in (-1, 1):  # the horns, a turn and a half
        t = np.linspace(0, 1, 60)
        a = math.pi * 0.62 - t * 2 * math.pi * 1.22
        r = 0.150 * (1 - 0.66 * t)
        hx, hy = cx + s_ * (0.215 + r * np.cos(a)), cy + 0.10 + r * np.sin(a)
        wd = 0.052 * (1 - 0.72 * t)
        L.put(np.clip(blur(L.discs([(x, y, q + 0.008) for x, y, q in zip(hx, hy, wd)], 1), 0.5), 0, 1), ink, 0.002, 0.6)
        m_ = L.discs(list(zip(hx, hy, wd)), 1)
        L.put(m_, horn, 0.004, 0.6)
        for k in range(2, 56, 3):  # its rings
            n_ = np.array([hx[k] - cx - s_ * 0.215, hy[k] - cy - 0.10])
            n_ = n_ / np.linalg.norm(n_)
            L.shade(L.lines([((hx[k] - n_[0] * wd[k], hy[k] - n_[1] * wd[k]), (hx[k] + n_[0] * wd[k], hy[k] + n_[1] * wd[k]))], 0.007, 0.4), 0.45, 0)
        ear = P([(0.10, 0.02), (0.19, -0.035), (0.245, -0.05), (0.20, 0.005), (0.12, 0.05)], s_)
        L.put(ear, rgb(60, 52, 46), 0.004, 0.6)
    face = P([(-0.105, 0.155), (-0.12, 0.05), (-0.09, -0.08), (-0.066, -0.20), (-0.045, -0.245), (0.045, -0.245), (0.066, -0.20), (0.09, -0.08), (0.12, 0.05), (0.105, 0.155), (0.05, 0.20), (-0.05, 0.20)])
    L.put(np.clip(blur(face, 1.2) * 1.6, 0, 1), ink, 0.003, 0.6)
    L.put(face, mix(rgb(64, 56, 50), rgb(104, 92, 80), smoothstep(0.09, 0.0, np.abs(L.X - cx + 0.02))), 0.006, 0.6)
    wool = L.discs([(cx + 0.075 * math.cos(a), cy + 0.165 + 0.035 * math.sin(a), 0.04) for a in np.linspace(0, 6.28, 9)], 1)
    L.put(wool, mix(rgb(188, 176, 148), cream, smoothstep(-1, 1, fl)), 0.008, 0.6)
    for s_ in (-1, 1):
        L.put(L.discs([(cx + s_ * 0.073, cy + 0.045, 0.021)], 1), rgb(206, 170, 84), 0.007, 0.5)
        L.put(L.rect(cx + s_ * 0.073 - 0.016, cy + 0.039, cx + s_ * 0.073 + 0.016, cy + 0.051, 0.6), ink, 0.007, 0.5)
        L.put(L.lines([((cx + s_ * 0.018, cy - 0.20), (cx + s_ * 0.042, cy - 0.178))], 0.013, 0.4), ink, 0.006, 0.6)
    L.put(L.lines([((cx, cy - 0.245), (cx, cy - 0.205))], 0.009, 0.4), ink, 0.006, 0.6)
    fr = 1 - L.rect(0.05, 0.05, w - 0.05, h - 0.05, 0.6)
    L.shade(blur(fr, 1.5) * (1 - fr), 0.5)
    L.put(fr, rgb(158, 124, 58) * (1 + 0.10 * L.noise(0.06, beta=1.8))[..., None], 0.014, 0.55)
    L.tint(smoothstep(0.6, 1.9, L.noise(0.04, 0.4, 1.8)), rgb(70, 66, 56), 0.3)
    L.tint(smoothstep(1.2, 1.9, L.noise(0.05, beta=1.8)), rgb(120, 110, 92), 0.45)


def paint_barrel(L):
    """Half round a cask: oak staves gone grey, four iron hoops rusting on them."""
    mt, gap = bb.boards(L, False, 0.09, rgb(74, 58, 42), rgb(136, 112, 84), 0.004, 0.45, rgb(132, 124, 110), 0.22, depth=0.004, cup=0.002)
    L.mat(ONE(L), mt)
    for y in (0.05, 0.25, L.hm - 0.25, L.hm - 0.05):
        hp = L.rect(-1, y - 0.024, 9, y + 0.024, 0.7)
        L.shade(blur(hp, 1.5) * (1 - hp), 0.4)
        L.put(hp, mix(rgb(66, 62, 58), rgb(112, 70, 44), smoothstep(-0.3, 1.2, L.noise(0.12, beta=2.0))), 0.008, 0.55)
    L.tint(smoothstep(0.25, 0.0, L.Y), rgb(70, 74, 46), 0.4)


# --- the circle, the shrine's fox
CIRCLE_FOOT = 0.8


def paint_menhir(L):
    """A granite slab's skin, the ground 0.8 m up the region: coarse pale stone, the rain's runs, grey and white
    lichen thickest towards the top, orange where the birds sit, green and earth at the foot."""
    tp.granite(L, 0.12, 0.35, 0.55, low=0.0, wet=0.3)
    L.hgt = 0.6 * blur(L.hgt, 0.8) + 0.03 * L.noise(0.8, beta=3.8)
    L.col = L.col * (1 + 0.10 * L.noise(0.9, beta=3.0) + 0.05 * L.noise(0.05, beta=1.8))[..., None]
    for _ in range(5):  # joints it split along
        x, y, a, ln = L.rng.uniform(0, L.wm), L.rng.uniform(0.9, L.hm), L.rng.normal(1.45, 0.25), L.rng.uniform(0.4, 1.2)
        q = [(x + t * ln * math.cos(a) + 0.015 * math.sin(9 * t + x), y + t * ln * math.sin(a)) for t in np.linspace(0, 1, 9)]
        ck = L.lines(list(zip(q, q[1:])), 0.014, 0.6)
        L.shade(ck, 0.5, 0.5)
        L.hgt = L.hgt - 0.02 * ck
    fp.crusts(L, 0.75, top=0.5)
    big = smoothstep(0.35, 1.2, L.noise(0.5, beta=2.8) + 0.5 * smoothstep(0.8, 2.6, L.Y) - 0.2)
    L.tint(big * smoothstep(-0.6, 0.6, L.noise(0.03, beta=1.5)), rgb(182, 182, 168), 0.3)
    L.tint(smoothstep(1.2, 2.2, L.noise(0.3, 0.6, 2.8)), rgb(84, 84, 76), 0.35)
    L.col = mix(L.col, rgb(150, 145, 132), 0.28)
    n = 0.5 * L.noise(0.4, beta=2.4)
    y = L.Y - CIRCLE_FOOT
    L.tint(smoothstep(0.7 * (1 + n), 0.0, y) * smoothstep(-0.6, 1.0, L.noise(0.10, 0.5, 2.0)), rgb(84, 96, 56), 0.5)
    L.tint(smoothstep(0.10 * (1 + n), -0.10, y), rgb(66, 60, 46), 0.62)
    L.ao = L.ao * (1 - 0.35 * smoothstep(0.15, 0.0, y))


def paint_carved(L):
    """Fine grey granite carved and polished by nobody since: speckled, rain-streaked, lichen, green in the hollows."""
    tp.granite(L, 0.03, 0.4, 0.6, low=0.0, wet=0.35)
    L.col = L.col * (0.92 + 0.06 * L.noise(0.4, beta=2.8))[..., None]
    L.tint(smoothstep(0.2, 1.8, L.noise(0.35, 0.7, 2.6)), rgb(82, 88, 66), 0.42)
    L.tint(smoothstep(0.9, 2.0, L.noise(0.05, 0.7, 2.2)), rgb(46, 46, 42), 0.5)


def paint_bib(L):
    """Red cotton, two summers old: faded on its folds, a white hem along its foot, stitching, rain spots."""
    fold = L.noise(0.09, 1.2, 2.2)
    big, wv = L.noise(0.3, beta=2.6), L.noise(0.006, beta=0.2)
    c = mix(rgb(146, 44, 36), rgb(188, 88, 72), np.clip(0.45 + 0.22 * fold + 0.2 * big, 0, 1)) * (1 + 0.03 * wv)[..., None]
    L.put(ONE(L), c, 0.006 * fold + 0.0003 * wv, 0.9, 1 - 0.2 * smoothstep(0.3, 1.5, -fold))
    L.tint(smoothstep(0.5, 1.8, L.noise(0.2, beta=2.4)), rgb(208, 120, 100), 0.35)
    L.put(L.rect(-1, 0.012, 9, 0.040, 0.7) * 0.9, rgb(206, 198, 184) * (1 + 0.04 * fold)[..., None], 0.002, 0.9)
    L.shade(smoothstep(0.005, 0.0015, np.abs(L.Y - 0.05)) * (np.mod(L.X, 0.014) < 0.008), 0.4)
    L.put(L.rect(-1, L.hm - 0.035, 9, 9, 0.7), rgb(150, 30, 28) * (1 + 0.10 * np.sin(L.X * 420))[..., None], 0.004, 0.85)
    L.tint(smoothstep(1.0, 1.9, L.noise(0.06, beta=2.0)), rgb(92, 40, 34), 0.45)
    L.tint(smoothstep(0.18, 0.0, L.Y) * smoothstep(-0.2, 1.4, L.noise(0.1, beta=2.2)), rgb(110, 74, 58), 0.4)


# --- the temple
LIMESTONE = [rgb(158, 154, 138), rgb(140, 138, 124), rgb(172, 168, 150), rgb(126, 126, 114), rgb(150, 142, 122), rgb(164, 162, 150)]


def algae(L, stone, k=1.0):
    """The jungle's coat on limestone: black algae in sheets and runs, green where it stays wet, white where it peels."""
    v = 0.8 * L.noise(0.35, 4.0, 2.6) + 0.75 * L.noise(1.6, beta=3.0) + 0.15 * L.noise(0.06, 0.7, 1.8)
    L.tint(smoothstep(-0.3, 1.3, v), rgb(62, 62, 56), 0.72 * k)
    L.tint(smoothstep(0.9, 2.0, v), rgb(34, 35, 33), 0.6 * k)
    g = 0.8 * L.noise(1.1, beta=3.0) + 0.3 * L.noise(0.12, beta=2.2)
    L.tint(smoothstep(0.1, 1.4, g), rgb(92, 106, 58), 0.6 * k)
    L.put(smoothstep(1.0, 1.35, g + 0.2 * L.noise(0.03, beta=1.4)) * k, mix(rgb(70, 82, 42), rgb(108, 116, 60), smoothstep(-1.2, 1.2, L.noise(0.025, beta=1.0))), L.hgt + 0.008, 0.95, 0.9)
    L.tint(smoothstep(1.1, 1.9, L.noise(0.4, 0.8, 2.6)) * stone, rgb(204, 200, 184), 0.45)


def paint_limestone(L):
    """Maya facing: limestone blocks cut fair and laid close, worn round, some fallen out to the dark fill."""
    stone = fp.drystone(L, 0.30, 0.52, LIMESTONE, rgb(66, 66, 54), joint=0.018, r=0.05, bulge=0.022, jh=0.3, jw=0.5, wob=0.014, tone=0.14, deep=0.03)
    lost = smoothstep(1.75, 1.95, L.noise(0.4, 0.3, 2.8))
    L.shade(lost, 0.55, 0.5)
    L.hgt = L.hgt - 0.05 * lost
    pit = smoothstep(1.3, 2.0, L.noise(0.05, beta=1.8))
    L.shade(pit, 0.25, 0.2)
    L.hgt = L.hgt - 0.006 * pit
    algae(L, stone)


def paint_limetop(L):
    """A ledge or a tread: stone under moss, leaf mould and seedlings."""
    fp.drystone(L, 0.42, 0.55, LIMESTONE, rgb(70, 66, 50), joint=0.02, r=0.06, bulge=0.02, jh=0.3, jw=0.4, wob=0.02, tone=0.12, deep=0.02)
    algae(L, ONE(L), 0.7)
    m_ = smoothstep(-0.2, 0.5, L.noise(0.9, beta=2.8) + 0.25 * L.noise(0.07, beta=1.8))
    f = L.noise(0.02, beta=0.9)
    L.put(m_, mix(rgb(66, 76, 38), rgb(108, 114, 60), np.clip(0.5 + 0.25 * f + 0.2 * L.noise(0.3, beta=2.4), 0, 1)), L.hgt + 0.012 + 0.004 * f, 0.96, 0.9)
    for _ in range(int(60 * L.wm * L.hm)):
        c = [rgb(116, 84, 48), rgb(142, 108, 62), rgb(86, 64, 42), rgb(150, 126, 70)][L.rng.integers(4)]
        bb.ct_leaf(L, L.rng.uniform(0, L.wm), L.rng.uniform(0, L.hm), L.rng.uniform(0.02, 0.045), c * L.rng.uniform(0.8, 1.1), 1.0, 0.006, 0.8)
    L.a[:] = 1


def paint_stucco(L):
    """The temple's own walls: lime stucco over block, most of it gone grey and black, relief worn to lumps."""
    pc, ph, pr = bb.plaster(L, rgb(196, 190, 170), rgb(170, 164, 146), 0.7, 0.004, 0.008)
    stone = fp.drystone(L, 0.28, 0.46, LIMESTONE, rgb(80, 78, 66), joint=0.016, r=0.05, bulge=0.018, jh=0.3, jw=0.5, wob=0.012, tone=0.12, deep=0.022)
    on = smoothstep(-0.25, -0.05, L.noise(0.9, beta=3.0) + 0.12 * L.noise(0.07, beta=1.8))
    e = np.clip(blur(on, 1.5) - on, 0, 1)
    L.shade(e, 0.6, 0.4)
    L.put(on, pc, 0.03 + ph, pr, 1.0)
    algae(L, stone, 0.62)


def paint_bark(L):
    """A strangler fig's root: smooth grey-tan bark, lengthwise folds, green on it."""
    g, b_ = L.noise(0.05, 1.2, 2.2), L.noise(0.3, 0.8, 2.6)
    L.put(ONE(L), mix(rgb(112, 98, 78), rgb(164, 150, 124), np.clip(0.5 + 0.22 * g + 0.2 * b_, 0, 1)) * (1 + 0.05 * L.noise(0.02, beta=1.0))[..., None], 0.01 * g, 0.85, 1 - 0.3 * smoothstep(0.4, 1.6, -g))
    L.shade(smoothstep(0.5, 1.6, -g), 0.35)
    for y in np.arange(0.06, L.hm, 0.11):
        L.shade(smoothstep(0.006, 0.001, np.abs(L.Y - y - 0.01 * L.noise(0.2, beta=2.4))) * (L.noise(0.12, beta=2.0) > 0.2), 0.3)
    L.tint(smoothstep(0.2, 1.6, L.noise(0.3, 0.6, 2.4)), rgb(92, 108, 58), 0.45)
    fp.crusts(L, 0.5)


def paint_fern(L):
    """A clump of fern and seedlings on a card, its fronds arching from one foot."""
    L.a[:] = 0
    L.col[:] = rgb(66, 98, 36)
    n = 13
    order = L.rng.permutation(n)
    for k in order:
        a = math.pi * (0.06 + 0.88 * (k + 0.5) / n) + L.rng.normal(0, 0.05)
        ln = L.rng.uniform(0.5, 0.66) * (0.86 + 0.24 * math.sin(a))
        c = [rgb(82, 116, 44), rgb(100, 136, 54), rgb(122, 152, 68), rgb(88, 122, 56)][L.rng.integers(4)] * L.rng.uniform(0.85, 1.15)
        pts = []
        for t in np.linspace(0, 1, 26):
            r = ln * t
            pts.append((L.wm / 2 + r * math.cos(a), 0.01 + r * math.sin(a) * (1 - 0.42 * t * t) ))
        leaf = []
        for i in range(3, 26):
            p, q = np.array(pts[i]), np.array(pts[i]) - np.array(pts[i - 1])
            q = q / np.linalg.norm(q)
            w = 0.105 * math.sin(math.pi * min(1, (i / 25) ** 0.75)) ** 0.8 + 0.008
            for sg in (-1, 1):
                d = np.array([-q[1], q[0]]) * sg * 0.9 + q * 0.45
                leaf.append((tuple(p), tuple(p + d * w)))
        mk = np.clip(L.lines(leaf, 0.017, 0.3) * 1.5, 0, 1)
        st = np.clip(L.lines(list(zip(pts, pts[1:])), 0.010, 0.3) * 1.5, 0, 1)
        L.shade(np.clip(blur(mk, 2) - mk, 0, 1), 0.5)
        L.put(mk, c, 0.004, 0.6)
        L.put(st, c * 0.7, 0.006, 0.6)
        L.a = np.maximum(L.a, np.maximum(mk, st))
    L.col = L.col * (0.65 + 0.35 * smoothstep(0, 0.3, L.Y))[..., None]


def paint():
    atl = Atlas(ATLAS)

    def add(key, wm, hm, ppm, seed, fn, *a):
        L = Lay(wm, hm, ppm, seed)
        fn(L, *a)
        atl.add(key, L)
    add("rock", ROCK["wm"], ROCK["hm"], ROCK["ppm"], 7001, paint_rock)
    add("rockflat", 4.0, 3.6, 46, 7002, paint_rockflat)
    add("rubble", 4.0, 3.2, 78, 7011, paint_rubble)
    add("core", 2.4, 2.0, 78, 7012, paint_core)
    add("quoin", 1.6, 0.9, 90, 7013, paint_quoin)
    add("ivy", 1.8, 1.8, 90, 7014, paint_ivy)
    add("grass", 1.0, 0.5, 100, 7015, paint_grass)
    add("turf", 1.5, 1.5, 70, 7016, paint_moorturf)
    add("wash", 5.0, 2.9, 64, 7021, paint_wash, False)
    add("washfoot", 5.0, 1.6, 64, 7022, paint_wash, True)
    add("slate", 4.0, 3.0, 64, 7023, paint_slate)
    add("sashL", 1.1, 1.35, 90, 7024, paint_sash, 4, 2, 0.35, 7124)
    add("sashU", 1.0, 1.0, 90, 7025, paint_sash, 3, 2, 0.0, 7125)
    add("inndoor", 1.1, 2.1, 80, 7026, paint_inndoor)
    add("timber", 1.6, 0.36, 90, 7027, lambda L: fp.grey_wood(L, True, -0.05, 0.25, 3, 6))
    add("ram", 0.95, 1.15, 110, 7028, paint_ram)
    add("barrel", 0.9, 0.85, 90, 7029, paint_barrel)
    add("ridge", 1.8, 0.36, 64, 7030, lambda L: med.ridge_tiles(L, [rgb(96, 70, 58), rgb(84, 64, 54), rgb(104, 80, 66)], rgb(150, 142, 126), 4, 0.45))
    add("white", 0.6, 0.3, 70, 7031, lambda L: fp.painted(L, rgb(214, 210, 198), True, 0.2, 0.3))
    add("pot", 0.6, 0.5, 60, 7032, lambda L: L.put(ONE(L), rgb(158, 96, 66) * (0.9 + 0.1 * L.noise(0.2, beta=2.2) + 0.1 * smoothstep(-0.3, 0.6, L.hm * 0.5 - L.Y))[..., None], 0.0, 0.85))
    add("dark", 0.3, 0.3, 40, 7033, lambda L: L.put(ONE(L), rgb(16, 15, 14), 0.0, 0.95, 0.5))
    add("menhir", 2.6, 3.0, 72, 7041, paint_menhir)
    add("carved", 1.5, 1.3, 140, 7042, paint_carved)
    add("bib", 0.66, 0.46, 130, 7043, paint_bib)
    add("lime", 4.4, 3.0, 70, 7051, paint_limestone)
    add("limetop", 2.5, 2.0, 70, 7052, paint_limetop)
    add("stucco", 2.6, 1.7, 70, 7053, paint_stucco)
    add("bark", 0.6, 2.4, 70, 7054, paint_bark)
    add("fern", 1.3, 0.85, 105, 7055, paint_fern)
    return atl


# ----------------------------------------------------------------------------------------------
# natural_arch
# ----------------------------------------------------------------------------------------------
ARCH_FOOT = 1.6
CLEAR = [(0.0, 5.55), (3.9, 5.5), (4.4, 5.35), (5.0, 5.1), (5.6, 4.65), (6.2, 4.2), (6.8, 3.65), (7.3, 3.1), (7.8, 2.15), (8.2, 1.1), (8.42, 0.0)]  # what the old one left open: height, half width


def arch_warp(x, z):
    """How far the beds lie off level: a gentle dip and a roll."""
    return 0.035 * z + 0.22 * np.sin(0.42 * z + 0.6) + 0.10 * np.sin(0.9 * x + 0.3 * z)


_cache = {}


def arch_solid():
    if "arch" in _cache:
        return _cache["arch"]
    G = Grid((-5.2, -ARCH_FOOT - 0.3, -14.4), (5.2, 11.6, 14.6), 0.16, 7100)
    X, Y, Z = G.X, G.Y, G.Z
    zk = [-14.0, -13.0, -12.2, -11.0, -10.2, -9.2, -7.6, -5.5, -3.0, 0.0, 2.6, 5.0, 7.2, 8.6, 9.6, 10.3, 11.2, 12.4, 13.4, 14.2]
    yk = [-0.8, 0.5, 2.6, 4.6, 6.9, 8.4, 9.7, 10.5, 10.8, 10.85, 11.15, 11.2, 10.3, 8.8, 6.6, 4.9, 3.6, 1.9, 0.5, -0.8]
    top = np.interp(Z, zk, yk).astype(np.float32)
    n1, n2, n3 = G.noise(5.0, 4.0, 5.0, 3.2), G.noise(1.7, 1.2, 1.7, 2.6), G.noise(0.7, 0.45, 0.7, 2.2)
    # the fin: thick at the feet, thin over the span, its middle wandering from side to side
    xc = 0.35 * np.sin(0.3 * Z + 0.5) + 0.0 * Y
    half = 1.6 + 1.75 * np.clip(1 - np.maximum(Y, -0.5) / 9.5, 0, 1.1) ** 1.25 + 0.25 * np.sin(0.8 * Z) * smoothstep(3, 9, np.abs(Z))
    half = half - 0.55 * np.exp(-((Y - 4.6) / 1.1) ** 2) * smoothstep(6, 8, Z)  # the one leg's waist
    fin = (np.abs(X - xc) - half) * 0.93
    upper = (Y - top) * np.where(np.abs(Z) > 8, 0.55, 0.9)
    F = smax(fin, upper + 0 * X, 1.5)
    # the opening
    a, b, p = 6.15, 8.85, 2.5
    zz = Z - 0.12 * np.sin(0.7 * Y)
    q = ((np.abs(zz) / a) ** p + (np.maximum(Y, 0) / b) ** p) ** (1 / p)
    op = (1 - q) * 6.2
    F = smax(F, op + 0 * X, 0.9)
    # weather: beds standing proud or cut back, the rock's own lumps, scoops where slabs came off
    v = Y + arch_warp(X, Z)
    F = F + 0.34 * (0.6 - bed_out(v, 0.16)) * (0.8 + 0.45 * np.clip(n1, -1.5, 1.5)) + (0.24 * n1 + 0.075 * n2 + 0.02 * n3) * (1 - 0.5 * smoothstep(7, 9, Y))
    for c, r in (((2.6, 6.6, -6.4), (1.5, 1.3, 2.2)), ((-2.9, 4.9, 8.4), (1.3, 1.5, 1.6)), ((2.7, 9.0, 3.4), (1.1, 0.9, 2.4)), ((-2.5, 9.0, -2.4), (1.0, 0.8, 1.9)), ((3.4, 2.6, 9.2), (1.1, 1.6, 1.2)),
                 ((-3.6, 2.4, -8.6), (1.2, 1.4, 1.7))):
        F = smax(F, -(G.ball(c, r) + 0.12 * n2), 0.18)
    for zc, sl, y0, y1 in ((-9.4, 0.10, -2, 7.5), (8.9, -0.12, -2, 5.5)):  # joints, worn open
        d = np.abs(Z - zc - sl * (Y - 3) - 0.12 * n1) * 0.95
        F = F + 0.45 * np.exp(-(d / 0.26) ** 2) * smoothstep(-0.6, 0.0, np.minimum(Y - y0, y1 - Y))
    # the slopes at the feet, and what has fallen on them
    dx = np.maximum(np.abs(X) - 2.9, 0)
    dz = np.maximum(np.abs(np.abs(Z) - 9.5) - 3.0, 0)
    d = np.sqrt(dx ** 2 + dz ** 2)
    F = smin(F, (Y - (0.75 - 0.58 * d) + 0.20 * n2 + 0.10 * n3) * 0.85, 0.4)
    rng = np.random.default_rng(7110)
    for s in (-1, 1):
        for k in range(20):
            r = rng.uniform(0.7, 1.0) if k < 3 else rng.uniform(0.22, 0.55)
            if k % 3 == 2:
                x, z = rng.uniform(-3.0, 3.0), rng.uniform(12.3, 13.5)
            else:
                x, z = rng.choice((-1, 1)) * rng.uniform(3.2, 4.4), rng.uniform(6.6, 12.6)
            y = 0.75 - 0.58 * math.hypot(max(abs(x) - 2.9, 0), max(abs(z - 9.5) - 3.0, 0)) + 0.2 * r
            Q = rot_y(rng.uniform(0, 6.3)) @ rot_x(rng.uniform(-0.5, 0.5)) @ rot_z(rng.uniform(-0.4, 0.4))
            F = np.minimum(F, G.box((x, y, z * s), (r * rng.uniform(0.9, 1.3), r * rng.uniform(0.5, 0.85), r), 0.25 * r, Q) + 0.05 * n2 + 0.02 * n3)
    # never into what the road needs
    ys, zs = zip(*CLEAR)
    keep = np.interp(Y, ys, zs, right=-3.0) + 0.05 - np.abs(Z)
    F = np.maximum(F, np.where(Y < 8.5, keep, -1.0) + 0 * X)
    P, T = skin_of(G, settle(F))
    _cache["arch"] = thin(P, pieces_over(P, T, 3000), 40000, True)
    return _cache["arch"]


def arch_build(R, lod=0):
    P, T = arch_solid()
    P, T = thin(P, T, (5600, 1080, 92)[lod])
    P[P[:, 1] < -ARCH_FOOT - 0.05, 1] = -ARCH_FOOT
    m = Mesh(7120)
    N = corner_normals(P, T, (58, 62, 80)[lod])
    rock, flat_ = R["rock"], R["rockflat"]
    sh, sh2 = slide(ROCK["wm"], 7121), slide(4.0, 7122)

    def pick(c, n):
        if abs(n[1]) > 0.80:
            return flat_, (lambda q: (q[2] * 0.8 + 0.6 * q[0], q[0] * 0.8 - 0.6 * q[2])), sh2
        u = sides(c, n)
        o = 2.3 * (n[0] < 0) + 5.1 * (abs(n[2]) >= abs(n[0])) + 3.3 * (c[2] > 0)
        return rock, (lambda q: (u(q) + o, q[1] + float(arch_warp(q[0], q[2])))), sh
    dress(m, P, T, N, pick, lod == 2)
    return m


# ----------------------------------------------------------------------------------------------
# castle_ruin
# ----------------------------------------------------------------------------------------------
FOOT = 0.7
# The tower's broken top, in long level breaks a few courses apart as rubble walls come down, by the bearing from its middle (degrees from +Z, the front, towards +X): the height left.
TOWER_TOP = [(-180, 10.4), (-166, 10.3), (-163, 9.3), (-124, 9.1), (-122, 7.7), (-104, 7.6), (-102, 6.2), (-79, 6.1), (-77, 4.8), (-63, 4.6), (-61, 4.2), (-38, 4.1), (-35, 3.0), (-28, 2.8), (-24, 1.6),
             (-16, 0.9), (-8, 0.5), (8, 0.6), (20, 1.1), (29, 2.3), (32, 4.9), (37, 5.1), (39, 7.5), (58, 7.6), (60, 6.7), (75, 6.7), (77, 7.9), (91, 8.0), (93, 9.5), (110, 9.6), (112, 11.4), (121, 11.6), (123, 13.0),
             (147, 13.1), (150, 11.7), (155, 11.5), (158, 10.4), (180, 10.4)]
WALL_TOP = [(3.5, 5.6), (4.6, 5.1), (6.0, 4.9), (7.2, 5.0), (8.6, 4.75), (9.6, 4.85), (10.4, 4.0), (11.2, 3.6), (11.9, 2.4), (12.4, 1.3), (12.9, 0.5), (13.4, 0.2)]
ARCHWAY = (8.6, 1.2, 2.0)  # the barmkin's gate: its middle, half its width, its springing
WZ = 3.4  # the barmkin wall's middle


def tower_top(x, z):
    a, h = zip(*TOWER_TOP)
    return np.interp(np.degrees(np.arctan2(x, z)), a, h)


def castle_solid():
    if "castle" in _cache:
        return _cache["castle"]
    G = Grid((-6.4, -FOOT - 0.3, -6.3), (13.9, 13.9, 7.2), 0.14, 7200)
    X, Y, Z = G.X, G.Y, G.Z
    XX, ZZ = np.broadcast_arrays(X[:, 0, :], Z[:, 0, :])
    n0, n1, n2 = G.noise(3.0, 3.0, 3.0, 3.0), G.noise(0.9, 0.7, 0.9, 2.4), G.noise(0.45, beta=1.6)
    # the tower: square, thick, stepped in at each floor where the joists lay
    bat = 0.10 * np.clip(1.2 - Y, 0, 1.9)  # a batter at the foot
    outer = np.maximum(np.abs(X), np.abs(Z)) - 4.0 - bat
    inner = 2.5 + 0.18 * smoothstep(4.3, 4.42, Y) + 0.16 * smoothstep(8.1, 8.22, Y)
    depth = np.maximum(np.abs(X), np.abs(Z))
    shell = np.maximum(outer, inner - depth)
    wall_ = np.maximum(np.abs(Z - WZ - 0.03 * np.sin(X)) - 0.45 - 0.05 * np.clip(1 - Y, 0, 1.8), np.maximum(3.2 - X, X - 13.2))
    # where they broke: down in courses, the heart of the wall lower than its faces, stones left standing up
    lump2 = lambda f, b: np.mean(G.noise(f, 6.0, f, b)[:, 8:11, :], 1)  # noqa: E731
    rough1, rough2 = lump2(1.3, 3.4), lump2(0.7, 3.0)
    rough1, rough2 = rough1 / rough1.std(), rough2 / rough2.std()
    core = smoothstep(0.55, 0.2, np.minimum(np.abs(np.maximum(np.abs(XX), np.abs(ZZ)) - 3.25) / 0.75, 1))
    Ht = tower_top(XX, ZZ) + 0.11 * rough1.clip(-1.6, 1.6) + 0.05 * rough2.clip(-1.4, 1.2) - 0.12 * core * (tower_top(XX, ZZ) > 1.5)
    wx, wh = zip(*WALL_TOP)
    Hw = np.interp(XX, wx, wh) + 0.07 * rough1 + 0.03 * rough2
    step = lambda H, c: np.where(True, 0.35 * H + 0.65 * c * np.round(H / c), 0)  # noqa: E731
    Ht, Hw = step(Ht, 0.42), step(Hw, 0.36)
    tower = np.maximum(shell, (Y - Ht[:, None, :]) * 0.75)
    wall_ = np.maximum(wall_, (Y - Hw[:, None, :]) * 0.75)
    # openings: slits outside, splayed wide within; (wall, along it, sill, height, half width out, in)
    for side, c, y0, h, wo, wi in (("b", 1.3, 5.3, 1.5, 0.24, 0.62), ("b", -1.5, 5.4, 1.4, 0.22, 0.6), ("b", 1.4, 8.45, 1.3, 0.24, 0.6), ("r", -0.4, 5.2, 1.5, 0.24, 0.62), ("r", -1.6, 9.0, 1.2, 0.2, 0.5),
                                 ("l", -0.9, 1.6, 1.1, 0.16, 0.45), ("r", 1.7, 1.5, 1.1, 0.16, 0.45), ("l", -1.6, 5.4, 1.4, 0.24, 0.6)):
        along, thr = (X, -Z) if side == "b" else ((Z, X) if side == "r" else (Z, -X))
        t = np.clip((4.0 - thr) / 1.4, 0, 1.2)
        w_, up = wo + (wi - wo) * t, 0.10 + 0.25 * t
        q = np.maximum(np.abs(along - c) - w_, np.maximum(y0 - 0.45 * t - Y, Y - (y0 + h + up - 0.35 * w_ * ((along - c) / w_) ** 2)))
        tower = np.maximum(tower, -np.maximum(q, 2.0 - thr))
    # the garderobe: a slot of a closet in the right-hand wall's thickness and its chute's mouth low down outside
    tower = np.maximum(tower, -G.box((3.35, 6.2, 1.9), (0.9, 1.0, 0.36), 0.0))
    tower = np.maximum(tower, -np.maximum(np.maximum(np.abs(Z - 1.9) - 0.27, np.abs(Y - 1.35) - 0.55 + 0.3 * np.abs(Z - 1.9)), 3.35 - X))
    # a great fireplace on the first floor, and the flue going up
    tower = np.maximum(tower, -np.maximum(np.maximum(np.abs(X + 0.1) - 0.72, np.maximum(4.35 - Y, Y - 5.75 + 0.35 * ((X + 0.1) / 0.72) ** 2)), np.maximum(-3.15 - Z, Z + 2.0)))
    tower = np.maximum(tower, -np.maximum(np.maximum(np.abs(X + 0.1) - 0.3, 5.5 - Y), np.maximum(-3.1 - Z, Z + 2.62)))
    # the gate
    c, w_, sp = ARCHWAY
    gate = np.where(Y > sp, np.sqrt((X - c) ** 2 + ((Y - sp) * 0.92) ** 2) - w_, np.abs(X - c) - w_)
    wall_ = np.maximum(wall_, -gate)
    F = np.minimum(tower, wall_) + 0.05 * n0 * smoothstep(0.5, 2, Y) + 0.028 * n1
    # what fell: a heap inside, spilling out through the front, and banks along the walls' feet
    ins = np.maximum(np.abs(XX), np.abs(ZZ))
    heap = np.where(ins < 3.2, 0.75 + 0.25 * ((XX - 1) / 3) - 0.09 * (ZZ + 2.5), -1.0)
    dz, dx = np.maximum(np.maximum(ZZ - 3.0, 1.8 - ZZ), 0), np.maximum(np.abs(XX - 0.6) - 1.5, 0)
    heap = np.maximum(heap, 0.75 - 0.33 * np.hypot(dz, dx))
    heap = np.maximum(heap, 0.42 - 0.45 * np.maximum(ins - 4.0, 0))
    heap = np.maximum(heap, 0.36 - 0.42 * np.maximum(np.maximum(np.abs(ZZ - WZ) - 0.5, XX - 13.0), 0) - 2.0 * np.clip(1.5 - np.abs(XX - c), 0, 1) - 9 * (XX < 3))
    heap = heap - 0.35 + 0.13 * rough1 + 0.05 * rough2 + 0.35 * (heap > 0.0) * smoothstep(0, 0.4, heap)
    F = smin(F, (Y - heap[:, None, :]) * 0.9, 0.22)
    rng = np.random.default_rng(7210)
    for k in range(44):
        r = rng.uniform(0.15, 0.36) if k > 4 else rng.uniform(0.4, 0.55)
        if k % 3:
            x, z = rng.uniform(-3.2, 3.4), rng.uniform(2.6, 5.9)
        else:
            x, z = [(rng.uniform(-2.3, 2.3), rng.uniform(-2.2, 2.0)), (rng.uniform(10.2, 12.8), WZ + rng.choice((-1, 1)) * rng.uniform(0.7, 1.3)), (-4 - rng.uniform(0.3, 1.2), rng.uniform(-1, 4))][(k // 3) % 3]
        i, l = int((x - G.lo[0]) / G.h), int((z - G.lo[2]) / G.h)
        y = max(heap[i, l], 0.0) + 0.10 * r
        Q = rot_y(rng.uniform(0, 6.3)) @ rot_x(rng.uniform(-0.35, 0.35)) @ rot_z(rng.uniform(-0.35, 0.35))
        F = np.minimum(F, G.box((x, y, z), (r * rng.uniform(1.0, 1.4), r * rng.uniform(0.5, 0.75), r * rng.uniform(0.7, 1.0)), 0.04, Q))
    P, T = skin_of(G, F)
    _cache["castle"] = thin(P, pieces_over(P, T, 1500), 45000, True) + ((G, Ht, Hw, heap),)
    return _cache["castle"]


def dressed_block(m, reg, c, half, rng, M=None, skip=(), bev=0.02):
    """A worked stone: a box with its arrises worn off, about c, turned by M; its faces laid on the region."""
    M = np.eye(3) if M is None else M
    c = np.asarray(c, float)
    for a in range(3):
        for sg in (-1, 1):
            if (a, sg) in skip:
                continue
            b, d = [x for x in range(3) if x != a]
            u_, v_ = (b, d) if d == 1 else ((d, b) if b == 1 else (b, d))
            o = rng.uniform(0, max(0.0, reg.wm - 2 * half[u_])), rng.uniform(0, max(0.0, reg.hm - 2 * half[v_]))
            pts, uv, nn = [], [], []
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                q, k = np.zeros(3), np.zeros(3)
                q[a], q[u_], q[v_] = sg * half[a], su * half[u_], sv * half[v_]
                k[a], k[u_], k[v_] = sg, 0.35 * su, 0.35 * sv
                pts.append(c + M @ q)
                nn.append(unit(M @ k))
                uv.append(reg.uv(o[0] + min(half[u_] * (1 + su), reg.wm), o[1] + min(half[v_] * (1 + sv), reg.hm)))
            m.poly(pts, uv, M[:, a] * sg, nn)


def hang(m, reg, o, eu, ev, out, nu, nv, rng, fr=(0, 0, 1, 1), off=0.10, puff=0.10):
    """A sheet of leaves on a wall (o: its lower left corner), bellied out and uneven, seen from its front."""
    o, eu, ev, out = (np.asarray(q, float) for q in (o, eu, ev, out))
    pts = [[o + eu * i / nu + ev * j / nv + out * (off + puff * rng.uniform(0, 1) + (0.10 if 0 < i < nu else 0)) for i in range(nu + 1)] for j in range(nv + 1)]
    U = [reg.wm * (fr[0] + (fr[2] - fr[0]) * i / nu) for i in range(nu + 1)]
    Vv = [reg.hm * (fr[1] + (fr[3] - fr[1]) * j / nv) for j in range(nv + 1)]
    fp.sheet(m, reg, pts, U, Vv, out)


def castle_far(R):
    """The walls as slabs, each a few columns as high as they stand, and the gate."""
    m = Mesh(7230)
    rub, core = R["rubble"], R["core"]

    def slab_(a, b, n, hs, top, y0=-FOOT):  # from a to b along the outside, the inside n away; hs: the height at each column's edges
        a, b, n = V(*a), V(*b), V(*n)
        k = len(hs) - 1
        for i in range(k):
            p, q = a + (b - a) * i / k, a + (b - a) * (i + 1) / k
            f = [p + UP * y0, q + UP * y0, q + UP * hs[i + 1], p + UP * hs[i]]
            ln = np.linalg.norm(b - a)
            uv = [(ln * i / k, y0 + FOOT), (ln * (i + 1) / k, y0 + FOOT), (ln * (i + 1) / k, hs[i + 1] + FOOT), (ln * i / k, hs[i] + FOOT)]
            lay(m, rub, f, uv, out=-n, whole=True)
            lay(m, rub, [c + n for c in f], uv, out=n, whole=True)
            lay(m, core, [f[3], f[2], f[2] + n, f[3] + n], [(0, 0), (1, 0), (1, 1), (0, 1)], out=UP, whole=True)
    H = lambda x, z: float(tower_top(x, z))  # noqa: E731
    for a, b, n, k in (((-4, 0, -4), (4, 0, -4), (0, 0, 1.4), 4), ((4, 0, -4), (4, 0, 4), (-1.4, 0, 0), 4), ((-4, 0, 4), (-4, 0, -4), (1.4, 0, 0), 2)):
        slab_(a, b, n, [H(*(V(*a) + (V(*b) - V(*a)) * i / k)[[0, 2]]) for i in range(k + 1)], True)
    slab_((-4, 0, 4), (-1.6, 0, 4), (0, 0, -1.4), [4.0, 2.2], True)
    c, w_, sp = ARCHWAY
    h = H(4, 4)
    lay(m, rub, [V(2.6, -FOOT, 4), V(4, -FOOT, 4), V(4, h, 4), V(2.6, h, 4)], [(0, 0), (1.4, 0), (1.4, h), (0, h)], out=V(0, 0, 1), whole=True)
    lay(m, core, [V(-1.6, -FOOT, 2.6), V(-1.6, -FOOT, 4), V(-1.6, 2.2, 4), V(-1.6, 2.2, 2.6)], [(0, 0), (1.4, 0), (1.4, 1.9), (0, 1.9)], out=V(1, 0, 0), whole=True)
    slab_((4, 0, WZ + 0.45), (c - w_, 0, WZ + 0.45), (0, 0, -0.9), [5.4, 5.0], True)
    slab_((c - w_, 0, WZ + 0.45), (c + w_, 0, WZ + 0.45), (0, 0, -0.9), [5.0, 4.8], True, 3.0)
    slab_((c + w_, 0, WZ + 0.45), (13.0, 0, WZ + 0.45), (0, 0, -0.9), [4.8, 3.4, 0.4], True)
    return m


def castle_build(R, lod=0):
    if lod == 2:
        return castle_far(R)
    P, T, (G, Ht, Hw, heap) = castle_solid()
    P, T = thin(P, T, (5300, 1180)[lod])
    P[P[:, 1] < -FOOT - 0.02, 1] = -FOOT
    m = Mesh(7220)
    rng = np.random.default_rng(7221)
    N = corner_normals(P, T, 38)
    rub, core, turf = R["rubble"], R["core"], R["turf"]
    sh, sh2, sh3 = slide(4.0, 7222), slide(2.4, 7223), slide(1.5, 7224)
    at = lambda H, c: H[int(np.clip((c[0] - G.lo[0]) / G.h, 0, H.shape[0] - 1)), int(np.clip((c[2] - G.lo[2]) / G.h, 0, H.shape[1] - 1))]  # noqa: E731

    def pick(c, n):
        on_tower = max(abs(c[0]), abs(c[2])) < 4.35 and max(abs(c[0]), abs(c[2])) > 2.0
        on_wall = c[0] > 3.6 and abs(c[2] - WZ) < 0.6
        top = at(Ht, c) if on_tower else (at(Hw, c) if on_wall else -9)
        low = c[1] < at(heap, c) + 0.30
        if low and n[1] > 0.55 and lod != 1 or (low and n[1] > 0.3 and lod == 1):
            if min(n[1], 1) > 0.8:
                return turf, (lambda q: (q[0], q[2])), sh3
            return core, (lambda q: (q[0], q[2])), sh2
        u = sides(c, n)
        if n[1] > 0.6:
            return core, (lambda q: (q[0], q[2])), sh2
        ruined = c[1] > top - 0.35 and lod < 2 and (abs(n[1]) > 0.25 or (max(abs(n[0]), abs(n[2])) < 0.95))
        end = on_tower and lod < 2 and c[2] > 2.7 and abs(n[0]) > 0.6 and abs(c[0]) < 3.2 or (on_wall and c[0] > 11.0 and n[0] > 0.6)
        if ruined or end:
            return core, (lambda q: (u(q), q[1])), sh2
        o = 1.7 * (abs(n[2]) >= abs(n[0])) + 1.1 * (c[0] > 0) + 0.6 * (c[2] > 0)
        return rub, (lambda q: (u(q) + o, q[1] + FOOT)), sh
    dress(m, P, T, N, pick, slack=(0.06, 0.3)[lod])
    qn = R["quoin"]
    if lod == 0:
        # quoins, long and short, up each corner as far as it stands
        for sx, sz in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            y, k = 0.30, 0
            while True:
                h = rng.uniform(0.28, 0.40)
                if y + h > tower_top(sx, sz) - 0.55:
                    break
                bat = 0.10 * max(0.0, 1.2 - y - h / 2)
                la, lb = (0.36, 0.17) if k % 2 else (0.17, 0.36)
                pr = rng.uniform(0.022, 0.045)
                dressed_block(m, qn, (sx * (4.0 + bat + pr - la), y + h / 2, sz * (4.0 + bat + pr - lb)), (la, h / 2 - 0.008, lb), rng, skip=((0, -sx), (2, -sz), (1, -1)))
                y, k = y + h, k + 1
        # the slits' dressed jambs and lintels outside, on the walls that are seen
        for ax, c, y0, h in (("r", -0.4, 5.2, 1.5), ("r", 1.7, 1.5, 1.1), ("l", -0.9, 1.6, 1.1), ("l", -1.6, 5.4, 1.4), ("b", 1.3, 5.3, 1.5), ("b", -1.5, 5.4, 1.4), ("b", 1.4, 8.45, 1.3)):
            for a, b, hw_, hh in ((-0.38, h / 2 + 0.05, 0.13, h / 2 + 0.05), (0.38, h / 2 + 0.05, 0.13, h / 2 + 0.05), (0, h + 0.22, 0.52, 0.13), (0, -0.12, 0.52, 0.11)):
                q = {"r": (3.98, y0 + b, c + a), "l": (-3.98, y0 + b, c + a), "b": (c + a, y0 + b, -3.98)}[ax]
                half = (hw_, hh, 0.07) if ax == "b" else (0.07, hh, hw_)
                dressed_block(m, qn, q, half, rng, skip=(((2, 1),) if ax == "b" else ((0, -1 if ax == "r" else 1),)))
        # what is left of the next course up: single stones along both faces, squared, bedded in the last of the mortar
        A_, B_, C_ = (P[T[:, k]] for k in range(3))
        den = (B_[:, 0] - A_[:, 0]) * (C_[:, 2] - A_[:, 2]) - (C_[:, 0] - A_[:, 0]) * (B_[:, 2] - A_[:, 2])
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)

        def top_of(x, z):  # the height of the thinned skin's top there
            v = ((x - A_[:, 0]) * (C_[:, 2] - A_[:, 2]) - (C_[:, 0] - A_[:, 0]) * (z - A_[:, 2])) / den
            w = ((B_[:, 0] - A_[:, 0]) * (z - A_[:, 2]) - (x - A_[:, 0]) * (B_[:, 2] - A_[:, 2])) / den
            on = (v >= 0) & (w >= 0) & (v + w <= 1)
            return float((A_[:, 1] + v * (B_[:, 1] - A_[:, 1]) + w * (C_[:, 1] - A_[:, 1]))[on].max()) if on.any() else -9.0
        r2 = np.random.default_rng(7225)
        rows = [(ax, sg, d_) for ax in (0, 1) for sg in (-1, 1) for d_ in (3.76, 2.98)] + [("w", 1, 0.22), ("w", -1, 0.22)]
        for ax, sg, d_ in rows:
            u, end_ = (4.3, 11.0) if ax == "w" else (-d_, d_)
            while u < end_ - 0.2:
                la, hh, lb = r2.uniform(0.16, 0.34), r2.uniform(0.11, 0.17), r2.uniform(0.15, 0.21)
                c = V(u + la, 0, WZ + sg * d_) if ax == "w" else (V(u + la, 0, sg * d_) if ax == 0 else V(sg * d_, 0, u + la))
                along_ = V(1, 0, 0) if ax != 1 else V(0, 0, 1)
                hs = [top_of(*(c + along_ * k)[[0, 2]]) for k in (-la, 0, la)]
                if r2.random() < 0.62 and max(hs) - min(hs) < 0.16 and min(hs) > 1.6:
                    half = (la - 0.012, hh, lb) if ax != 1 else (lb, hh, la - 0.012)
                    dressed_block(m, rub if r2.random() < 0.8 else qn, c + UP * (min(hs) + hh - 0.05), half, r2, rot_y(r2.uniform(-0.07, 0.07)), skip=((1, -1),))
                u += 2 * la
    if lod < 2:
        # the gate's ring of voussoirs, both sides
        c, w_, sp = ARCHWAY
        nv = 11 if lod == 0 else 6
        for sg in (1, -1):
            for k in range(nv):
                a0, a1 = math.pi * k / nv + 0.005, math.pi * (k + 1) / nv - 0.005
                r1 = w_ + rng.uniform(0.32, 0.42)
                z0 = WZ + 0.03 * math.sin(c)
                rad = lambda r, a: V(c + r * math.cos(a), sp + r / 0.92 * math.sin(a), 0)  # noqa: E731
                z1 = z0 + sg * (0.45 + rng.uniform(0.035, 0.06))
                pr = [rad(w_ + 0.015, a0), rad(r1, a0), rad(r1, a1), rad(w_ + 0.015, a1)]
                f = [p + V(0, 0, z1) for p in pr]
                b = [p + V(0, 0, z0 + sg * 0.30) for p in pr]
                o = rng.uniform(0, 0.9), rng.uniform(0, 0.35)
                m.poly(f, [qn.uv(o[0] + u_, o[1] + v_) for u_, v_ in ((0, 0), (0.4, 0), (0.4, 0.38), (0, 0.38))], V(0, 0, sg))
                mid = rad((w_ + r1) / 2, (a0 + a1) / 2)
                for i in range(4):
                    if lod and i % 2 == 0:
                        continue
                    j = (i + 1) % 4
                    m.quad(qn, b[i], b[j], f[j], f[i], (pr[i] + pr[j]) / 2 - mid)
        dk = R["dark"]
        for y in (4.12, 7.92):  # the joists' sockets
            for x in (-1.9, -1.1, 0.7, 1.4, 2.1) if y < 5 else (-0.6, 0.2, 1.0, 1.8):
                z = -2.5 - (0.18 if y > 5 else 0) + 0.05
                m.quad(dk, V(x - 0.12, y - 0.13, z), V(x + 0.12, y - 0.13, z), V(x + 0.12, y + 0.13, z), V(x - 0.12, y + 0.13, z), V(0, 0, 1), fit=True)
        iv = R["ivy"]
        for x, y, z, w, h, ax in ((2.7, -0.5, 4.03, 2.2, 2.3, 0), (3.1, 0.9, 4.03, 1.8, 2.2, 0), (2.8, 2.2, 4.02, 1.9, 2.2, 0), (3.0, 3.7, 4.01, 1.6, 2.0, 0), (4.5, -0.4, WZ + 0.47, 2.2, 1.9, 0), (4.4, 0.8, WZ + 0.46, 1.4, 1.9, 0),
                                  (4.02, -0.5, 4.2, 2.3, 2.3, 1), (4.02, 1.1, 4.2, 2.0, 2.2, 1), (4.02, 2.6, 4.1, 1.6, 2.1, 1), (-4.02, -0.5, -0.4, 2.3, 2.4, 2), (-4.02, 1.1, 0.2, 2.1, 2.2, 2), (-4.02, 2.6, 0.3, 1.5, 1.9, 2),
                                  (-3.9, 1.7, 4.03, 2.2, 2.1, 0), (10.4, -0.4, WZ + 0.47, 2.4, 2.3, 0), (10.1, 1.1, WZ + 0.46, 2.0, 2.1, 0), (9.7, 2.5, WZ + 0.45, 1.8, 1.9, 0)):
            eu = {0: V(w, 0, 0), 1: V(0, 0, -w), 2: V(0, 0, w)}[ax]
            hang(m, iv, (x, y, z), eu, (0, h, 0), {0: V(0, 0, 1), 1: V(1, 0, 0), 2: V(-1, 0, 0)}[ax], 1 if lod else 2, 1 if lod else 2, rng, off=0.07 + 0.012 * (len(m.tris) % 5))
        gr = R["grass"]
        spots = []
        for k in range(200):
            x, z = rng.uniform(-4, 13), rng.uniform(-4, 4.6)
            d_ = max(abs(x), abs(z))
            H = Ht if 2.6 < d_ < 3.9 and x < 4 else (Hw if x > 4 and abs(z - WZ) < 0.35 else (heap if (d_ < 2.4 or z > 4.1) else None))
            if H is None:
                continue
            y = min(at(H, (x + p_, 0, z + q_)) for p_ in (-0.25, 0, 0.25) for q_ in (-0.25, 0, 0.25)) + (0.08 if H is not heap else 0)
            if y > 0.02:
                spots.append((x, y - 0.12, z))
        for x, y, z in spots[:42 if lod == 0 else 12]:
            med.cards(m, gr, (x, y, z), rng.uniform(0.5, 0.85), rng.uniform(0.3, 0.5), 0, 1.0, 2, rng.uniform(0, 3))
    return m


# ----------------------------------------------------------------------------------------------
# inn
# ----------------------------------------------------------------------------------------------
INN = dict(hx=7.5, hz=3.1, eave=4.95, pitch=T_(39), over=0.30, verge=0.12, thick=0.07)
INN_FRONT = [("sashL", x, 1.12, 1.1, 1.35) for x in (-5.7, -3.3, 3.3, 5.7)] + [("sashU", x, 3.35, 1.0, 1.0) for x in (-5.7, -3.3, 0.0, 3.3, 5.7)]
INN_BACK = [("sashL", x, 1.12, 1.1, 1.35) for x in (-5.0, 1.6)] + [("sashU", x, 3.35, 1.0, 1.0) for x in (-5.0, -1.2, 4.4)]


def elevation(m, R, o, ud, n, w, top, opens, uo, lod, whole=False, y0=-FOOT):
    """An upright wall w metres along ud from o, up to `top`, limewashed, holes left at opens [(u0, v0, u1, v1)]."""
    o, ud = V(*o), V(*ud)
    band_ = 0.9  # the splashed foot's picture ends here
    vs_all = sorted({y0, band_, top} | {v for q in opens for v in (q[1], q[3])})
    us = sorted({0.0, w} | {u for q in opens for u in (q[0], q[2])})
    if lod == 0:  # enough points for the wall to be uneven
        us = [a + (b - a) * i / k for a, b in zip(us, us[1:]) for k in [max(1, round((b - a) / 0.75))] for i in range(k)] + [w]

    def put_(ua, va, ub, vb):
        for a, b, reg, v0 in ((va, min(vb, band_), R["washfoot"], -0.7), (max(va, band_), vb, R["wash"], band_)):
            if lod == 0 and b - a > 1.1:
                put_(ua, a, ub, (a + b) / 2)
                put_(ua, (a + b) / 2, ub, b)
            elif b - a > 1e-6:
                lay(m, reg, [o + ud * u + UP * v for u, v in ((ua, a), (ub, a), (ub, b), (ua, b))], [(uo + u, v - v0) for u, v in ((ua, a), (ub, a), (ub, b), (ua, b))], out=n, whole=whole,
                    shift=None if reg is R["washfoot"] else (lambda r: 1.9 * r), slack=0.06 if lod == 0 else 0.3)
    del vs_all
    for ua, ub in zip(us, us[1:]):
        v = y0
        for q in sorted((q for q in opens if q[0] < ub - 1e-6 and q[2] > ua + 1e-6), key=lambda q: q[1]):
            put_(ua, v, ub, q[1])
            v = q[3]
        put_(ua, v, ub, top)


def sash(m, R, key, c, ud, n, w, h, lod, rng, deep=0.17):
    """A window in its hole: c the middle of its sill line on the wall's face; reveals, the sashes, a slate sill."""
    c, ud, n = V(*c), V(*ud), V(*n)
    a, b = c - ud * w / 2, c + ud * w / 2
    back = -n * deep
    m.quad(R[key], a + back, b + back, b + back + UP * h, a + back + UP * h, n, fit=True)
    ws = R["wash"]
    m.quad(ws, a + back, a, a + UP * h, a + back + UP * h, ud)
    m.quad(ws, b + back, b, b + UP * h, b + back + UP * h, -ud)
    m.quad(ws, a + back + UP * h, b + back + UP * h, b + UP * h, a + UP * h, -UP)
    q = R["quoin"]
    if lod == 0:
        M = np.stack([ud, UP, n], 1)
        dressed_block(m, q, c - UP * 0.045 + n * (-deep / 2 + 0.04), (w / 2 + 0.07, 0.045, deep / 2 + 0.05), rng, M, skip=((2, -1),))
    else:
        m.quad(q, a + back, b + back, b, a, UP)


def slates(m, R, A, B, up, run, lod, nx, ns, sag=0.0, whole=False, u0=0.0, edges=(True, True)):
    """A slope of slates: A -> B its eave, `up` the unit way up it, run metres long; its thickness at eave and verge."""
    A, B, up = V(*A), V(*B), V(*up)
    ln = np.linalg.norm(B - A)
    e = (B - A) / ln
    n = unit(np.cross(e, up))
    n = n if n[1] > 0 else -n
    rg = np.random.default_rng(int(1000 * abs(A[2]) + 10 * ln))
    dz = rg.normal(0, 0.012, (ns + 1, nx + 1)) if lod == 0 else np.zeros((ns + 1, nx + 1))
    P = [[A + e * ln * i / nx + up * run * j / ns + n * dz[j, i] * (0 < j < ns) - UP * sag * math.sin(math.pi * i / nx) * (0.35 + 0.65 * j / ns) for i in range(nx + 1)] for j in range(ns + 1)]
    reg = R["slate"]
    for j in range(ns):
        for i in range(nx):
            q = [P[j][i], P[j][i + 1], P[j + 1][i + 1], P[j + 1][i]]
            uv = [(u0 + ln * a / nx, run * b / ns) for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
            lay(m, reg, q, uv, out=n, shift=lambda r: 1.3 * r, whole=whole, slack=0.06 if lod == 0 else 0.3)
    if whole:
        return
    th = -n * INN["thick"]
    dk = R["timber"]
    for i in range(nx):  # the eave's edge, and the boards under it
        m.quad(reg, P[0][i] + th, P[0][i + 1] + th, P[0][i + 1], P[0][i], -up)
        m.quad(dk, P[0][i] + th, P[0][i + 1] + th, P[0][i + 1] + th + up * 0.5, P[0][i] + th + up * 0.5, -n)
    for on, k, sg in ((edges[0], 0, -1), (edges[1], nx, 1)):
        if on:
            for j in range(ns):
                m.quad(reg, P[j][k] + th, P[j + 1][k] + th, P[j + 1][k], P[j][k], e * sg)
                m.quad(dk, P[j][k] + th, P[j + 1][k] + th, P[j + 1][k] + th - e * sg * 0.35, P[j][k] + th - e * sg * 0.35, -n)


def ridging(m, R, a, b, nx, sag, lod):
    a, b = V(*a), V(*b)
    ln = np.linalg.norm(b - a)
    e = (b - a) / ln
    s_ = np.cross(e, UP)
    prof = [(-0.17, -0.10), (-0.09, 0.03), (0.0, 0.075), (0.09, 0.03), (0.17, -0.10)] if lod == 0 else [(-0.17, -0.10), (0.0, 0.075), (0.17, -0.10)]
    reg = R["ridge"]
    at = lambda i: a + e * ln * i / nx - UP * sag * math.sin(math.pi * i / nx)  # noqa: E731
    nn = [unit(s_ * x * 5 + UP * 0.8) for x, _ in prof]
    for i in range(nx):
        for k in range(len(prof) - 1):
            q = [at(i) + s_ * prof[k][0] + UP * prof[k][1], at(i + 1) + s_ * prof[k][0] + UP * prof[k][1], at(i + 1) + s_ * prof[k + 1][0] + UP * prof[k + 1][1], at(i) + s_ * prof[k + 1][0] + UP * prof[k + 1][1]]
            v0, v1 = reg.hm * k / (len(prof) - 1), reg.hm * (k + 1) / (len(prof) - 1)
            nr = [nn[k], nn[k], nn[k + 1], nn[k + 1]]
            if np.dot(np.cross(q[1] - q[0], q[3] - q[0]), nn[k] + nn[k + 1]) < 0:
                q, nr = q[::-1], nr[::-1]
                uv = [(ln * i / nx, v1), (ln * (i + 1) / nx, v1), (ln * (i + 1) / nx, v0), (ln * i / nx, v0)]
            else:
                uv = [(ln * i / nx, v0), (ln * (i + 1) / nx, v0), (ln * (i + 1) / nx, v1), (ln * i / nx, v1)]
            lay(m, reg, q, uv, nrm=nr)


def stack_(m, R, x, z, y0, y1, sx, sz, lod, rng):
    """A chimney: limewashed stone, a drip course where the slates meet it, a slab coping, two pots."""
    ws, q = R["wash"], R["quoin"]
    for n_, ud, w, d in ((V(0, 0, 1), V(1, 0, 0), sx, sz), (V(0, 0, -1), V(-1, 0, 0), sx, sz), (V(1, 0, 0), V(0, 0, -1), sz, sx), (V(-1, 0, 0), V(0, 0, 1), sz, sx)):
        c = V(x, 0, z) + n_ * d / 2
        o = rng.uniform(0, 3)
        lay(m, ws, [c - ud * w / 2 + UP * y0, c + ud * w / 2 + UP * y0, c + ud * w / 2 + UP * y1, c - ud * w / 2 + UP * y1], [(o, 0.2), (o + w, 0.2), (o + w, 0.2 + y1 - y0), (o, 0.2 + y1 - y0)], out=n_, slack=0.3)
    dressed_block(m, q, (x, y1 + 0.05, z), (sx / 2 + 0.07, 0.05, sz / 2 + 0.07), rng)
    if lod == 0:
        dressed_block(m, q, (x, y1 - 0.30, z), (sx / 2 + 0.04, 0.035, sz / 2 + 0.04), rng)
    for dx in (-0.22, 0.22):
        n = 9 if lod == 0 else 4
        prof = [(0.13, y1 + 0.08), (0.105, y1 + 0.38), (0.135, y1 + 0.40), (0.13, y1 + 0.46), (0.09, y1 + 0.46)] if lod == 0 else [(0.13, y1 + 0.08), (0.12, y1 + 0.46)]
        tp.turn(m, R["pot"], prof, n, at=(x + dx, z), vcrease=(1, 2, 3) if lod == 0 else (), phase=0.4)
        tp.cap(m, R["dark"], tp.ring(prof[-1][0], y1 + (0.44 if lod == 0 else 0.46), n, 0.4, at=(x + dx, z)), UP, fit=True)


def inn_build(R, lod=0):
    if lod == 2:
        return inn_far(R)
    m = Mesh(7300)
    rng = np.random.default_rng(7301)
    hx, hz, ye, pt, ov, vg = (INN[k] for k in ("hx", "hz", "eave", "pitch", "over", "verge"))
    sx_, front, back = V(1, 0, 0), V(0, 0, 1), V(0, 0, -1)
    # walls
    op = [(x - w / 2 + hx, y, x + w / 2 + hx, y + h) for _, x, y, w, h in INN_FRONT]
    elevation(m, R, (-hx, 0, hz), (1, 0, 0), front, 2 * hx, ye, op + [(hx - 0.55, 0.12, hx + 0.55, 2.22)], 0.0, lod)
    op = [(hx - x - w / 2, y, hx - x + w / 2, y + h) for _, x, y, w, h in INN_BACK]
    elevation(m, R, (hx, 0, -hz), (-1, 0, 0), back, 2 * hx, ye, op, 2.2, lod)
    yr = ye + hz * math.tan(pt)
    gw = [("sashU", 0.9, 3.35, 1.0, 1.0)]
    for sg in (-1, 1):
        o, ud = (V(sg * hx, 0, sg * hz), V(0, 0, -sg))
        elevation(m, R, o, ud, V(sg, 0, 0), 2 * hz, ye, [(hz + 0.4, 3.35, hz + 1.4, 4.35)] if lod == 0 or sg > 0 else [], 1.1 + sg, lod)
        tri = [(0, ye), (2 * hz, ye), (hz, yr)]
        lay(m, R["wash"], [o + ud * u + UP * v for u, v in tri], [(1.1 + sg + u, v - 0.9) for u, v in tri], out=V(sg, 0, 0), shift=lambda r: 1.9 * r, slack=0.06 if lod == 0 else 0.3)
        if lod == 0 or sg > 0:
            sash(m, R, "sashU", o + ud * (hz + 0.9) + UP * 3.35, ud, V(sg, 0, 0), 1.0, 1.0, lod, rng)
    del gw
    for key, x, y, w, h in INN_FRONT:
        sash(m, R, key, (x, y, hz), sx_, front, w, h, lod, rng)
    for key, x, y, w, h in INN_BACK:
        sash(m, R, key, (x, y, -hz), -sx_, back, w, h, lod, rng)
    # the roof: old timbers, sagging between the chimneys
    c_, s_ = math.cos(pt), math.sin(pt)
    run = (hz + ov) / c_
    sag = 0.13
    nx, ns = (10, 4) if lod == 0 else (4, 1)
    lift = INN["thick"] * 0.5
    for sg in (1, -1):
        A, B = V(-hx - vg, ye - ov * math.tan(pt) + lift / c_, sg * (hz + ov)), V(hx + vg, ye - ov * math.tan(pt) + lift / c_, sg * (hz + ov))
        slates(m, R, A, B, (0, s_, -sg * c_), run, lod, nx, ns, sag, u0=0.0 if sg > 0 else 1.7)
    top = yr + lift / c_
    ridging(m, R, (-hx - vg, top, 0), (hx + vg, top, 0), nx, sag, lod)
    for x in (-hx + 0.55, hx - 0.55):
        stack_(m, R, x, 0.0, yr - 0.65, 8.62, 1.05, 0.72, lod, rng)
    if lod == 0:  # cast-iron gutters and downpipes
        dk = R["dark"]
        for sg in (1, -1):
            y, z = ye - ov * math.tan(pt) - 0.06, sg * (hz + ov + 0.035)
            pr = [(-0.055, 0.03), (-0.04, -0.035), (0.0, -0.055), (0.04, -0.035), (0.055, 0.03)]
            for i in range(nx):
                xa, xb = [-hx - vg + (2 * hx + 2 * vg) * k / nx for k in (i, i + 1)]
                ya, yb = [y - sag * 0.35 * math.sin(math.pi * k / nx) for k in (i, i + 1)]
                for (a, b), (c, d) in zip(pr, pr[1:]):
                    m.quad(dk, V(xa, ya + b, z + a), V(xb, yb + b, z + a), V(xb, yb + d, z + c), V(xa, ya + d, z + c), V(0, b + d - 0.01, a + c), fit=True)
                    if b > 0 or d > 0:
                        m.quad(dk, V(xa, ya + b, z + a), V(xb, yb + b, z + a), V(xb, yb + d, z + c), V(xa, ya + d, z + c), -V(0, b + d - 0.01, a + c), fit=True)
            for x in (-hx + 0.25, hx - 0.25):
                tube(m, dk, [V(x, y - 0.05, z), V(x, y - 0.22, z - sg * 0.02), V(x, y - 0.55, sg * (hz + 0.07)), V(x, 0.12, sg * (hz + 0.07)), V(x, 0.03, sg * (hz + 0.17))], 0.038, 6, fit=True)
    # the porch: bare stone, slated, gable to the road
    px, pz, pe, pp = 1.35, hz + 1.65, 2.25, T_(42)
    rub, q = R["rubble"], R["quoin"]
    sl = 0.06 if lod == 0 else 0.3

    def stone_(pts, uv, out):
        lay(m, rub, pts, uv, out=out, slack=sl, shift=lambda r: 1.3 * r)
    for sg in (-1, 1):
        stone_([V(sg * px, y, z) for y, z in ((-FOOT, hz), (-FOOT, pz), (pe, pz), (pe, hz))], [(z, y + FOOT) for y, z in ((-FOOT, hz), (-FOOT, pz), (pe, pz), (pe, hz))], V(sg, 0, 0))
        m.quad(R["washfoot"], V(sg * (px - 0.38), 0.05, hz), V(sg * (px - 0.38), 0.05, pz - 0.3), V(sg * (px - 0.38), 1.6, pz - 0.3), V(sg * (px - 0.38), 1.6, hz), V(-sg, 0, 0), v0=0.0)
        m.quad(R["wash"], V(sg * (px - 0.38), 1.6, hz), V(sg * (px - 0.38), 1.6, pz - 0.3), V(sg * (px - 0.38), 2.4, pz - 0.3), V(sg * (px - 0.38), 2.4, hz), V(-sg, 0, 0))
    ow, oh = 0.62, 2.08
    pr_ = pe + px * math.tan(pp)
    f = lambda pts: stone_([V(x, y, pz) for x, y in pts], [(x + 1.5, y + FOOT) for x, y in pts], front)  # noqa: E731
    f([(-px, -FOOT), (-ow, -FOOT), (-ow, oh), (-px, oh)])
    f([(ow, -FOOT), (px, -FOOT), (px, oh), (ow, oh)])
    f([(-ow, -FOOT), (ow, -FOOT), (ow, 0.05), (-ow, 0.05)])
    f([(-px, oh), (px, oh), (px, pe), (-px, pe)])
    f([(-px, pe), (px, pe), (0, pr_)])
    dressed_block(m, q, (0, oh + 0.10, pz - 0.12), (ow + 0.22, 0.13, 0.16), rng, skip=((2, -1),))
    for sg in (-1, 1):
        m.quad(q, V(sg * ow, 0.05, pz - 0.4), V(sg * ow, 0.05, pz), V(sg * ow, oh, pz), V(sg * ow, oh, pz - 0.4), V(-sg, 0, 0), fit=False)
        m.quad(R["wash"], V(sg * ow, 0.05, pz - 0.4), V(sg * (px - 0.38), 0.05, pz - 0.4), V(sg * (px - 0.38), 2.4, pz - 0.4), V(sg * ow, 2.4, pz - 0.4), back)
        if lod == 0:  # stone seats inside
            m.box(q, (sg * (px - 0.38) if sg < 0 else px - 0.72, 0.05, hz + 0.05), (sg * (px - 0.72) if sg < 0 else px - 0.38, 0.5, pz - 0.45), grain=None, skip="-y")
    m.quad(R["quoin"], V(-px + 0.38, 0.05, hz - 0.2), V(px - 0.38, 0.05, hz - 0.2), V(px - 0.38, 0.05, pz + 0.0), V(-px + 0.38, 0.05, pz + 0.0), UP, fit=True)
    m.quad(R["timber"], V(-px + 0.38, 2.4, hz), V(px - 0.38, 2.4, hz), V(px - 0.38, 2.4, pz - 0.38), V(-px + 0.38, 2.4, pz - 0.38), -UP, fit=True)
    m.quad(R["inndoor"], V(-0.55, 0.12, hz - 0.15), V(0.55, 0.12, hz - 0.15), V(0.55, 2.22, hz - 0.15), V(-0.55, 2.22, hz - 0.15), front, fit=True)
    dressed_block(m, q, (0, 0.03, hz + 0.02), (0.6, 0.09, 0.17), rng)
    for sg in (-1, 1):
        m.quad(R["wash"], V(sg * 0.55, 0.12, hz - 0.15), V(sg * 0.55, 0.12, hz), V(sg * 0.55, 2.22, hz), V(sg * 0.55, 2.22, hz - 0.15), V(-sg, 0, 0))
    m.quad(R["wash"], V(-0.55, 2.22, hz - 0.15), V(0.55, 2.22, hz - 0.15), V(0.55, 2.22, hz), V(-0.55, 2.22, hz), -UP)
    po, cp, sp_ = 0.2, math.cos(pp), math.sin(pp)
    for sg in (1, -1):
        slates(m, R, (sg * (px + po), pe - po * math.tan(pp) + 0.05, hz), (sg * (px + po), pe - po * math.tan(pp) + 0.05, pz + 0.12), (-sg * cp, sp_, 0), (px + po) / cp, lod, 2 if lod == 0 else 1, 2 if lod == 0 else 1, 0.0, u0=0.8, edges=(False, True))
    ridging(m, R, (0, pr_ + 0.05, hz), (0, pr_ + 0.05, pz + 0.12), 1, 0.0, lod)
    dressed_block(m, q, (0.0, -0.05, pz + 0.24), (0.75, 0.16, 0.26), rng, skip=((1, -1),))
    # the sign on its post, turned a little to both ways of the road
    a0 = V(6.5, 0, 7.35)
    d = unit(V(1, 0, 1))
    k = np.cross(d, UP)
    tm = R["timber"]
    M = np.stack([d, UP, np.cross(d, UP)], 1)
    bv = 0.012 if lod == 0 else 0.0
    bar(m, tm, a0 - UP * FOOT, a0 + UP * 4.35, 0.17, 0.17, up=d, bev=bv, caps=(False, True))
    bar(m, tm, a0 - d * 0.18 + UP * 4.06, a0 + d * 1.42 + UP * 4.06, 0.10, 0.13, bev=bv)
    bar(m, tm, a0 + d * 0.07 + UP * 3.42, a0 + d * 0.62 + UP * 4.0, 0.07, 0.09, bev=bv)
    ram = R["ram"]
    sb = a0 + d * 0.86 + UP * 2.70
    w2, th = 0.475, 0.028
    M2 = M @ rot_z(0.0) @ rot_x(0.05)
    for sg in (1, -1):
        cs = [(-w2, 0), (w2, 0), (w2, 1.15), (-w2, 1.15)]
        piv = sb + UP * 1.2
        pts = [piv + M2 @ V(u, v - 1.2, sg * th) for u, v in cs]
        uv = [ram.uv(ram.wm if (u > 0) == (sg > 0) else 0, v) for u, v in cs]
        m.poly(pts, uv, M2 @ V(0, 0, sg))
        if sg > 0:
            pf = pts
        else:
            for i in range(4):
                j = (i + 1) % 4
                m.quad(tm, pf[i], pf[j], pts[j], pts[i], (pf[i] + pf[j]) / 2 - (sb + UP * 0.575))
    if lod == 0:
        dk = R["dark"]
        for u in (-0.33, 0.33):
            tube(m, dk, [sb + M2 @ V(u, 1.14, 0), sb + d * u + UP * 1.31], 0.010, 4, fit=True)
        # by the door: casks, a mounting block, a bench of a plank on stones
        for x, z, r, ph in ((2.05, hz + 0.45, 0.29, 0.3), (2.75, hz + 0.42, 0.28, 1.4)):
            tp.turn(m, R["barrel"], [(r * 0.86, -0.1), (r * 0.88, 0.02), (r * 0.97, 0.22), (r, 0.42), (r * 0.97, 0.62), (r * 0.88, 0.84)], 12, at=(x, z), phase=ph, rep=2, fit=True)
            tp.cap(m, tm, tp.ring(r * 0.86, 0.81, 12, ph, at=(x, z)), UP, fit=True)
            tp.turn(m, R["barrel"], [(r * 0.88, 0.84), (r * 0.84, 0.84), (r * 0.84, 0.80)], 12, at=(x, z), phase=ph, rep=2, vcrease=(1,), cen=[(x, 0.7, z)] * 3)
        for i, (w, h) in enumerate(((0.95, 0.24), (0.66, 0.47), (0.36, 0.70))):
            dressed_block(m, q, (4.95 - (0.95 - w) / 2 * 1.0 + 0.0, h - 0.12 - (0.2 if i == 0 else 0), 4.6), (w / 2, 0.12 + (0.2 if i == 0 else 0), 0.30 - 0.01 * i), rng, skip=((1, -1),))
        for x in (-5.4, -3.6):
            dressed_block(m, q, (x, 0.12, hz + 0.42), (0.13, 0.26, 0.17), rng, skip=((1, -1),))
        bar(m, tm, V(-5.75, 0.415, hz + 0.42), V(-3.25, 0.415, hz + 0.42), 0.36, 0.065, bev=0.01)
        gr = R["grass"]
        for k_ in range(26):
            t = rng.uniform(0, 1)
            x, z = [(rng.uniform(-hx, hx), hz + 0.1), (rng.uniform(-hx, hx), -hz - 0.1), (rng.choice((-1, 1)) * (hx + 0.1), rng.uniform(-hz, hz)), (6.5 + rng.normal(0, 0.15), 7.35 + rng.normal(0, 0.15))][min(int(t * 4), 3)]
            if abs(x) < 1.7 and z > 0:
                continue
            med.cards(m, gr, (x, -0.06, z), rng.uniform(0.5, 0.8), rng.uniform(0.22, 0.38), 0, 1.0, 2, rng.uniform(0, 3))
    ripple(m, 0.022, 2.6, 7302)
    return m


def inn_far(R):
    m = Mesh(7320)
    hx, hz, ye, pt, ov, vg = (INN[k] for k in ("hx", "hz", "eave", "pitch", "over", "verge"))
    yr = ye + hz * math.tan(pt)
    ws, sl_ = R["wash"], R["slate"]

    def face_(reg, pts, w, h, out, n=1):
        if n > 1:  # in columns, so its slates and stones are not blown up
            a, b, c, d = pts
            for i in range(n):
                f, g = i / n, (i + 1) / n
                face_(reg, [a + (b - a) * f, a + (b - a) * g, d + (c - d) * g, d + (c - d) * f], w / n, h, out)
            return
        lay(m, reg, pts, [(0, 0), (w, 0), (w, h), (0, h)][:len(pts)] if len(pts) == 4 else [(0, 0), (w, 0), (w / 2, h)], out=out, whole=True)

    def box_(reg, lo, hi, top=None, skip=()):
        (x0, y0, z0), (x1, y1, z1) = lo, hi
        for pts, w, out in (([V(x0, y0, z1), V(x1, y0, z1), V(x1, y1, z1), V(x0, y1, z1)], x1 - x0, V(0, 0, 1)), ([V(x1, y0, z0), V(x0, y0, z0), V(x0, y1, z0), V(x1, y1, z0)], x1 - x0, V(0, 0, -1)),
                            ([V(x1, y0, z1), V(x1, y0, z0), V(x1, y1, z0), V(x1, y1, z1)], z1 - z0, V(1, 0, 0)), ([V(x0, y0, z0), V(x0, y0, z1), V(x0, y1, z1), V(x0, y1, z0)], z1 - z0, V(-1, 0, 0))):
            if tuple(out.astype(int)) not in skip:
                face_(reg, pts, w, y1 - y0, out)
        if top is not None:
            face_(top, [V(x0, y1, z1), V(x1, y1, z1), V(x1, y1, z0), V(x0, y1, z0)], x1 - x0, z1 - z0, UP)
    box_(ws, (-hx, -FOOT, -hz), (hx, ye, hz))
    for sg in (-1, 1):
        face_(ws, [V(sg * hx, ye, sg * hz), V(sg * hx, ye, -sg * hz), V(sg * hx, yr, 0)], 2 * hz, yr - ye, V(sg, 0, 0))
        e, y = sg * (hz + ov), ye - ov * math.tan(pt) + 0.05
        face_(sl_, [V(-hx - vg, y, e), V(hx + vg, y, e), V(hx + vg, yr + 0.1, 0), V(-hx - vg, yr + 0.1, 0)], 2 * hx, 4.4, V(0, 1, sg), 3)
        x = sg * (hx - 0.55)
        box_(ws, (x - 0.52, yr - 0.6, -0.36), (x + 0.52, 9.05, 0.36), top=R["quoin"])
    box_(R["rubble"], (-1.35, -FOOT, hz), (1.35, 2.25, hz + 1.65), skip=((0, 0, -1),))
    face_(R["rubble"], [V(-1.35, 2.25, hz + 1.65), V(1.35, 2.25, hz + 1.65), V(0, 3.45, hz + 1.65)], 2.7, 1.2, V(0, 0, 1))
    face_(R["dark"], [V(-0.62, 0, hz + 1.68), V(0.62, 0, hz + 1.68), V(0.62, 2.1, hz + 1.68), V(-0.62, 2.1, hz + 1.68)], 0.3, 0.3, V(0, 0, 1))
    for sg in (-1, 1):
        face_(sl_, [V(sg * 1.55, 2.1, hz + 1.75), V(sg * 1.55, 2.1, hz), V(0, 3.52, hz), V(0, 3.52, hz + 1.75)], 1.7, 2.1, V(sg, 1, 0))
    for key, x, y, w, h in INN_FRONT:
        m.quad(R[key], V(x - w / 2, y, hz + 0.03), V(x + w / 2, y, hz + 0.03), V(x + w / 2, y + h, hz + 0.03), V(x - w / 2, y + h, hz + 0.03), V(0, 0, 1), fit=True)
    d = unit(V(1, 0, 1))
    k = np.cross(d, UP)
    p = V(6.5, 0, 7.35)
    for a, b in ((d, k), (k, d)):  # the sign's post, two crossed strips; and its board
        for sg in (1, -1):
            face_(R["timber"], [p - a * 0.1 - UP * FOOT, p + a * 0.1 - UP * FOOT, p + a * 0.1 + UP * 4.35, p - a * 0.1 + UP * 4.35], 0.2, 0.3, b * sg)
    for sg in (1, -1):
        c = p + d * 0.86 + UP * 2.7 + k * sg * 0.02
        m.quad(R["ram"], c - d * sg * -0.475, c + d * sg * -0.475, c + d * sg * -0.475 + UP * 1.4, c - d * sg * -0.475 + UP * 1.4, k * sg, fit=True)
    return m


# ----------------------------------------------------------------------------------------------
# stone_circle
# ----------------------------------------------------------------------------------------------
# Each stone: height, half its breadth (across the ring's radius is its thickness), half its thickness, shape: 0 a
# slab, 1 a pillar, 2 a squat block; the two with a negative height have fallen.
STONES = [(1.55, 0.52, 0.24, 0), (2.05, 0.34, 0.27, 1), (0.95, 0.62, 0.34, 2), (1.75, 0.58, 0.22, 0), (-1.9, 0.48, 0.24, 0), (1.30, 0.46, 0.30, 2), (2.20, 0.46, 0.28, 1), (1.15, 0.66, 0.26, 0), (1.80, 0.30, 0.26, 1),
          (-1.5, 0.42, 0.26, 1), (0.80, 0.55, 0.36, 2), (1.65, 0.62, 0.26, 0)]


def stone_at(k):
    rng = np.random.default_rng(7400 + k)
    a = 2 * math.pi * k / 12 + rng.uniform(-0.09, 0.09)
    r = 7.45 + rng.uniform(-0.22, 0.22)
    return r * math.cos(a), r * math.sin(a), a


def menhir_solid(k):
    if ("m", k) in _cache:
        return _cache["m", k]
    h, w, t, kind = STONES[k]
    rng = np.random.default_rng(7420 + k)
    down_ = h < 0
    h = abs(h)
    w2, t2 = (h * 0.5, t) if down_ else (w, t)
    lim = (w2 + 0.4, 0.75 if down_ else t + 0.42)
    H = 2 * t + 0.35 if down_ else h + 0.3
    G = Grid((-lim[0], -CIRCLE_FOOT - 0.15, -lim[1]), (lim[0], H, lim[1]), 0.05, 7440 + k)
    n1, n2 = G.noise(0.9, 1.3, 0.9, 3.2), G.noise(0.3, 0.4, 0.3, 2.6)
    if down_:  # it lies on its broad side, sunk: what is under the turf goes straight down
        G.Y = np.maximum(G.Y, 0.06)
        F = G.box((0, 0.12, 0), (h * 0.5, t * 0.95, w * 0.9), 0.10, rot_z(rng.uniform(-0.05, 0.05)) @ rot_x(rng.uniform(-0.10, 0.10)))
        c, hh = V(0, 0.12, 0), V(h * 0.5, t, w)
    else:
        yy = np.clip(G.Y / h, 0, 1)
        k_ = {0: 0.10, 1: 0.16, 2: 0.14}[kind]
        F = np.maximum(np.abs(G.X) - w * (1 - k_ * yy ** 1.5), np.abs(G.Z) - t * (1 - 0.25 * yy))
        F = smax(F, (G.Y - h) * 0.9 + 0 * G.X, 0.12)
        c, hh = V(0, h * 0.5, 0), V(w, h * 0.5, t)
    for i in range(9 if not down_ else 5):  # split along its joints: corners and edges gone
        d = unit(np.array([rng.normal(0, 1), rng.uniform(-0.1, 1.1) if i < 6 else 0.1, rng.normal(0, 0.8)]))
        reach = float(np.sum(np.abs(d) * hh)) * rng.uniform(0.70, 0.94)
        F = smax(F, (G.X - c[0]) * d[0] + (G.Y - c[1]) * d[1] + (G.Z - c[2]) * d[2] - reach, 0.05)
    F = F + 0.035 * n1 + 0.008 * n2
    P, T = skin_of(G, F)
    T = pieces_over(P, T, 400)
    _cache["m", k] = thin(P, T, 6000, True)
    return _cache["m", k]


def circle_build(R, lod=0):
    m = Mesh(7460)
    reg = R["menhir"]
    for k, (h, w, t, kind) in enumerate(STONES):
        rng = np.random.default_rng(7480 + k)
        x, z, a = stone_at(k)
        lean = (0, 0) if h < 0 else (rng.normal(0, 0.07), rng.normal(0, 0.09))
        M = rot_y(-a + math.pi / 2 + rng.uniform(-0.2, 0.2) + (0.8 if h < 0 else 0))
        o = rng.uniform(0, 2.6)
        if lod == 2:
            hh, ww, tt = (abs(h), w, t) if h > 0 else (2 * t * 0.75, abs(h) * 0.5, w * 0.85)
            lo = [V(sx * ww * 0.95, -CIRCLE_FOOT, sz * tt * 0.9) for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
            hi = [V(sx * ww * 0.72, hh * (1.0 if sx * (1 if k % 2 else -1) > 0 else 0.86), 0) for sx in (-1, 1)]
            put_ = lambda q: M @ (q + V(lean[0], 0, lean[1]) * max(q[1], 0)) + V(x, 0, z)  # noqa: E731
            for pts in ((lo[0], lo[1], hi[1], hi[0]), (lo[2], lo[3], hi[0], hi[1]), (lo[1], lo[2], hi[1]), (lo[3], lo[0], hi[0])):
                mid = sum(pts) / len(pts)
                u = (lambda q: q[0]) if len(pts) == 4 else (lambda q: q[2])
                lay(m, reg, [put_(q) for q in pts], [(o + u(q), q[1] + CIRCLE_FOOT) for q in pts], out=M @ V(mid[0] if len(pts) == 3 else 0, 0.2, mid[2]), whole=True)
            continue
        P, T = thin(*menhir_solid(k), (305, 66)[lod])
        P[P[:, 1] < -CIRCLE_FOOT - 0.01, 1] = -CIRCLE_FOOT
        N = corner_normals(P, T, (52, 60)[lod])

        def pick(c, n):
            if n[1] > 0.72:
                return reg, (lambda q: (o + q[0], 2.35 + 0.8 * q[2])), None
            u = sides(c, n)
            return reg, (lambda q: (o + u(q) + (1.2 if abs(n[2]) < abs(n[0]) else 0), q[1] + CIRCLE_FOOT)), None
        t_ = Mesh(0)
        dress(t_, P, T, N, pick, slack=(0.1, 0.4)[lod])
        t_.verts = [(px + lean[0] * max(py, 0), py, pz + lean[1] * max(py, 0)) for px, py, pz in t_.verts]
        into(m, t_, M, (x, 0, z))
        for _ in range(4 if lod == 0 else 0):
            b = rng.uniform(0, 6.3)
            q = M @ V((w if h > 0 else abs(h) * 0.5) * 1.02 * math.cos(b), 0, (t if h > 0 else w * 0.9) * 1.1 * math.sin(b))
            med.cards(m, R["grass"], (x + q[0], -0.05, z + q[2]), rng.uniform(0.45, 0.8), rng.uniform(0.18, 0.36), 0, 1.0, 2, rng.uniform(0, 3))
    return m


# ----------------------------------------------------------------------------------------------
# lost_temple
# ----------------------------------------------------------------------------------------------
BAT = 0.055  # how much the tiers' faces lean in, metres a metre
TIERS = [(7.5, 0.0, 2.05), (6.55, 2.05, 4.0), (5.6, 4.0, 5.85), (4.7, 5.85, 7.6), (3.85, 7.6, 9.2)]  # half its breadth at the foot, foot, top
FANS = ((5.7, -5.7, 3.3, 1.12), (-6.5, 5.5, 1.7, 1.0), (6.4, 6.3, 1.4, 0.92))  # rubble at the corners: where, how high, how steep
STAIR = dict(w=1.35, z0=8.95, z1=4.10, top=9.2, n=27, wall=0.48)
SHRINE = dict(w=2.0, z0=-1.95, z1=1.35, h=2.55, y=9.2)  # the room on top


def temple_solid():
    if "temple" in _cache:
        return _cache["temple"]
    G = Grid((-8.7, -FOOT - 0.3, -8.8), (8.7, 9.9, 8.9), 0.15, 7500)
    X, Y, Z = G.X, G.Y, G.Z
    XX, ZZ = np.broadcast_arrays(X[:, 0, :], Z[:, 0, :])
    n1, n2, n3 = G.noise(3.2, 2.2, 3.2, 3.0), G.noise(1.0, 0.7, 1.0, 2.6), G.noise(0.5, 0.35, 0.5, 2.2)
    f2 = lambda f, b: (lambda q: q / q.std())(np.mean(G.noise(f, 6.0, f, b)[:, 10:13, :], 1))  # noqa: E731
    r1, r2 = f2(4.0, 3.2), f2(1.1, 2.8)
    F = np.full(np.broadcast_shapes(X.shape, Y.shape, Z.shape), 9.0, np.float32)
    ax, az = np.abs(X), np.abs(Z)
    corner = np.minimum(np.abs(XX), np.abs(ZZ))
    for i, (hw, y0, y1) in enumerate(TIERS):
        up = np.clip(Y - y0, 0, 9)
        lip = 0.17 * smoothstep(y1 - 0.62, y1 - 0.50, Y)  # the overhanging apron at each tier's head
        w = hw - BAT * up + lip
        side = smax(ax - w, az - w, 0.35)
        side = np.maximum(side, (ax + az - 2 * w + 0.42) * 0.707)  # the corners set in
        gone = 0.75 * smoothstep(0.62, 1.0, corner / hw) * smoothstep(-0.5, 0.9, r1 + 0.3 * i - 0.4) + 0.24 * smoothstep(0.3, 1.6, r2) + 0.04 * r2
        gone = np.where((np.abs(XX) < 1.9) & (ZZ > 0), 0, gone)
        slump = 0.20 * gone[:, None, :] * smoothstep(1.4, 0.0, y1 - Y)
        F = np.minimum(F, np.maximum(side + slump, (Y - y1 + gone[:, None, :]) * 0.9))
    F = F + (0.07 * n1 + 0.035 * n2 + 0.012 * n3) * np.where((np.abs(X) < 1.9) & (Z > 0) | (Y > 9.0), 0.3, 1.0)
    # what has come down: fans of rubble at two corners, soil and rubbish banked along the foot
    for cx, cz, h, r in FANS:
        d = np.sqrt((X - cx) ** 2 + (Z - cz) ** 2)
        F = smin(F, (Y - (h - r * np.maximum(d - 0.4, 0)) + 0.12 * n2 + 0.05 * n3) * 0.72, 0.4)
    foot_ = np.maximum(ax, az) - 7.5
    F = smin(F, (Y - (0.30 - 0.6 * np.maximum(foot_, 0)) + 0.16 * n1 + 0.05 * n2 + 3 * smoothstep(2.6, 1.9, np.abs(X)) * smoothstep(7, 7.5, Z)) * 0.8, 0.3)
    F = np.minimum(F, np.maximum(ax - 1.6, np.maximum((Z - 4.10 + 0.5273 * (Y - 9.2)) * 0.885 + 0.42, 3.0 - Z)))  # the stair's own bulk, under its steps
    rng = np.random.default_rng(7510)
    for k in range(46):  # blocks lying about on it
        if k % 4 == 0:
            i = rng.integers(0, 4)
            hw, y = TIERS[i][0] - 0.10 * 2 - 0.35, TIERS[i][2] + 0.05
            t = rng.uniform(-hw, hw)
            x, z = [(t, hw), (hw, t), (-hw, t)][rng.integers(3)]
            if abs(x) < 2.3 and z > 0:
                continue
        else:
            cx, cz, h, r_ = FANS[k % 3]
            x, z = cx + rng.normal(0, 1.0), cz + rng.normal(0, 1.0)
            x, z = np.clip(x, -8.2, 8.2), np.clip(z, -8.2, 8.3)
            y = max(0.05, h - r_ * max(math.hypot(x - cx, z - cz) - 0.4, 0))
        s_ = rng.uniform(0.16, 0.34)
        F = np.minimum(F, G.box((x, y, z), (s_ * rng.uniform(1.0, 1.5), s_ * 0.7, s_), 0.05, rot_y(rng.uniform(0, 6)) @ rot_x(rng.normal(0, 0.4)) @ rot_z(rng.normal(0, 0.4))))
    P, T = skin_of(G, F)
    body = thin(P, pieces_over(P, T, 1500), 45000, True)
    solid = np.broadcast_to(F < 0, F.shape)
    high = np.where(solid.any(1), G.lo[1] + G.h * (F.shape[1] - 1 - np.argmax(solid[:, ::-1, :], axis=1)), -9.0)  # how high it stands at each place
    ground = (G, high)
    # the room and its roof comb
    b, y0 = SHRINE, SHRINE["y"]
    G = Grid((-2.75, y0 - 0.35, b["z0"] - 0.6), (2.75, 14.4, b["z1"] + 0.6), 0.085, 7520)
    X, Y, Z = G.X, G.Y, G.Z
    n1, n2, n3 = G.noise(1.6, beta=3.0), G.noise(0.5, 0.4, 0.5, 2.6), G.noise(0.25, beta=2.2)
    zc, hz = (b["z0"] + b["z1"]) / 2, (b["z1"] - b["z0"]) / 2
    Y0 = Y - y0
    w = np.where(Y0 < 0.22, 0.12, 0.0) - 0.30 * np.clip(Y0 - 1.75, 0, 2)  # a plinth; the upper wall leaning in
    ledge = 0.15 * ((np.abs(Y0 - 1.72) < 0.13) | (np.abs(Y0 - 2.55) < 0.12))
    F = np.maximum(np.maximum(np.abs(X) - b["w"] - w - ledge, np.abs(Z - zc) - hz - w - ledge), Y0 - 2.67 + 0.12 * n1.clip(0, 2) * 1.0)
    F = np.maximum(F, -np.maximum(np.maximum(np.abs(X + 0.02) - 0.52, Y0 - 1.55), b["z1"] - 1.5 - Z))  # the doorway
    c = np.maximum(np.maximum(np.abs(X) - 1.45 + 0.16 * (Y0 - 2.6), np.abs(Z - zc) - 0.36 + 0.07 * (Y0 - 2.6)), np.abs(Y0 - 3.7) - 1.12)
    top_ = Y0 - 4.72 + 0.45 * smoothstep(0.2, 1.4, np.abs(X + 0.35)) + 0.12 * n1
    c = np.maximum(c, top_)
    for yy, xs in ((3.15, (-0.90, -0.30, 0.30, 0.90)), (3.95, (-0.62, 0.0, 0.62))):
        for x in xs:
            c = np.maximum(c, -np.maximum(np.abs(X - x) - 0.17, np.abs(Y0 - yy) - 0.25))
    F = np.minimum(F, c)
    bite = np.sqrt((X - 1.9) ** 2 + (Y0 - 2.8) ** 2 + (Z - b["z1"]) ** 2) - 0.75  # a corner of the cornice fallen
    F = np.maximum(F, -bite - 0.12 * n2) + 0.030 * n1 + 0.020 * n2 + 0.010 * n3
    P, T = skin_of(G, F)
    _cache["temple"] = body, thin(P, pieces_over(P, T, 1500), 30000, True), ground
    return _cache["temple"]


def tier_edge(y):
    """How far out the pyramid's side stands at the height y, about."""
    for hw, y0, y1 in TIERS:
        if y < y1 - 1e-6:
            return hw - BAT * (y - y0)
    return TIERS[-1][0] - 0.2


def root(m, reg, side, t0, y_top, r0, r1, rng, n=6, drift=0.5, step_=0.55, dn=1.0):
    """A strangler's root let down over the tiers from a ledge: along each ledge, over its lip, down its face, into
    the ground. side: 0 +Z, 1 +X, 2 -X, 3 -Z; t0: where along it."""
    pts, t = [], t0
    out = {0: V(0, 0, 1), 1: V(1, 0, 0), 2: V(-1, 0, 0), 3: V(0, 0, -1)}[side]
    al = V(-out[2], 0, out[0]) if side in (1, 2) else V(1, 0, 0)
    k = [i for i, q in enumerate(TIERS) if q[2] <= y_top + 0.05][-1]
    d0 = TIERS[k][0] - BAT * (TIERS[k][2] - TIERS[k][1])
    pts.append((d0 - 0.75, TIERS[k][2] + 0.0, t))
    for i in range(k, -1, -1):
        hw, y0, y1 = TIERS[i]
        e = hw - BAT * (y1 - y0) + 0.13
        t += rng.normal(0, drift) * 0.4
        pts.append((e - 0.12, y1 + 0.05, t))
        pts.append((e + 0.07, y1 - 0.18, t + rng.normal(0, 0.05)))
        t += rng.normal(0, drift)
        pts.append((hw - 0.05, (y0 + y1) / 2 - 0.1, t))
        t += rng.normal(0, drift) * 0.5
        if i:
            pts.append((hw + 0.10, y0 + 0.08, t))
        else:
            pts.append((hw + 0.22, 0.35, t))
            pts.append((hw + 0.85 + rng.uniform(0, 0.25), -0.25, t + rng.normal(0, 0.3)))
    P = [out * d + UP * y + al * t for d, y, t in pts]
    N_ = len(P)
    tg = [unit(P[min(i + 1, N_ - 1)] - P[max(i - 1, 0)]) for i in range(N_)]
    secs = []
    for i, (p, g) in enumerate(zip(P, tg)):
        r = (r0 + (r1 - r0) * i / (N_ - 1)) * (1 + 0.16 * rng.normal())
        e1 = al - g * np.dot(al, g)
        e1 = unit(e1)
        e2 = np.cross(g, e1)
        secs.append([p + r * (e1 * math.cos(6.2832 * j / n) * 1.15 + e2 * math.sin(6.2832 * j / n)) for j in range(n)])
    ln = 0.0
    for i in range(N_ - 1):
        L_ = float(np.linalg.norm(P[i + 1] - P[i]))
        for j in range(n):
            q = [secs[i][j], secs[i][(j + 1) % n], secs[i + 1][(j + 1) % n], secs[i + 1][j]]
            nn = [unit(q[0] - P[i]), unit(q[1] - P[i]), unit(q[2] - P[i + 1]), unit(q[3] - P[i + 1])]
            u = reg.wm / n
            lay(m, reg, q, [(u * j, ln), (u * (j + 1), ln), (u * (j + 1), ln + L_), (u * j, ln + L_)], nrm=nn, slack=0.45) if np.dot(np.cross(q[1] - q[0], q[3] - q[0]), nn[0]) > 0 else \
                lay(m, reg, q[::-1], [(u * j, ln + L_), (u * (j + 1), ln + L_), (u * (j + 1), ln), (u * j, ln)], nrm=nn[::-1], slack=0.45)
        ln += L_


def plume(m, reg, at, wd, ht, rng, n=3, lean=0.35):
    """Fern fronds: cards standing in a ring, each leaning out; both sides drawn."""
    at = V(*at)
    a0 = rng.uniform(0, 6)
    for i in range(n):
        a = a0 + math.pi * i / n
        d, o = V(math.cos(a), 0, math.sin(a)) * wd / 2, V(-math.sin(a), 0, math.cos(a)) * lean * ht * rng.uniform(-0.6, 1)
        q = [at - d, at + d, at + d + UP * ht + o, at - d + UP * ht + o]
        k = np.cross(q[1] - q[0], q[3] - q[0])
        for sg in (1, -1):
            m.poly(q, [reg.uv(0, 0), reg.uv(reg.wm, 0), reg.uv(reg.wm, reg.hm), reg.uv(0, reg.hm)], k * sg, [unit(unit(k) * sg * 0.5 + UP)] * 4)


def temple_build(R, lod=0):
    if lod == 2:
        return temple_far(R)
    (P, T), (P2, T2), (Gt, high) = temple_solid()
    m = Mesh(7540)
    rng = np.random.default_rng(7541)
    lime, ltop, stu, dk = R["lime"], R["limetop"], R["stucco"], R["dark"]
    if lod == 0:
        P, T = thin(P, T, 3400)
        P[P[:, 1] < -FOOT - 0.02, 1] = -FOOT
    s1, s2, s3 = slide(4.4, 7542), slide(2.5, 7543), slide(2.6, 7544)
    sl = (0.08, 0.35)[lod]

    def pick(c, n):
        if n[1] > 0.62:
            return ltop, (lambda q: (q[0], q[2])), s2
        if n[1] > 0.40:
            return R["core"], (lambda q: (q[0], q[2] - 0.8 * q[1])), None
        u = sides(c, n)
        o = 1.9 * (abs(n[2]) >= abs(n[0])) + 0.9 * (c[0] > 0)
        return lime, (lambda q: (u(q) + o, q[1] + FOOT)), s1
    if lod == 0:
        dress(m, P, T, corner_normals(P, T, 40), pick, slack=sl)
    else:
        temple_tiers(m, R, False)
        for cx, cz, h, r in FANS:
            q = V(cx, h, cz)
            ring_ = [V(cx + (h + FOOT) / r * f * math.cos(a), -FOOT, cz + (h + FOOT) / r * f * math.sin(a)) for a, f in zip(np.arange(7) * 2 * math.pi / 7, rng.uniform(0.75, 1.0, 7))]
            ring_ = [V(np.clip(p[0], -8.8, 8.8), p[1], np.clip(p[2], -8.8, 9.0)) for p in ring_]
            for a, c in zip(ring_, ring_[1:] + ring_[:1]):
                lay(m, R["core"], [a, c, q], [(p[0], p[2]) for p in (a, c, q)], out=UP, nrm=None, slack=0.5)
    P2, T2 = thin(P2, T2, (1500, 360)[lod])
    b = SHRINE

    def pick2(c, n):
        if c[2] < b["z1"] - 0.75 and abs(c[0]) < 0.62 and c[1] < b["y"] + 1.62 and c[2] > b["z1"] - 1.6:
            return dk, (lambda q: (0.1, 0.1)), None
        if n[1] > 0.62:
            return ltop, (lambda q: (q[0], q[2])), s2
        u = sides(c, n)
        return stu, (lambda q: (u(q) + 1.1 * (abs(n[2]) >= abs(n[0])), q[1] - b["y"] - 0.03)), s3
    dress(m, P2, T2, corner_normals(P2, T2, 38), pick2, slack=sl)
    # the stair, steep, its treads worn and some of them out of line, a sloping wall either side
    st = STAIR
    n = st["n"] if lod == 0 else 16
    rise, run = st["top"] / n, (st["z0"] - st["z1"]) / n
    segs = 3 if lod == 0 else 1
    xs = [-st["w"] + 2 * st["w"] * i / segs for i in range(segs + 1)]
    for i in range(segs):
        off = [(0.0, 0.0)] * (n + 1) if lod else [(rng.normal(0, 0.022) - 0.10 * (rng.random() < 0.10), rng.normal(0, 0.025)) for _ in range(n + 1)]
        for k in range(n):
            zf, zb = st["z0"] - run * k + off[k][1], st["z0"] - run * (k + 1) + off[k + 1][1]
            ya, yb = (-FOOT if k == 0 else rise * k + off[k - 1][0]), rise * (k + 1) + off[k][0]
            xa, xb = xs[i], xs[i + 1]
            v = rng.uniform(0, 2.6)
            lay(m, lime, [V(xa, ya, zf), V(xb, ya, zf), V(xb, yb, zf), V(xa, yb, zf)], [(xa + 2 + 1.3 * k, v), (xb + 2 + 1.3 * k, v), (xb + 2 + 1.3 * k, v + yb - ya), (xa + 2 + 1.3 * k, v + yb - ya)], out=V(0, 0, 1), slack=0.4)
            m.quad(ltop, V(xa, yb, zf), V(xb, yb, zf), V(xb, yb, zb), V(xa, yb, zb), UP)
    if lod == 0:
        m.quad(ltop, V(-st["w"], st["top"], st["z1"]), V(st["w"], st["top"], st["z1"]), V(st["w"], st["top"], st["z1"] - 0.9), V(-st["w"], st["top"], st["z1"] - 0.9), UP)
    for sg in (-1, 1):
        xa, xb = sg * st["w"], sg * (st["w"] + st["wall"])
        nk = 8 if lod == 0 else 3
        zs = [st["z0"] + 0.12 + (st["z1"] - 0.1 - st["z0"] - 0.12) * i / nk for i in range(nk + 1)]
        ys = [0.42 + (st["top"] + 0.12 - 0.42) * i / nk + (rng.normal(0, 0.05) - 0.22 * (rng.random() < 0.3) if 0 < i < nk and lod == 0 else 0) for i in range(nk + 1)]
        lay(m, lime, [V(min(xa, xb), -FOOT, zs[0]), V(max(xa, xb), -FOOT, zs[0]), V(max(xa, xb), ys[0], zs[0]), V(min(xa, xb), ys[0], zs[0])], [(0, 0), (0.48, 0), (0.48, ys[0] + FOOT), (0, ys[0] + FOOT)], out=V(0, 0, 1))
        for i in range(nk):
            q = [V(xa, ys[i], zs[i]), V(xb, ys[i], zs[i]), V(xb, ys[i + 1], zs[i + 1]), V(xa, ys[i + 1], zs[i + 1])]
            ln = float(np.linalg.norm(q[3] - q[0]))
            lay(m, ltop if i % 3 == 1 else lime, q, [(0.1, 1.2 * i), (0.58, 1.2 * i), (0.58, 1.2 * i + ln), (0.1, 1.2 * i + ln)], out=UP + V(0, 0, 1), slack=0.4)
            for x, o in ((xa, -sg), (xb, sg)):  # its cheeks, down into the tiers and the steps
                deep = 1.6 if o == sg else 0.75
                q = [V(x, max(ys[i] - deep, -FOOT), zs[i]), V(x, max(ys[i + 1] - deep, -FOOT), zs[i + 1]), V(x, ys[i + 1], zs[i + 1]), V(x, ys[i], zs[i])]
                lay(m, lime, q, [(-p[2] + 9, p[1] + FOOT) for p in q], out=V(o, 0, 0), slack=0.4, shift=s1)
    # a strangler fig has had it: its roots down the tiers at one corner, a few elsewhere
    bk = R["bark"]
    nr = 6 if lod == 0 else 4
    for i, (side, t, y, r0, r1) in enumerate([(0, 4.4, 5.85, 0.17, 0.10), (0, 3.5, 5.85, 0.13, 0.16), (1, -4.3, 5.85, 0.16, 0.10), (0, 5.1, 4.0, 0.12, 0.08), (1, -3.3, 5.85, 0.12, 0.14), (1, -5.2, 4.0, 0.10, 0.07), (2, 2.0, 7.6, 0.12, 0.09),
                                              (0, -4.6, 4.0, 0.12, 0.08), (0, 2.8, 4.0, 0.09, 0.06), (2, 3.0, 5.85, 0.10, 0.07)][:9 if lod == 0 else 2]):
        root(m, bk, side, t, y, r0, r1, rng, nr if i < 6 or lod else 5, drift=0.22)
    if lod == 0:  # they run together over the ledges
        for a, c, r in (((3.6, 5.93, 4.45), (5.0, 5.93, 3.2), 0.12), ((4.9, 4.08, 5.45), (5.6, 4.08, 4.4), 0.10), ((2.9, 5.93, 4.4), (4.5, 5.95, 4.3), 0.11), ((3.3, 2.1, 6.5), (5.4, 2.12, 6.35), 0.08)):
            a, c = V(*a), V(*c)
            pts = [a + (c - a) * t + V(0.1 * math.sin(9 * t), 0.03 * math.sin(7 * t), 0.12 * math.sin(6 * t + 1)) for t in np.linspace(0, 1, 5)]
            tube(m, bk, pts, r, 5)
    # what else grows on it
    fe, gr, iv = R["fern"], R["grass"], R["ivy"]
    for k in range(40 if lod == 0 else 8):
        i = int(rng.integers(0, 5))
        hw, y0, y1 = TIERS[i]
        e = hw - BAT * (y1 - y0) - rng.uniform(0.15, 0.6)
        t = rng.uniform(-e, e)
        x, z = [(t, e), (t, e), (e, t), (-e, t), (t, -e)][k % 5]
        if k % 7 == 6:
            x, z, y1 = rng.choice((-1, 1)) * rng.uniform(2.6, 7.9), 7.75, 0.16
        if abs(x) < 2.1 and z > 0:
            x = math.copysign(2.1 + rng.uniform(0.1, 0.8), x)
        sc = rng.uniform(0.6, 1.0)
        i_, j_ = int(round((x - Gt.lo[0]) / Gt.h)), int(round((z - Gt.lo[2]) / Gt.h))
        y1 = float(high[max(i_ - 1, 0):i_ + 2, max(j_ - 1, 0):j_ + 2].min())
        if y1 < -0.2:
            continue
        if k % 3 == 2:
            med.cards(m, gr, (x, y1 - 0.14, z), 0.9 * sc, 0.5 * sc, 0, 1.0, 2, rng.uniform(0, 3))
        else:
            plume(m, fe, (x, y1 - 0.12, z), 1.35 * sc, 0.95 * sc, rng, 3 if lod == 0 else 2)
    for k, (side, t, y1, w, h) in enumerate(((0, -5.6, 2.05, 1.9, 1.7), (0, -3.4, 4.0, 1.7, 1.6), (0, 2.3, 7.6, 1.6, 1.5), (0, 5.5, 2.05, 1.8, 1.9), (1, 1.5, 4.0, 2.0, 1.7), (1, -1.0, 2.05, 2.1, 1.9), (2, -3.0, 4.0, 1.8, 1.7), (2, 3.2, 2.05, 2.0, 1.9), (3, 0.5, 4.0, 2.2, 1.8), (0, -3.3, 5.85, 1.3, 1.5))):
        if lod and k > 3:
            break
        out = {0: V(0, 0, 1), 1: V(1, 0, 0), 2: V(-1, 0, 0), 3: V(0, 0, -1)}[side]
        eu = np.cross(UP, out)
        e = tier_edge(y1 - 0.3) + 0.12
        hang(m, iv, out * e + eu * (t - w / 2) + UP * (y1 - h + 0.05) + out * 0.10, eu * w, UP * h - out * 0.08, out, 2 - lod, 2 - lod, rng, off=0.06)
        if lod == 0:  # and over the lip, back along the ledge
            q = out * (e + 0.10) + eu * (t - w / 2) + UP * (y1 + 0.05)
            pts = [q, q + eu * w, q + eu * w - out * 0.8 - UP * 0.02, q - out * 0.8 - UP * 0.02]
            m.poly(pts, [iv.uv(0, 0.6), iv.uv(iv.wm, 0.6), iv.uv(iv.wm, 1.5), iv.uv(0, 1.5)], UP)
    return m


def temple_tiers(m, R, whole, tilt=0.3):
    """The tiers as they were built, plain (the mid and far twins)."""
    lime, ltop = R["lime"], R["limetop"]

    def ring_(reg, w0, d0, y0, w1, d1, y1, zc=0.0, skip=()):
        for i, (a, c) in enumerate(((0, 1), (1, 0), (0, -1), (-1, 0))):
            if i in skip:
                continue
            o, t = V(a, 0, c), V(c, 0, -a)
            h0, h1 = (w0, d0) if c else (d0, w0)
            g0, g1 = (w1, d1) if c else (d1, w1)
            q = [o * h1 - t * h0 + UP * y0, o * h1 + t * h0 + UP * y0, o * g1 + t * g0 + UP * y1, o * g1 - t * g0 + UP * y1]
            q = [p + V(0, 0, zc) for p in q]
            flat_ = reg is ltop and abs(y1 - y0) < 0.05
            lay(m, reg, q, [(0, 0), (2 * h0, 0), (2 * h0, 0.8), (0, 0.8)] if flat_ else [(0, y0 + FOOT), (2 * h0, y0 + FOOT), (2 * h0, y1 + FOOT), (0, y1 + FOOT)], out=o + UP * (9 if flat_ else tilt), whole=whole, slack=0.45,
                shift=None if whole else slide(4.0, 7545 + i))
    for i, (hw, y0, y1) in enumerate(TIERS):
        t = hw - BAT * (y1 - y0) + 0.05
        ring_(lime, hw, hw, y0 if i else -FOOT, t, t, y1)
        nx_ = TIERS[i + 1][0] if i < 4 else 1.9
        if i < 4 or not whole:
            ring_(ltop, t, t, y1, nx_, nx_, y1 + 0.01, skip=(2,) if whole else ())
    return ring_


def temple_far(R):
    m = Mesh(7550)
    lime, ltop, stu, dk = R["lime"], R["limetop"], R["stucco"], R["dark"]
    ring_ = temple_tiers(m, R, True)
    b = SHRINE
    zc, hz = (b["z0"] + b["z1"]) / 2, (b["z1"] - b["z0"]) / 2
    ring_(stu, b["w"], hz, 9.2, b["w"] - 0.2, hz - 0.2, 11.85, zc)
    ring_(stu, 1.42, 0.36, 11.8, 0.85, 0.22, 13.85, zc)
    lay(m, ltop, [V(-1.8, 11.85, zc + hz - 0.2), V(1.8, 11.85, zc + hz - 0.2), V(1.8, 11.85, zc - hz + 0.2), V(-1.8, 11.85, zc - hz + 0.2)], [(0, 0), (2.4, 0), (2.4, 1.9), (0, 1.9)], out=UP, whole=True)
    m.quad(dk, V(-0.52, 9.2, b["z1"] + 0.04), V(0.52, 9.2, b["z1"] + 0.04), V(0.52, 10.75, b["z1"] + 0.04), V(-0.52, 10.75, b["z1"] + 0.04), V(0, 0, 1), fit=True)
    st = STAIR
    w = st["w"] + st["wall"]
    q = [V(-w, -FOOT, st["z0"] + 0.1), V(w, -FOOT, st["z0"] + 0.1), V(w, 9.25, st["z1"]), V(-w, 9.25, st["z1"])]
    lay(m, lime, q, [(0, 0), (3.6, 0), (3.6, 3), (0, 3)], out=V(0, 1, 1), whole=True)
    for sg in (-1, 1):
        lay(m, lime, [V(sg * w, -FOOT, st["z0"] + 0.1), V(sg * w, 9.25, st["z1"]), V(sg * w, 0, 3.4)], [(0, 0), (3, 3), (3, 0)], out=V(sg, 0, 0), whole=True)
    return m


# ----------------------------------------------------------------------------------------------
# fox
# ----------------------------------------------------------------------------------------------
FOX_FOOT = 0.3
FB = 0.90  # the top of the plinth: what the fox sits on


def fox_solid():
    if "fox" in _cache:
        return _cache["fox"]
    G = Grid((-0.42, -0.05, -0.80), (0.42, 1.66, 0.62), 0.0125, 7600)
    X, Y, Z = G.X, G.Y, G.Z
    ball, limb = G.ball, G.limb
    # one half: everything is done with |x|, so the two sides match as a carver's would
    S_ = Grid.__new__(Grid)
    S_.__dict__.update(G.__dict__)
    S_.X = np.abs(X)
    F = ball((0, 0.33, -0.20), (0.205, 0.31, 0.27))  # the rump
    F = smin(F, limb((0, 0.42, -0.14), (0, 0.80, 0.07), 0.205, 0.160), 0.10)
    F = smin(F, ball((0, 0.72, 0.12), (0.150, 0.22, 0.135)), 0.08)  # the breast
    F = smin(F, limb((0, 0.82, 0.07), (0, 1.13, 0.10), 0.135, 0.092), 0.09)
    th = S_.ball((0.165, 0.27, -0.08), (0.085, 0.235, 0.215), rot_x(-0.25))  # the haunch, standing out from the flank
    F = smin(F, th, 0.035)
    F = smin(F, S_.limb((0.185, 0.05, -0.12), (0.185, 0.045, 0.10), 0.052, 0.043), 0.04)  # the hind foot
    F = smin(F, S_.ball((0.185, 0.038, 0.135), (0.050, 0.040, 0.065)), 0.03)
    leg = smin(S_.limb((0.088, 0.66, 0.13), (0.082, 0.34, 0.215), 0.080, 0.052), S_.limb((0.082, 0.34, 0.215), (0.080, 0.05, 0.235), 0.052, 0.045), 0.03)
    leg = smin(leg, S_.ball((0.080, 0.040, 0.272), (0.054, 0.043, 0.078)), 0.03)
    F = smin(F, leg, 0.045)
    # the head: broad between the ears, a long fine muzzle, looking straight ahead and a little down
    hd = ball((0, 1.215, 0.115), (0.118, 0.105, 0.135))
    hd = smin(hd, S_.ball((0.062, 1.175, 0.155), (0.058, 0.060, 0.085)), 0.05)
    hd = smin(hd, limb((0, 1.185, 0.20), (0, 1.145, 0.352), 0.070, 0.041), 0.055)
    hd = smin(hd, ball((0, 1.162, 0.388), (0.024, 0.019, 0.018)), 0.015)
    hd = smin(hd, S_.limb((0.030, 1.262, 0.205), (0.088, 1.285, 0.150), 0.022, 0.014), 0.025)  # the brow
    ear = np.maximum(S_.limb((0.074, 1.265, 0.085), (0.100, 1.560, 0.060), 0.076, 0.008), np.abs(Z - 0.082 + 0.10 * (Y - 1.26)) - 0.036)
    ear = np.maximum(ear, -S_.limb((0.078, 1.285, 0.128), (0.100, 1.51, 0.105), 0.050, 0.008))
    hd = smin(hd, ear, 0.02)
    F = smin(F, hd, 0.06)
    # cut lines: the eyes, long and slanting, the mouth, the toes, the haunch, the tail's locks
    F = np.maximum(F, -S_.limb((0.044, 1.222, 0.252), (0.096, 1.250, 0.196), 0.010, 0.017))
    F = np.maximum(F, -S_.limb((0.0, 1.126, 0.392), (0.070, 1.140, 0.225), 0.008, 0.008))
    for dx in (-0.018, 0.018):
        F = np.maximum(F, -S_.limb((0.080 + dx, 0.060, 0.345), (0.080 + dx * 0.8, 0.080, 0.285), 0.006, 0.005))
        F = np.maximum(F, -S_.limb((0.185 + dx, 0.055, 0.200), (0.185 + dx * 0.8, 0.072, 0.145), 0.006, 0.005))
    # the tail, up behind it like a flame
    path = fp.catmull([V(0, 0.10, -0.36), V(0, 0.10, -0.50), V(0, 0.32, -0.585), V(0, 0.62, -0.60), V(0, 0.92, -0.545), V(0, 1.16, -0.455), V(0, 1.33, -0.42)], 3)
    rad = np.interp(np.linspace(0, 1, len(path)), [0, 0.15, 0.35, 0.55, 0.75, 0.92, 1.0], [0.05, 0.065, 0.100, 0.138, 0.118, 0.05, 0.008])
    tail = np.full(F.shape, 9.0, np.float32)
    for a, b, ra, rb in zip(path, path[1:], rad, rad[1:]):
        tail = smin(tail, limb(a, b, ra, rb), 0.02)
    ang = np.arctan2(X, Z + 0.56)
    tail = tail + 0.011 * np.sin(7 * ang + 9 * Y) * smoothstep(0.15, 0.45, Y) * smoothstep(1.3, 1.0, Y)
    F = smin(F, tail, 0.03)
    F = F + 0.0035 * G.noise(0.25, beta=3.0) + 0.0012 * G.noise(0.05, beta=2.4)
    P, T = skin_of(G, F)
    _cache["fox"] = thin(P, pieces_over(P, T, 1000), 40000, True) + ((G, F),)
    return _cache["fox"]


def fox_reach(G, F, o, d, far=0.6):
    """How far from o along d the fox's skin is (the last way out of it)."""
    s = np.arange(0, far, 0.004)
    q = np.array(o) + s[:, None] * np.array(d)
    i = np.clip(np.round((q - G.lo) / G.h).astype(int), 0, G.n - 1)
    on = np.nonzero(F[i[:, 0], i[:, 1], i[:, 2]] < 0)[0]
    return float(s[on[-1]]) if len(on) else 0.0


def fox_build(R, lod=0):
    m = Mesh(7620)
    rng = np.random.default_rng(7621)
    if lod == 2:
        return fox_far(R)
    P, T, (G, F) = fox_solid()
    P, T = thin(P, T, (2750, 580)[lod])
    P = P + V(0, FB, 0)
    P[:, 1] = np.maximum(P[:, 1], FB - 0.012)
    reg = R["carved"]
    sh = slide(1.5, 7622)

    def pick(c, n):
        if abs(n[1]) > 0.8:
            return reg, (lambda q: (q[0] + 0.7, q[2] + 0.9)), sh
        u = sides(c, n)
        return reg, (lambda q: (u(q) + 0.75 + 0.35 * (abs(n[2]) < abs(n[0])), q[1] - FB + 0.05)), sh
    N = corner_normals(P, T, (62, 70)[lod])
    keep = ~((P[T][:, :, 1] < FB - 0.005).all(1))
    dress(m, P, T[keep], N[keep], pick, slack=0.2)
    # the plinth: a rough footing, a block, a coping, and the slab the fox is cut in one with
    blocks = [((0, -0.06, 0), (0.55, 0.24, 0.70)), ((0, 0.42, 0), (0.44, 0.25, 0.59)), ((0, 0.735, 0), (0.53, 0.07, 0.68)), ((0, 0.845, -0.08), (0.30, 0.055, 0.56))]
    for i, (c, half) in enumerate(blocks):
        if lod == 0:
            hx, hy, hz = half
            b = 0.018
            secs = []
            for y, k in ((c[1] - hy, b), (c[1] - hy + b, 0), (c[1] + hy - b, 0), (c[1] + hy, b)):
                ring_ = []
                for sx, sz in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
                    x_, z_ = hx - k, hz - k
                    ring_ += [V(sx * (x_ - (b if (sx > 0) == (sz > 0) else 0)), y, c[2] + sz * (z_ - (0 if (sx > 0) == (sz > 0) else b))), V(sx * (x_ - (0 if (sx > 0) == (sz > 0) else b)), y, c[2] + sz * (z_ - (b if (sx > 0) == (sz > 0) else 0)))]
                secs.append([q + V(rng.normal(0, 0.003), 0, rng.normal(0, 0.003)) for q in ring_])
            for a, d in zip(secs, secs[1:]):
                for j in range(8):
                    k = (j + 1) % 8
                    q = [a[j], a[k], d[k], d[j]]
                    o = (a[j] + a[k]) / 2 - V(c[0], a[j][1], c[2])
                    nn = np.cross(q[1] - q[0], q[3] - q[0])
                    along = q[1] - q[0]
                    u = (lambda p: p[0] * np.sign(o[2])) if abs(along[0]) > abs(along[2]) else (lambda p: -p[2] * np.sign(o[0]))
                    del nn
                    lay(m, reg, q, [(u(p) + 0.75 + 0.4 * i, p[1] - c[1] + hy + 0.31 * i) for p in q], out=o + UP * (0.5 if a is secs[2] else (-0.5 if a is secs[0] else 0)), slack=0.15)
            lay(m, reg, secs[3], [(p[0] + 0.75, p[2] * 0.9 + 0.65) for p in secs[3]], out=UP, slack=0.2)
        else:
            dressed_block(m, reg, c, half, rng, skip=((1, -1),))
    # the bib: tied at the neck with a cord, hung over the breast in folds
    bib = R["bib"]
    ax0 = lambda y: V(0, y, 0.085 - 0.10 * max(0.0, 0.98 - y))  # noqa: E731  the middle of the neck and chest at the height y
    na, nr_ = ((15, 7), (6, 3))[lod]
    grid, U, Vv = [], [], []
    for j in range(nr_ + 1):
        t = j / nr_
        row = []
        for i in range(na + 1):
            s_ = 2 * i / na - 1
            a = s_ * math.radians(118 - 40 * t)
            y = 0.985 - 0.335 * t * (1 - 0.20 * abs(s_) ** 3) + 0.035 * (1 - math.cos(a)) * (1 - t)
            o = ax0(y)
            d = V(math.sin(a), 0, math.cos(a))
            r = fox_reach(G, F, o, d)
            if j:  # cloth hangs: never in under what is above it by much
                r = max(r, float(np.linalg.norm((grid[j - 1][i] - ax0(grid[j - 1][i][1] - FB) - V(0, FB, 0))[[0, 2]])) - 0.012)
            fold = (0.007 + 0.014 * t) * math.sin(5.2 * a + 1.1 + 0.8 * t) + 0.006 * t * math.sin(11 * a)
            row.append(o + d * (r + (0.014, 0.018)[lod] + max(fold, -0.006)) + V(0, FB, 0))
        grid.append(row)
    U = [bib.wm * i / na for i in range(na + 1)]
    Vv = [bib.hm * (1 - j / nr_) for j in range(nr_ + 1)]
    cloth(m, bib, grid, U, Vv)
    if lod == 0:  # its thickness at the foot and the sides, and the cord round behind
        edge = grid[-1]
        for a, b, u in zip(edge, edge[1:], U):
            inn_ = lambda p: p - unit((p - V(0, p[1], 0.05)) * V(1, 0, 1)) * 0.012  # noqa: E731
            m.poly([a, b, inn_(b), inn_(a)], [bib.uv(u, 0.02), bib.uv(u + 0.04, 0.02), bib.uv(u + 0.04, 0.03), bib.uv(u, 0.03)], -UP)
        for col in (0, -1):
            for a, b in zip([g[col] for g in grid], [g[col] for g in grid][1:]):
                m.poly([a, b, inn_(b), inn_(a)], [bib.uv(0.02, 0.3), bib.uv(0.02, 0.25), bib.uv(0.03, 0.25), bib.uv(0.03, 0.3)], V(np.sign(a[0]), 0, -1))
        pts = []
        for i in range(17):
            a = 2 * math.pi * i / 16
            y = 0.992 + 0.035 * (1 - math.cos(a))
            o = ax0(y)
            d = V(math.sin(a), 0, math.cos(a))
            pts.append(o + d * (fox_reach(G, F, o, d, 0.24) + 0.016) + V(0, FB, 0))
        secs = []
        for i, p in enumerate(pts):
            o = unit((p - ax0(p[1] - FB) - V(0, FB, 0)) * V(1, 0, 1))
            secs.append([p + 0.014 * (o * math.cos(q) + UP * math.sin(q)) for q in (0, 1.257, 2.513, 3.770, 5.027)])
        for a, b in zip(secs, secs[1:]):
            for j in range(5):
                k = (j + 1) % 5
                ca, cb = sum(a) / 5, sum(b) / 5
                nn = [a[j] - ca, a[k] - ca, b[k] - cb, b[j] - cb]
                m.poly([a[j], a[k], b[k], b[j]], [bib.uv(0.05, 0.445), bib.uv(0.05, 0.455), bib.uv(0.15, 0.455), bib.uv(0.15, 0.445)], sum(nn), [unit(q) for q in nn])
    return m


def fox_far(R):
    """The fox in a handful of rings, on two blocks."""
    m = Mesh(7630)
    rng = np.random.default_rng(7631)
    reg, bib = R["carved"], R["bib"]
    for c, half in (((0, 0.135, 0), (0.46, 0.435, 0.61)), ((0, 0.735, -0.01), (0.53, 0.165, 0.67))):
        dressed_block(m, reg, c, half, rng, skip=((1, -1),))
    oval = lambda y, z, rx, rz: [V(rx * math.sin(a), FB + y, z + rz * math.cos(a)) for a in np.arange(5) * 2 * math.pi / 5]  # noqa: E731
    secs = [oval(-0.02, -0.04, 0.23, 0.36), oval(0.32, -0.06, 0.21, 0.30), oval(0.68, 0.05, 0.17, 0.20), oval(1.0, 0.09, 0.115, 0.12), oval(1.22, 0.12, 0.125, 0.14), oval(1.33, 0.09, 0.06, 0.06)]
    loft(m, reg, secs[:3], True, fit=True)
    loft(m, bib, secs[2:4], True, v0=0.1, fit=True)
    loft(m, reg, secs[3:], True, fit=True)
    uv = [reg.uv(0.3, 0.3), reg.uv(0.6, 0.3), reg.uv(0.45, 0.6)]
    nose, brow, l_, r_ = V(0, FB + 1.14, 0.39), V(0, FB + 1.24, 0.22), V(-0.09, FB + 1.13, 0.15), V(0.09, FB + 1.13, 0.15)
    for a, b, o in ((brow, l_, V(-1, 1, 0)), (r_, brow, V(1, 1, 0)), (l_, r_, V(0, -1, 0))):
        m.poly([a, b, nose], uv, o)
    for sg in (-1, 1):
        for o in (1, -1):
            m.poly([V(sg * 0.02, FB + 1.28, 0.08), V(sg * 0.14, FB + 1.24, 0.08), V(sg * 0.10, FB + 1.56, 0.06)], uv, V(0, 0, o))
    tl = [[V(0, FB + y, z + r), V(r, FB + y, z - r * 0.6), V(-r, FB + y, z - r * 0.6)] for y, z, r in ((0.0, -0.46, 0.06), (0.62, -0.60, 0.13), (1.33, -0.43, 0.012))]
    loft(m, reg, tl, True, fit=True)
    return m


def cloth(m, reg, Gd, U, Vv):
    """A smooth sheet through a grid of points that bends right round something: facing away from its middle."""
    Gd = np.array(Gd, float)
    nr, nc = Gd.shape[:2]
    c = Gd.mean((0, 1)) * V(1, 1, 0) + V(0, 0, 0.0)
    N = np.zeros_like(Gd)
    for i in range(nr):
        for j in range(nc):
            k = np.cross(Gd[i, min(j + 1, nc - 1)] - Gd[i, max(j - 1, 0)], Gd[min(i + 1, nr - 1), j] - Gd[max(i - 1, 0), j])
            o = (Gd[i, j] - c) * V(1, 0, 1)
            N[i, j] = unit(k if np.dot(k, o) >= 0 else -k)
    for i in range(nr - 1):
        for j in range(nc - 1):
            idx = ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
            m.poly([Gd[a, b] for a, b in idx], [reg.uv(U[b], Vv[a]) for a, b in idx], sum(N[a, b] for a, b in idx), [N[a, b] for a, b in idx])


# ----------------------------------------------------------------------------------------------
# export, check, views
# ----------------------------------------------------------------------------------------------
MODELS = {  # name -> (build(R, lod), the most triangles, how far its foot is under the ground)
    "natural_arch": (arch_build, 8000, ARCH_FOOT),
    "castle_ruin": (castle_build, 8000, FOOT),
    "inn": (inn_build, 8000, FOOT),
    "stone_circle": (circle_build, 4000, CIRCLE_FOOT),
    "lost_temple": (temple_build, 8000, FOOT),
    "fox": (fox_build, 3500, FOX_FOOT),
}
OLD = {"castle_ruin": ((-4.02, 0.0, -4.02), (13.0, 13.4, 6.24)), "inn": ((-7.75, 0.0, -3.4), (8.1, 9.22, 8.2)), "stone_circle": ((-8.1, -0.18, -7.95), (7.92, 2.71, 7.97)),
       "lost_temple": ((-7.5, -0.29, -8.07), (8.09, 14.1, 8.4)), "natural_arch": ((-3.77, -1.6, -13.04), (3.65, 10.66, 13.55)), "fox": ((-0.55, 0.0, -0.87), (0.55, 2.48, 0.7))}
FAR_MOST = 100


def twins(base):
    build, limit, foot_ = MODELS[base]
    return [("", 0, limit, foot_), ("_mid", 1, limit // 4, foot_), ("_far", 2, FAR_MOST, foot_)]


def check(names=None):
    bad = []
    mean = np.array(bp.atlas_mean_linear(ATLAS))
    full = 0
    for base in names or MODELS:
        for twin, lod, lim, foot_ in twins(base):
            name = base + twin
            j, acc = read_glb(os.path.join(MODEL_DIR, name + ".glb"))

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
            idx = acc(pr["indices"]).ravel()
            tris = len(idx) // 3
            full = tris if lod == 0 else full
            ok(tris <= (lim if lod != 1 else full // 4), "triangles %d <= %d" % (tris, lim if lod != 1 else full // 4))
            ok(j["materials"][0]["name"] == "plant:" + ATLAS, "material name")
            bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
            ok(np.abs(bcf[:3] - mean).max() < 2e-3, "baseColorFactor")
            ok(np.isfinite(pos).all() and np.isfinite(nrm).all() and np.isfinite(uv).all(), "finite numbers")
            ok(abs(pos[:, 1].min() + foot_) < 1e-3, "foot at y = %g (%g)" % (-foot_, pos[:, 1].min()))
            ok(uv.min() >= 0 and uv.max() <= 1, "uv range %g..%g" % (uv.min(), uv.max()))
            ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
            t = pos[idx.reshape(-1, 3)]
            gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ok((np.linalg.norm(gn, axis=1) > 1e-11).all(), "no degenerate triangles")
            ok(((gn * nrm[idx.reshape(-1, 3)].sum(1)).sum(1) > 0).all(), "normals agree with winding")
            key = np.sort(np.round(t, 3).view([("", t.dtype)] * 3).reshape(-1, 3), axis=1)
            _, c = np.unique(key, axis=0, return_counts=True)
            twofold = int((c > 1).sum())
            lo, hi = pos.min(0), pos.max(0)
            print("%-18s tris %4d  verts %5d  min %s  max %s  two-sided %d" % (name, tris, len(pos), [round(float(v), 2) for v in lo], [round(float(v), 2) for v in hi], twofold))
            if lod == 0:
                print("%-18s the old one:            min %s  max %s" % ("", list(OLD[base][0]), list(OLD[base][1])))
            if base == "natural_arch":  # the road's way through, as the old one left it
                w = np.random.default_rng(0).dirichlet([1, 1, 1], 60)
                q = np.einsum("sk,tkc->tsc", w, t).reshape(-1, 3)
                ys, zs = zip(*CLEAR)
                into_ = (np.interp(q[:, 1], ys, zs, right=-1) - np.abs(q[:, 2]))[(q[:, 1] > 0.05)]
                ok(into_.max() < (0.1, 0.3, 0.9)[lod], "the opening kept clear (%.2f m into it)" % into_.max())
    for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
        p = os.path.join(TEX, ATLAS + suf)
        if not (os.path.exists(p) and Image.open(p).size == (S, S)):
            bad.append("texture " + suf)
    srgb = np.where(mean <= 0.0031308, mean * 12.92, 1.055 * mean ** (1 / 2.4) - 0.055) * 255
    print("atlas mean: linear %s, sRGB #%02x%02x%02x" % (mean.round(4).tolist(), *[int(round(v)) for v in srgb]))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


GRASS, DESERT, JUNGLE, MOOR, GRAVEL = (0.09, 0.10, 0.045), (0.42, 0.22, 0.12), (0.05, 0.07, 0.03), (0.12, 0.11, 0.05), (0.20, 0.18, 0.15)


def view(path, items, target, eye, lens=35, poles=(), ground=GRASS, res=(900, 600), sun=(50, -30), samples=None):
    """Daylight. items: (name, x, y, turn[, z]) in Blender's axes (the model's +Z is Blender's -Y); eye: the camera."""
    import bpy
    from mathutils import Vector
    bp.reset_scene()
    fp.ATLAS = ATLAS
    for it in items:
        fp.load(*it)
    for px, py in poles:
        ref_post(px, py)
    sc = bb.stage(res, ground, samples=samples or (12 if os.environ.get("QUICK") else 24), sun=sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens, cam.data.clip_end = lens, 2000
    cam.location = Vector(eye)
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("rendered", path)


EYE = 1.5
VIEWS = {  # key -> (label, items, target, eye, lens, poles, ground)
    "arch": ("natural_arch astride the trail, 24 m away", [("natural_arch", 0, 0, 0.0)], (0, 0.6, 5.0), (-24, 1.0, EYE), 24, ((-3.9, 2.0),), DESERT),
    "archnear": ("natural_arch from under it", [("natural_arch", 0, 0, 0.0)], (0, -5.5, 4.8), (-7.0, 1.5, EYE), 20, ((-1.5, -4.6),), DESERT),
    "castle": ("castle_ruin, 24 m from the road", [("castle_ruin", 0, 0, T_(-15))], (3.0, -1.0, 5.0), (-1.0, -25.0, EYE), 26, ((2.6, -8.0),), MOOR),
    "castlenear": ("castle_ruin, 10 m away", [("castle_ruin", 0, 0, T_(-38))], (1.0, 0.0, 4.6), (1.0, -14.0, EYE), 20, ((-1.0, -7.5),), MOOR),
    "castleback": ("castle_ruin from behind", [("castle_ruin", 0, 0, T_(150))], (0, 0, 5.0), (3.0, -20.0, EYE), 26, (), MOOR),
    "inn": ("inn, 16 m from the road", [("inn", 0, 0, T_(-14))], (0.6, -1.0, 3.6), (1.0, -21.0, EYE), 26, ((-2.4, -5.8),), MOOR),
    "innnear": ("inn, 7 m away", [("inn", 0, 0, T_(-30))], (0.5, -3.0, 2.6), (-3.0, -11.5, EYE), 20, ((-1.6, -5.4),), MOOR),
    "innback": ("inn from behind; _mid, _far", [("inn", -14, 0, T_(145)), ("inn_mid", 4, 0, T_(-25)), ("inn_far", 24, 0, T_(-25))], (4.0, -1.0, 4.0), (0.0, -42.0, EYE), 28, (), MOOR),
    "circle": ("stone_circle from its edge", [("stone_circle", 0, 0, 0.3)], (0, 0, 0.9), (2.0, -13.5, EYE), 22, ((-1.5, -5.0),), MOOR),
    "circlenear": ("stone_circle: a stone, 3 m away", [("stone_circle", 0, 0, 0.0)], (0.5, -7.4, 0.9), (0.8, -11.5, EYE), 26, (), MOOR),
    "temple": ("lost_temple, 22 m from the trail", [("lost_temple", 0, 0, T_(-28))], (0.0, 0.0, 6.3), (0.0, -26.0, EYE), 26, ((-3.0, -9.5),), JUNGLE),
    "templenear": ("lost_temple, 6 m away", [("lost_temple", 0, 0, T_(-30))], (1.0, 0.0, 4.4), (0.0, -14.5, EYE), 18, ((-2.0, -10.0),), JUNGLE),
    "fox": ("fox, 2.4 m from the trail", [("fox", 0, 0, T_(-35))], (0, 0, 1.35), (0, -3.6, EYE), 32, ((0.95, 0.1),), JUNGLE),
    "foxside": ("fox from the side", [("fox", -0.75, 0, T_(-90)), ("fox", 0.9, 0, T_(0))], (0, 0, 1.45), (0, -4.0, EYE), 32, (), JUNGLE),
    "castlefar": ("castle_ruin_mid, _far", [("castle_ruin_mid", -10, 0, T_(-15)), ("castle_ruin_far", 10, 0, T_(-15))], (0.0, -1.0, 5.0), (0.0, -45.0, EYE), 34, (), MOOR),
    "templefar": ("lost_temple_mid, _far", [("lost_temple_mid", -10, 0, T_(-28)), ("lost_temple_far", 10, 0, T_(-28))], (0.0, -1.0, 5.0), (0.0, -45.0, EYE), 34, (), JUNGLE),
    "restfar": ("natural_arch, stone_circle, fox: _mid, _far", [("natural_arch_mid", -20, 12, T_(90)), ("natural_arch_far", 16, 12, T_(90)), ("stone_circle_mid", -11, -6, 0), ("stone_circle_far", 11, -6, 0), ("fox_mid", -1, -26, 0), ("fox_far", 1.2, -26, 0)], (0.0, 0.0, 3.5), (0.0, -34.0, EYE), 24, (), DESERT),
}


def lineup(out, only=None):
    os.makedirs("/tmp/prev-ruins", exist_ok=True)
    tiles_ = []
    for key, (label, items, target, eye, lens, poles, ground) in VIEWS.items():
        p = "/tmp/prev-ruins/%s.png" % key
        if only is None or key in only:
            view(p, items, target, eye, lens=lens, poles=poles, ground=ground)
        if os.path.exists(p):
            im = Image.open(p).convert("RGB")
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, im.width, 28], fill=(20, 22, 20))
            d.text((10, 14), label + ("   (pole: 1.75 m)" if poles else ""), fill=(240, 240, 230), font=font(18), anchor="lm")
            tiles_.append(im)
    if not tiles_:
        return
    w, h = tiles_[0].size
    cols = 3
    sheet_ = Image.new("RGB", (cols * w, ((len(tiles_) + cols - 1) // cols) * h), (20, 22, 20))
    for i, im in enumerate(tiles_):
        sheet_.paste(im, ((i % cols) * w, (i // cols) * h))
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet_.save(out, quality=88)
    print("wrote", out)


def main():
    global SQUEEZE
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "check", "lineup")] or ["textures", "models", "check"]
    names = [a for a in args if a in MODELS] or list(MODELS)
    only = [a for a in args if a in VIEWS] or None
    out = next((a for a in args if a.endswith(".jpg")), "/tmp/prev-ruins/ruins-lineup.jpg")
    os.makedirs(TEX, exist_ok=True)
    if "textures" in steps or "models" in steps:
        atl = paint()
        regs = atl.pack()
        if "textures" in steps:
            atl.write()
    if "models" in steps:
        for name in names:
            full = 0
            for twin, lod, lim, foot_ in twins(name):
                SQUEEZE = 1.0
                m = MODELS[name][0](regs, lod)
                while len(m.tris) > (full // 4 if lod == 1 else lim) and SQUEEZE > 0.2:
                    SQUEEZE *= max(0.8, 1 - 1.3 * (1 - (full // 4 if lod == 1 else lim) / len(m.tris)) - 0.01)
                    m = MODELS[name][0](regs, lod)
                m.verts = [(x, -foot_ if y < -foot_ + 0.04 else y, z) for x, y, z in m.verts]
                tidy(m)
                full = len(m.tris) if lod == 0 else full
                print(name + twin, len(m.tris), "triangles")
                assert len(m.tris) <= (full // 4 if lod == 1 else lim), "%s%s: %d triangles" % (name, twin, len(m.tris))
                bp.export_model(name + twin, ATLAS, m)
    if "check" in steps and not check(names):
        sys.exit(1)
    if "lineup" in steps:
        lineup(out, only)


if __name__ == "__main__":
    main()
