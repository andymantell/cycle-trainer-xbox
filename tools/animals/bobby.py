"""The trail cat, Bobby: a real black-and-white cat, not an invented one.

His shape is "3d modelling my cat: Fripouille" by guillaume bolis (CC BY 4.0,
https://sketchfab.com/3d-models/none-0ab14bf98e754f8d90fe1bf1c84ca66c), changed: its texture replaced by Bobby's
own coat, eyes set in, new joints. bobby/skin.npz is that skin in its maker's units (it faces -y, up +z, its left
+x) with its place in the atlas and its maker's weights; bobby/coat.png is that part of the atlas. Here it is
brought to the game's size, given joints, locks and whiskers, and handed to build_companions.py, whose poses,
gaits and checks are the other animals' too.
"""
import math
import os

import numpy as np
from PIL import Image

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bobby")
K = 0.0761              # metres to one of the skin's units: 29 cm at the withers


def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def view(V):
    """The side view the landmarks are read off: 140 pixels a unit, from ahead of the nose, down from the ears."""
    return (V[:, 1] + 4.6) * 140, (5.1 - V[:, 2]) * 140


def place(px, py):
    """A place in the side view: (metres forward, metres up)."""
    return (560 - np.asarray(px, float)) / 140 * K, (714 - np.asarray(py, float)) / 140 * K


def neck(px, py):
    """0 at the foot of the neck .. 1 at the skull."""
    return ((px - 335) * -120 + (py - 270) * -90) / 22500.0


def shape(V):
    """The skin's points in the game's axes and size: x forward, y up, z to his right."""
    px, py = view(V)
    x, y = place(px, py)
    slim = 1 - 0.10 * (1 - ss(0.6, 1.0, neck(px, py))) * ss(560, 440, py)
    return np.stack([x, y, -V[:, 0] * slim * K], 1)


FORE = [(350, 235), (268, 350), (388, 452), (352, 638), (318, 688)]
HIND = [(860, 290), (738, 448), (942, 572), (885, 688)]
TAIL = [tuple(float(v) for v in place(*p)) + (r,) * 3 for p, r in
        zip([(885, 250), (992, 291), (1085, 342), (1152, 412), (1212, 463), (1260, 493), (1332, 545)], (0.027, 0.022, 0.018, 0.017, 0.016, 0.015, 0.010))]


def along(P2, J):
    """How far down a leg each point is (0 the pivot, 1 the next joint ..): the nearest place on its bones."""
    best, out = np.full(len(P2), 1e9), np.zeros(len(P2))
    for k in range(len(J) - 1):
        d = J[k + 1] - J[k]
        tc = np.clip(((P2 - J[k]) @ d) / (d @ d), 0, 1)
        e = np.linalg.norm(P2 - J[k] - tc[:, None] * d, axis=1)
        m = e < best
        best[m], out[m] = e[m], k + tc[m]
    return out


def make_plan(bc):
    pl = dict(key="trailcat", C=36, size=0.45, root=(0.0, 0.22))
    at = lambda *p: tuple(float(v) for v in place(*p))
    st = [(0, 0, 1, 1, 1, 0.03, 0), (0, 0, 1, 1, 1, 0.03, 4)]
    F = bc.Leg("F", [at(*p) for p in FORE], tuck=(8, -22, 55, -40), ext=(-12, 40, -6, 12), z=0.030, rides="thx", key="tuft_catwhite", stations=st)
    H = bc.Leg("H", [at(*p) for p in HIND], tuck=(30, -45, 45), ext=(-22, 42, -16), z=0.032, rides="lum2", key="tuft_catwhite", stations=st)
    pl["legs"] = {"F": F, "H": H}
    pl["joints"] = [("lum1", at(610, 250), None), ("lum2", at(725, 250), "lum1"), ("thx", at(480, 260), None), ("nky", at(275, 235), "thx"),
                    ("nk0", at(322, 245), "nky"), ("nk1", at(265, 215), "nk0"), ("head", at(222, 180), "nk1")]
    return pl


def spread(W, T, rounds):
    """The weights smoothed over the skin."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    n = np.zeros(len(W))
    np.add.at(n, e[:, 0], 1.0)
    for _ in range(rounds):
        A = np.zeros_like(W)
        np.add.at(A, e[:, 0], W[e[:, 1]])
        W = np.where(n[:, None] > 0, 0.5 * W + 0.5 * A / np.maximum(n, 1)[:, None], W)
    return W


def build(bc, tail_path):
    """The model for build_companions: its rig, its parts and their weights."""
    pl = make_plan(bc)
    d = np.load(os.path.join(HERE, "skin.npz"))
    V, T, uvc, grp, M, names = d["V"].astype(float), d["T"].astype(int), d["uv"].astype(float), d["grp"], d["W"].astype(float), [str(n) for n in d["names"]]
    keep = grp != 6                         # (the sockets' insides, behind the eyes)
    T, uvc, grp = T[keep], uvc[keep], grp[keep]
    P = shape(V)
    if _inward(P, T):
        T, uvc = T[:, ::-1], uvc[:, ::-1]
    px, py = view(V)
    rig = bc.Rig()
    for n, piv, par in pl["joints"]:
        rig.add(n, piv, par)
    legs = {}
    for which, L in pl["legs"].items():
        for side, sn in ((1, "L"), (-1, "R")):
            nm, par = which + sn, L.rides
            for k in range(L.nb + 1):
                rig.add("%s%d" % (nm, k), (L.J[k, 0], L.J[k, 1], side * L.z), par)
                par = "%s%d" % (nm, k)
            legs[nm] = (L, side)
    par = "lum2"
    for k in range(len(tail_path) - 1):
        rig.add("tail%d" % k, tail_path[k][:2], par)
        par = "tail%d" % k
    ex, ey = place(185, 95)
    for side, sn in ((1, "L"), (-1, "R")):
        rig.add("ear" + sn, (float(ex), float(ey), side * 0.034), "head")
    of_ = lambda *ns: M[:, [i for i, n in enumerate(names) if any(n.startswith("Bone.%03d" % q) for q in ns)]].sum(1)
    W = np.zeros((len(V), len(rig.names)))
    t, ax, sgn = neck(px, py), np.abs(V[:, 0]), np.where(P[:, 2] >= 0, 1, -1)
    W[:, rig.i("lum1")] = ss(520, 680, px)
    W[:, rig.i("lum2")] = ss(640, 790, px)
    W[:, rig.i("thx")] = ss(590, 430, px)
    up = px < 420
    W[:, rig.i("nky")] = np.clip(t / 1.05, 0, 1) * up
    W[:, rig.i("nk0")] = ss(-0.10, 0.50, t) * up
    W[:, rig.i("nk1")] = ss(0.25, 0.80, t) * up
    W[:, rig.i("head")] = ss(0.55, 1.0, t) * up
    part = np.zeros(len(V), int)
    owns = {"F": np.maximum(of_(15, 16, 17, 18), of_(19, 20, 21, 22)), "H": np.maximum(of_(11, 12, 13, 14), of_(23, 24, 25, 26))}
    order = ("FL", "FR", "HL", "HR")
    for i, nm in enumerate(order):
        L, side = legs[nm]
        b = along(P[:, :2], L.J)
        low = (py > (480 if nm[0] == "F" else 500)) & ((px < 560) if nm[0] == "F" else (px > 560)) & (of_(5, 6, 7, 8, 9, 10) < 0.5)
        m = np.where(low, 1.0, owns[nm[0]]) * (sgn == side)
        part[(sgn == side) & low] = i + 1
        W[:, rig.i(nm + "0")] = m
        for k in range(1, L.nb + 1):
            hb = 0.24 if k < L.nb else 0.18
            W[:, rig.i("%s%d" % (nm, k))] = m * ss(k - hb, k + hb, b)
        for n in rig.chain(L.rides):
            W[low & (sgn == side), n] = 1.0
    tw = np.stack([of_(*range(5 + k, 11)) for k in range(6)], 1)
    W[:, rig.i("lum2")] = np.maximum(W[:, rig.i("lum2")], tw[:, 0])
    W[:, rig.i("lum1")] = np.maximum(W[:, rig.i("lum1")], tw[:, 0])
    for k in range(6):
        W[:, rig.i("tail%d" % k)] = tw[:, k]
    eyes = np.zeros(len(V), bool)
    eyes[T[grp == 8].ravel()] = True
    rigid = eyes | (t > 0.98) & up
    W2 = spread(W, T, 4)
    W2[rigid] = rig.w("head")
    for i, nm in enumerate(order):          # (a paw is one piece, so that it stays where it is put down)
        a = (ss(640, 672, py) if nm[0] == "F" else ss(636, 668, py))[:, None] * (part == i + 1)[:, None]
        W2 = W2 * (1 - a) + rig.w(nm + str(legs[nm][0].nb)) * a
    ears = np.zeros(len(V), bool)
    ears[T[grp == 4].ravel()] = True
    for side, sn in ((1, "L"), (-1, "R")):
        W2[:, rig.i("ear" + sn)] = ss(98, 72, py) * ears * (sgn == side)
    W = W2
    # --- the parts: the trunk and head, each leg below the trunk, the tail, the eyes
    tp = part[T]
    of = np.where((tp == tp[:, :1]).all(1), tp[:, 0], 0)
    of[grp == 5], of[grp == 8] = 5, 6
    parts, src = [], []
    for i, nm in enumerate(("body",) + order + ("tail", "eyes")):
        q = of == i
        key = np.concatenate([T[q].reshape(-1, 1).astype(float), (uvc[q].reshape(-1, 2) * 1e6).round()], 1)
        u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        v = u[:, 0].astype(int)
        p = bc.Part(nm)
        p.P, p.uv, p.W = P[v], uvc[q].reshape(-1, 2)[first], W[v]
        p.tris, p.weld = inv.reshape(-1, 3), v
        p.attr = np.stack([px[v], py[v]], 1)
        p.done()
        parts.append(p)
        src.append(v)

    def model(parts):
        m = bc.Model(rig, parts)
        n = sum(len(s) for s in src)
        m.weld[:n] = np.concatenate(src)            # (one skin, whatever part of it a vertex is in)
        if len(m.weld) > n:
            m.weld[n:] += len(V) - m.weld[n:].min()
        m.N0 = m.normals(m.P)
        m.legs, m.pl = legs, pl
        return m
    m = model(parts)
    parts.append(cards(bc, rig, m, tail_path))
    m = model(parts)
    a, b = m.span["fur"]
    t = m.T[(m.T[:, 0] >= a) & (m.T[:, 0] < b)] - a
    lab = np.arange(b - a)
    for _ in range(8):
        for q in t:
            lab[q] = lab[q].min()
    m.card = np.unique(lab, return_inverse=True)[1].ravel()
    return m


def _inward(P, T):
    t = P[T]
    return (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * (t.mean(1) - P.mean(0))).sum() < 0


def cards(bc, rig, m, tail_path):
    """The hair that breaks his outline: the brush of his tail, and his whiskers and brows."""
    rng = np.random.default_rng(78)
    picks = []
    tp = np.array(tail_path)[:, :2]

    def flow(P, N, A):
        k = int(np.argmin(((0.5 * (tp[1:] + tp[:-1]) - P[:2]) ** 2).sum(1)))
        d = bc.unit(tp[k + 1] - tp[k])
        return (d[0], d[1] - 0.06, 0.0)
    bc.coat(m, rng, picks, ["tail"], 7000, lambda P, N, A: ss(900, 940, A[:, 0]), 330, 0.0105, 0.038, 0.020, 13, flow, "tuft_catblack", sink=0.003, twist=30.0)
    # locks of the coat, short, where it shows against what is behind it: attr is the place in the side view
    a = np.asarray(Image.open(os.path.join(HERE, "coat.png")).convert("RGB"), np.float32)

    def tone(v, P):
        x, y = m.uv[v] * bc.S - (0, 560)
        x, y = int(np.clip(x, 2, 1021)), int(np.clip(y, 2, 461))
        return "tuft_catwhite" if a[y - 2:y + 3, x - 2:x + 3].mean() > 110 else "tuft_catblack"
    sg = lambda P: (1.0 if P[2] >= 0 else -1.0)
    down = lambda P, N, A: (-0.25, -1.0, 0.2 * sg(P))
    back = lambda P, N, A: (-0.85, -0.25, 0.1 * sg(P))
    sk = dict(sink=0.003, twist=22.0)
    bc.coat(m, rng, picks, ["body"], 9000, lambda P, N, A: ss(0.3, 0.6, -N[:, 1]) * ss(420, 480, A[:, 0]) * ss(720, 660, A[:, 0]),
            34, 0.015, 0.022, 0.020, 7, back, tone, **sk)
    bc.coat(m, rng, picks, ["body"], 9000, lambda P, N, A: ss(0.2, 0.5, -N[:, 0]) * ss(300, 340, A[:, 1]) * (A[:, 0] > 820),
            50, 0.014, 0.024, 0.020, 12, down, tone, **sk)
    p = bc.make_cards(m, "fur", picks, rng)
    P_, uv_, W_, weld_, tris_, host, lean = [list(x) for x in (p.P, p.uv, p.W, p.weld, p.tris, p.host, p.lean)]
    b0, b1 = m.span["body"]

    x, y = place(88, 150)                   # (lit as the bridge of his nose: white from either side)
    hv = b0 + int(np.argmin(((m.P[b0:b1] - (float(x), float(y), 0.0)) ** 2).sum(1)))

    def card(root, along_, length, width, flip, droop):
        across = bc.unit(np.cross(along_, (1.0, 0.0, 0.0)))
        k, seg = len(P_), 6
        for t in np.linspace(0.0, 1.0, seg + 1):
            for sg, v in ((-1, 0.0), (1, 1.0)):
                P_.append(root + along_ * length * t - np.array([0.25, 1.0, 0.0]) * length * droop * t * t + across * width * sg * (0.25 + 0.75 * t))
                uv_.append(bc.reg_uv("whisker", t, 1 - v if flip else v))
                W_.append(rig.w("head"))
                weld_.append(len(weld_))
                host.append(hv)
                lean.append(np.zeros(3))
        for q in range(k, k + 2 * seg, 2):
            tris_.extend([(q, q + 1, q + 3), (q, q + 3, q + 2)])
    for side in (1, -1):
        x, y = place(80, 214)
        root = np.array([float(x), float(y), side * 0.0165])
        for tilt, back in ((0.10, -0.30), (-0.22, -0.12)):
            card(root, bc.unit(np.array([back, tilt, side * 1.0])), 0.088, 0.016, side < 0, 0.40)
    q = bc.Part("fur")
    q.P, q.uv, q.W, q.weld, q.tris = P_, uv_, W_, weld_, tris_
    q.done()
    q.host, q.lean, q.sheet = np.array(host, int), np.array(lean, float), True
    return q


def paint(bc, cv, rng, m):
    """His coat, laid in the atlas as it is; the tail, the locks and the whiskers beside it."""
    S = bc.S
    x0, y0 = 0, 560
    a = np.asarray(Image.open(os.path.join(HERE, "coat.png")).convert("RGBA"), np.float32) / 255
    h, w = a.shape[:2]
    on = np.zeros((S, S), bool)
    on[y0:y0 + h, x0:x0 + w] = a[..., 3] > 0.5
    col = np.zeros((S, S, 3), np.float32)
    col[y0:y0 + h, x0:x0 + w] = a[..., :3]
    cv.col = np.where(on[..., None], col, cv.col)
    lum = col.mean(2)
    from_blur = lum - _blur(lum, on, 5)
    eye = np.zeros((S, S), bool)
    eye[980:, :250] = True                  # (the two eyes' strip)
    cv.hgt = np.where(on, np.where(eye, 0, np.clip(from_blur * 0.8, -0.12, 0.12)), cv.hgt)
    cv.rough = np.where(on, np.where(eye, 0.28, 0.64), cv.rough)
    cv.ao = np.where(on, 1.0, cv.ao)
    cv.done |= on
    DARK, WHITE = bc.rgb(21, 20, 21), bc.rgb(242, 239, 233)
    bc.paint_whiskers(cv, rng)
    kw = dict(n=46, wave=0.12, lo=0.35, thick=1.0, fan=0.62, core=0.24)
    bc.paint_tufts(cv, rng, "tuft_catblack", DARK * 1.4, DARK * 0.8, **kw)
    bc.paint_tufts(cv, rng, "tuft_catwhite", WHITE * 0.95, WHITE * 0.86, **kw)


def _blur(a, on, r):
    """A box blur, twice, of what is on."""
    def box(x):
        for ax in (0, 1):
            c = np.cumsum(np.concatenate([np.zeros_like(np.take(x, [0], ax)), np.pad(x, [(r, r) if i == ax else (0, 0) for i in (0, 1)], mode="edge")], ax), ax, dtype=np.float64)
            n = x.shape[ax]
            x = (np.take(c, np.arange(n) + 2 * r + 1, ax) - np.take(c, np.arange(n), ax)) / (2 * r + 1)
        return x
    o = on.astype(np.float64)
    return (box(box(a * o)) / np.maximum(box(box(o)), 1e-3)).astype(np.float32)
