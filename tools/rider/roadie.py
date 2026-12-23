"""The road rider's body and kit: close cloth on a body with muscles, where
the mountain biker (hero.py) wears loose cloth over one.

What makes a road rider read as one from behind, which is where the game
rides: a jersey that lies on the back like a skin, with three loaded pockets
across the small of it; bib shorts that run from the seat into the thigh
without a ledge; bare calves with a shape to them over tall white socks; and
a low helmet that is mostly holes. The head, the neck, the glasses and the
arms' muscles are the mountain biker's own (anatomy.py, build_rider.py).

Everything here is on the "rider" atlas, never "rider2" (the mountain biker's second): a road ride then has no need to
load that one, and nothing of him is missing until it has.
"""
import math

import numpy as np

import anatomy
import hero
from meshkit import Part, Region, catmull, norm

PI = math.pi
HIP = np.array([-0.250, 1.000])          # rider.cpp's kRoad.hip
SHOULDER = np.array([0.161, 1.356])      # and kRoad.shoulder, |z| = 0.166
NECK = np.array([0.240, 1.418])          # the middle of the neck where it leaves the collar

# The jersey: (t from the hip joint up the line to the shoulder joint, behind that line, in front of it, half width).
JERSEY = [(0.020, 0.139, 0.114, 0.175), (0.070, 0.131, 0.117, 0.168), (0.130, 0.113, 0.117, 0.153), (0.200, 0.101, 0.116, 0.145),
          (0.280, 0.102, 0.113, 0.149), (0.370, 0.115, 0.106, 0.165), (0.450, 0.125, 0.097, 0.180), (0.510, 0.123, 0.088, 0.187),
          (0.548, 0.111, 0.081, 0.186), (0.575, 0.095, 0.075, 0.166), (0.600, 0.077, 0.071, 0.128), (0.622, 0.062, 0.069, 0.086),
          (0.642, 0.053, 0.067, 0.065)]
# The seat and hips in the bib shorts, up to under the jersey.
SEAT = [(-0.100, 0.030, 0.022, 0.058), (-0.085, 0.078, 0.052, 0.112), (-0.048, 0.115, 0.076, 0.156), (0.000, 0.125, 0.090, 0.168),
        (0.050, 0.114, 0.095, 0.156), (0.100, 0.099, 0.095, 0.145), (0.130, 0.090, 0.093, 0.138)]
# What creases there are: tight cloth pulled into fine lines, not hanging in folds.
CREASES = [
    ([(0.262, -0.95), (0.246, -0.40), (0.243, 0.15), (0.254, 0.70)], 0.0030, 0.010),
    ([(0.292, -0.45), (0.280, 0.10), (0.288, 0.62)], 0.0022, 0.010),
    ([(0.445, 1.20), (0.375, 0.92), (0.310, 0.62)], 0.0034, 0.010),
    ([(0.440, -1.22), (0.365, -0.95), (0.300, -0.60)], 0.0032, 0.010),
    ([(0.400, 1.32), (0.330, 1.14), (0.270, 0.95)], 0.0026, 0.009),
    ([(0.395, -1.34), (0.335, -1.18), (0.280, -1.00)], 0.0026, 0.009),
    ([(0.320, PI - 0.9), (0.262, PI - 0.3), (0.258, PI + 0.3), (0.310, PI + 0.9)], 0.0060, 0.013),
    ([(0.235, PI - 0.9), (0.190, PI - 0.2), (0.196, PI + 0.4), (0.240, PI + 0.9)], 0.0055, 0.012),
    ([(0.150, PI - 0.8), (0.122, PI), (0.146, PI + 0.8)], 0.0045, 0.012),
]


def box(x, lo, hi, w):
    """1 between lo and hi, easing to 0 over w outside each."""
    s = lambda k: np.clip(k, 0, 1) ** 2 * (3 - 2 * np.clip(k, 0, 1))
    return s((x - lo) / w + 1) * s((hi - x) / w + 1)


def trunk(B, p):
    """The seat and the jersey on part p. B: build_rider. Returns the jersey's points and normals, for the sleeves."""
    RR = B.RR
    along = norm(SHOULDER - HIP)
    back = np.array([-along[1], along[0]])
    # ---- the seat: one skin from the saddle to the waist
    P, t, th, a3 = hero.body_rings(HIP, along, back, SEAT, 22, 48, e=2.2)
    tt, hh = t[:, None], th[None, :]
    wrap = (hh + PI) % (2 * PI) - PI
    cheeks = sum(0.008 * np.exp(-((wrap - s * 0.62) / 0.42) ** 2 - ((tt + 0.030) / 0.042) ** 2) for s in (-1, 1))
    cleft = -0.007 * np.exp(-(wrap / 0.17) ** 2 - ((tt + 0.02) / 0.06) ** 2)
    P = P + hero.grid_normals(P) * (cheeks + cleft)[..., None]
    P[0] = P[0].mean(0)
    p.grid(P, B.SHORTS, RR["lycra"], wrap=True, urep=5.0, vrep=1.4)
    # ---- the jersey
    n, rings = 104, 84
    P, t, th, a3 = hero.body_rings(HIP, along, back, JERSEY, rings, n, e=lambda q: 2.35 - 0.40 * np.clip((q - 0.47) / 0.10, 0, 1))
    tt, hh = t[:, None], th[None, :]
    wrap = (hh + PI) % (2 * PI) - PI
    blades = sum(0.0085 * np.exp(-((wrap - s * 0.62) / 0.30) ** 2 - ((tt - 0.455) / 0.070) ** 2) for s in (-1, 1))
    furrow = -0.0060 * np.exp(-(wrap / 0.13) ** 2) * np.exp(-((tt - 0.36) / 0.13) ** 2)
    # the pockets, where atlas.p_torso draws their seams: a mouth standing a little off the back, each full of
    # something else (a jacket, a tube and levers, a bar)
    top_t, hem_t = t[-1], t[0]
    at_v = lambda v: top_t - (v - 0.012) / 0.973 * (top_t - hem_t)
    mouth, foot = at_v(0.66), at_v(0.945)
    k = np.clip((mouth - tt) / (mouth - foot), 0, 1)
    pockets = 0.0035 * box(wrap, -1.17, 1.17, 0.05) * box(tt, foot, mouth, 0.004)
    for mid, half, full, low in ((-0.80, 0.36, 0.016, 0.60), (0.0, 0.36, 0.011, 0.70), (0.80, 0.36, 0.020, 0.55)):
        across = np.clip(1 - np.abs((wrap - mid) / half) ** 2.6, 0, 1) ** 0.75
        pockets = pockets + full * across * np.sin(PI * np.clip(k, 0, 1) ** low) ** 0.8 * (tt < mouth)
    hem = np.clip((0.045 - tt) / 0.025, 0, 1) * 0.0010 * np.sin(9 * hh + 1)
    d = hero.folds(tt, hh, CREASES, 0.15) * (1 - 0.8 * box(tt, foot, mouth, 0.02) * box(wrap, -1.2, 1.2, 0.1)) + hero.ripple(tt, hh, 7, 0.0009) + \
        blades + furrow + pockets + hem
    P = P + hero.grid_normals(P) * d[..., None]
    P = P + a3 * (np.clip((0.16 - tt) / 0.14, 0, 1) ** 1.5 * (-0.034 * np.cos(hh) + 0.004))[..., None]      # longer behind
    v = 0.012 + (top_t - t) / (top_t - hem_t) * 0.973
    uv = np.stack(np.broadcast_arrays((np.arange(n + 1) / n)[None, :], v[:, None]), axis=-1)
    half = n // 2                                             # the atlas starts at the zip, in front

    def jersey(i, j, cen):
        vc, a = (v[i] + v[i + 1]) / 2, abs((j + 0.5) / n * 2 * PI - PI)
        rear = a < PI / 2
        if vc < 0.045:
            return B.KIT_D                                     # the collar
        if vc > 0.955:
            return B.KIT_D                                     # the gripper round the hem
        if 0.235 < vc < 0.290:
            return B.TRIM if rear else B.TRIM_D                # a band across the shoulder blades and the chest
        return B.KIT_D if abs(a - PI / 2) < 0.115 * PI and vc > 0.29 else B.KIT
    p.grid(P[:, (np.arange(n) + half) % n], jersey, RR["torso"], wrap=True, uv=uv)
    hero.hem_inside(p, P[0], P[2] - P[0], B.KIT_D, RR["lycra"], shrink=0.95)
    ring = P[-1]
    mid = ring.mean(0)
    for fl in (False, True):                                   # the collar's inside
        p.grid(np.array([ring, mid + (ring - mid) * 0.90 - a3 * 0.012]), B.KIT_D, RR["lycra"], wrap=True, flip=fl)
    return P, hero.grid_normals(P)


# ---------------------------------------------------------------- the helmet
# x from the brow to the tail, the crown's height, half the width, the height of the widest line, the rim
HELMET = [(0.129, 0.060, 0.036, 0.050, 0.042), (0.120, 0.086, 0.064, 0.054, 0.041), (0.096, 0.107, 0.083, 0.054, 0.040), (0.060, 0.121, 0.094, 0.052, 0.036),
          (0.020, 0.128, 0.0985, 0.046, 0.029), (-0.020, 0.129, 0.100, 0.040, 0.021), (-0.060, 0.123, 0.0965, 0.031, 0.009), (-0.098, 0.109, 0.086, 0.020, -0.006),
          (-0.130, 0.089, 0.069, 0.009, -0.016), (-0.152, 0.066, 0.049, 0.003, -0.017), (-0.161, 0.044, 0.030, 0.002, -0.012)]
# The vents, in rows running back from the brow: how far across the shell the row's middle runs at the brow and at the
# tail (0 the crown's line, 1 the widest line), and its slots: (half width, start, stop) from brow to tail.
VENTS = [(0.0, 0.0, ((0.066, 0.07, 0.43), (0.060, 0.49, 0.91))), (0.215, 0.180, ((0.070, 0.05, 0.40), (0.066, 0.46, 0.93))),
         (0.435, 0.370, ((0.070, 0.06, 0.37), (0.066, 0.43, 0.89))), (0.665, 0.580, ((0.070, 0.09, 0.38), (0.068, 0.43, 0.84)))]
VENT_DEEP = 0.019


def helmet(B, p, hc, Rh):
    """A light road helmet: a smooth low shell with eight rows of deep slots running back from the brow, black foam in
    them, the ribs between carried through to a short tail; a dark band under it in the kit's colour behind."""
    RR = B.RR
    M = RR["mshell"]
    plain = Region(M.u0, M.v0, M.u0 + 0.13 * (M.u1 - M.u0), M.v1, None, M.atlas)      # (a part of the paint with nothing drawn on it)
    ns = 61
    st, _ = catmull(np.array(HELMET), ns)
    s = np.linspace(0, 1, ns)
    # the grid's columns run along the slots' edges, so an edge is a clean line however it curves. From the crown's line
    # out: (where, how far let in, which row's floor starts here)
    cols, floor = [], []
    for c, (c0, c1, slots) in enumerate(VENTS):
        mid = c0 + (c1 - c0) * s
        width = np.full(ns, 0.004)
        for half, s0, s1 in slots:
            k = np.clip((s - s0) / (s1 - s0), 0, 1)
            width = np.maximum(width, half * np.sin(PI * k) ** 0.38)
        deep = np.clip((width - 0.004) / 0.030, 0, 1)
        if c:
            last = cols[-1][0]
            cols += [(last + (mid - width - last) * f_, 0 * s) for f_ in (0.35, 0.65)]
            floor += [None] * 2
        edges = [(-1.0, 0.0), (-0.88, 0.25), (-0.78, 1.0), (0.0, 1.12), (0.78, 1.0), (0.88, 0.25), (1.0, 0.0)][0 if c else 3:]
        cols += [(mid + width * o, deep * d_) for o, d_ in edges]
        floor += [None, c, c, c, c, None, None][0 if c else 3:]
    last = cols[-1][0]
    cols += [(last + (1 - last) * f_, 0 * s) for f_ in (0.25, 0.5, 0.75, 1.0)]
    floor += [None] * 4
    Q = np.stack([q for q, _ in cols], axis=1)
    D = np.stack([d for _, d in cols], axis=1)
    Q, D = np.hstack([-Q[:, :0:-1], Q]), np.hstack([D[:, :0:-1], D])
    floor = floor[-2::-1] + floor[:-1]
    a = np.abs(Q) * PI / 2
    x, top, w, belt = (st[:, k][:, None] for k in range(4))
    e = 0.90
    P = np.stack([x + 0 * Q, belt + (top - belt) * np.cos(a) ** e, np.sign(Q) * w * np.sin(a) ** e], axis=-1)
    N = norm(np.stack([-np.gradient(st[:, 1], st[:, 0])[:, None] * np.cos(a) * w, np.cos(a) * w, np.sign(Q) * np.sin(a) * (top - belt)], axis=-1))
    P = P - N * (VENT_DEEP * D)[..., None]
    place = lambda G: np.asarray(G) @ Rh.T + hc
    G = place(P)
    foam = lambda i, j: floor[j] is not None and min(D[i, j:j + 2].max(), D[i + 1, j:j + 2].max()) > 0.35
    p.grid(G, lambda i, j, c: None if foam(i, j) else B.HELMET, plain, flip=False)
    p.grid(G, lambda i, j, c: B.SHELL_EPS if foam(i, j) else None, RR["eps"], flip=False, urep=4.0, vrep=6.0)
    # the band under the shell, from the widest line down to the rim, and the lip turned in under it
    for side in (-1, 1):
        edge = P[:, 0 if side < 0 else -1]
        low = np.stack([st[:, 0], st[:, 4], side * st[:, 2] * 0.965], axis=1)
        lip = np.stack([st[:, 0], st[:, 4] + 0.002, side * st[:, 2] * 0.84], axis=1)
        band = place([edge, (edge + low) / 2 + (0, 0, side * 0.0015), low, lip])
        out = np.array([0, 0, side]) @ Rh.T
        B.facing(p, band[:3], lambda i, j, c: B.KIT if s[j] > 0.55 and i == 0 else B.SHELL_BAND, RR["pad"], out, urep=8.0, vrep=1.0)
        B.facing(p, band[2:], B.BLACK, RR["pad"], np.array([0, -1.0, 0]) @ Rh.T)
    for row, nx in ((0, 1.0), (ns - 1, -1.0)):                 # the brow's face and the tail's, and the band across each
        ring = P[row]
        out = np.array([nx, 0, 0]) @ Rh.T
        p.fan(place(ring.mean(0)), place(ring), out, B.HELMET, plain)
        low = np.array([[st[row, 0], st[row, 4], z * st[row, 2] * 0.965] for z in (-1, 1)])
        p.quad(place([low[0], ring[0], ring[-1], low[1]]), B.SHELL_BAND, RR["pad"], outward=out)
    # the cradle round the back of the head and its dial
    up = tuple(np.array([0, 1.0, 0]) @ Rh.T)
    p.tube(place([(-0.056, -0.030, -0.069), (-0.079, -0.045, -0.043), (-0.0885, -0.050, 0), (-0.079, -0.045, 0.043), (-0.056, -0.030, 0.069)]),
           [(0.0022, 0.007)] * 5, B.BLACK, RR["pad"], n=6, rings=13, up=up)
    p.tube(place([(-0.088, -0.050, 0), (-0.0955, -0.051, 0)]), 0.0105, B.BLACK, RR["pad"], n=14, caps=(None, "flat"))


def straps(B, p, hc, Rh, HP):
    """The straps, lying on the cheeks: from the temple and from behind the ear to a clip below it, and under the chin."""
    loc = lambda q: hc + Rh @ np.array(q, float)
    for s in (-1, 1):
        on = lambda x, y, lift=0.0022: loc((x, y, s * (anatomy.head_width(HP, x, y) + lift)))
        p.tube([loc((0.006, 0.024, s * 0.086)), on(0.010, -0.020), on(0.016, -0.060), on(0.026, -0.100), loc((0.034, -0.1200, s * 0.034)),
                loc((0.036, -0.1250, s * 0.012)), loc((0.036, -0.1255, 0))], [(0.0009, 0.0052)] * 7, B.SHELL_BAND, B.RR["strap"], n=4, rings=22, up=(0, 0, 1))
        p.tube([loc((-0.060, 0.000, s * 0.082)), on(-0.030, -0.036, 0.004), on(0.014, -0.052)], [(0.0009, 0.0052)] * 3, B.SHELL_BAND, B.RR["strap"], n=4,
               rings=9, up=(0, 0, 1))
        p.box(on(0.015, -0.056, 0.0035), (0.012, 0.016, 0.004), B.BLACK, B.RR["pad"], rot=Rh)


# ---------------------------------------------------------------- the arms
def sewn_to(Q, NQ):
    """hero.shaded_into for a sleeve this close: eased over further, and only where the two surfaces face the same way (in
    the armpit the nearest of the jersey faces the sleeve)."""
    Qf, Nf = Q.reshape(-1, 3), NQ.reshape(-1, 3)

    def shade_(P, N):
        flat, own = P.reshape(-1, 3), N.reshape(-1, 3)
        d2 = ((flat[:, None, :] - Qf[None, :, :]) ** 2).sum(-1)
        i = d2.argmin(1)
        w = 1 - np.clip((np.sqrt(d2[np.arange(len(i)), i]) - 0.016) / 0.060, 0, 1)
        w = w * w * (3 - 2 * w) * np.clip((own * Nf[i]).sum(1) * 1.6, 0, 1)
        return norm(own * (1 - w[:, None]) + Nf[i] * w[:, None]).reshape(P.shape)
    return shade_


def arm(B, q, s, S, E, W, G, jersey):
    """An arm on part q (s: +1 the right), from the shoulder S by the elbow E to the wrist W, its hand on the brake
    hood whose middle is G: a close sleeve to above the elbow, a bare forearm, a fingerless mitt, four fingers over the
    hood's front to the lever and a thumb inside it."""
    A, RR = anatomy, B.RR
    path, t, tj = A.bent_path(S, E, W, 0.046)
    L = t[-1]
    hinge = norm(np.cross(E - S, W - E))
    st = np.array([(0.0, 0.055, 0.055), (0.10, 0.0495, 0.0475), (0.20, 0.0430, 0.0400), (tj - 0.03, 0.0390, 0.0390), (tj, 0.0372, 0.0410),
                   (tj + 0.055, 0.0390, 0.0445), (tj + 0.115, 0.0350, 0.0395), (tj + 0.18, 0.0265, 0.0320), (L - 0.03, 0.0215, 0.0280), (L, 0.0208, 0.0278)])
    r = A.pchip(st[:, 0], st[:, 1:], t)
    n = 28
    tw_dir = norm(W - E)
    b0 = norm(hinge - np.dot(hinge, tw_dir) * tw_dir)
    zt = np.array([0, 0, 1.0]) - tw_dir[2] * tw_dir            # the hand lies flat across the hood
    tw = math.atan2(-np.dot(zt, np.cross(b0, tw_dir)), np.dot(zt, b0))
    tw = (tw + PI / 2) % PI - PI / 2
    k = np.clip((t - tj - 0.02) / (L - tj - 0.04), 0, 1)
    twist = tw * k * k * (3 - 2 * k)
    P, t, th, _, _ = A.limb_grid(path, hinge, r[:, 0], r[:, 1], n, twist=twist, exp=2.15)
    j = int(np.argmin(np.abs(t - tj)))
    d_j = norm(path[j + 1] - path[j - 1])
    a_j = np.cross(norm(hinge - np.dot(hinge, d_j) * d_j), d_j)
    out = 0.0 if np.dot(a_j, E - (S + W) / 2) > 0 else PI      # the way round that is the outside of the bend
    tt, hh = t[:, None], th[None, :] + twist[:, None]
    P = P + hero.grid_normals(P) * A.bellies(tt, hh, [
        (tj + 0.004, out, 0.0075, 0.017, 0.50), (tj + 0.050, out, 0.0020, 0.050, 0.30), (tj - 0.105, out, 0.0055, 0.060, 0.80),
        (tj - 0.110, out + PI, 0.0060, 0.060, 0.80), (tj - 0.012, out + PI, -0.0035, 0.020, 0.60), (tj + 0.070, out + PI - 0.95, 0.0055, 0.060, 0.60),
        (tj + 0.065, out + PI + 0.95, 0.0050, 0.055, 0.60), (tj + 0.150, out + PI, -0.0015, 0.050, 0.50), (L - 0.014, out + 0.9, 0.0030, 0.010, 0.35)])[..., None]
    q.grid(P, lambda i, jj, c: B.SKIN if t[i] > 0.20 else None, RR["skin"], wrap=True, urep=2.0, vrep=3.5)
    # the sleeve: a skin to a hand above the elbow, a few creases where the armpit pulls it, its cuff in the kit's trim
    creases = [([(0.055, 2.4), (0.090, 1.5), (0.120, 0.5)], 0.0026, 0.008), ([(0.075, 3.7), (0.110, 4.6), (0.150, 5.4)], 0.0024, 0.008),
               ([(0.105, 2.8), (0.140, 2.2), (0.175, 1.6)], 0.0018, 0.008)]
    end = 0.78
    SL = hero.draped(B, q,
                     [S + (-0.004, -0.012, -s * 0.004), B.lerp(S, E, 0.30), B.lerp(S, E, 0.58), B.lerp(S, E, end)],
                     [0.053, (0.0545, 0.0530), (0.0505, 0.0485), (0.0470, 0.0455)],
                     lambda v, a, c: (B.TRIM if 0.0 < a < 0.5 else B.TRIM_D) if v > 0.915 else B.KIT, RR["lycra"], creases, n=40, rings=34,
                     up=(0, 0.2, 1), r0=0.050, seed=3 + s, hem_wave=0.0004, shade=sewn_to(*jersey))
    hero.hem_inside(q, SL[-1], SL[-4] - SL[-1], B.TRIM_D, RR["lycra"], shrink=0.90)
    # ---- the hand
    H = G + (-0.008, 0.030, 0)
    kn = lambda z: G + np.array([0.030, 0.0275 - 9.0 * z * z, z])
    up_arm = norm(path[-4] - path[-1])
    q.tube([W + up_arm * 0.020, W + up_arm * 0.002, W * 0.45 + H * 0.55, H, H + (kn(0) - H) * 0.65, kn(0)],
           [(0.0232, 0.0302), (0.0232, 0.0302), (0.0195, 0.0390), (0.0175, 0.0425), (0.0150, 0.0420), (0.0125, 0.0405)], B.BLACK, RR["glove"], n=22, rings=18,
           up=(0, 0, 1), theta0=PI, exp=2.5, caps=(None, "round"), uv_v=[0.0, 0.10, 0.45, 0.75, 0.92, 1.0])
    for kf, off in enumerate((-0.030, -0.010, 0.010, 0.030)):  # the first finger is the inside one
        z = s * off
        thin, long = (1.0, 1.03, 0.98, 0.86)[kf], (0.98, 1.05, 1.0, 0.84)[kf]
        pts = [kn(z) + (-0.006, -0.002, 0)] + [G + np.array([0.030 + (x - 0.030) * long, y, z * k_]) for x, y, k_ in
                                               ((0.046, 0.0235, 1.0), (0.061, 0.0130, 0.98), (0.0665, -0.0030, 0.94), (0.0640, -0.0190, 0.88), (0.0560, -0.0330, 0.84))]
        rr = [0.0098, 0.0094, 0.0098, 0.0087, 0.0086, 0.0072]
        q.tube(pts, [(r_ * thin * 0.95, r_ * thin * 1.04) for r_ in rr], B.SKIN, RR["skin"], n=10, rings=16, up=(0, 0, 1), theta0=PI, caps=("round", "round"))
        q.tube([pts[0], pts[0] * 0.35 + pts[1] * 0.65], [0.0112 * thin, 0.0110 * thin], B.BLACK, RR["glove"], n=10, up=(0, 0, 1), caps=("round", "flat"),
               uv_v=[0.1, 0.2])                                # the mitt's short finger
    zi = -s
    q.tube([W * 0.6 + H * 0.4 + (0.002, -0.010, zi * 0.016), H + (-0.010, -0.012, zi * 0.034), H + (0.006, -0.026, zi * 0.042)],
           [(0.0160, 0.0145), (0.0158, 0.0146), (0.0130, 0.0128)], B.BLACK, RR["glove"], n=12, rings=8, caps=("round", "round"), uv_v=[0.1, 0.2, 0.3])
    q.tube([H + (0.002, -0.022, zi * 0.041), H + (0.020, -0.036, zi * 0.042), H + (0.038, -0.045, zi * 0.036), H + (0.052, -0.050, zi * 0.028)],
           [0.0112, 0.0108, 0.0098, 0.0080], B.SKIN, RR["skin"], n=10, rings=11, caps=("round", "round"))


# ---------------------------------------------------------------- the legs
def thigh(B):
    """From the hip (the origin) down -Y to the knee, 0.44 m, front +X: a cyclist's thigh, the big muscle in front hung
    outside and inside the knee, the hamstrings behind; bib shorts to a hand above the knee, then skin and a kneecap."""
    A, RR = anatomy, B.RR
    p = Part("rider_thigh", "rider")
    # (metres below the hip, the front, the back, the half width)
    st = np.array([(-0.080, 0.0005, -0.0005, 0.0005), (-0.066, 0.045, -0.050, 0.048), (-0.035, 0.074, -0.079, 0.072), (0.0, 0.089, -0.092, 0.0815),
                   (0.060, 0.101, -0.088, 0.0850), (0.130, 0.100, -0.074, 0.0815), (0.210, 0.090, -0.061, 0.0725), (0.290, 0.075, -0.052, 0.0620),
                   (0.350, 0.062, -0.047, 0.0545), (0.400, 0.055, -0.046, 0.0515), (0.440, 0.053, -0.049, 0.0510), (0.468, 0.040, -0.040, 0.0400),
                   (0.485, 0.0005, -0.0005, 0.0005)])
    t = np.hstack([np.linspace(st[0, 0], 0.0, 9)[:-1], np.linspace(0.0, 0.44, 48), np.linspace(0.44, st[-1, 0], 6)[1:]])
    f = A.pchip(st[:, 0], st[:, 1:], t)
    n = 36
    cen = np.stack([(f[:, 0] + f[:, 1]) / 2, -t, 0 * t], axis=1)
    P, _, th, _, _ = A.limb_grid(cen, (0, 0, 1), (f[:, 0] - f[:, 1]) / 2, f[:, 2], n, exp=2.1)
    P[:, :, 1] = -t[:, None]
    tt, hh = t[:, None], th[None, :]
    # (the same leg is drawn on both sides, so what is inside the knee is outside it too)
    d = A.bellies(tt, hh, [
        (0.300, 1.05, 0.0055, 0.060, 0.40), (0.300, -1.05, 0.0055, 0.060, 0.40),      # the teardrops above the knee
        (0.200, 1.25, 0.0030, 0.100, 0.50), (0.200, -1.25, 0.0030, 0.100, 0.50),
        (0.250, 0.0, 0.0030, 0.110, 0.42), (0.360, 0.0, -0.0030, 0.028, 0.45),        # the middle one, gone to its tendon above the kneecap
        (0.200, PI - 0.60, 0.0045, 0.110, 0.42), (0.200, PI + 0.60, 0.0045, 0.110, 0.42), (0.220, PI, -0.0025, 0.120, 0.20),      # hamstrings
        (0.405, PI - 0.80, 0.0045, 0.045, 0.24), (0.405, PI + 0.80, 0.0045, 0.045, 0.24), (0.425, PI, -0.0040, 0.040, 0.36),      # their cords
        (0.428, 0.0, 0.0050, 0.026, 0.50), (0.420, 0.95, -0.0025, 0.026, 0.28), (0.420, -0.95, -0.0025, 0.026, 0.28),             # the kneecap
    ]) * np.clip((tt + 0.02) / 0.04, 0, 1) * np.clip((0.478 - tt) / 0.03, 0, 1)
    P = P + hero.grid_normals(P) * d[..., None]
    hem, band = 0.318, 0.274
    mid = lambda i: (t[i] + t[i + 1]) / 2
    creases = hero.folds(tt, hh, [([(0.050, -1.0), (0.038, 0.0), (0.050, 1.0)], 0.0028, 0.010), ([(0.082, -0.8), (0.070, 0.1), (0.084, 0.9)], 0.0020, 0.010)], 0.09)
    cloth = P + hero.grid_normals(P) * (0.0022 + creases)[..., None]
    p.grid(cloth, lambda i, j, c: (B.GRIPPER if mid(i) > band else B.SHORTS) if mid(i) < hem else None, RR["lycra"], wrap=True, urep=2.5, vrep=2.5)
    k = int(np.argmax([mid(i) >= hem for i in range(len(t) - 1)]))
    N = hero.grid_normals(P)
    p.grid(np.array([cloth[k], P[k] - N[k] * 0.0008]), B.GRIPPER, RR["lycra"], wrap=True, urep=2.5, flip=False)      # the hem's edge, biting a little
    p.grid(P, lambda i, j, c: B.SKIN if mid(i) > hem - 0.012 else None, RR["skin"], wrap=True, urep=2.0, vrep=3.0)
    return p


def shin(B):
    """From the knee (the origin) down -Y to the ankle, 0.45 m: a bare calf, and a tall white sock."""
    RR = B.RR
    p = Part("rider_shin", "rider")
    P, t, th = B.shin_form(1.35)
    n = P.shape[1]
    mid = lambda i: (t[i] + t[i + 1]) / 2
    N = hero.grid_normals(P)
    top = 0.292
    p.grid(P, lambda i, j, c: B.SKIN if mid(i) < top + 0.008 else None, RR["skin"], wrap=True, urep=2.0, vrep=3.0)
    sock = P + N * 0.0017
    p.grid(sock, lambda i, j, c: B.WHITE if mid(i) > top else None, RR["sock"], wrap=True, urep=6.0, vrep=8.0)
    k = int(np.argmax([mid(i) > top for i in range(len(t) - 1)]))
    p.grid(np.array([P[k] - N[k] * 0.0006, sock[k]]), B.WHITE, RR["sock"], wrap=True, urep=6.0, flip=False)
    return p


# The shoe: (x from the ankle, the top's height, the sole's, half the width), the ankle at the origin
SHOE = [(-0.0790, -0.0200, -0.0420, 0.012), (-0.0760, -0.0020, -0.0520, 0.023), (-0.0660, 0.0085, -0.0555, 0.0310), (-0.0450, 0.0065, -0.0565, 0.0355),
        (-0.0100, 0.0030, -0.0570, 0.0365), (0.0250, 0.0020, -0.0570, 0.0365), (0.0500, -0.0045, -0.0570, 0.0385), (0.0800, -0.0170, -0.0570, 0.0425),
        (0.1100, -0.0265, -0.0570, 0.0450), (0.1400, -0.0325, -0.0560, 0.0430), (0.1640, -0.0365, -0.0540, 0.0355), (0.1790, -0.0405, -0.0515, 0.0225),
        (0.1845, -0.0455, -0.0490, 0.0080)]


def foot(B):
    """A road shoe from the ankle (the origin), level: a close white upper over the instep, held by two dials down its
    tongue, a dark padded collar and heel, a thin stiff sole with the cleat under the ball of the foot."""
    RR = B.RR
    p = Part("rider_foot", "rider")
    Sh = RR["shoe"]
    plain = Region(Sh.u0, Sh.v0 + 0.1 * (Sh.v1 - Sh.v0), Sh.u0 + 0.2 * (Sh.u1 - Sh.u0), Sh.v0 + 0.7 * (Sh.v1 - Sh.v0), None, Sh.atlas)
    f, _ = catmull(np.array(SHOE), 40)
    n = 28
    th = 2 * PI * np.arange(n) / n                             # from the top, round by +z
    c, s = np.cos(th), np.sin(th)
    top, bot, w = f[:, 1:2], f[:, 2:3], f[:, 3:4]
    mid = bot + (top - bot) * 0.40                             # widest low down, over the sole
    slim = np.clip((0.09 - f[:, :1]) / 0.05, 0, 1)            # the instep is a ridge, the toe a dome
    y = np.where(c > 0, mid + (top - mid) * np.abs(c) ** 0.95, mid - (mid - bot) * np.abs(c) ** 0.40)
    z = np.sign(s) * np.abs(s) ** np.where(c > 0, 0.95 + 0.25 * slim, 0.62) * w
    P = np.stack([f[:, :1] + 0 * th, y, z], axis=-1)
    P = np.concatenate([np.repeat(P[:1].mean(1, keepdims=True), n, 1), P, np.repeat(P[-1:].mean(1, keepdims=True), n, 1)])      # closed at both ends
    a = np.minimum(np.arange(n), n - np.arange(n)) / n        # 0 the top, 0.5 underneath

    def upper(i, j, cen):
        k = (a[j] + a[(j + 1) % n]) / 2
        if k > 0.36:
            return None
        return B.SHELL_BAND if cen[0] < -0.056 and cen[1] > -0.040 else B.WHITE
    p.grid(P, upper, plain, wrap=True, urep=1.0, vrep=1.0, flip=False)
    p.grid(P, lambda i, j, cen: B.SOLE if (a[j] + a[(j + 1) % n]) / 2 > 0.36 else None, RR["sole"], wrap=True, urep=2.0, vrep=3.0, flip=False)
    # the collar, padded, dipping under the ankle's knobs, and the sock down into it
    # (its top is a ball about the ankle's joint, so it stays inside the leg's sock however the foot turns)
    p.tube([(0, 0.0, 0), (0.001, -0.010, 0), (0.004, -0.024, 0)], [0.0318, 0.0318, 0.0315], B.WHITE, RR["sock"], n=20, caps=("round", None),
           urep=6.0, vrep=2.0)
    ring = 2 * PI * np.arange(24) / 24
    rise = 0.0085 + 0.0075 * np.cos(ring) + 0.0045 * np.cos(2 * ring)      # (the angle is from the heel)
    rim = np.stack([-0.0005 - 0.0385 * np.cos(ring), 0 * ring, 0.0365 * np.sin(ring)], axis=1)
    up = np.array([0, 1.0, 0])
    p.grid(np.array([rim * (1.03, 0, 0.98) + up * (rise[:, None] - 0.026), rim * (1.02, 0, 1.0) + up * (rise[:, None] - 0.008),
                     rim * (0.985, 0, 0.985) + up * (rise[:, None] - 0.001), rim * (0.92, 0, 0.92) + up * rise[:, None],
                     rim * (0.80, 0, 0.80) + up * (rise[:, None] - 0.006)]), B.SHELL_BAND, RR["lycra"], wrap=True, urep=2.0)
    # the upper's overlap, a flap lying across the instep, and the two dials that draw it down
    at = lambda x: np.array([np.interp(x, f[:, 0], f[:, k]) for k in (1, 2, 3)])

    def on(x, ang, lift):
        t_, b_, w_ = at(x)
        m_ = b_ + (t_ - b_) * 0.40
        sl = np.clip((0.09 - x) / 0.05, 0, 1)
        return np.array([x, m_ + (t_ - m_) * math.cos(ang) ** 0.95 + lift * math.cos(ang), np.sign(ang) * abs(math.sin(ang)) ** (0.95 + 0.25 * sl) * w_ + lift * math.sin(ang)])
    for x0, x1 in ((0.044, 0.060), (0.080, 0.096)):
        for sd in (-1, 1):                                     # the lace's straps, out to the shoe's sides
            band = np.array([[on(x, sd * g, 0.0014) for g in np.linspace(0.12, 1.35, 8)] for x in (x0 + 0.002, x1 - 0.002)])
            B.facing(p, band, B.SHELL_BAND, RR["strap"], np.array([0, 1.0, sd * 0.6]))
        xm = (x0 + x1) / 2
        o, nrm = on(xm, 1e-6, 0.0), norm(np.array([at(xm - 0.01)[0] - at(xm + 0.01)[0], 0.02, 0]))
        p.tube([o - nrm * 0.001, o + nrm * 0.0055, o + nrm * 0.0068], [0.0102, 0.0098, 0.0080], B.BLACK, RR["pad"], n=16, up=(0, 0, 1), caps=(None, "flat"))
    p.box((0.066, -0.0615, 0), (0.055, 0.007, 0.046), B.CLEAT, RR["sole"], taper=(1.0, 1.0))
    p.box((-0.050, -0.0585, 0), (0.030, 0.006, 0.036), B.SOLE, RR["sole"])      # the heel's pad
    return p
