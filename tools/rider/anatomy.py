"""The mountain biker's bare parts as anatomy, not as tubes: a head with a
skull, a jaw, cheekbones, a brow, a nose and ears, on a neck that runs up
under the jaw and into the collar; arms with an elbow, a forearm's muscle
and a flat wrist; a calf; and a gloved hand whose fingers are jointed.

Each is still a grid of points (meshkit.Part.grid): rings drawn through
measured stations, then pushed out and in along the surface by the forms
that lie on it (a ridge, a hollow, a muscle's belly). Sizes are an adult
man's, from the usual anthropometric tables' middle values (head 195 mm
long, 155 broad, 235 chin to crown; hand 190 long, 86 across the knuckles);
nothing is scanned, traced or taken from another model.
"""
import math

import numpy as np

from hero import grid_normals
from meshkit import Part, norm, rot_y, rot_z

PI = math.pi


def pchip(x, y, xi):
    """Monotone cubic interpolation (Fritsch-Carlson) of the columns of y
    given at x, at xi: it never overshoots a station, which a head's
    profile, all sudden turns, needs."""
    x, y, xi = np.asarray(x, float), np.asarray(y, float), np.asarray(xi, float)
    if y.ndim == 1:
        return pchip(x, y[:, None], xi)[:, 0]
    h = np.diff(x)[:, None]
    d = np.diff(y, axis=0) / h
    m = np.zeros_like(y)
    m[1:-1] = np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / np.where(d[:-1] + d[1:] == 0, 1, d[:-1] + d[1:]), 0.0)
    m[0], m[-1] = d[0], d[-1]
    i = np.clip(np.searchsorted(x, xi) - 1, 0, len(x) - 2)
    t = ((xi - x[i]) / (x[i + 1] - x[i]))[:, None]
    hh = (x[i + 1] - x[i])[:, None]
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * y[i] + (t ** 3 - 2 * t ** 2 + t) * hh * m[i]
            + (-2 * t ** 3 + 3 * t ** 2) * y[i + 1] + (t ** 3 - t ** 2) * hh * m[i + 1])


def gauss(*terms):
    """exp(-sum((value / width)^2)) over (value, width) pairs."""
    return np.exp(-sum((v / w) ** 2 for v, w in terms))


def near_segment(P, a, b):
    """How far each point of P is from the segment a..b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(np.sum((P - a) * ab, axis=-1) / np.dot(ab, ab), 0, 1)
    return np.linalg.norm(P - (a + t[..., None] * ab), axis=-1), t


# ---------------------------------------------------------------- the head and neck
# In the head's own frame: x out through the face, y up through the crown, z to its right, the origin at its
# middle (the crown 118 mm up, the chin 118 down, as the helmet was made round it). Each station is a ring from a
# point on the front profile (F) to one on the back (B): how many rings to the next, F, B, the half width, how
# square the front and the back halves are (2 an ellipse), and v in the face's picture (atlas.p_face).
# Down to the mouth the rings lie nearly level; from there they tip, front down, to lie in the plane of the jaw's
# lower edge, turn under the chin, and go on tipping down the throat to the collar. Behind they all crowd into the
# nape, which is short and hollow with the head held up to look ahead from a forward lean.
HEAD = [
    # n   F              B                 w      ef   eb    v
    (3, 0.064, 0.094, -0.086, 0.080, 0.0640, 2.25, 2.2, 0.20),      # under the helmet
    (3, 0.082, 0.070, -0.096, 0.052, 0.0730, 2.3, 2.2, 0.30),
    (3, 0.0905, 0.050, -0.099, 0.024, 0.0765, 2.35, 2.2, 0.36),     # the forehead
    (4, 0.0935, 0.033, -0.098, 0.000, 0.0770, 2.3, 2.2, 0.41),      # the brow
    (5, 0.0880, 0.017, -0.094, -0.018, 0.0765, 2.2, 2.2, 0.454),    # the root of the nose, the eyes
    (5, 0.0875, -0.004, -0.088, -0.036, 0.0750, 2.1, 2.2, 0.51),    # the cheekbones
    (5, 0.0880, -0.022, -0.082, -0.048, 0.0708, 1.98, 2.2, 0.56),
    (6, 0.0895, -0.038, -0.078, -0.056, 0.0658, 1.86, 2.2, 0.604),  # under the nose
    (8, 0.0925, -0.0565, -0.076, -0.062, 0.0608, 1.74, 2.2, 0.645),  # the lips
    (5, 0.0868, -0.0765, -0.0755, -0.067, 0.0565, 1.62, 2.2, 0.71),  # the dip under the lower lip
    (5, 0.0905, -0.0970, -0.076, -0.072, 0.0522, 1.52, 2.2, 0.80),  # the point of the chin
    (3, 0.0810, -0.1140, -0.077, -0.076, 0.0500, 1.58, 2.2, 0.86),  # the jaw's lower edge
    (3, 0.0600, -0.1210, -0.078, -0.079, 0.0495, 1.85, 2.2, 0.885),  # under the chin
    (3, 0.0300, -0.1265, -0.080, -0.083, 0.0500, 2.0, 2.2, 0.91),   # where it meets the throat
    (3, 0.0130, -0.1400, -0.084, -0.088, 0.0515, 2.0, 2.2, 0.93),
    (3, -0.0010, -0.1600, -0.091, -0.095, 0.0545, 2.0, 2.2, 0.95),  # the throat
    (2, -0.0130, -0.1780, -0.100, -0.103, 0.0590, 2.1, 2.25, 0.965),
    (2, -0.0210, -0.1880, -0.108, -0.110, 0.0630, 2.2, 2.3, 0.98),  # the collar
    (3, -0.0340, -0.2060, -0.122, -0.125, 0.0670, 2.2, 2.3, 0.992),  # inside it,
    # and on down inside the jersey, so no gap opens at the collar when the head is turned (rider.cpp turns the
    # head and neck as one about the collar's middle)
    (0, -0.0640, -0.2480, -0.150, -0.164, 0.0600, 2.1, 2.2, 0.999),
]
HEAD_M = 0.46            # where along B..F a ring is widest (the ears lie a little behind the middle)


# The mouth, in rings: the line between the lips, and how many rings the upper and the lower lip are deep at the
# middle. The rings there are drawn together towards the corners of the mouth, so the lips' outline runs along
# rings and comes to a point at each corner instead of stepping from quad to quad.
MOUTH_AT, LIP_UP, LIP_LOW, MOUTH_HALF = 34.6, 2.5, 3.6, 0.0235
LIP_W, LIP_E = HEAD[8][5], HEAD[8][6]        # the lips' ring: its half width, how square its front is
LIP_Y = HEAD[8][2] - 0.0015                  # the height of the line between the lips
LIP_ROWS = (31, 34, 35, 38)          # the upper lip's rings, the line's, the lower lip's


def head_grid(n=100, dense=0.5):
    """The head and neck's grid of points in the head's frame, (rings, n, 3),
    column 0 at the back; its (u, v) in the face's picture; and zm, each
    column's place across the mouth (metres; far off round the sides); and
    th, each column's angle round from the front."""
    st = np.array(HEAD, float)
    at = np.hstack([0.0, np.cumsum(st[:-1, 0])])
    R = int(at[-1]) + 1
    u = -PI + 2 * PI * np.arange(n) / n
    th = u - dense * np.sin(u)                               # more columns across the face than round the back
    c, s = np.cos(th)[None, :], np.sin(th)[None, :]
    zm = np.where(c[0] > 0, LIP_W * np.sign(s[0]) * np.abs(s[0]) ** (2 / LIP_E), 1.0)
    S = np.tile(np.arange(R, dtype=float)[:, None], (1, n))
    r0, r1, r2, r3 = LIP_ROWS
    for j in range(n):
        az = abs(zm[j])
        if az > MOUTH_HALF + 0.014:
            continue
        e = math.sqrt(max(1 - (az / MOUTH_HALF) ** 2, 0.0)) if az < MOUTH_HALF else 0.0
        e = max(e, 0.10, min((az - MOUTH_HALF) / 0.014, 1.0))
        up = LIP_UP * e * (1 - 0.16 * math.exp(-(az / 0.0055) ** 2))
        S[r0 - 4:r3 + 5, j] = np.interp(np.arange(r0 - 4, r3 + 5), [r0 - 4, r0, r1, r2, r3, r3 + 4],
                                         [r0 - 4, MOUTH_AT - up, MOUTH_AT - 0.22 * e, MOUTH_AT + 0.22 * e, MOUTH_AT + LIP_LOW * e, r3 + 4])
    q = pchip(at, st[:, 1:], S.ravel()).reshape(R, n, -1)
    F, B, w, ef, eb, v = q[..., 0:2], q[..., 2:4], q[..., 4], q[..., 5], q[..., 6], q[..., 7]
    C = B + (F - B) * HEAD_M
    f = norm(F - B)
    df, db = np.linalg.norm(F - C, axis=-1), np.linalg.norm(C - B, axis=-1)
    e = np.where(c > 0, ef, eb)
    depth = np.where(c > 0, df, db) * np.sign(c) * np.abs(c) ** (2 / e)
    side = w * np.sign(s) * np.abs(s) ** (2 / e)
    P = np.stack([C[..., 0] + f[..., 0] * depth, C[..., 1] + f[..., 1] * depth, side], axis=-1)
    P = face_forms(P)
    uu = np.hstack([0.5 + th / (2 * PI), 1.0])
    uv = np.stack([np.broadcast_to(uu[None, :], (R, n + 1)), np.concatenate([v, v[:, :1]], axis=1)], axis=-1)
    return P, uv, zm, th


def face_forms(P):
    """What lies on the skull: the brow's ridge and the sockets under it, the
    cheekbones, the nose, the lips, the chin, the angle of the jaw, and on
    the neck the two muscles from behind the ears to the breastbone and the
    larynx between them."""
    N = grid_normals(P)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    az = np.abs(z)
    front = np.clip((x - 0.035) / 0.03, 0, 1)                 # the face, not the sides
    d = np.zeros(x.shape)
    # the brow: a ridge over each eye, joined low across the middle; the socket under it, and in the socket the
    # closed round of the eye itself; the temple's hollow
    d += 0.0034 * gauss((y - 0.031, 0.0075)) * np.clip((az - 0.004) / 0.012, 0.45, 1) * np.clip((0.062 - az) / 0.012, 0, 1) * front
    d -= 0.0095 * gauss((y - 0.013, 0.011), (az - 0.031, 0.015)) * front
    d += 0.0046 * gauss((y - 0.0125, 0.0060), (az - 0.032, 0.0120)) * front
    d -= 0.0012 * gauss((y - 0.0030, 0.0045), (az - 0.030, 0.0130)) * front      # the crease under the lower lid
    d -= 0.0022 * gauss((y - 0.030, 0.022), (x - 0.050, 0.020)) * (az > 0.03)
    # the cheekbone, running back towards the ear, and the hollow of the cheek under it
    d += 0.0046 * gauss((y + 0.010, 0.012), (az - 0.050, 0.016)) * front
    d += 0.0020 * gauss((y + 0.006, 0.008), (x - 0.030, 0.030)) * (az > 0.04)
    d -= 0.0034 * gauss((y + 0.056, 0.018), (az - 0.045, 0.014)) * front
    # the fold from each wing of the nose down past the corner of the mouth: the cheek stands proud outside it
    fold = az - (0.0185 + (-0.034 - y) / 0.027 * 0.0150)
    along = gauss((y + 0.048, 0.015)) * front
    d += (0.0024 * np.exp(-((fold - 0.0105) / 0.0095) ** 2) - 0.0013 * np.exp(-(fold / 0.0035) ** 2)) * along
    # the jaw: the muscle at its angle, the chin's point, the edge standing a little proud all the way along
    d += 0.0030 * gauss((y + 0.078, 0.016), (x - 0.004, 0.018)) * (az > 0.03)
    d += 0.0034 * gauss((y + 0.099, 0.011), (az, 0.015)) * front
    d -= 0.0024 * gauss((y + 0.078, 0.007), (az, 0.020)) * front
    # the lips: the upper thinner, dipped in the middle; the lower fuller; the line between them, and the little
    # hollow at each corner
    ly = -LIP_Y
    mouth = np.sqrt(np.clip(1 - (z / (MOUTH_HALF * 1.02)) ** 2, 0, 1)) * front
    d += 0.0026 * gauss((y + ly - 0.0040 - 0.0010 * gauss((az, 0.005)), 0.0030)) * mouth
    d += 0.0036 * gauss((y + ly + 0.0050, 0.0040)) * np.sqrt(np.clip(1 - (z / (MOUTH_HALF * 0.87)) ** 2, 0, 1)) * front
    d -= 0.0032 * gauss((y + ly, 0.0016)) * np.clip(mouth * 1.4, 0, 1)
    d -= 0.0016 * gauss((y + ly + 0.0005, 0.0055), (az - MOUTH_HALF - 0.0025, 0.0050)) * front
    # the groove from the nose to the lip, between its two low ridges
    d -= 0.0016 * gauss((y + ly - 0.0125, 0.0050), (az, 0.0035)) * front
    d += 0.0007 * gauss((y + ly - 0.0115, 0.0055), (az - 0.0062, 0.0028)) * front
    P = P + N * d[..., None]
    # the nose: a ridge from between the eyes out to its tip, cut back under to the lip, with a wing each side and
    # the crease behind each wing
    ys = [0.026, 0.015, 0.003, -0.011, -0.0225, -0.0295, -0.0340, -0.0380, -0.0420]
    hgt = np.interp(-y, [-v for v in ys], [0.0, 0.0060, 0.0115, 0.0168, 0.0212, 0.0226, 0.0214, 0.0125, 0.0])
    wid = np.interp(-y, [-v for v in ys], [0.0088, 0.0080, 0.0084, 0.0100, 0.0120, 0.0130, 0.0124, 0.0102, 0.009])
    ridge = np.exp(-(az / wid) ** 2.7) * front
    P[..., 0] += hgt * ridge
    P[..., 0] += 0.0020 * gauss((y + 0.0290, 0.0065), (az, 0.0080)) * front          # the ball of the tip
    wing = gauss((y + 0.0315, 0.0058), (az - 0.0138, 0.0048)) * front
    P[..., 0] += 0.0070 * wing
    P[..., 2] += np.sign(z) * 0.0030 * wing
    P[..., 0] -= 0.0016 * gauss((y + 0.0300, 0.0070), (az - 0.0215, 0.0030)) * front
    # the neck: sternocleidomastoid each side, the larynx, the hollow above the breastbone
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    neck = np.clip((-0.085 - y) / 0.03, 0, 1) + (x < 0.0) * np.clip((-0.03 - y) / 0.03, 0, 1)
    dn = np.zeros(x.shape)
    for s in (-1, 1):
        dist, t = near_segment(P, (-0.040, -0.040, s * 0.060), (-0.026, -0.196, s * 0.022))
        dn += 0.0048 * np.exp(-(dist / 0.013) ** 2) * np.sin(PI * np.clip(t * 0.9 + 0.1, 0, 1)) ** 0.5
    dn += 0.0040 * gauss((y + 0.152, 0.011), (az, 0.011)) * (x > -0.03)
    dn -= 0.0030 * gauss((y + 0.190, 0.012), (az, 0.012)) * (x > -0.06)
    # the nape: the two cords of muscle either side of the spine's furrow
    dn += 0.0030 * gauss((az - 0.022, 0.014), (y + 0.085, 0.030)) * (x < -0.05)
    return P + grid_normals(P) * (dn * np.clip(neck, 0, 1))[..., None]


def head_width(P, x, y):
    """The half width of the head's grid P at (x, y) in its side view."""
    right = P[..., 2] > 0.02
    d = (P[..., 0] - x) ** 2 + (P[..., 1] - y) ** 2 + np.where(right, 0, 1e3)
    return float(P[..., 2].ravel()[np.argmin(d)])


def ear(side, nr=9, na=30):
    """An ear, in the head's frame at the origin of its own: a thin shell
    with a rolled rim, the fold inside it, the bowl and the lobe. Returns
    (front grid, back grid), each (nr, na, 3), to be placed where its
    front edge meets the head."""
    a = 2 * PI * np.arange(na) / na                          # 0 the front edge, 90 degrees the top
    r = np.linspace(0, 1, nr)[:, None]
    ca, sa = np.cos(a)[None, :], np.sin(a)[None, :]
    # the outline: broad and round at the top, drawn in to a lobe below
    wide = 0.0165 * (1 + 0.16 * sa) * (1 - 0.22 * np.clip(-sa, 0, 1) ** 2)
    p = -wide * ca * r + 0.0165                               # back from the front edge
    q = 0.0315 * sa * r * (1 + 0.04 * ca) - 0.001
    rimmed = np.clip(sa + 0.55 + 0.5 * np.clip(-ca, 0, 1), 0, 1)        # the rolled rim: over the top and down the back
    h = 0.0036 * np.exp(-((r - 0.90) / 0.10) ** 2) * rimmed                                   # helix
    h -= 0.0020 * np.exp(-((r - 0.70) / 0.09) ** 2) * rimmed                                  # the groove inside it
    h += 0.0024 * np.exp(-((r - 0.50) / 0.10) ** 2) * np.clip(-ca * 0.8 + sa * 0.5 + 0.3, 0, 1)   # the inner fold
    h -= 0.0065 * np.exp(-(r / 0.36) ** 2)                                                   # the bowl
    h += 0.0030 * np.exp(-((r - 0.85) / 0.2) ** 2) * np.clip(ca, 0, 1) * np.exp(-((sa + 0.05) / 0.3) ** 2)   # the flap over the canal
    h *= np.clip(1.6 - 1.6 * r, 0, 1) ** 0.5 * 0 + 1
    edge = np.clip((r - 0.9) / 0.1, 0, 1)
    front = np.stack([-p, q, (h - 0.0012 * edge ** 2) * np.ones_like(p)], axis=-1)
    back = np.stack([-p, q, (-0.0045 * (1 - r ** 2) ** 0.5 - 0.0012 + 0 * h) * np.ones_like(p)], axis=-1)
    back[-1] = front[-1]
    # stood off the head: turned out about its front edge, and tipped back a little
    R = rot_z(math.radians(14)) @ rot_y(math.radians(24))
    front, back = front @ R.T, back @ R.T
    if side < 0:
        front, back = front * (1, 1, -1), back * (1, 1, -1)
    return front, back


# ---------------------------------------------------------------- limbs
def limb_grid(path, frame_b, ra, rb, n, twist=None, theta0=0.0, exp=2.0):
    """Rings round a centre line (rows of path), each square to it: rb along
    frame_b made square to the line, ra along the other axis; twist turns
    each ring's axes about the line. Returns the grid, the distance of
    each ring along the line, the angles round, and the two axes."""
    path = np.asarray(path, float)
    tan = norm(np.gradient(path, axis=0))
    fb = np.broadcast_to(np.asarray(frame_b, float), path.shape)
    b = norm(fb - np.sum(fb * tan, axis=1, keepdims=True) * tan)
    a = np.cross(b, tan)
    if twist is not None:
        tw = np.asarray(twist, float)[:, None]
        a, b = a * np.cos(tw) + b * np.sin(tw), b * np.cos(tw) - a * np.sin(tw)
    th = theta0 + 2 * PI * np.arange(n) / n
    cx = np.sign(np.cos(th)) * np.abs(np.cos(th)) ** (2.0 / exp)
    cy = np.sign(np.sin(th)) * np.abs(np.sin(th)) ** (2.0 / exp)
    ra, rb = np.asarray(ra, float), np.asarray(rb, float)
    P = path[:, None, :] + a[:, None, :] * (ra[:, None] * cx[None, :])[..., None] + b[:, None, :] * (rb[:, None] * cy[None, :])[..., None]
    t = np.hstack([0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    return P, t, th, a, b


def bent_path(A, J, C, radius, step=0.006):
    """A centre line from A to C through a joint at J, the corner rounded to
    `radius`: two straight bones and the arc between them. Returns its
    points, each one's distance along, and the distance at which the joint lies."""
    A, J, C = (np.asarray(v, float) for v in (A, J, C))
    u1, u2 = norm(J - A), norm(C - J)
    half = math.acos(float(np.clip(np.dot(u1, u2), -1, 1))) / 2      # half the angle the line turns through
    cut = radius * math.tan(half)
    p1, p2 = J - u1 * cut, J + u2 * cut
    inward = norm(u2 - u1)
    centre = J + inward * (radius / math.cos(half))
    pts = [A + (p1 - A) * k for k in np.linspace(0, 1, max(2, int(np.linalg.norm(p1 - A) / step) + 1))[:-1]]
    e1, e2 = norm(p1 - centre), norm(p2 - centre)
    na = max(6, int(2 * half * radius / (step * 0.5)))
    for k in np.linspace(0, 1, na + 1):
        ang = 2 * half * k
        v = e1 * math.cos(ang) + norm(e2 - e1 * np.dot(e1, e2)) * math.sin(ang)
        pts.append(centre + v * radius)
    pts += [p2 + (C - p2) * k for k in np.linspace(0, 1, max(2, int(np.linalg.norm(C - p2) / step) + 1))[1:]]
    pts = np.array(pts)
    t = np.hstack([0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    joint = float(np.linalg.norm(p1 - A) + half * radius)
    return pts, t, joint


def bellies(t, th, forms):
    """Muscles and bones as heights over a limb unrolled to t (metres along)
    and th (radians round): each form is (t, th, height, length, breadth in
    radians)."""
    out = np.zeros(np.broadcast(t, th).shape)
    for t0, th0, amp, lt, lth in forms:
        dth = (th - th0 + PI) % (2 * PI) - PI
        out = out + amp * np.exp(-((t - t0) / lt) ** 2 - (dth / lth) ** 2)
    return out
