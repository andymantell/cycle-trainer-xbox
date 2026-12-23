# build_herds.py - the savanna's big herd animals that move: zebra, giraffe and elephant, as key frames
# the game blends between (game/core/fauna.cpp, the live herds), in the same poses and with the same file
# rules as the deer's (tools/animals/build_mammals.py, whose skin, legs and gaits these use):
#
#     mam_<species>_graze, graze1, graze2   feeding, the head (an elephant's trunk) here and there
#     mam_<species>_up0 .. up2              from feeding to looking up, equally spaced
#     mam_<species>_alert                   head up, looking (an elephant: ears spread, the trunk raised to smell)
#     mam_<species>_w0 .. w7                one stride of the walk
#     mam_<species>_r0 .. r7                one stride of the run (not the elephant: it has none)
#
# The animals are build_safari.py's: its rings, legs, manes, horns, ears and tusks, and its atlas ("safari"),
# so they are the ones already standing on the savanna and cost no new texture.
#
#     python3 -I tools/animals/build_herds.py                 # models + check
#     python3 -I tools/animals/build_herds.py quick giraffe   # a contact sheet (QUICK_DIR)
#
# The gaits:
#   zebra     walk: a horse's, four even beats in lateral sequence (Hildebrand, "Symmetrical gaits of
#             horses", Science 150, 1965); run: a transverse gallop, as the deer's
#   giraffe   walk: lateral sequence, the fore foot of a side landing soon after its hind, so the two swing
#             nearly together, long slow strides (Dagg, "Gaits of the giraffe and okapi", J. Mammalogy 41,
#             1960; Basu, Wilson & Hutchinson, "The locomotor kinematics and ground reaction forces of
#             walking giraffes", J. Exp. Biol. 222, 2019); run: the rocking gallop, the hind feet together
#             and landing outside and ahead of the fore, the neck pumping once a stride
#   elephant  walk: lateral sequence, even beats, two or three feet always down; it goes faster by quicker,
#             longer steps, never with all four feet off the ground (Hutchinson, Famini, Lair & Kram,
#             "Are fast-moving elephants really running?", Nature 422, 2003)
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_mammals as bm  # noqa: E402
import build_safari as sb  # noqa: E402
from build_mammals import G, GALLOP_EVEN, Leg, Plan, harm, smoothstep, unit, walk  # noqa: E402

bm.REG.update({k: (len(bm.ATLASES),) + v for k, v in sb.REG.items()})
bm.ATLASES = bm.ATLASES + ("safari",)
sb.add_tail = lambda m, pose, sp: None    # (the tail here is build_mammals.py's, which swings)


class Shim:
    """A build_mammals.py pose as build_safari.py's extras (manes, ears, horns, tusks) ask for one."""

    def __init__(self, plan, pose, spec):
        self.plan, self.pose, self.spec = plan, pose, spec

    def head(self, P):
        return self.pose.head(P)

    def at_ring(self, P, fr):
        i = int(min(max(math.floor(fr), 0), len(self.plan.W) - 2))
        f = fr - i
        return self.pose.skin(P, self.plan.W[i] * (1 - f) + self.plan.W[i + 1] * f)


def extras_of(sp):
    return lambda m, plan, pose, spec: sb.EXTRAS[sp.key](m, Shim(plan, pose, {}), sp)


def safari_plan(sp, unit_, fleg, hleg, lumbar, slack=(0.07, 0.03), extras=None):
    p = Plan()
    p.name, p.kind, p.key, p.atlas, p.B = sp.key, "hoof", sp.key + ".body", len(bm.ATLASES) - 1, None
    R = sp.rings
    p.R = R[:, :8].copy()
    cx = (R[:, 0] + R[:, 2]) / 2
    flex = smoothstep(lumbar[0] + 0.35 * unit_, lumbar[0] - 0.15 * unit_, cx) * (np.arange(len(R)) < 9)
    p.W = np.concatenate([R[:, 8:11], flex[:, None]], 1)
    p.joints = [("n%d" % i, np.array(j), True) for i, j in enumerate(sp.joints)] + [("lumbar", np.array(lumbar, float), False)]
    p.head_w = np.array(list(sp.head_w) + [0.0])
    p.neck_ax = unit(sp.poll - sp.joints[0])
    p.root = np.array([0.0, R[5, 1] - 0.25 * unit_])
    p.ring_u, p.sculpt = sp.ring_u, sp.sculpt
    p.ho, p.ha, p.hn, p.hsz = sp.poll, sp.ha, sp.hn, sp.hs
    p.C, p.head0 = sp.C, sp.head0
    p.legs = {"F": Leg(sp.fleg, slack=slack[0] * unit_, C=sp.Cl, hoof=True, v=sp.fleg_v, key=sp.key + ".fleg", **fleg),
              "H": Leg(sp.hleg, slack=slack[1] * unit_, C=sp.Cl, hoof=True, v=sp.hleg_v, key=sp.key + ".hleg", **hleg)}
    for ld in p.legs.values():
        ld.cloven = sp.cloven
    p.leg_root = bm.HOOF_ROOT
    T = sp.tail
    seg = np.diff(T[:, :2], axis=0)
    p.tail = dict(root=T[0, :2], lens=np.linalg.norm(seg, axis=1), rest=np.degrees(np.arctan2(seg[:, 1], -seg[:, 0])), rf=T[:, 2], rl=T[:, 2],
                  key=sp.key + ".tail", C=5, cap=False)
    p.ear, p.extras = None, extras or extras_of(sp)
    p.scale, p.unit, p.budget = 1.0, unit_, sp.budget
    return p


FORE = dict(j=(0, 2, 5, 7), tuck=(12, 48, -75), ext=(0, 0, 0), curl=-70.0, ka=0.75, kf=12.0, alim=(-28, 40), bend=1)
HIND = dict(j=(0, 2, 5, 7), tuck=(35, -45, 50), ext=(-4, 30, -8), curl=-40.0)
ZEBRA_UNIT, GIRAFFE_UNIT, ELEPHANT_UNIT = 1.08, 2.3, 1.85


# ----------------------------------------------------------------------------------------------
# the elephant: a trunk of five joints, ears that turn out from the neck
# ----------------------------------------------------------------------------------------------
def elephant_plan():
    sp = sb.ELEPHANT
    p = safari_plan(sp, ELEPHANT_UNIT, dict(FORE, curl=-38.0), dict(j=(0, 1, 3, 6), tuck=(20, 25, -45), ext=(0, 0, 0), curl=-28.0, ka=0.5, kf=20.0,
                                                                  alim=(-25, 30), bend=1), (-0.6, 1.9), extras=elephant_extras)
    i = np.arange(sp.nr)
    n0 = p.W[:, 0]
    trunk = [(14.3, 1.2), (16.2, 1.0), (17.6, 1.0), (18.9, 1.0), (20.0, 1.0)]      # each joint's ring and how many rings it bends over
    mid = lambda f: [np.interp(f, i, (sp.rings[:, k] + sp.rings[:, k + 2]) / 2) for k in (0, 1)]
    W = [n0] + [np.clip((i - c) / w + 0.5, 0, 1) for c, w in trunk] + [p.W[:, 3]]
    p.W = np.stack(W, 1).astype(float)
    p.joints = [p.joints[0]] + [("n%d" % (k + 1), np.array(mid(c)), True) for k, (c, _) in enumerate(trunk)] + [p.joints[-1]]
    p.head_w = np.array([1.0] + [0.0] * (len(p.joints) - 1))
    return p


def elephant_extras(m, plan, pose, spec):
    """The ears, each turned out from the neck about its root (x: ear, degrees) with its rim trailing (flap),
    and the tusks."""
    x = spec.get("x", {})
    ear, flap = x.get("ear", 0.0), x.get("flap", 0.0)
    sh = Shim(plan, pose, {})
    for s in (1, -1):
        G0 = sb.E_EAR.copy()
        root = G0[:, :1].copy()
        d = G0 - root
        for c in range(G0.shape[1]):
            a = math.radians(ear + flap * (c / 3.0))      # (forward: from back along the neck to straight out)
            dx, dz = d[:, c, 0].copy(), d[:, c, 2].copy()
            d[:, c, 0], d[:, c, 2] = math.cos(a) * dx + math.sin(a) * dz, -math.sin(a) * dx + math.cos(a) * dz
        Gm = root + d
        Gm[..., 2] *= s
        ha = math.radians(ear)
        out = np.array([-0.35 * math.cos(ha) + math.sin(ha), 0.0, s * (0.35 * math.sin(ha) + math.cos(ha))])
        inner = Gm - 0.02 * unit(out)
        inner[:, 0] = Gm[:, 0]
        R, C = Gm.shape[:2]
        u, v = np.linspace(0, 1, C), np.linspace(0, 1, R)
        # (at rest the back of the ear is what shows; turned out, it is behind and the inside faces ahead)
        at = np.array([1.28, 2.08, 0.38 * s])
        back = pose.head(at + out) - pose.head(at)
        m.grid(pose.head(Gm), "elephant.ear_out", u, v, wrap=False, facing=back)
        m.grid(pose.head(inner), "elephant.ear_in", u, v, wrap=False, facing=-back)
    ears, sb.elephant_ears = sb.elephant_ears, lambda *a, **k: None
    sb.extras_elephant(m, sh, sb.ELEPHANT)
    sb.elephant_ears = ears


bm.PLANS["zebra"] = safari_plan(sb.ZEBRA, ZEBRA_UNIT, FORE, HIND, (-0.10, 1.10))
bm.PLANS["giraffe"] = safari_plan(sb.GIRAFFE, GIRAFFE_UNIT, FORE, HIND, (-0.25, 2.35))
bm.PLANS["elephant"] = elephant_plan()


def legs(fl, fr, hl, hr):
    return bm._legs(fl, fr, hl, hr)


def J(*n):
    return {"n%d" % i: (v if isinstance(v, tuple) else (v, 0)) for i, v in enumerate(n)}


def giraffe_gallop():
    # The hind feet come down nearly together, wide of the fore feet and past them.
    k = 0.60
    f = lambda a, b, c, d, *r: (a, b, c * k, d * k) + r
    return dict(legs=dict(HL=f(0.00, 0.26, 0.62, -0.48, 0.22, 0.8), HR=f(0.06, 0.26, 0.66, -0.44, 0.22, 0.8),
                          FL=f(0.44, 0.24, 0.48, -0.54, 0.18, 1.0), FR=f(0.55, 0.24, 0.54, -0.48, 0.18, 1.0)),
                lift=harm(-0.05, 0.03, 0.85), pitch=harm(0, 3.5, 0.12), flex=harm(2, 6, 0.92), neck=(-10, -2, 6), nod=(9.0, 0.62), level=0.4,
                ears="back", splay=dict(HL=0.05, HR=0.05), tail=70.0)


def elephant_walk(t):
    w = lambda a, ph, k=1: a * math.sin(2 * math.pi * (k * t - ph))
    return dict(j={"n0": (-3 + w(1.5, 0.1, 2), 0), "n1": (6 + w(3, 0.2, 2), w(5, 0.0)), "n2": (w(3, 0.28, 2), w(5, 0.08)),
                   "n3": (2 + w(4, 0.36, 2), w(5, 0.16)), "n4": (-26 + w(4, 0.44, 2), w(5, 0.22)), "n5": (-44 + w(4, 0.5, 2), w(4, 0.28))},
                x=dict(ear=10 + w(9, 0.15), flap=w(-9, 0.35)))


SP = {
    "zebra": dict(frames=8, gait=G(GALLOP_EVEN, neck=(-8, -2, 6), tail=45.0),
                  graze=dict(j=J(-60, (20, 3), (62, 4)), graze=True, reach=0.16, legs=legs(0.13, -0.10, -0.04, 0.05)),
                  alert=dict(j=J((10, -8), (5, -9), (-6, -10)), legs=legs(0.02, -0.03, 0.03, -0.03), tail=4),
                  walk=walk(stride=1.42, neck=(-14, -3, 8), swish=0.08)),
    "giraffe": dict(frames=8, gait=giraffe_gallop(),
                    graze=dict(j=J((-22, 0), (-8, 4), (26, 6)), legs=legs(0.02, -0.02, 0.02, -0.03)),
                    alert=dict(j=J((9, -8), (5, -10), (-4, -14)), legs=legs(0.02, -0.03, 0.03, -0.03)),
                    walk=walk(stride=1.20, lag=0.125, duty=0.625, clear=(0.05, 0.045), neck=(-13, -3, 8), nod=2.2, pitch=0.4, sink=0.02,
                              curl=(0.6, 0.7), swish=0.05)),
    "elephant": dict(frames=0, gait=None,
                     graze=dict(j=J(-5, (8, 0), (4, 0), (-6, 0), (-28, 8), (-40, 10)), legs=legs(0.06, -0.05, -0.03, 0.04), x=dict(ear=4)),
                     alert=dict(j=J((7, -6), (32, 0), (26, -4), (12, 0), (-34, 0), (-44, 0)), legs=legs(0.02, -0.03, 0.03, -0.02), x=dict(ear=58, flap=8)),
                     walk=walk(stride=1.22, duty=0.75, clear=(0.055, 0.04), curl=(0.8, 0.7), pitch=0.35, sink=0.012, bob=0.004, swish=0.06,
                               more=elephant_walk),
                     vars=(dict(j=J(-1, (20, 0), (6, 0), (-48, 0), (-62, 0), (-52, 0)), x=dict(ear=14, flap=-6), swish=0.05),
                           dict(j=J((-6, 5), (2, 8), (2, 8), (-4, 6), (-22, 0), (-36, 0)), x=dict(ear=34, flap=10), swish=-0.05))),
}
GRAZE = {"zebra": bm.GRAZE_VARS,
         "giraffe": (dict(yaw=10, reach=0.05, pitch=-0.3, swish=0.04), dict(yaw=-9, reach=-0.04, pitch=0.2, swish=-0.04))}


def finish():
    for s, sp in SP.items():
        sp["plan"] = s
        plan = bm.PLANS[s]
        for i, v in enumerate(sp.pop("vars", None) or GRAZE[s]):
            v = dict(v)
            j = v.pop("j", None)
            g = bm.graze_var(plan, sp["graze"], **v)
            if j:
                g["j"] = dict(g["j"], **j)
            sp["graze%d" % (i + 1)] = g
        bm.SP[s] = sp


finish()

if __name__ == "__main__":
    args = sys.argv[1:]
    if not any(a in args for a in ("models", "previews", "check", "quick")):
        args += ["models", "check"]
    if not any(a in SP for a in args):
        args += list(SP)
    sys.argv[1:] = args
    bm.main()
