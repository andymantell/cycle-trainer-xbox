# build_torii.py - the shrine road's gates, which the rider passes under within a couple of metres:
#
#     torii    a myojin torii, 6.15 m across and 5.45 m high, the way through along Z, repainted a few years ago:
#              vermilion laid on smooth and still half glossy, the drying cleft (sewari) sawn down each pillar's back
#              showing as one dark line, a few hair checks and knocks.
#     torii_1  the same gate twenty years on: the paint chalked pink where the sky gets at it, dull, split a little
#              more, flaked off in small scales near the foot, its sleeves gone green.
#
# After photographs of Fushimi Inari and Kamigamo (pakutaso.com, free stock; looked at, nothing copied from them; kept
# in the project's closeup-refs/): the pillars stand in rounded stone rings (kamebara); round each foot a sleeve of
# black staves (nemaki) a good three centimetres proud of the pillar, held by two hoops; the tie beam's (nuki's) ends
# and the lintel's are capped in black; the top board (kasagi) is black all over.
#
# One atlas of their own, "torii": in "trailprops" they had 5 mm to a texel, which showed as dashes from the saddle.
# Built with build_buildings.py's kit and build_trailprops.py's helpers and conventions (Y up, metres, origin at the
# base centre on the ground, the foot running on 0.3 m below; DirectX normals; baseColorFactor = the atlas's mean).
# Each has a "_mid" twin (<= 400 triangles) and a "_far" twin (<= 60).
#
#     python3 -I tools/buildings/build_torii.py [textures] [models] [check] [lineup [out.jpg]]
#
# Output (relative to the repo root):
#     game/assets/models/{torii,torii_1}{,_mid,_far}.glb
#     game/assets/plants/textures/torii_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_trailprops as tp  # noqa: E402
from build_buildings import Atlas, Layer, Mesh, V, mix  # noqa: E402
from build_plants import blur, rgb, smoothstep  # noqa: E402
from build_trailprops import ALGAE, FOOT, ONE, SOIL, UP, bar, cap, checks, granite, loft, ring  # noqa: E402

ATLAS = "torii"
RED, RED_L = rgb(186, 52, 18), rgb(212, 78, 30)  # vermilion, in its folds and in the light
CHALK = rgb(198, 108, 82)  # gone to powder
UNDER = rgb(92, 52, 38)  # the primed wood where a scale has come off
BLACK, BLACK_L, DUST = rgb(20, 20, 21), rgb(40, 39, 38), rgb(92, 88, 80)

PILLAR = dict(x0=1.75, x1=1.58, r0=0.20, r1=0.165, top=4.72, stone=0.285, sleeve=0.86, proud=0.032)
NUKI = (3.90, 0.27, 0.13, 2.12)  # height, depth, thickness, half its length
SHIMAKI = (4.70, 0.27, 0.29, 2.84, 2.93)  # its foot's height, depth, thickness, half its length below and above
KASAGI = (0.20, 0.36, 0.42, 2.98, 3.076)  # depth, thickness below and above, half its length below and above
SORI, TOP = 0.285, 5.448
HALF = math.pi * PILLAR["r0"]
SCALE = 1.0  # of every region's texels to the metre: the most that fits


# ----------------------------------------------------------------------------------------------
# the paint
# ----------------------------------------------------------------------------------------------
def along(L, horiz):
    """Noise drawn out along the grain: N(length, width, beta)."""
    return (lambda a, t, beta=1.5: L.noise(a, t, beta)) if horiz else (lambda a, t, beta=1.5: L.noise(t, a, beta))


def scales(L, horiz, m):
    """The paint off in small scales where the mask is: the primed wood below, the paint's edge standing round it."""
    L.shade(np.clip(blur(m, 1.2) - m, 0, 1), 0.25, 0.1)
    L.put(m, UNDER * (1 + 0.12 * along(L, horiz)(0.2, 0.006))[..., None], L.hgt - 0.0006, 0.85)


def vermilion(L, horiz, old, foot=False):
    """`old` 0..1: from a fresh coat to one due for renewal."""
    N = along(L, horiz)
    big, mid, grain = L.noise(0.7, beta=2.3), L.noise(0.10, beta=1.9), N(1.2, 0.010, 1.3)
    col = mix(RED, RED_L, np.clip(0.55 + 0.16 * big + 0.05 * mid, 0, 1)) * (1 + (0.015 + 0.02 * old) * grain)[..., None]
    L.put(ONE(L), col, 0.00012 * grain * (1 + old) + 0.0003 * mid, 0.36 + 0.26 * old + 0.04 * mid, 1.0)
    # powdered in broad clouds, drawn down by the rain
    ch = smoothstep(-0.9, 1.3, 0.8 * big + 0.5 * N(0.8, 0.09, 1.9) + 0.25 * mid) * old
    L.tint(ch, CHALK, 0.72)
    L.rough = np.clip(L.rough + 0.16 * ch, 0, 1)
    # the rain's dirt: soft grey runs
    L.tint(smoothstep(0.6, 2.2, N(0.9, 0.035, 1.8)), rgb(96, 40, 28), 0.16 + 0.16 * old)
    checks(L, 1 + int(4 * old), horiz, 0.7, 0.0016, 0.42)
    # knocks and scratches: a pale line, a dark chip
    a, t = (L.wm, L.hm) if horiz else (L.hm, L.wm)
    segs = []
    for _ in range(int(9 * a * t * (1 + old))):
        p, q, d, g = L.rng.uniform(0, a), L.rng.uniform(0, t), L.rng.uniform(0.02, 0.07), L.rng.normal(0, 0.5)
        s = ((p, q), (p + d * math.cos(g), q + d * math.sin(g)))
        segs.append(s if horiz else tuple((y, x) for x, y in s))
    if segs:
        L.tint(L.lines(segs, 0.0012, 0.5), rgb(222, 130, 96), 0.45)
    L.tint(L.discs([(L.rng.uniform(0, L.wm), L.rng.uniform(0, L.hm), L.rng.uniform(0.002, 0.005)) for _ in range(int(14 * a * t * (1 + 2 * old)))]), UNDER, 0.8)
    if foot:  # the metre above the sleeve: splashed, and (old) scaling
        up = smoothstep(0.75 * (1 + 0.2 * big), 0.0, L.Y)
        if old > 0.5:
            scales(L, horiz, smoothstep(1.55, 1.75, N(0.10, 0.018, 1.7) + 0.5 * L.noise(0.02, beta=1.4) + 1.0 * up - 0.75))
        L.tint(up * smoothstep(-0.6, 1.4, L.noise(0.12, 0.3, 1.8)), rgb(84, 50, 36), 0.22 + 0.2 * old)


def cleft(L, x):
    """The saw cut down a pillar's back that keeps it from splitting elsewhere: one dark line, nearly straight."""
    w = 0.0016 * L.noise(4.0, 1.5, 2.4)[:, :1]
    d = np.abs(L.X - x - w)
    m = smoothstep(0.0040, 0.0018, d)
    L.shade(m, 0.8, 0.7)
    L.shade(smoothstep(0.016, 0.003, d) * (1 - m), 0.16, 0.15)
    L.hgt = L.hgt - 0.003 * m


def black(L, horiz, old):
    """Black paint on planed boards."""
    N = along(L, horiz)
    big, grain = L.noise(0.35, beta=2.1), N(0.6, 0.007, 1.3)
    L.put(ONE(L), mix(BLACK, BLACK_L, np.clip(0.45 + 0.2 * big + 0.12 * grain, 0, 1)), 0.0002 * grain, 0.44 + 0.2 * old + 0.05 * big, 1.0)
    L.tint(smoothstep(0.2, 2.0, L.noise(0.12, beta=1.9)), DUST, 0.14 + 0.16 * old)
    wear = smoothstep(1.7, 2.1, N(0.12, 0.012, 1.6) + 0.35 * old)
    L.tint(wear, rgb(92, 82, 70), 0.5)


def sleeve(L, old):
    """The staves round a pillar's foot (y = 0 at the stone), their two hoops, green creeping up from the damp."""
    black(L, False, old)
    n = 8
    sx = L.wm / n
    fx = np.abs((L.X / sx + 0.5) % 1.0 - 0.5) * sx
    tone = L.rng.uniform(0.82, 1.18, n)[np.clip((L.X / sx).astype(int), 0, n - 1)]
    L.col = L.col * tone[..., None]
    j = smoothstep(0.0035, 0.0012, fx)
    L.shade(j, 0.7, 0.6)
    L.hgt = L.hgt - 0.002 * j
    for y in (L.hm - 0.055, L.hm - 0.125):  # the hoops
        d = np.abs(L.Y - y)
        h = smoothstep(0.0125, 0.0095, d)
        L.shade(smoothstep(0.024, 0.012, d) * (1 - h), 0.45, 0.4)
        L.put(h, rgb(44, 43, 42) * (1 + 0.1 * L.noise(0.2, 0.02))[..., None], 0.0022 * np.sqrt(np.clip(1 - (d / 0.0125) ** 2, 0, 1)), 0.5, 1.0)
    big = L.noise(0.3, 0.5, 2.0)
    g = smoothstep(0.1, 1.5, big + 0.35 * L.noise(0.03, beta=1.5) + 1.5 * smoothstep(L.hm * (0.35 + 0.5 * old), 0.0, L.Y) - 0.9 + 0.7 * old)
    L.tint(g, mix(rgb(44, 58, 26), ALGAE, np.clip(0.5 + 0.3 * L.noise(0.05), 0, 1)), 0.72)
    L.rough = np.clip(L.rough + 0.3 * g, 0, 0.95)
    L.tint(smoothstep(0.05, 0.0, L.Y), SOIL, 0.5)


def paint(k=SCALE):
    atl = Atlas(ATLAS)
    p, long_ = PILLAR, (PILLAR["top"] - PILLAR["sleeve"]) / 2
    for v, old in (("", 0.12), ("_1", 1.0)):
        s = 100 if v else 0
        L = Layer(HALF, long_, 400 * k, 5201 + s)
        vermilion(L, False, old, foot=True)
        cleft(L, HALF * 0.5)
        atl.add("foot" + v, L)
        L = Layer(2.2, 0.34, 320 * k, 5202 + s)
        vermilion(L, True, old)
        atl.add("beam" + v, L)
        L = Layer(HALF * 1.16, p["sleeve"] - p["stone"], 345 * k, 5203 + s)
        sleeve(L, old)
        atl.add("sleeve" + v, L)
    L = Layer(1.65, 0.20, 300 * k, 5301)
    black(L, True, 0.6)
    atl.add("board", L)
    L = Layer(0.32, 0.32, 260 * k, 5302)
    black(L, False, 0.3)
    atl.add("cap", L)
    L = Layer(0.80, 0.52, 300 * k, 5303)
    granite(L, 0.26, 0.14, 0.35, low=1.0)
    atl.add("stone", L)
    return atl


# ----------------------------------------------------------------------------------------------
# the gate
# ----------------------------------------------------------------------------------------------
def lerp(a, b, t):
    return a + (b - a) * t


def pillar_x(y):
    return lerp(PILLAR["x0"], PILLAR["x1"], y / PILLAR["top"])


def radius(y):
    return lerp(PILLAR["r0"], PILLAR["r1"], max(y, 0.0) / PILLAR["top"])


def sori(x, half):
    """How much the lintel has risen by x from its middle: level over the middle third, then up to its ends."""
    return SORI * max(0.0, (abs(x) / half - 0.3) / 0.7) ** 1.8


def lintel(m, R, v, stations):
    """The lintel and its cap, in two halves from the middle, curving up to their slanted ends."""
    sy, sh, sw, slb, slt = SHIMAKI
    kh, kw0, kw1, klb, klt = KASAGI
    red, blk = R["beam" + v], R["board"]
    rise = (TOP - sy - sh - kh) / SORI
    for s in (-1, 1):
        sm, ks = [], []
        for f in stations:
            xb, xt = s * f * slb, s * f * slt
            yb, yt = sy + sori(xb, slb), sy + sh + sori(xt, slt)
            sm.append([V(xb, yb, sw / 2), V(xt, yt, sw / 2), V(xt, yt, -sw / 2), V(xb, yb, -sw / 2)])
            xb, xt = s * f * klb, s * f * klt
            yb, yt = sy + sh + sori(xb * slt / klb, slt), sy + sh + kh * 0.72 + sori(xt, klt) * rise
            ks.append([V(xb, yb, kw0 / 2), V(xt, yt, kw1 / 2), V((xb + 2 * xt) / 3, yt + kh * 0.28, 0.0), V(xt, yt, -kw1 / 2), V(xb, yb, -kw0 / 2)])
        tp.beam_strips(m, sm, [red, None, red, red])
        tp.beam_strips(m, ks, [blk] * 5)
        for sec, half in ((sm[-1], slt), (ks[-1], klt)):
            cap(m, R["cap"], sec, V(s, -0.3, 0), e1=V(0, 0, 1))


def gate(R, v="", lod=0):
    m = Mesh(5400 + 10 * bool(v) + lod)
    p, n = PILLAR, (24, 8)[lod]
    foot, beam, slv, blk = R["foot" + v], R["beam" + v], R["sleeve" + v], R["cap"]
    for s in (-1, 1):
        def rings(prof):
            return [ring(r, y, n, 0, (s * pillar_x(max(y, 0.0)), 0.0)) for r, y in prof]
        st, sl = p["stone"], p["sleeve"]
        rs = radius(sl) + p["proud"]
        prof = [(0.375, -FOOT), (0.385, 0.09), (0.39, 0.165), (0.375, 0.225), (0.335, 0.265), (0.28, st), (rs - 0.01, st + 0.002)] if lod == 0 else [(0.38, -FOOT), (0.385, 0.18), (rs - 0.01, st + 0.002)]
        loft(m, R["stone"], rings(prof), rep=n // 8, fit=True)
        # the sleeve, its top edge taken off, then in to the pillar
        loft(m, slv, rings([(rs + 0.006, st), (rs, sl - 0.006)]), rep=2, fit=True)
        loft(m, blk, rings([(rs, sl - 0.006), (rs - 0.006, sl), (radius(sl) - 0.004, sl + 0.004)] if lod == 0 else [(rs, sl - 0.006), (radius(sl) - 0.004, sl + 0.004)]), rep=4, vcrease="all", fit=True)
        # the pillar: one length of paint up from the sleeve and the same again upside down, so they meet
        mid = (sl + p["top"]) / 2
        loft(m, foot, rings([(radius(y), y) for y in (sl, mid)]), rep=2, fit=True)
        loft(m, foot, rings([(radius(y), y) for y in (p["top"] + 0.03, mid)]), rep=2, v0=0.75 * foot.hm / 2, fit=True)
    # the tie beam through the pillars, its ends sheathed in black, its wedges, the strut over it
    ny, nh, nt, nl = NUKI
    bev = 0.010 if lod == 0 else 0.0
    for s in (-1, 1):
        bar(m, beam, V(0, ny, 0), V(s * (nl - 0.045), ny, 0), nt, nh, bev=bev, caps=(False, False))
        bar(m, blk, V(s * (nl - 0.05), ny, 0), V(s * nl, ny, 0), nt + 0.012, nh + 0.012, bev=bev, end=blk, caps=(lod == 0, True))
        px = pillar_x(ny)
        for so in (-1, 1) if lod == 0 else ():
            xa = s * px + so * (radius(ny) - 0.02)
            xb, y0, wz = xa + so * 0.2, ny + nh / 2, nt / 2 + 0.012
            secs = [[V(x, y0, -wz), V(x, y0 + h, -wz), V(x, y0 + h, wz), V(x, y0, wz)] for x, h in ((xa, 0.035), (xb, 0.075))]
            loft(m, beam, secs, crease="all", swap=True, uw=0.2, u0=m.rng.uniform(0, 0.15), v0=m.rng.uniform(0, 1.8))
            cap(m, blk, secs[1], V(so, 0, 0))
    bar(m, beam, V(0, ny + nh / 2, 0), V(0, SHIMAKI[0] + 0.01, 0), 0.16, 0.11, up=V(0, 0, 1), bev=0.008 if lod == 0 else 0.0, caps=(False, False))
    lintel(m, R, v, [0.0, 0.3, 0.42, 0.53, 0.63, 0.73, 0.82, 0.91, 1.0] if lod == 0 else [0.0, 0.3, 0.65, 1.0])
    return m


def gate_far(R, v=""):
    m = Mesh(5490)
    p, red, beam, blk = PILLAR, R["foot" + v], R["beam" + v], R["board"]
    for s in (-1, 1):
        ph = 0 if s > 0 else math.pi
        yb = p["sleeve"]
        loft(m, R["sleeve" + v], [ring((p["r0"] + p["proud"]) * 1.25, y, 3, ph, (s * p["x0"], 0.0)) for y in (-FOOT, yb)], crease="all", fit=True)
        loft(m, red, [ring(radius(y) * 1.25, y, 3, ph, (s * pillar_x(y), 0.0)) for y in (yb, p["top"])], crease="all", fit=True)
    ny, nh, nt, nl = NUKI
    sy, sh, sw, _, _ = SHIMAKI
    kh, _, _, _, klt = KASAGI
    for sz in (-1, 1):
        z = V(0, 0, sz)
        m.quad(beam, V(-sz * nl, ny - nh / 2, sz * nt / 2), V(sz * nl, ny - nh / 2, sz * nt / 2), V(sz * nl, ny + nh / 2, sz * nt / 2), V(-sz * nl, ny + nh / 2, sz * nt / 2), z, fit=True)
        for reg, y0, h in ((beam, sy, sh), (blk, sy + sh, kh)):  # the lintel under its black cap: level over the middle, up to each end
            e = TOP - sy - sh - kh
            ends = [(-klt, e), (-0.45 * klt, 0.0), (0.45 * klt, 0.0), (klt, e)]
            for (xa, ea), (xb, eb) in zip(ends, ends[1:]):
                pa, pb = V(xa, y0 + ea, sz * sw / 2), V(xb, y0 + eb, sz * sw / 2)
                m.quad(reg, pa, pb, pb + V(0, h, 0), pa + V(0, h, 0), z, fit=True)
    return m


def check_outward(name):
    """Every pillar's skin looks away from its middle, all the way up (the first game's upper halves were inside out)."""
    j, acc = tp.read_glb(os.path.join(tp.MODEL_DIR, name + ".glb"))
    pr = j["meshes"][0]["primitives"][0]
    idx = acc(pr["indices"]).ravel()
    t, n = (acc(pr["attributes"][k])[idx].reshape(-1, 3, 3) for k in ("POSITION", "NORMAL"))
    c, n = t.mean(1), n.mean(1)
    dx = c[:, 0] - np.sign(c[:, 0]) * pillar_x(c[:, 1])
    on = (np.hypot(dx, c[:, 2]) < 0.3) & (np.ptp(t[:, :, 1], axis=1) > 0.5) & (c[:, 1] < PILLAR["top"])
    assert on.any() and (n[on, 0] * dx[on] + n[on, 2] * c[on, 2] > 0).all(), name + ": a pillar's skin faces inwards"


VIEWS = {
    "torii": ("torii and torii_1, 9 m away", [("torii", 0.0, 0.0, 0.0), ("torii_1", 0.0, 3.2, 0.0)], (0, 0, 2.7), -70, 9.0, 28, ((0.9, -0.4),)),
    "foot": ("torii: a pillar's foot, 2.5 m away", [("torii", 0.0, 0.0, 0.0)], (1.7, 0, 1.0), -60, 2.5, 35, ((2.5, -0.2),)),
    "foot_1": ("torii_1: a pillar's foot, 2.5 m away", [("torii_1", 0.0, 0.0, 0.0)], (1.7, 0, 1.0), -60, 2.5, 35, ((2.5, -0.2),)),
    "through": ("a run of them, from the saddle", [("torii_1" if i in (1, 4) else "torii", 0.0, 3.2 * i, 0.0) for i in range(6)], (0.0, 3.0, 1.9), -90, 6.0, 24, ()),
    "mid": ("the _mid twins, 14 m away", [("torii_mid", -3.4, 0.0, 0.0), ("torii_1_mid", 3.4, 0.0, 0.0)], (0, 0, 2.7), -85, 14.0, 32, ((0.0, 0.0),)),
    "far": ("the _far twins, 40 m away", [("torii_far", -3.4, 0.0, 0.0), ("torii_1_far", 3.4, 0.0, 0.0)], (0, 0, 2.7), -85, 40.0, 85, ((0.0, 0.0),)),
}


def main():
    # build_trailprops.py's build, check and line-up, over this file's models and atlas
    tp.ATLAS, tp.VIEWS, tp.FAR_BUDGET = ATLAS, VIEWS, 60
    tp.MODELS = {"torii": (lambda R: gate(R), 2000, FOOT), "torii_1": (lambda R: gate(R, "_1"), 2000, FOOT)}
    tp.MIDS = {"torii": lambda R: gate(R, "", 1), "torii_1": lambda R: gate(R, "_1", 1)}
    tp.FARS = {"torii": lambda R: gate_far(R), "torii_1": lambda R: gate_far(R, "_1")}
    tp.OLD = {"torii": ((-3.076, 0.0, -0.21), (3.076, 5.448, 0.21))}
    tp.paint, tp.wood_mean = paint, lambda atl: None
    tp.main()
    for name in tp.MODELS:
        for twin in ("", "_mid", "_far"):
            check_outward(name + twin)


if __name__ == "__main__":
    main()
