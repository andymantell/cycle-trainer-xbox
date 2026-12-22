#!/usr/bin/env python3
"""An invented place, as its generator drew it (height.png, cover.png,
place.json: tools/places/skimdalen/make_place.py), packed for the game:

    python3 export_invented.py <generator's output folder> <game/places/<id>> <things.json>

things.json: "things", what people have built there, each near a point on the
map; it is stood on the nearest level ground clear of the trails and the water.
"falls", where the river goes over a drop, upstream first (step_fall).
"meadows", woods cleared besides the map's.

near.r16   the map itself, as drawn
far.r16    made-up country beyond the map's edges, to the horizon: the fjord
           goes on north and south, with its far shore, and fells inland
cover.r16  what grows or lies where, a class to a sample (place.h Cover)
place.json the trails (each a leg between two junctions), the river and its
           streams, the bridges and the landmarks
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

FAR_CELL = 50.0
FAR_REACH = 6000.0
FJORD = 1500.0  # how wide the fjord is


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def value_noise(x, z, seed):
    xi, zi = np.floor(x).astype(np.int64), np.floor(z).astype(np.int64)
    fx, fz = x - xi, z - zi
    fx, fz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)

    def h(a, b):
        n = (a * 374761393 + b * 668265263 + seed * 144665) & 0xFFFFFFFF
        n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
        return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0

    top = h(xi, zi) * (1 - fx) + h(xi + 1, zi) * fx
    low = h(xi, zi + 1) * (1 - fx) + h(xi + 1, zi + 1) * fx
    return top * (1 - fz) + low * fz


def fells(x, z, seed):
    """0..1: ridges and broad tops."""
    out, amp, total = np.zeros_like(x), 1.0, 0.0
    for o, wave in enumerate((3200, 1500, 700, 330)):
        n = value_noise(x / wave, z / wave, seed + o)
        out += amp * (1 - np.abs(2 * n - 1)) ** 1.3
        total += amp
        amp *= 0.5
    return out / total


def put_things(asked, near, cover, classes, cell, trails, river):
    """Each on level ground near where it's asked for, the land evened under it and its trees felled."""
    nz, nx = near.shape
    lines = np.vstack([t[:, :2] for t in trails])
    # (A point every metre or so of the trails and the river.)
    water = river[:, :2]
    out = []
    for a in asked:
        house = a["model"].startswith(("fjordhouse", "naust"))
        room = a.get("off", 9.0)
        for k in range(a["count"]):
            best = None
            for r in np.arange(0, 70, 2.0):
                for q in np.arange(0, 2 * np.pi, np.pi / 12):
                    x, z = a["near"][0] + r * np.cos(q), a["near"][1] + r * np.sin(q)
                    i, k0 = int(round(z / cell)), int(round(x / cell))
                    if not (3 < i < nz - 4 and 3 < k0 < nx - 4):
                        continue
                    trail = np.hypot(*(lines - (x, z)).T).min()
                    wet = np.hypot(*(water - (x, z)).T).min()
                    patch = near[i - 1:i + 2, k0 - 1:k0 + 2]
                    if trail < room or trail > room + 45 or wet < 17 or patch.min() < 1.0:
                        continue
                    if any(np.hypot(x - o["x"], z - o["z"]) < max(a.get("gap", 0), 14 if house and o["house"] else 5) for o in out):
                        continue
                    if a.get("face") == "water" and patch.mean() > 3.5:
                        continue
                    cost = r + 14 * np.ptp(patch)
                    if best is None or cost < best[0]:
                        best = (cost, x, z, i, k0)
            if best is None:
                print("no room for", a["model"], a["why"])
                continue
            _, x, z, i, k0 = best
            if a.get("face") == "water":
                yy, xx = np.mgrid[max(0, i - 12):i + 13, max(0, k0 - 12):k0 + 13]
                low = near[yy, xx] < -0.3
                to = (xx[low].mean() * cell - x, yy[low].mean() * cell - z) if low.any() else (-1, 0)
            else:
                d = lines - (x, z)
                to = d[np.hypot(*d.T).argmin()]
            if house:
                level = float(near[i - 1:i + 2, k0 - 1:k0 + 2].mean())
                for ii in range(i - 4, i + 5):
                    for kk in range(k0 - 4, k0 + 5):
                        px, pz = kk * cell, ii * cell
                        w = float(1 - smooth(7, 16, np.hypot(px - x, pz - z))) * float(smooth(4, 9, np.hypot(*(lines - (px, pz)).T).min()))
                        near[ii, kk] += (level - near[ii, kk]) * w
                        if np.hypot(px - x, pz - z) < 16 and classes[cover[ii, kk]] in ("birch wood", "spruce wood"):
                            cover[ii, kk] = classes.index("meadow")
            out.append({"model": a["model"], "x": round(float(x), 1), "z": round(float(z), 1), "yaw": round(float(np.arctan2(to[0], to[1])), 3),
                        "scale": a.get("scale", 1.0), "house": bool(house)})
    return out


def clear_meadows(cover, classes, cell, asked):
    """Woods people have cleared: a strip along a line, its edges ragged."""
    wood = [classes.index(c) for c in ("birch wood", "spruce wood")]
    zz, xx = np.mgrid[0:cover.shape[0], 0:cover.shape[1]] * cell
    for m in asked:
        a, b = np.array(m["from"], float), np.array(m["to"], float)
        t = np.clip(((xx - a[0]) * (b[0] - a[0]) + (zz - a[1]) * (b[1] - a[1])) / ((b - a) ** 2).sum(), 0, 1)
        away = np.hypot(xx - a[0] - t * (b[0] - a[0]), zz - a[1] - t * (b[1] - a[1]))
        edge = m["half"] * (0.75 + 0.5 * value_noise(xx / 22, zz / 22, 41))
        cover[(away < edge) & np.isin(cover, wood)] = classes.index("meadow")


def step_fall(near, cell, river, trails, asked):
    """The river's fall made a real one. A map drawn every 5 m gives a river
    that falls hard a steep even bed; here the bed is held up behind a band of
    hard rock and let down below it, so that it drops over the edge there. The river's half of the gorge floor moves with it, the ground the
    trails are on doesn't. Returns where along the river it goes over, and
    where it lands."""
    xy = river[:, :2]
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    fine_s = np.arange(0, s[-1], 1.0)
    fine = np.stack([np.interp(fine_s, s, xy[:, k]) for k in (0, 1)], 1)
    lip = float(np.argmin(np.hypot(*(fine - np.array(asked["near"])).T)))
    foot = lip + asked["run"]
    up, down = asked["up"], asked["down"]  # (how far the bed is raised at the lip, and sunk at the foot)
    nz, nx = near.shape
    x0, x1 = fine[int(max(0, lip - 400)):int(foot + 400), 0].min() - 80, fine[int(max(0, lip - 400)):int(foot + 400), 0].max() + 80
    z0, z1 = fine[int(max(0, lip - 400)):int(foot + 400), 1].min() - 80, fine[int(max(0, lip - 400)):int(foot + 400), 1].max() + 80
    paths = np.vstack([t[:, :2] for t in trails])
    for iz in range(max(0, int(z0 / cell)), min(nz, int(z1 / cell) + 1)):
        for ix in range(max(0, int(x0 / cell)), min(nx, int(x1 / cell) + 1)):
            p = np.array([ix * cell, iz * cell])
            d = np.hypot(*(fine - p).T)
            at = float(np.argmin(d))
            w = (1 - smooth(16, 60, d.min())) * smooth(8, 34, np.hypot(*(paths - p).T).min())
            if at < lip:
                by = up * smooth(lip - asked["back"], lip, at)
            elif at > foot:
                by = -down * (1 - smooth(foot, foot + asked["back"], at))
            else:
                by = up - (up + down) * (at - lip) / (foot - lip)
            near[iz, ix] += by * w
    return fine, int(lip), int(round(foot))


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    j = json.loads((src / "place.json").read_text())
    g = j["height"]
    near = np.asarray(Image.open(src / g["file"])).astype(np.float64) * g["y_per_unit"] + g["y_at_zero"]
    cover = np.array(Image.open(src / j["cover"]["file"])).astype(np.int64)
    nz, nx = near.shape
    cell = g["cell_m"]
    asked = json.loads(Path(sys.argv[3]).read_text())
    course = np.array(j["water"]["river"]["line"], dtype=np.float64)
    over = []  # (each fall's lip and foot along the river, upstream first)
    for f in asked["falls"]:
        fine, lip, foot = step_fall(near, cell, course, [np.array(t["polyline"], dtype=np.float64) for t in j["trails"]], f)
        over.append((lip, foot))
    clear_meadows(cover, j["cover"]["classes"], cell, asked["meadows"])
    things = put_things(asked["things"], near, cover, j["cover"]["classes"], cell,
                        [np.array(t["polyline"], dtype=np.float64) for t in j["trails"]], np.array(j["water"]["river"]["line"], dtype=np.float64))
    wide, deep = (nx - 1) * cell, (nz - 1) * cell

    # Beyond the map.
    fx = np.arange(-FAR_REACH, wide + FAR_REACH + 1, FAR_CELL)
    fz = np.arange(-FAR_REACH, deep + FAR_REACH + 1, FAR_CELL)
    X, Z = np.meshgrid(fx, fz)
    cx, cz = np.clip(X, 0, wide), np.clip(Z, 0, deep)
    edge = near[np.rint(cz / cell).astype(int), np.rint(cx / cell).astype(int)]
    away = np.hypot(X - cx, Z - cz)
    # The shore, carried on from where it leaves the map.
    shore = np.array([(row > 0).argmax() * cell for row in near])
    coast = shore[np.rint(cz / cell).astype(int)] + 260 * (value_noise(Z / 900, Z * 0, 77) - 0.5) * smooth(0, 900, away)
    inland = np.maximum(X - coast, coast - FJORD - X)  # metres from the water, either shore
    # (The fells near the map no higher than its own mountain, rising inland;
    # the far shore of the fjord a tall wall.)
    rise = np.where(X < coast - FJORD, 1.0, smooth(1200, 5000, away))
    top = 280 + (190 + 430 * rise) * fells(X, Z, 5)
    land = top * (1 - np.exp(-np.maximum(inland, 0) / 420.0))
    made = np.where(inland > 0, land, np.maximum(-70, inland * 0.6))
    far = edge + (made - edge) * smooth(0, 700, away)

    base = float(np.floor(min(near.min(), far.min()) - 1))
    scale = 65535.0 / (max(near.max(), far.max()) + 1 - base)
    scale = float(np.floor(scale))

    def pack(a, name):
        np.clip(np.rint((a - base) * scale), 0, 65535).astype("<u2").tofile(out / name)

    pack(near, "near.r16")
    pack(far, "far.r16")
    cover.astype("<u2").tofile(out / "cover.r16")

    # Each trail with the ones before and after it on its ends (the first a
    # rider would come from and go on to), so that it runs through the
    # junctions rather than stopping at them.
    run = 220.0
    lines = {t["id"]: np.array(t["polyline"], dtype=np.float64) for t in j["trails"]}
    before = {t["id"]: next((u["id"] for u in j["trails"] if u["to"] == t["from"]), None) for t in j["trails"]}
    after = {t["id"]: next((u["id"] for u in j["trails"] if u["from"] == t["to"]), None) for t in j["trails"]}

    def along(p):
        return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))])

    trails = {}
    for t in j["trails"]:
        xy = lines[t["id"]]
        whole = along(xy)[-1]
        lead = lines[before[t["id"]]]
        lead = lead[along(lead) > along(lead)[-1] - run]
        tail = lines[after[t["id"]]]
        tail = tail[along(tail) < run]
        start = along(np.vstack([lead[:-1], xy[:1]]))[-1]
        xy = np.vstack([lead[:-1], xy, tail[1:]])
        # Every 2 m along it.
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy[:, :2], axis=0).T))])
        at = np.arange(0, s[-1], 2.0)
        cols = [np.interp(at, s, xy[:, k]) for k in range(3)]
        trails[t["id"]] = {
            "name": t["name"],
            "start": round(float(start), 1),
            "end": round(float(start + whole), 1),
            "step": 2.0,
            "xz": [[round(float(a), 2), round(float(b), 2)] for a, b in zip(cols[0], cols[1])],
            "y": [round(float(y), 2) for y in cols[2]],
            "bridges": [[round(float(start + a), 1), round(float(start + b), 1)] for a, b in t["bridge_spans_m"]],
        }
    river = j["water"]["river"]

    def dots(a):
        return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in a]

    starts, ends = [0] + [b for _, b in over], [a for a, _ in over] + [len(fine) - 1]
    reaches = [dots(np.vstack([fine[a:b:4], fine[b : b + 1]])) for a, b in zip(starts, ends)]

    streams = [{"line": s["line"]} for s in j["water"]["streams"] if len(s["line"]) > 6]
    place = {
        "id": j["id"],
        "name": j["name"],
        "invented": True,
        "credit": "",
        "frame": j["frame"],
        "base": base,
        "scale": scale,
        "data_cell": cell,
        "sea": j["water"]["sea_level"],
        "lake": round(j["water"]["tarn"]["level"] - 0.35, 2),  # (as the river's water stands where it leaves)
        "near": {"x": g["x0"], "z": g["z0"], "cell": cell, "nx": nx, "nz": nz},
        "far": {"x": float(fx[0]), "z": float(fz[0]), "cell": FAR_CELL, "nx": len(fx), "nz": len(fz)},
        "cover": j["cover"]["classes"],
        "trails": trails,
        "things": things,
        "features": {
            # (Down to each fall, and on from its foot.)
            "river": [{"name": river["name"], "half": river["half_width_m"], "line": pts} for pts in reaches],
            "fall": [{"name": f["name"], "half": f["half"], "line": dots(fine[a : b + 1])} for f, (a, b) in zip(asked["falls"], over)],
            "stream": streams,
        },
    }
    (out / "place.json").write_text(json.dumps(place, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(out, "near", near.shape, "far", far.shape, "base", base, "scale", scale)


if __name__ == "__main__":
    main()
