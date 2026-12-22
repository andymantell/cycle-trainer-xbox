"""A small mesh kit for the rider and bike parts (tools/rider/build_rider.py).

Everything is a grid of points (a lofted tube, a lathe, a blob) or a flat
piece (a box, a card), collected per colour zone as triangles with their
own normals and texture coordinates, and written straight to a .glb in the
game's textured-model format: one mesh, a primitive per atlas and colour, every
material named "plant:<atlas>" (the atlas of the region it is textured from), no node transform, no images, no tangents.
Game axes throughout: X forward, Y up, Z to the rider's right. Metres.
"""
import json
import math
import struct

import numpy as np


def rgb(h):
    """'#rrggbb' or (r, g, b) -> an sRGB tuple of ints."""
    if isinstance(h, str):
        h = h.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    return tuple(int(v) for v in h)


def shade(c, f):
    """As the game's shade(): each sRGB channel times f, rounded."""
    return tuple(min(255, max(0, int(math.floor(v * f + 0.5)))) for v in rgb(c))


def to_linear(v):
    s = v / 255.0
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


def norm(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def catmull(pts, m):
    """Resample rows of pts (k, d) to m rows through a Catmull-Rom spline.
    Returns the new rows and each one's parameter (0 .. k-1)."""
    pts = np.asarray(pts, float)
    k = len(pts)
    if k < 3:
        s = np.linspace(0, k - 1, m)
        i = np.minimum(s.astype(int), k - 2)
        t = (s - i)[:, None]
        return pts[i] * (1 - t) + pts[i + 1] * t, s
    ext = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    s = np.linspace(0, k - 1, m)
    i = np.minimum(s.astype(int), k - 2)
    t = (s - i)[:, None]
    p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
    out = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
    return out, s


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


class Region:
    """A rectangle of an atlas, in UV (0..1, v down the image), and how many
    metres one copy of it should span on a surface (tile) if it repeats."""

    def __init__(self, u0, v0, u1, v1, tile=None, atlas=None):
        self.u0, self.v0, self.u1, self.v1, self.tile, self.atlas = u0, v0, u1, v1, tile, atlas

    def map(self, uv):
        uv = np.asarray(uv, float)
        out = np.empty_like(uv)
        out[..., 0] = self.u0 + np.clip(uv[..., 0], 0, 1) * (self.u1 - self.u0)
        out[..., 1] = self.v0 + np.clip(uv[..., 1], 0, 1) * (self.v1 - self.v0)
        return out


class Part:
    def __init__(self, name, atlas):
        self.name, self.atlas = name, atlas
        self.prims = {}

    # ------------------------------------------------------------ raw
    def _add(self, colour, P, N, T, region=None):
        colour = rgb(colour)
        atlas = (region.atlas if region is not None and region.atlas else self.atlas)
        d = self.prims.setdefault((atlas, colour), ([], [], []))
        P = np.array(P, float).reshape(-1, 3, 3)
        N = np.array(N, float).reshape(-1, 3, 3)
        T = np.array(T, float).reshape(-1, 3, 2)
        # wind each triangle the way its normals face
        back = np.sum(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * N.sum(1), axis=1) < 0
        for a in (P, N, T):
            a[back] = a[back][:, [0, 2, 1]]
        d[0].append(P)
        d[1].append(N)
        d[2].append(T)

    def triangles(self):
        return sum(len(a) for d in self.prims.values() for a in d[0])

    def bounds(self):
        P = np.vstack([a.reshape(-1, 3) for d in self.prims.values() for a in d[0]])
        return P.min(0), P.max(0)

    def colours(self):
        return sorted({c for _, c in self.prims.keys()})

    # ------------------------------------------------------------ grids
    def grid(self, P, colour, region, wrap=False, uv=None, urep=1.0, vrep=1.0, flip=None, flat=False, normals=None):
        """A grid of points P (rows, cols, 3) as quads. wrap: the last column
        joins the first. colour: a colour, or f(i, j, centre) -> colour or
        None (leave the quad out). uv: (rows, cols + wrap, 2) within the
        region, or made from the grid: u across the columns, v down the rows,
        repeating urep and vrep times. normals: the points' own, where the
        grid's are not wanted (a surface shaded into its neighbour)."""
        P = np.asarray(P, float)
        R, C = P.shape[:2]
        Cq = C if wrap else C - 1
        jn = (np.arange(Cq) + 1) % C
        a, b, c, d = P[:-1, :Cq], P[:-1, jn], P[1:, jn], P[1:, :Cq]
        fn = np.cross(c - a, d - b)                      # (R-1, Cq, 3), area weighted
        N = np.zeros_like(P)
        for (ri, ci) in ((slice(0, R - 1), np.arange(Cq)), (slice(0, R - 1), jn), (slice(1, R), jn), (slice(1, R), np.arange(Cq))):
            np.add.at(N, (np.arange(R)[ri][:, None], ci[None, :]), fn)
        # A row drawn to a point (a pole) shares one normal.
        for i in range(R):
            if np.abs(P[i] - P[i, :1]).max() < 1e-7:
                N[i] = N[i].sum(0)
        N = norm(N)
        if flip is None:
            flip = float(np.sum(N * (P - P.reshape(-1, 3).mean(0)))) < 0
        if flip:
            N, fn = -N, -fn
        if normals is not None:
            N = norm(np.asarray(normals, float))
        if uv is None:
            def cells(n, rep):
                if rep <= 1.0:
                    return np.arange(n) / n * rep, np.arange(1, n + 1) / n * rep
                k = max(1, int(round(n / rep)))
                lo = (np.arange(n) % k) / k
                return lo, lo + 1.0 / k
            ul, ur = cells(Cq, urep)
            vt, vb = cells(R - 1, vrep)
        fcol = colour if callable(colour) else None
        Ps, Ns, Ts, by = [], [], [], {}
        for i in range(R - 1):
            for j in range(Cq):
                j1 = jn[j]
                col = fcol(i, j, (P[i, j] + P[i, j1] + P[i + 1, j1] + P[i + 1, j]) / 4) if fcol else colour
                if col is None:
                    continue
                q = [(i, j), (i, j1), (i + 1, j1), (i + 1, j)]
                if uv is None:
                    t = [(ul[j], vt[i]), (ur[j], vt[i]), (ur[j], vb[i]), (ul[j], vb[i])]
                else:
                    t = [uv[i, j], uv[i, j + 1], uv[i + 1, j + 1], uv[i + 1, j]]
                t = region.map(np.array(t))
                pp = np.array([P[x] for x in q])
                nn = np.array([N[x] for x in q]) if not flat else np.tile(norm(fn[i, j]), (4, 1))
                bucket = by.setdefault(rgb(col), ([], [], []))
                for tri in ((0, 1, 2), (0, 2, 3)):
                    p3 = pp[list(tri)]
                    if np.linalg.norm(np.cross(p3[1] - p3[0], p3[2] - p3[0])) < 1e-10:
                        continue
                    bucket[0].append(p3)
                    bucket[1].append(nn[list(tri)])
                    bucket[2].append(t[list(tri)])
        for col, (p, n, t) in by.items():
            if p:
                self._add(col, p, n, t, region)

    def tube(self, path, radii, colour, region, n=10, up=(0, 0, 1), rings=None, exp=2.0, section=None, theta0=0.0,
             caps=(None, None), urep=None, vrep=None, uv_v=None, twist=None):
        """A loft along path. radii: one number, or per point a number or a
        pair (ra, rb): rb along `up` (made square to the path), ra along the
        other axis. exp: 2 is an ellipse, more is squarer. colour: a colour
        or f(s, a, centre) with s the place along the given points (0 ..
        len-1) and a the way round (0..1). caps: None, 'flat' or 'round' for
        each end. With a region that tiles, the texture repeats to its scale."""
        path = np.asarray(path, float)
        k = len(path)
        if np.isscalar(radii):
            radii = [radii] * k
        rad = np.array([(r, r) if np.isscalar(r) else r for r in radii], float)
        if rings:
            both, s = catmull(np.hstack([path, rad]), rings)
            path, rad = both[:, :3], np.maximum(both[:, 3:], 1e-5)
        else:
            s = np.arange(k, dtype=float)
        tan = norm(np.gradient(path, axis=0))
        # round caps: more rings, drawn in to a point
        def cap(end):
            i = 0 if end == 0 else len(path) - 1
            sign = -1.0 if end == 0 else 1.0
            r = rad[i].min()
            ps, rs = [], []
            for ph in (30, 60, 90):
                ph = math.radians(ph)
                ps.append(path[i] + sign * tan[i] * r * math.sin(ph))
                rs.append(rad[i] * max(math.cos(ph), 0.0))
            return np.array(ps), np.array(rs), np.tile(tan[i], (3, 1)), np.full(3, s[i])
        if caps[0] == "round":
            ps, rs, ts, ss = cap(0)
            path, rad, tan, s = np.vstack([ps[::-1], path]), np.vstack([rs[::-1], rad]), np.vstack([ts, tan]), np.hstack([ss, s])
        if caps[1] == "round":
            ps, rs, ts, ss = cap(1)
            path, rad, tan, s = np.vstack([path, ps]), np.vstack([rad, rs]), np.vstack([tan, ts]), np.hstack([s, ss])
        upv = np.asarray(up, float)
        b = upv[None, :] - np.sum(tan * upv, axis=1, keepdims=True) * tan
        b = norm(b)
        a = np.cross(b, tan)
        th = theta0 + 2 * math.pi * np.arange(n) / n
        if section is not None:
            cx, cy = section(th)
        else:
            cx = np.sign(np.cos(th)) * np.abs(np.cos(th)) ** (2.0 / exp)
            cy = np.sign(np.sin(th)) * np.abs(np.sin(th)) ** (2.0 / exp)
        if twist is not None:
            tw = np.interp(s, np.arange(k), twist)
            a, b = (a * np.cos(tw)[:, None] + b * np.sin(tw)[:, None]), (b * np.cos(tw)[:, None] - a * np.sin(tw)[:, None])
        P = (path[:, None, :] + a[:, None, :] * (rad[:, 0, None] * cx[None, :])[..., None]
             + b[:, None, :] * (rad[:, 1, None] * cy[None, :])[..., None])
        R = len(path)
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        length = float(seg.sum())
        circ = float(np.mean(np.linalg.norm(np.roll(P, -1, 1) - P, axis=2).sum(1)))
        if region.tile:
            urep = circ / region.tile if urep is None else urep
            vrep = length / region.tile if vrep is None else vrep
        uv = None
        if (vrep is None or vrep <= 1.0) and (urep is None or urep <= 1.0):
            # v by distance along the path, so the texture does not stretch
            v = np.hstack([0, np.cumsum(seg)]) / max(length, 1e-9) * (vrep or 1.0)
            if uv_v is not None:
                v = np.interp(s, np.arange(len(uv_v)), uv_v)
            u = np.arange(n + 1) / n * (urep or 1.0)
            uv = np.stack(np.broadcast_arrays(u[None, :], v[:, None]), axis=-1)
        fcol = None
        if callable(colour):
            def fcol(i, j, centre):
                return colour((s[i] + s[i + 1]) / 2, (j + 0.5) / n, centre)
        self.grid(P, fcol or colour, region, wrap=True, uv=uv, urep=urep or 1.0, vrep=vrep or 1.0, flip=None)
        for end, kind in enumerate(caps):
            if kind == "flat":
                i = 0 if end == 0 else R - 1
                col = colour(s[i], 0.0, path[i]) if callable(colour) else colour
                if col is not None:
                    self.fan(path[i], P[i], (-tan[i] if end == 0 else tan[i]), col, region)
        return P

    def fan(self, centre, ring, normal, colour, region):
        ring = np.asarray(ring, float)
        n = len(ring)
        ang = 2 * math.pi * np.arange(n) / n
        t = np.stack([0.5 + 0.2 * np.cos(ang), 0.5 + 0.2 * np.sin(ang)], axis=1)
        if region.tile:
            t = 0.5 + (t - 0.5) * min(1.0, np.linalg.norm(ring[0] - centre) * 5 / region.tile)
        t = region.map(t)
        tc = region.map(np.array([0.5, 0.5]))
        P = [[centre, ring[i], ring[(i + 1) % n]] for i in range(n)]
        T = [[tc, t[i], t[(i + 1) % n]] for i in range(n)]
        N = np.tile(norm(normal), (n, 3, 1))
        self._add(colour, P, N, T, region)

    def revolve(self, profile, colour, region, n=24, centre=(0, 0, 0), axis="z", urep=None, vrep=None, phase=0.0, flip=None,
                arc=None):
        """Turn a profile of (radius, along the axis) points about an axis
        through centre. colour: a colour or f(i, a, centre): i the profile's
        segment, a the way round (0..1). u goes round, v along the profile."""
        prof = np.asarray(profile, float)
        full = arc is None
        cols = n if full else n + 1
        th = phase + (2 * math.pi if full else arc) * np.arange(cols) / n
        c, s = np.cos(th), np.sin(th)
        r, h = prof[:, 0][:, None], prof[:, 1][:, None]
        if axis == "z":
            P = np.stack([r * c, r * s, h + 0 * c], axis=-1)
        elif axis == "y":
            P = np.stack([r * c, h + 0 * c, r * s], axis=-1)
        else:
            P = np.stack([h + 0 * c, r * c, r * s], axis=-1)
        P = P + np.asarray(centre, float)
        if region.tile:
            rm = float(np.abs(prof[:, 0]).mean())
            urep = (2 * math.pi * rm / region.tile) if urep is None else urep
            ln = float(np.linalg.norm(np.diff(prof, axis=0), axis=1).sum())
            vrep = ln / region.tile if vrep is None else vrep
        fcol = None
        if callable(colour):
            def fcol(i, j, cen):
                return colour(i, (j + 0.5) / n, cen)
        self.grid(P, fcol or colour, region, wrap=full, urep=urep or 1.0, vrep=vrep or 1.0, flip=flip)
        return P

    def blob(self, centre, radii, colour, region, nu=12, nv=8, rot=None, deform=None, lat=(0.0, 180.0), uvfn=None, urep=None,
             vrep=None, theta0=0.0):
        """An ellipsoid with its poles on the local Y axis, from lat[0] (0 =
        the top) down to lat[1] degrees. deform(unit points) -> unit points.
        colour: a colour or f(unit point, centre of the quad).
        uvfn(unit points) -> uv in the region."""
        ph = np.radians(np.linspace(lat[0], lat[1], nv + 1))[:, None]
        th = (theta0 + 2 * math.pi * np.arange(nu) / nu)[None, :]
        U = np.stack([np.sin(ph) * np.cos(th), np.cos(ph) + 0 * th, np.sin(ph) * np.sin(th)], axis=-1)
        if deform:
            U = deform(U)
        L = U * np.asarray(radii, float)
        if rot is not None:
            L = L @ np.asarray(rot).T
        P = L + np.asarray(centre, float)
        uv = None
        if uvfn:
            Uw = np.concatenate([U, U[:, :1]], axis=1)
            uv = uvfn(Uw)
        elif region.tile:
            r = float(np.mean(radii))
            urep = 2 * math.pi * r / region.tile if urep is None else urep
            vrep = math.pi * r * (lat[1] - lat[0]) / 180 / region.tile if vrep is None else vrep
        fcol = None
        if callable(colour):
            def fcol(i, j, cen):
                u = (U[i, j] + U[i, (j + 1) % nu] + U[i + 1, (j + 1) % nu] + U[i + 1, j]) / 4
                return colour(u, cen)
        self.grid(P, fcol or colour, region, wrap=True, uv=uv, urep=urep or 1.0, vrep=vrep or 1.0)
        return P

    def box(self, centre, size, colour, region, rot=None, taper=(1.0, 1.0), skip=()):
        """A box; taper narrows its top (+Y) face in x and z. skip: faces to
        leave out, of '+x', '-x', '+y', '-y', '+z', '-z'."""
        hx, hy, hz = np.asarray(size, float) / 2
        tx, tz = taper
        c = np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz],
                      [-hx * tx, hy, -hz * tz], [hx * tx, hy, -hz * tz], [hx * tx, hy, hz * tz], [-hx * tx, hy, hz * tz]])
        if rot is not None:
            c = c @ np.asarray(rot).T
        c = c + np.asarray(centre, float)
        faces = {"-y": (0, 1, 2, 3), "+y": (7, 6, 5, 4), "-z": (0, 4, 5, 1), "+z": (3, 2, 6, 7), "-x": (0, 3, 7, 4), "+x": (1, 5, 6, 2)}
        mid = c.mean(0)
        for name, f in faces.items():
            if name in skip:
                continue
            q = c[list(f)]
            self.quad(q, colour, region, outward=q.mean(0) - mid)

    def quad(self, q, colour, region, outward=None, uv=None, double=False):
        """Four corners in order round the quad. uv within the region (the
        default is all of it, or its scale if it tiles)."""
        q = np.asarray(q, float)
        n = norm(np.cross(q[2] - q[0], q[3] - q[1]))
        if outward is not None and np.dot(n, outward) < 0:
            n = -n
        if uv is None:
            w = np.linalg.norm(q[1] - q[0])
            h = np.linalg.norm(q[3] - q[0])
            fu = min(1.0, w / region.tile) if region.tile else 1.0
            fv = min(1.0, h / region.tile) if region.tile else 1.0
            uv = [(0, 0), (fu, 0), (fu, fv), (0, fv)]
        t = region.map(np.array(uv, float))
        for nn in ([n, -n] if double else [n]):
            self._add(colour, [q[[0, 1, 2]], q[[0, 2, 3]]], np.tile(nn, (2, 3, 1)), [t[[0, 1, 2]], t[[0, 2, 3]]], region)

    # ------------------------------------------------------------ output
    def write(self, path):
        prims, accessors, views, materials = [], [], [], []
        blob = bytearray()

        def view(data, target):
            while len(blob) % 4:
                blob.append(0)
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
            blob.extend(data)
            return len(views) - 1

        for atlas, colour in sorted(self.prims.keys()):
            Pl, Nl, Tl = self.prims[(atlas, colour)]
            P = np.vstack(Pl).reshape(-1, 3)
            N = norm(np.vstack(Nl).reshape(-1, 3))
            T = np.clip(np.vstack(Tl).reshape(-1, 2), 0.0, 1.0)
            allv = np.hstack([np.round(P, 5), np.round(N, 3), np.round(T, 5)])
            uniq, first, inv = np.unique(allv, axis=0, return_index=True, return_inverse=True)
            inv = inv.reshape(-1)
            P, N, T = P[first].astype("<f4"), N[first].astype("<f4"), T[first].astype("<f4")
            big = len(P) > 65535
            idx = inv.astype("<u4" if big else "<u2")
            a0 = len(accessors)
            accessors.append({"bufferView": view(P.tobytes(), 34962), "componentType": 5126, "count": len(P), "type": "VEC3",
                              "min": [float(v) for v in P.min(0)], "max": [float(v) for v in P.max(0)]})
            accessors.append({"bufferView": view(N.tobytes(), 34962), "componentType": 5126, "count": len(N), "type": "VEC3"})
            accessors.append({"bufferView": view(T.tobytes(), 34962), "componentType": 5126, "count": len(T), "type": "VEC2"})
            accessors.append({"bufferView": view(idx.tobytes(), 34963), "componentType": 5125 if big else 5123, "count": len(idx),
                              "type": "SCALAR"})
            materials.append({"name": "plant:" + atlas,
                              "pbrMetallicRoughness": {"baseColorFactor": [to_linear(colour[0]), to_linear(colour[1]),
                                                                           to_linear(colour[2]), 1.0],
                                                       "metallicFactor": 0.0, "roughnessFactor": 0.7}})
            prims.append({"attributes": {"POSITION": a0, "NORMAL": a0 + 1, "TEXCOORD_0": a0 + 2}, "indices": a0 + 3,
                          "material": len(materials) - 1, "mode": 4})
        while len(blob) % 4:
            blob.append(0)
        doc = {"asset": {"version": "2.0", "generator": "tools/rider/build_rider.py"}, "scene": 0, "scenes": [{"nodes": [0]}],
               "nodes": [{"mesh": 0, "name": self.name}], "meshes": [{"name": self.name, "primitives": prims}],
               "materials": materials, "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
            f.write(struct.pack("<II", len(js), 0x4E4F534A))
            f.write(js)
            f.write(struct.pack("<II", len(blob), 0x004E4942))
            f.write(bytes(blob))


def read_glb(path):
    """Bounds, triangle count and sRGB material colours of a .glb."""
    d = open(path, "rb").read()
    jl = struct.unpack_from("<I", d, 12)[0]
    j = json.loads(d[20:20 + jl])
    b = d[20 + jl + 8:]
    lo, hi, tris = np.full(3, 1e9), np.full(3, -1e9), 0
    for m in j["meshes"]:
        for p in m["primitives"]:
            a = j["accessors"][p["attributes"]["POSITION"]]
            bv = j["bufferViews"][a["bufferView"]]
            P = np.frombuffer(b, "<f4", a["count"] * 3, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, 3)
            lo, hi = np.minimum(lo, P.min(0)), np.maximum(hi, P.max(0))
            tris += (j["accessors"][p["indices"]]["count"] if "indices" in p else a["count"]) // 3

    def s(l):
        return int(round(255 * (l * 12.92 if l <= 0.0031308 else 1.055 * l ** (1 / 2.4) - 0.055)))
    cols = [tuple(s(c) for c in m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1])[:3]) for m in j.get("materials", [])]
    return lo, hi, tris, cols, j
