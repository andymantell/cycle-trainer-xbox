# build_place.py - a real place for the game: the land's heights from open survey data and the
# trail, woods, water, walls and tors from OpenStreetMap, cut down to what a stage needs and
# written under game/places/<id>/ (see game/core/place.h for how the game reads it).
#
# Run (Python 3.11+, numpy and pyproj; tifffile, scipy and scikit-image too for lidar GeoTIFFs
# and boundaries traced from them):
#
#     python3 -I tools/places/build_place.py tools/places/lustleigh_cleave.json
#
# The recipe (tools/places/<id>.json) names the place, the waypoints the trail is routed through
# and the data to build from:
#
#   "osm":      an OpenStreetMap .osm extract covering the place (fetched with the OSM API's
#               /api/0.6/map?bbox=... if the file is missing; the API serves up to 0.25 square
#               degrees, plenty for a ride of a few kilometres).
#   "lidar":    a folder of Environment Agency LIDAR Composite DTM tiles (1 m or 2 m, GeoTIFF or
#               ESRI ASCII grid, British National Grid). Optional: where it doesn't reach, or
#               if there is none, the land comes from OS Terrain 50.
#   "terrain50": a folder of OS Terrain 50 ASCII grid tiles (sx78.asc and so on: the 10 km
#               squares round the place). Always needed: it carries the land out to the horizon.
#
# Data and licences (all open; the game shows "credit_line" where the route is picked):
#   - Environment Agency LIDAR Composite DTM: Open Government Licence v3.0.
#     "© Environment Agency copyright and/or database right 2022. All rights reserved."
#   - OS Terrain 50: OS OpenData, Open Government Licence v3.0.
#     "Contains OS data © Crown copyright and database right 2026."
#   - OpenStreetMap: Open Database Licence (ODbL) 1.0. "© OpenStreetMap contributors".
#     The game uses it as a Produced Work (shapes in a 3D scene); the extract written here is a
#     Derivative Database and so is itself under the ODbL (place.json says so).
#
# The trail is routed only along ways a bike may legally use in England: bridleways, byways,
# restricted byways, tracks and lanes, and paths tagged for bicycles. Public footpaths are never
# used (cycling on them isn't a right).
#
# Output (game/places/<id>/):
#   place.json  the trail (every 2 m, x/z metres from the origin), what it passes (named tors,
#               bridges, hamlets), and the map features near it (woods, scrub, heath, fields,
#               streams and rivers, hedges, walls, lanes and tracks, buildings), all in the place's own frame
#   near.r16    the land round the trail, every `near_cell` metres (little-endian uint16, metres
#               = base + value / 32)
#   far.r16     the country round about, every 50 m out to `far_reach` metres
#
# The place's frame: x metres east and z metres SOUTH of the origin (the game's +z is the rider's
# right when riding east), y metres above sea level (Ordnance Datum Newlyn).
import json
import math
import os
import sys
import heapq
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TO_BNG = Transformer.from_crs(4326, 27700, always_xy=True)
SCALE = 32.0  # r16 steps per metre (3 cm), range 2048 m above the base


# --- heights -----------------------------------------------------------------------------------

class Grid:
    """A raster in British National Grid: z[row, col], row 0 the northern edge."""

    def __init__(self, x0, ytop, cell, z):
        self.x0, self.ytop, self.cell, self.z = x0, ytop, cell, z

    def sample(self, e, n):
        """Bilinear at (easting, northing) arrays; NaN outside or over missing data."""
        c = (np.asarray(e, float) - self.x0) / self.cell - 0.5
        r = (self.ytop - np.asarray(n, float)) / self.cell - 0.5
        h, w = self.z.shape
        ok = (c >= 0) & (r >= 0) & (c <= w - 1.001) & (r <= h - 1.001)
        c = np.clip(c, 0, w - 1.001)
        r = np.clip(r, 0, h - 1.001)
        c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
        fc, fr = c - c0, r - r0
        z = self.z
        v = (z[r0, c0] * (1 - fc) * (1 - fr) + z[r0, c0 + 1] * fc * (1 - fr) +
             z[r0 + 1, c0] * (1 - fc) * fr + z[r0 + 1, c0 + 1] * fc * fr)
        return np.where(ok, v, np.nan)


def read_asc(path):
    with open(path) as f:
        head = {}
        for _ in range(6):
            pos = f.tell()
            line = f.readline().split()
            if line[0].lower() in ('ncols', 'nrows', 'xllcorner', 'yllcorner', 'xllcenter', 'yllcenter', 'cellsize', 'nodata_value'):
                head[line[0].lower()] = float(line[1])
            else:
                f.seek(pos)
                break
        z = np.loadtxt(f, dtype=np.float32)
    cell = head['cellsize']
    x0 = head.get('xllcorner', head.get('xllcenter', 0) - cell / 2)
    y0 = head.get('yllcorner', head.get('yllcenter', 0) - cell / 2)
    if 'nodata_value' in head:
        z[z == head['nodata_value']] = np.nan
    return Grid(x0, y0 + z.shape[0] * cell, cell, z)


def read_tif(path):
    import tifffile
    with tifffile.TiffFile(path) as t:
        page = t.pages[0]
        z = page.asarray().astype(np.float32)
        tags = page.tags
        scale = tags['ModelPixelScaleTag'].value
        tie = tags['ModelTiepointTag'].value
        nodata = tags.get('GDAL_NODATA')
    if nodata is not None:
        z[z == float(nodata.value)] = np.nan
    z[z < -1000] = np.nan
    return Grid(tie[3] - tie[0] * scale[0], tie[4] + tie[1] * scale[1], scale[0], z)


def mosaic(grids):
    """One grid over several tiles of the same cell size."""
    cell = grids[0].cell
    x0 = min(g.x0 for g in grids)
    ytop = max(g.ytop for g in grids)
    x1 = max(g.x0 + g.z.shape[1] * g.cell for g in grids)
    y1 = min(g.ytop - g.z.shape[0] * g.cell for g in grids)
    out = np.full((int(round((ytop - y1) / cell)), int(round((x1 - x0) / cell))), np.nan, np.float32)
    for g in grids:
        r, c = int(round((ytop - g.ytop) / cell)), int(round((g.x0 - x0) / cell))
        h, w = g.z.shape
        tile = out[r:r + h, c:c + w]
        np.copyto(tile, g.z[:tile.shape[0], :tile.shape[1]], where=~np.isnan(g.z[:tile.shape[0], :tile.shape[1]]))
    return Grid(x0, ytop, cell, out)


def load_folder(folder):
    grids = []
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if name.lower().endswith('.asc'):
            grids.append(read_asc(p))
        elif name.lower().endswith(('.tif', '.tiff')):
            grids.append(read_tif(p))
    if not grids:
        return None
    by_cell = {}
    for g in grids:
        by_cell.setdefault(g.cell, []).append(g)
    finest = min(by_cell)
    return mosaic(by_cell[finest])


# --- OpenStreetMap -------------------------------------------------------------------------------

def fetch_osm(path, bbox):
    w, s, e, n = bbox
    url = f'https://api.openstreetmap.org/api/0.6/map?bbox={w},{s},{e},{n}'
    print('fetching', url)
    req = urllib.request.Request(url, headers={'User-Agent': 'trailhead-place-builder/1.0'})
    with urllib.request.urlopen(req, timeout=120) as r, open(path, 'wb') as f:
        f.write(r.read())


def bike_ok(tg):
    """A way a bike may ride in England (rights of way and lanes; never a public footpath)."""
    hw = tg.get('highway')
    des = tg.get('designation', '')
    if not hw or hw in ('motorway', 'trunk', 'primary', 'footway', 'steps', 'pedestrian', 'construction', 'proposed'):
        return False
    if tg.get('bicycle') in ('no', 'dismount'):
        return False
    if 'footpath' in des:
        return tg.get('bicycle') in ('yes', 'designated', 'permissive')
    if hw == 'path':
        return 'bridleway' in des or 'byway' in des or tg.get('bicycle') in ('yes', 'designated', 'permissive') or \
            'bridleway' in tg.get('name', '').lower()
    return True


class Osm:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.nodes = {}
        self.node_tags = {}
        for n in root.iter('node'):
            e, no = TO_BNG.transform(float(n.get('lon')), float(n.get('lat')))
            self.nodes[n.get('id')] = (e, no)
            tg = {t.get('k'): t.get('v') for t in n.iter('tag')}
            if tg:
                self.node_tags[n.get('id')] = tg
        self.ways = {}
        for w in root.iter('way'):
            ids = [x.get('ref') for x in w.iter('nd')]
            if not all(i in self.nodes for i in ids):
                continue
            self.ways[w.get('id')] = ({t.get('k'): t.get('v') for t in w.iter('tag')}, ids)
        # Multipolygon relations' outer rings (big woods are often drawn that way).
        self.relations = []
        for r in root.iter('relation'):
            tg = {t.get('k'): t.get('v') for t in r.iter('tag')}
            if tg.get('type') != 'multipolygon':
                continue
            outers = [m.get('ref') for m in r.iter('member') if m.get('type') == 'way' and m.get('role') == 'outer']
            self.relations.append((tg, outers))

    def pt(self, i):
        return self.nodes[i]


def route(osm, waypoints):
    adj = {}
    for wid, (tg, ids) in osm.ways.items():
        if not bike_ok(tg):
            continue
        hw = tg['highway']
        # Prefer the trails to the lanes, as a mountain biker would.
        cost = 1.0 if hw in ('bridleway', 'path', 'track') else 1.25 if hw in ('byway', 'service') else 1.6
        for a, b in zip(ids, ids[1:]):
            d = math.dist(osm.pt(a), osm.pt(b)) * cost
            adj.setdefault(a, []).append((b, d, wid))
            adj.setdefault(b, []).append((a, d, wid))

    def nearest(e, n):
        return min(adj, key=lambda k: (osm.pt(k)[0] - e) ** 2 + (osm.pt(k)[1] - n) ** 2)

    def shortest(a, b):
        dist, prev, q = {a: 0}, {}, [(0, a)]
        while q:
            d, u = heapq.heappop(q)
            if u == b:
                break
            if d > dist[u]:
                continue
            for v, c, wid in adj[u]:
                if d + c < dist.get(v, 1e18):
                    dist[v], prev[v] = d + c, (u, wid)
                    heapq.heappush(q, (d + c, v))
        if b not in dist:
            raise SystemExit('no legal way between two waypoints')
        out, ways = [b], []
        while out[-1] != a:
            u, wid = prev[out[-1]]
            out.append(u)
            ways.append(wid)
        return out[::-1], ways[::-1]

    nodes, ways = [], []
    pts = [nearest(*TO_BNG.transform(lon, lat)) for lat, lon in waypoints]
    for a, b in zip(pts, pts[1:]):
        p, w = shortest(a, b)
        nodes += p if not nodes else p[1:]
        ways += w
    # No spurs: where the line comes back through a node it has been through (out to a waypoint
    # and back), cut the loop out, so the trail never doubles back on itself.
    i = 0
    while i < len(nodes):
        j = len(nodes) - 1 - nodes[::-1].index(nodes[i])
        if j > i:
            del nodes[i + 1:j + 1]
            del ways[i:j]
        i += 1
    return nodes, ways


def resample(line, step):
    """A polyline (N x 2) as points every `step` metres along it."""
    line = np.asarray(line, float)
    seg = np.hypot(*np.diff(line, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1], step)
    return np.stack([np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])], axis=1), s[-1]


def smooth_line(p, passes=2, w=2):
    """Round off the survey's corners (OSM nodes are a few metres apart) without moving the line far."""
    p = p.copy()
    for _ in range(passes):
        q = p.copy()
        for k in range(1, w + 1):
            q[w:-w] += p[w - k:-w - k] + p[w + k:len(p) - w + k]
        q[w:-w] /= 2 * w + 1
        p = q
    return p


def snap_to_ridge(grid, pts, reach=5.0):
    """A field boundary read off the lidar by eye (easting, northing corners), laid on the bank itself:
    each corner moved to the highest standing ground within `reach`, and between corners the way that
    keeps to the raised line. Fine lidar only; the line comes back every metre or so."""
    from scipy import ndimage
    from skimage.graph import route_through_array
    pts = np.asarray(pts, float)
    pad = 20
    c0 = int((pts[:, 0].min() - grid.x0) / grid.cell) - pad
    c1 = int((pts[:, 0].max() - grid.x0) / grid.cell) + pad
    r0 = int((grid.ytop - pts[:, 1].max()) / grid.cell) - pad
    r1 = int((grid.ytop - pts[:, 1].min()) / grid.cell) + pad
    z = grid.z[r0:r1, c0:c1]
    up = np.clip(ndimage.gaussian_filter(z, 0.8) - ndimage.gaussian_filter(z, 5.0), 0, 0.5)
    rc = np.stack([(grid.ytop - pts[:, 1]) / grid.cell - r0 - 0.5, (pts[:, 0] - grid.x0) / grid.cell - c0 - 0.5], axis=1)
    rr, cc = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    ends = []
    for r, c in rc:
        d = np.hypot(rr - r, cc - c)
        ends.append(np.unravel_index(int(np.argmax(np.where(d <= reach, up - 0.02 * d, -1))), z.shape))
    cost = 1 / (0.03 + up)
    out = []
    for a, b, p, q in zip(ends, ends[1:], rc, rc[1:]):
        # (Only near the line as read: never off along some other bank.)
        u = (q - p) / max(1e-6, np.hypot(*(q - p)))
        off = np.abs((rr - p[0]) * u[1] - (cc - p[1]) * u[0])
        path, _ = route_through_array(np.where(off < 8, cost, 1e4), a, b, geometric=True)
        out += path if not out else path[1:]
    out = np.array(out, float)
    line = np.stack([grid.x0 + (out[:, 1] + c0 + 0.5) * grid.cell, grid.ytop - (out[:, 0] + r0 + 0.5) * grid.cell], axis=1)
    if len(line) > 12:
        line = smooth_line(line, passes=2, w=2)
    stands = float(np.mean([up[int(r), int(c)] for r, c in out]))
    return line, stands


def simplify(line, tol):
    """Ramer-Douglas-Peucker."""
    line = np.asarray(line, float)
    if len(line) < 3:
        return line
    a, b = line[0], line[-1]
    d = b - a
    l = np.hypot(*d)
    off = np.abs((line[:, 0] - a[0]) * d[1] - (line[:, 1] - a[1]) * d[0]) / l if l > 1e-6 else np.hypot(*(line - a).T)
    i = int(np.argmax(off))
    if off[i] <= tol:
        return np.array([a, b])
    return np.concatenate([simplify(line[:i + 1], tol)[:-1], simplify(line[i:], tol)])


def blocks(ring, step=0.25, least=3.0):
    """A building's outline as oblong blocks (centre x, z, length, depth, yaw), the biggest first: its plan
    in the frame of its longest wall, and out of that the largest oblong left, again and again. yaw as the
    game turns a model (+x to (cos, -sin), +z to (sin, cos)): a block's length lies along its x."""
    r = np.asarray(ring, float)[:-1]
    e = np.roll(r, -1, axis=0) - r
    u = e[int(np.argmax(np.hypot(*e.T)))]
    u = u / np.hypot(*u)
    v = np.array([-u[1], u[0]])
    q = np.stack([r @ u, r @ v], axis=1)
    lo, hi = q.min(axis=0), q.max(axis=0)
    a, b = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
    inside = np.zeros(a.shape, bool)
    for i in range(len(q)):
        (x0, y0), (x1, y1) = q[i - 1], q[i]
        if y0 != y1:
            inside ^= ((y0 > b) != (y1 > b)) & (a < (x1 - x0) * (b - y0) / (y1 - y0) + x0)
    total, out = inside.sum(), []
    while total and inside.sum() > 0.06 * total and len(out) < 6:
        best, tall = (0, 0, 0, 0, 0), np.zeros(inside.shape[1], int)
        for row in range(inside.shape[0]):
            tall = np.where(inside[row], tall + 1, 0)
            stack = []
            for col in range(len(tall) + 1):
                h = tall[col] if col < len(tall) else 0
                start = col
                while stack and stack[-1][1] >= h:
                    start, was = stack.pop()
                    if was * (col - start) > best[0]:
                        best = (was * (col - start), start, col, row - was + 1, row + 1)
                stack.append((start, h))
        _, c0, c1, r0, r1 = best
        inside[r0:r1, c0:c1] = False
        w, d = (c1 - c0) * step, (r1 - r0) * step
        if min(w, d) < least and out:
            continue
        c = u * (lo[0] + (c0 + c1) / 2 * step) + v * (lo[1] + (r0 + r1) / 2 * step)
        yaw = math.atan2(-u[1], u[0])
        if d > w:
            w, d, yaw = d, w, yaw + math.pi / 2
        out.append([float(c[0]), float(c[1]), w, d, yaw])
    return out


def road_kind(tg):
    """What a mapped way looks like on the ground: (kind, half its width, surface), or None."""
    hw = tg.get('highway')
    if hw in ('unclassified', 'residential', 'tertiary', 'secondary'):
        return 'lane', 1.5 if hw == 'unclassified' else 2.4, 'asphalt'
    if hw == 'service':
        return 'lane', 1.3, tg.get('surface', 'asphalt')
    if hw == 'track':
        return 'track', 1.3, tg.get('surface', 'compacted' if tg.get('tracktype') in ('grade1', 'grade2') else 'ground')
    if hw in ('bridleway', 'path', 'footway', 'byway'):
        return 'path', 0.35, tg.get('surface', 'ground')
    return None


def main(recipe_path):
    R = json.load(open(recipe_path))
    here = os.path.dirname(os.path.abspath(recipe_path))
    rel = lambda p: p if os.path.isabs(p) else os.path.join(here, p)
    out_dir = os.path.join(ROOT, 'game', 'places', R['id'])
    os.makedirs(out_dir, exist_ok=True)

    osm_path = rel(R['osm'])
    if not os.path.exists(osm_path):
        fetch_osm(osm_path, R['bbox'])
    osm = Osm(osm_path)

    nodes, ways = route(osm, R['waypoints'])
    raw = np.array([osm.pt(n) for n in nodes])
    line, length = resample(raw, 1.0)
    # (And no spur by way of two different ways: wherever the line comes back within 6 m of
    # where it was 20 to 400 m before, it went out and back. Cut it.)
    keep, i = [], 0
    while i < len(line):
        keep.append(line[i])
        ahead = line[i + 20:i + 400]
        near = np.nonzero(np.hypot(*(ahead - line[i]).T) < 6)[0] if len(ahead) else []
        i = i + 20 + int(near[-1]) + 1 if len(near) else i + 1
    if len(keep) < len(line):
        print(f'cut {len(line) - len(keep)} m of out-and-back spurs')
    line, length = resample(np.array(keep), 1.0)
    line = smooth_line(line, passes=3, w=3)
    line, length = resample(line, 2.0)
    print(f'trail: {length:.0f} m through {len(set(ways))} ways')

    # The origin: the trail's start, to the metre.
    E0, N0 = float(round(line[0, 0])), float(round(line[0, 1]))
    local = lambda e, n: (np.asarray(e) - E0, -(np.asarray(n) - N0))

    # Heights: lidar where there is any, OS Terrain 50 under it and beyond.
    t50 = load_folder(rel(R['terrain50']))
    lidar = load_folder(rel(R['lidar'])) if R.get('lidar') and os.path.isdir(rel(R['lidar'])) else None
    sources = ['OS Terrain 50']
    if lidar is not None:
        sources.insert(0, f'Environment Agency LIDAR Composite DTM ({lidar.cell:g} m)')
    print('heights from', ', '.join(sources))

    def height(e, n):
        h = t50.sample(e, n)
        if lidar is not None:
            l = lidar.sample(e, n)
            h = np.where(np.isnan(l), h, l)
        return h

    # Near: the trail's box and a margin, every near_cell metres.
    nc = R.get('near_cell', 2.0)
    m = R.get('near_margin', 450.0)
    e0, e1 = line[:, 0].min() - m, line[:, 0].max() + m
    n0, n1 = line[:, 1].min() - m, line[:, 1].max() + m
    nx, nz = int((e1 - e0) / nc) + 1, int((n1 - n0) / nc) + 1
    ee, nn = np.meshgrid(e0 + np.arange(nx) * nc, n1 - np.arange(nz) * nc)  # row 0 the north edge: z grows south
    near = height(ee, nn)
    if np.isnan(near).any():
        raise SystemExit('near grid has holes: more Terrain 50 tiles needed')
    # Far: every 50 m out to far_reach either side of the trail's middle.
    fr = R.get('far_reach', 12000.0)
    ce, cn = (e0 + e1) / 2, (n0 + n1) / 2
    fx = int(2 * fr / 50) + 1
    fe, fn = np.meshgrid(ce - fr + np.arange(fx) * 50, cn + fr - np.arange(fx) * 50)
    far = t50.sample(fe, fn)
    far = np.where(np.isnan(far), np.nanmin(far), far)  # (the sea or missing tiles: low ground)

    base = math.floor(min(np.nanmin(near), np.nanmin(far)) - 5)

    def r16(a, path):
        v = np.clip(np.round((a - base) * SCALE), 0, 65535).astype('<u2')
        v.tofile(path)

    r16(near, os.path.join(out_dir, 'near.r16'))
    r16(far, os.path.join(out_dir, 'far.r16'))

    # The trail's own heights (for the profile in the recipe's report).
    th = height(line[:, 0], line[:, 1])

    # What the trail passes: named things within reach of it, at their distance along it.
    lx, lz = local(line[:, 0], line[:, 1])
    def along(e, n, reach):
        x, z = local(e, n)
        d = np.hypot(lx - x, lz - z)
        i = int(np.argmin(d))
        return (i * 2.0, float(d[i])) if d[i] <= reach else (None, None)

    passes = []
    for nid, tg in osm.node_tags.items():
        name = tg.get('name')
        if not name:
            continue
        kind = tg.get('natural') or tg.get('place') or tg.get('historic') or tg.get('tourism')
        if kind not in ('peak', 'rock', 'stone', 'tor', 'village', 'hamlet', 'locality', 'farm',
                        'archaeological_site', 'monument', 'memorial', 'ruins'):
            continue
        reach = 120 if kind in ('village', 'hamlet', 'locality', 'farm') else 90
        at, off = along(*osm.pt(nid), reach)
        if at is not None:
            passes.append({'at': round(at), 'name': name, 'kind': kind, 'off': round(off)})
    for wid in dict.fromkeys(ways):
        tg, ids = osm.ways[wid]
        if tg.get('bridge') and tg.get('name'):
            e, n = np.mean([osm.pt(i) for i in ids], axis=0)
            at, off = along(e, n, 20)
            if at is not None:
                passes.append({'at': round(at), 'name': tg['name'], 'kind': 'bridge', 'off': 0})
    passes.sort(key=lambda p: p['at'])

    # The trail's ways, as runs along it (their right of way, surface and difficulty): each stretch
    # of the trail by the way that lies nearest under it.
    used = list(dict.fromkeys(ways))
    dist = []
    for wid in used:
        w, _ = resample([osm.pt(i) for i in osm.ways[wid][1]], 1.0)
        dist.append(np.array([np.min(np.hypot(*(w - q).T)) for q in line]))
    under = np.argmin(np.array(dist) + 0.01 * np.arange(len(used))[:, None], axis=0)
    runs = []
    for i, u in enumerate(under):
        tg, _ = osm.ways[used[u]]
        ref = tg.get('prow_ref') or tg.get('name') or ''
        kind, half, surface = road_kind(tg) or ('path', 0.35, 'ground')
        key = (tg.get('highway'), ref, surface)
        if not runs or runs[-1]['key'] != key:
            runs.append({'key': key, 'from': round(i * 2.0), 'to': 0, 'highway': key[0], 'ref': ref, 'surface': surface,
                         'mtb_scale': tg.get('mtb:scale', ''), 'kind': kind, 'half': half})
        runs[-1]['to'] = round(min(float(length), i * 2.0 + 2))
    for r in runs:
        del r['key']

    # The trail's bridges: each mapped one, and any mapped end to end with it, as a span.
    spans = []
    on_bridge = np.array([osm.ways[used[u]][0].get('bridge', 'no') != 'no' for u in under])
    for i in np.nonzero(on_bridge)[0]:
        if spans and i * 2.0 - spans[-1][1] < 6:
            spans[-1][1] = i * 2.0
        else:
            spans.append([i * 2.0, i * 2.0])
    spans = [s for s in spans if s[1] - s[0] >= 6]
    # (A bridge whose length is known, from an account of it, is that long about its mapped middle.)
    for b in R.get('bridge_lengths', []):
        for s in spans:
            if s[0] - 30 < b['at'] < s[1] + 30:
                mid = (s[0] + s[1]) / 2
                s[:] = [round(mid - b['length'] / 2, 1), round(mid + b['length'] / 2, 1)]

    # Features near the trail (within the near grid), simplified to about a metre.
    def xy(ids):
        pts = np.array([osm.pt(i) for i in ids])
        x, z = local(pts[:, 0], pts[:, 1])
        return [[round(float(a), 1), round(float(b), 1)] for a, b in zip(x, z)]

    def inside_near(ids):
        pts = np.array([osm.pt(i) for i in ids])
        return ((pts[:, 0] > e0 - 200) & (pts[:, 0] < e1 + 200) & (pts[:, 1] > n0 - 200) & (pts[:, 1] < n1 + 200)).any()

    feats = {k: [] for k in ('wood', 'scrub', 'heath', 'grass', 'farmland', 'water', 'stream', 'river', 'hedge', 'wall',
                             'building', 'rock', 'lane', 'track', 'path', 'bank', 'common')}
    # (How far a point is from the trail: buildings and lanes further off than build_reach are left out.)
    reach = R.get('build_reach', 300.0)
    to_trail = lambda p: float(np.min(np.hypot(line[:, 0] - p[0], line[:, 1] - p[1])))
    area_kind = lambda tg: ('wood' if tg.get('natural') == 'wood' or tg.get('landuse') == 'forest' else
                            'scrub' if tg.get('natural') == 'scrub' else
                            'heath' if tg.get('natural') in ('heath', 'moor') else
                            'grass' if tg.get('natural') == 'grassland' or tg.get('landuse') in ('meadow', 'grass') else
                            'farmland' if tg.get('landuse') in ('farmland', 'pasture', 'paddock') else
                            'water' if tg.get('natural') == 'water' else
                            'rock' if tg.get('natural') in ('bare_rock', 'rocks', 'scree') else None)
    for wid, (tg, ids) in osm.ways.items():
        if not inside_near(ids):
            continue
        k = area_kind(tg)
        if k and ids[0] == ids[-1]:
            f = {'ring': xy(ids)}
            if k == 'wood' and tg.get('leaf_type'):
                f['leaf'] = tg['leaf_type']
            feats[k].append(f)
        elif tg.get('waterway') in ('stream', 'river', 'brook', 'ditch', 'drain'):
            feats['river' if tg['waterway'] == 'river' else 'stream'].append({'line': xy(ids), 'name': tg.get('name', '')})
        elif tg.get('barrier') == 'hedge':
            feats['hedge'].append({'line': xy(ids)})
        elif tg.get('barrier') in ('wall', 'retaining_wall'):
            feats['wall'].append({'line': xy(ids)})
        elif tg.get('building') and ids[0] == ids[-1]:
            pts = np.array([osm.pt(i) for i in ids])
            if to_trail(pts.mean(axis=0)) < reach:
                feats['building'].append({'ring': xy(ids), 'kind': tg['building']})
        elif road_kind(tg) and tg.get('tunnel', 'no') == 'no':
            # Lanes, tracks and paths, every 4 m, as far as they are near the trail. Where the trail
            # rides one, or crosses or joins it, the lane is drawn to the trail's own (smoothed) line.
            kind, half, surface = road_kind(tg)
            w, _ = resample([osm.pt(i) for i in ids], 4.0)
            w = np.concatenate([w, [osm.pt(ids[-1])]])
            part = []
            for p in list(w) + [None]:
                d = np.hypot(line[:, 0] - p[0], line[:, 1] - p[1]) if p is not None else None
                if d is not None and d.min() < reach:
                    if d.min() < 3:
                        p = line[int(np.argmin(d))]
                    part.append(p)
                    continue
                if len(part) > 1:
                    a = np.array(part)
                    on = np.mean([to_trail(p) < 0.1 for p in a])
                    x, z = local(a[:, 0], a[:, 1])
                    f = {'line': [[round(float(q), 1), round(float(r), 1)] for q, r in zip(x, z)], 'half': half, 'surface': surface}
                    # (A path the trail follows from end to end is the trail.)
                    if not (kind == 'path' and on > 0.9):
                        feats[kind].append(f)
                part = []
    for tg, outers in osm.relations:
        k = area_kind(tg)
        for wid in outers:
            if k and wid in osm.ways and inside_near(osm.ways[wid][1]):
                feats[k].append({'ring': xy(osm.ways[wid][1])})

    ox, oy = R.get('trace_origin', [0, 0])
    # What the map leaves out, read off the lidar by eye (the recipe's "traced", from its "trace_origin"):
    # field boundaries, each laid on the bank or wall that stands in the survey. "wall" (dry stone) or
    # "bank" (a Devon hedge bank): which is which the lidar can't say, so the recipe's choice is a guess
    # from photos of the place. And areas ("common": open moor and bracken) as drawn.
    for t in R.get('traced', []):
        pts = np.array(t.get('line') or t['ring'], float) + [ox, oy]
        if 'line' in t:
            stands = None
            if lidar is not None and lidar.cell <= 1:
                pts, stands = snap_to_ridge(lidar, pts)
            if stands is not None and stands < 0.05:
                print(f"  weak: {t['kind']} from {t['line'][0]} stands only {stands:.2f} m above the ground about it")
            pts = simplify(pts, 0.4)
        x, z = local(pts[:, 0], pts[:, 1])
        feats[t['kind']].append({('line' if 'line' in t else 'ring'): [[round(float(a), 1), round(float(b), 1)] for a, b in zip(x, z)]})

    # The buildings as the game puts them up: each outline's blocks, its front (the block's +z) to the
    # nearest lane, track or the trail; what it looks like by the recipe's "building_styles" (the first
    # whose circle it is in), else a cottage if it's the size of one, and a slated stone shed if not.
    ways_by = np.array([[lx[i], lz[i]] for i in range(len(lx))] + [q for k in ('lane', 'track') for f in feats[k] for q in f['line']])
    built = []
    for f in feats.pop('building'):
        for k, (x, z, w, d, yaw) in enumerate(blocks(f['ring'])):
            style = next((t for t in R.get('building_styles', [])
                          if math.dist(local(t['at'][0] + ox, t['at'][1] + oy), (x, z)) < t['within'] and w * d >= t.get('least', 0)
                          and w * d <= t.get('most', 1e9)), {})
            to = ways_by[int(np.argmin(np.hypot(ways_by[:, 0] - x, ways_by[:, 1] - z)))] - [x, z]
            if to @ [math.sin(yaw), math.cos(yaw)] < 0:
                yaw += math.pi
            house = k == 0 and w >= 8 and d >= 5 and w * d < 260
            built.append({'x': round(x, 1), 'z': round(z, 1), 'w': round(w, 1), 'd': round(d, 1), 'yaw': round(math.remainder(yaw, 2 * math.pi), 3),
                          'style': style.get('style') or ('cottage' if house else 'shed')})

    tors = []
    for nid, tg in osm.node_tags.items():
        if tg.get('natural') in ('peak', 'tor', 'rock', 'stone') and inside_near([nid]):
            x, z = local(*osm.pt(nid))
            tors.append({'x': round(float(x), 1), 'z': round(float(z), 1), 'name': tg.get('name', ''), 'kind': tg['natural']})
    feats['tor'] = tors

    place = {
        'id': R['id'],
        'name': R['name'],
        'credit': ('Land: ' + ' and '.join(sources) + ' (Open Government Licence v3.0). '
                   '© Environment Agency copyright and/or database right 2022. '
                   'Contains OS data © Crown copyright and database right 2026. '
                   'Trails and map features © OpenStreetMap contributors (ODbL).'),
        'credit_line': 'Map data © OpenStreetMap contributors (ODbL). Land © Environment Agency 2022; contains OS data © Crown copyright '
                       'and database right 2026 (Open Government Licence v3.0).',
        'licence': 'Heights: Open Government Licence v3.0. Map features: derived from OpenStreetMap, '
                   'Open Database Licence 1.0 (https://www.openstreetmap.org/copyright).',
        'crs': 'EPSG:27700',
        'origin': [E0, N0],
        'frame': 'x metres east of the origin, z metres south, y metres above Ordnance Datum',
        'base': base,
        'scale': SCALE,
        'data_cell': float(lidar.cell) if lidar is not None else 50.0,
        'near': {'x': round(float(e0 - E0), 2), 'z': round(float(N0 - n1), 2), 'cell': nc, 'nx': nx, 'nz': nz},
        'far': {'x': round(float(ce - fr - E0), 2), 'z': round(float(N0 - (cn + fr)), 2), 'cell': 50.0, 'nx': fx, 'nz': fx},
        'trail': {'step': 2.0, 'length': round(float(length), 1),
                  'xz': [[round(float(a), 2), round(float(b), 2)] for a, b in zip(lx, lz)],
                  'bridges': spans},
        'runs': runs,
        'passes': passes,
        'buildings': built,
        'features': feats,
    }
    with open(os.path.join(out_dir, 'place.json'), 'w') as f:
        json.dump(place, f, separators=(',', ':'))

    climb = float(np.sum(np.maximum(0, np.diff(th))))
    print(f'heights {np.nanmin(near):.0f}-{np.nanmax(near):.0f} m, trail {th[0]:.0f} m to {th[-1]:.0f} m, climbs {climb:.0f} m')
    for p in passes:
        print(f"  {p['at']:5d} m  {p['name']} ({p['kind']}, {p['off']} m off)")
    for r in runs:
        print(f"  {r['from']:5d}-{r['to']:5d} m  {r['highway']:12s} {r['ref']:28s} {r['surface']:10s} mtb {r['mtb_scale']}")
    print('bridges', spans, 'buildings', len(built), {s: sum(b['style'] == s for b in built) for s in sorted({b['style'] for b in built})})
    print({k: len(v) for k, v in feats.items()})
    print('wrote', out_dir)


if __name__ == '__main__':
    main(sys.argv[1])
