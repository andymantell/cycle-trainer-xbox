# build_place.py - a real place for the game: the land's heights from open survey data and the
# trail, woods, water, walls and tors from OpenStreetMap, cut down to what a stage needs and
# written under game/places/<id>/ (see game/core/place.h for how the game reads it).
#
# Run (Python 3.11+, numpy and pyproj; tifffile too for lidar GeoTIFFs):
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
# Data and licences (all open; the game shows the credits on the route's card):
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
#               streams and rivers, hedges, walls, buildings), all in the place's own frame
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

    # The trail's ways, as runs along it (their right of way, surface and difficulty).
    runs = []
    for wid in ways:
        tg, _ = osm.ways[wid]
        key = (tg.get('highway'), tg.get('prow_ref') or tg.get('name') or '', tg.get('surface', ''))
        if not runs or runs[-1]['key'] != key:
            runs.append({'key': key, 'highway': key[0], 'ref': key[1], 'surface': key[2],
                         'mtb_scale': tg.get('mtb:scale', ''), 'ways': [wid]})
        elif wid not in runs[-1]['ways']:
            runs[-1]['ways'].append(wid)
    for r in runs:
        del r['key']

    # Features near the trail (within the near grid), simplified to about a metre.
    def xy(ids):
        pts = np.array([osm.pt(i) for i in ids])
        x, z = local(pts[:, 0], pts[:, 1])
        return [[round(float(a), 1), round(float(b), 1)] for a, b in zip(x, z)]

    def inside_near(ids):
        pts = np.array([osm.pt(i) for i in ids])
        return ((pts[:, 0] > e0 - 200) & (pts[:, 0] < e1 + 200) & (pts[:, 1] > n0 - 200) & (pts[:, 1] < n1 + 200)).any()

    feats = {k: [] for k in ('wood', 'scrub', 'heath', 'grass', 'farmland', 'water', 'stream', 'river', 'hedge', 'wall',
                             'building', 'rock')}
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
            feats['building'].append({'ring': xy(ids), 'kind': tg['building']})
    for tg, outers in osm.relations:
        k = area_kind(tg)
        for wid in outers:
            if k and wid in osm.ways and inside_near(osm.ways[wid][1]):
                feats[k].append({'ring': xy(osm.ways[wid][1])})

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
                  'xz': [[round(float(a), 2), round(float(b), 2)] for a, b in zip(lx, lz)]},
        'runs': runs,
        'passes': passes,
        'features': feats,
    }
    with open(os.path.join(out_dir, 'place.json'), 'w') as f:
        json.dump(place, f, separators=(',', ':'))

    climb = float(np.sum(np.maximum(0, np.diff(th))))
    print(f'heights {np.nanmin(near):.0f}-{np.nanmax(near):.0f} m, trail {th[0]:.0f} m to {th[-1]:.0f} m, climbs {climb:.0f} m')
    for p in passes:
        print(f"  {p['at']:5d} m  {p['name']} ({p['kind']}, {p['off']} m off)")
    for r in runs:
        print(f"  {r['highway']:12s} {r['ref']:28s} {r['surface']:10s} mtb {r['mtb_scale']}")
    print({k: len(v) for k, v in feats.items()})
    print('wrote', out_dir)


if __name__ == '__main__':
    main(sys.argv[1])
