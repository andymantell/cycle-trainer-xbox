# build_boulders.py - builds the granite boulders rock_{0..4} from photo-scanned rocks, each at
# three levels of detail (near, mid, far).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/rocks/build_boulders.py              # models + previews
#     python3 -I tools/rocks/build_boulders.py models       # only the .glb files
#     python3 -I tools/rocks/build_boulders.py previews     # only the Cycles previews (needs the models)
#     python3 -I tools/rocks/build_boulders.py models rock_1   # only the named ones
#
# Output (relative to the repo root):
#     game/assets/models/rock_{0..4}.glb       <= 2600 triangles  smooth-shaded, with TEXCOORD_0 (below)
#     game/assets/models/rock_{0..4}_mid.glb   <= 600 triangles   the same, coarser
#     game/assets/models/rock_{0..4}_far.glb   <= 60 triangles    same silhouette, smooth, with TEXCOORD_0
#     game/assets/rocks/previews/rock_*.png    Cycles previews of the exported .glb files
#     game/assets/rocks/previews/boulders_{sheet,wire,ao}.png   all fifteen side by side; the near
#         models' triangles; the near and mid models' baked occlusion (copied to SHEET_DIR if it exists)
#
# Sources: photogrammetry scans from Poly Haven (polyhaven.com), CC0 (polyhaven.com/license), see
# SCANS below and game/assets/rocks/CREDITS.md. Only the mesh is used (the 1k glTF and its .bin;
# the mesh is the same at every texture size), never the textures: the game's shader gives the
# stone its colour, moss and lichen. The files are cached under CACHE and fetched again if absent.
# They are read as data by this script's own small glTF reader, never by an importer.
#
# How a model is made: the scan is turned so its long side lies along x, sunk a fifth to a third
# into the ground (cut flat there, not at its widest), and scaled to the footprint and height of
# the model it replaces: one scale for all three axes, then each axis let go by at most 15%. The
# scaled scan is drawn again as an even skin of 2 cm voxels (which closes the scan's pinholes and
# drops what is finer than a triangle could show), cut 12 cm under the ground, and collapsed
# (quadric error) to the three budgets; edge flips on near-flat ground then mend the splinters.
# The far twin is collapsed from the scan's hull-like outline so that it keeps the silhouette.
#
# Conventions (as build_rocks.py and build_mossrocks.py): Y up, metres, origin at the base centre,
# no node transform, no textures, one primitive, the colour as baseColorFactor (linear): a neutral
# mid grey. The sides run 12 cm into the ground and there is no underside.
#   near, mid   SMOOTH per-vertex normals (weighted by face area and corner angle), material
#               "smooth:stone_<hex>"; the game's loader (core/meshes.cpp) keys on that prefix to
#               keep the normals. Where the stone has a real sharp fracture edge (a chain of edges
#               folded more than CREASE degrees) the vertices are split, so the edge stays crisp.
#               TEXCOORD_0 = (u, v):
#                 u = ambient occlusion of the vertex, 0 = a closed crevice .. 1 = open to the sky,
#                     ray-cast on the full-resolution scan (AO_RAYS rays of AO_REACH metres, evenly
#                     over the half-ball about the normal, from each scan vertex) and averaged over the scan vertices nearest to
#                     the model's vertex;
#                 v = -(1 + h), h = the vertex's height above the ground over the model's height
#                     (0 at and under the ground, 1 at the top). The shader takes v < -0.5 as the
#                     mark of these models, h for the band of moss and soil at the foot.
#   far         flat, material "c_<hex>", POSITION and NORMAL only.
# All seeds are fixed: the build is deterministic. Then check with:
#     python3 -I tools/rocks/check_rocks.py
import json
import math
import os
import shutil
import sys
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
MODEL_DIR = os.path.join(ROOT, "game", "assets", "models")
PREV = os.path.join(ROOT, "game", "assets", "rocks", "previews")
SHEET_DIR = "/mnt/project-files/rocks"       # the sheets are copied here when the folder exists
CACHE = "/tmp/phrocks"                        # downloads: one folder per scan, nothing else in it
API = "https://api.polyhaven.com/files/"

try:
    import bpy  # noqa: E402
    import bmesh  # noqa: E402  (after bpy)
except ImportError:  # (build_rock_patches.py uses only the scans and their places)
    bpy = bmesh = None

BUDGET = {"": 2600, "_mid": 600, "_far": 60}
BOTTOM = -0.12             # how far the sides run into the ground
VOXEL = 0.02               # the even skin the models are collapsed from
CREASE = 50.0              # degrees: a fold sharper than this, in a chain, is a real edge...
CREASE_WIDE = 38.0         # ...if the faces about it, taken broadly, also turn by this much
CREASE_CHAIN = 5           # edges in a chain before it counts
AO_RAYS, AO_REACH, AO_POINTS = 48, 0.6, 30000
STONE = "#8a8780"          # neutral mid grey; the shader does the rest

# What the first three replace (game axes: x, height, z): game/blender/assets.py rock().
OLD = {
    "rock_0": ((-1.35, 1.40), 0.76, (-0.98, 0.93)),
    "rock_1": ((-1.31, 0.96), 0.84, (-0.85, 0.98)),
    "rock_2": ((-1.10, 1.44), 0.75, (-0.94, 1.27)),
}

# Per rock:
#   scan    Poly Haven asset id; node: which of its meshes (None: the only one)
#   bury    share of the scan's height under the ground
#   yaw     degrees about the vertical before fitting (None: the long side along x)
#   tilt    degrees about x and y before that (to level a scan that leans)
#   across  rock_3, rock_4: the footprint's long side in metres (the others fit OLD)
SCANS = [
    dict(scan="namaqualand_boulder_06", node=None, bury=0.30, yaw=None, tilt=(0, 0)),
    dict(scan="namaqualand_boulder_04", node=None, bury=0.33, yaw=None, tilt=(0, 0)),
    dict(scan="namaqualand_boulder_03", node=None, bury=0.30, yaw=None, tilt=(0, 0)),
    dict(scan="namaqualand_boulder_05", node=None, bury=0.20, yaw=None, tilt=(0, 0), across=2.6),
    dict(scan="rock_07", node=None, bury=0.24, yaw=None, tilt=(0, 0), across=2.7),
]
NAMES = ["rock_%d" % i for i in range(len(SCANS))]


# ----------------------------------------------------------------------------------------------
# the scans
# ----------------------------------------------------------------------------------------------
def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "cycle-trainer-materials/1"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        return f.read()


def scan_mesh(asset, node=None):
    """(verts, triangles) of a Poly Haven scan, in its own glTF axes (y up). Only the .gltf and
    the .bin it names are fetched; both are parsed here as plain data."""
    d = os.path.join(CACHE, asset)
    listing = os.path.join(d, asset + ".files.json")
    gltf_path = os.path.join(d, asset + ".gltf")
    urls = None
    if not os.path.exists(gltf_path):
        urls = json.loads(fetch(API + asset, listing).decode())["gltf"]["1k"]["gltf"]
        fetch(urls["url"], gltf_path)
    j = json.loads(open(gltf_path, "rb").read().decode())
    uri = os.path.basename(j["buffers"][0]["uri"])
    if not uri.endswith(".bin") or uri.startswith("."):
        raise RuntimeError("unexpected buffer name in %s" % asset)
    bin_path = os.path.join(d, uri)
    if not os.path.exists(bin_path):
        urls = urls or json.loads(fetch(API + asset, listing).decode())["gltf"]["1k"]["gltf"]
        fetch(urls["include"][uri]["url"], bin_path)
    blob = open(bin_path, "rb").read()

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
        w = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        if bv.get("byteStride", 0) not in (0, w * np.dtype(dt).itemsize):
            raise RuntimeError("interleaved buffer in %s" % asset)
        return np.frombuffer(blob, dt, a["count"] * w, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, w)
    nodes = [n for n in j["nodes"] if "mesh" in n and (node is None or n.get("name") == node)]
    if len(nodes) != 1:
        raise RuntimeError("%s: %d meshes match %r" % (asset, len(nodes), node))
    prims = j["meshes"][nodes[0]["mesh"]]["primitives"]
    if len(prims) != 1:
        raise RuntimeError("%s: more than one primitive" % asset)
    v = acc(prims[0]["attributes"]["POSITION"]).astype(np.float64)
    f = acc(prims[0]["indices"]).reshape(-1, 3).astype(np.int64)
    if not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise RuntimeError("%s: bad mesh data" % asset)
    return v, f


# ----------------------------------------------------------------------------------------------
# colours and materials
# ----------------------------------------------------------------------------------------------
def _rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def material(hex_colour, smooth=False):
    """Near and mid: "smooth:stone_<hex>" (the loader keeps their normals); far: "c_<hex>"."""
    h = hex_colour.lstrip("#")
    name = "smooth:stone_" + h if smooth else "c_" + h
    mat = bpy.data.materials.get(name)
    if mat is None:
        rgb = [srgb_to_linear(c) for c in _rgb(hex_colour)]
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.85
        mat.diffuse_color = (*rgb, 1.0)
    return mat


# ----------------------------------------------------------------------------------------------
# mesh helpers
# ----------------------------------------------------------------------------------------------
def reset_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.cameras, bpy.data.lights):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def new_object(name, verts, faces):
    me = bpy.data.meshes.new(name)
    v = np.asarray(verts, np.float64)
    f = np.asarray(faces, np.int64)
    if f.ndim == 2 and f.shape[1] == 3 and len(f) > 64:
        me.vertices.add(len(v))
        me.vertices.foreach_set("co", v.ravel())
        me.loops.add(len(f) * 3)
        me.loops.foreach_set("vertex_index", f.ravel())
        me.polygons.add(len(f))
        me.polygons.foreach_set("loop_start", np.arange(0, len(f) * 3, 3))
        me.update(calc_edges=True)
        me.validate()
    else:
        me.from_pydata([tuple(map(float, p)) for p in verts], [], [tuple(map(int, p)) for p in faces])
        me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def get_verts(me):
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    return v.reshape(-1, 3)


def set_verts(me, v):
    me.vertices.foreach_set("co", np.asarray(v, float).ravel())
    me.update()


def get_tris(me):
    f = np.empty(len(me.polygons) * 3, np.int64)
    me.polygons.foreach_get("vertices", f)
    return f.reshape(-1, 3)


def evaluated(ob, name, keep=False):
    """A new object holding ob's mesh with its modifiers applied; ob is removed unless keep."""
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    if keep:
        ob.modifiers.clear()
    else:
        old = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.meshes.remove(old)
    out = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(out)
    return out


def remove(ob):
    me = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(me)


def cut_below(ob, z):
    """Everything under z removed, the cut left open."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-6, plane_co=(0, 0, z),
                           plane_no=(0, 0, 1), clear_inner=True, clear_outer=False)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def aspects(v, f):
    """Per triangle: longest edge over the height on it (1.15 for an equilateral one)."""
    t = v[f]
    e = np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2)
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    return e.max(1) ** 2 / np.maximum(2 * area, 1e-12)


# ----------------------------------------------------------------------------------------------
# placing the scan
# ----------------------------------------------------------------------------------------------
def rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
         "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    return np.array(m)


def place(i):
    """The scan's verts in Blender axes (z up, y the game's -z), metres, the ground at z = 0,
    fitted to the box the model must fill. Returns (verts, triangles, box), the box being
    ((x0, x1), height, (y0, y1)) in Blender axes."""
    spec = SCANS[i]
    name = NAMES[i]
    v, f = scan_mesh(spec["scan"], spec["node"])
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
    v = v @ rot("x", spec["tilt"][0]).T @ rot("y", spec["tilt"][1]).T
    v -= (v.min(0) + v.max(0)) / 2
    zc = v[:, 2].min() + spec["bury"] * np.ptp(v[:, 2])     # the ground, in the scan's own size
    old = OLD.get(name)
    if old:
        wx, wy, h = old[0][1] - old[0][0], old[2][1] - old[2][0], old[1]
    best = None
    yaws = [spec["yaw"]] if spec["yaw"] is not None else list(range(0, 360, 2))
    for yaw in yaws:
        p = v @ rot("z", yaw).T
        skirt = 0.0
        for _ in range(3):                                   # the skirt's depth depends on the scale
            up = p[p[:, 2] >= zc - skirt]
            lo, hi = up.min(0), up.max(0)
            ex, ey, ez = hi[0] - lo[0], hi[1] - lo[1], hi[2] - zc
            if old:
                sx, sy = wx / ex, wy / ey
                s = math.sqrt(sx * sy)
                sx, sy = (min(max(a, 0.85 * s), 1.15 * s) for a in (sx, sy))
                sz = min(max(h / ez, 0.85 * s), 1.15 * s)
            else:
                s = sx = sy = sz = spec["across"] / max(ex, ey)
            skirt = -BOTTOM / sz
        # the least stretch wins
        cost = abs(math.log(sx / s)) + abs(math.log(sy / s)) + abs(math.log(sz / s)) + (1e-3 if ey > ex else 0)
        if not old:
            cost = ey / ex                                   # the long side along x
        if best is None or cost < best[0] - 1e-9:
            best = (cost, yaw, (sx, sy, sz), s, lo, hi)
    cost, yaw, (sx, sy, sz), s, lo, hi = best
    p = v @ rot("z", yaw).T
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    p = (p - np.array([cx, cy, zc])) * np.array([sx, sy, sz])
    ex, ey, top = (hi[0] - lo[0]) * sx, (hi[1] - lo[1]) * sy, (hi[2] - zc) * sz
    if old:
        # on the old model's footprint: its middle where the old one's was
        ox, oy = (old[0][0] + old[0][1]) / 2, -(old[2][0] + old[2][1]) / 2
        box = ((ox - ex / 2, ox + ex / 2), top, (oy - ey / 2, oy + ey / 2))
        p[:, 0] += ox
        p[:, 1] += oy
    else:
        box = ((-ex / 2, ex / 2), top, (-ey / 2, ey / 2))
    print("%s: %s%s, %d triangles; yaw %d, scale %.2f (x %+.0f%%, z %+.0f%%, height %+.0f%%), %.0f%% buried"
          % (name, spec["scan"], "/" + spec["node"] if spec["node"] else "", len(f), yaw, s,
             100 * (sx / s - 1), 100 * (sy / s - 1), 100 * (sz / s - 1), 100 * spec["bury"]))
    return p, f, box


def fit_box(v, box):
    """Verts stretched (a few per cent at most) to fill the box exactly; the foot stays at BOTTOM."""
    (x0, x1), h, (y0, y1) = box
    lo, hi = v.min(0), v.max(0)
    out = np.empty_like(v)
    out[:, 0] = x0 + (v[:, 0] - lo[0]) / (hi[0] - lo[0]) * (x1 - x0)
    out[:, 1] = y0 + (v[:, 1] - lo[1]) / (hi[1] - lo[1]) * (y1 - y0)
    out[:, 2] = BOTTOM + (v[:, 2] - lo[2]) / (hi[2] - lo[2]) * (h - BOTTOM)
    return out


# ----------------------------------------------------------------------------------------------
# the skin and its three levels
# ----------------------------------------------------------------------------------------------
def skin(scan):
    """The scan drawn again in even 2 cm voxels and cut off under the ground."""
    ob = new_object("skin", get_verts(scan.data), get_tris(scan.data))
    m = ob.modifiers.new("remesh", "REMESH")
    m.mode = "VOXEL"
    m.voxel_size = VOXEL
    m.adaptivity = 0.0
    m.use_smooth_shade = True
    m = ob.modifiers.new("smooth", "SMOOTH")     # the voxels' steps and the scan's grit, not its form
    m.factor = 0.5
    m.iterations = 2
    ob = evaluated(ob, "skin")
    cut_below(ob, BOTTOM)
    return ob


def mend(ob, rounds=6, flat=12.0):
    """Edge flips where the stone is nearly flat across the edge and the flip makes the worse of
    the two triangles better: the splinters a collapse leaves on flat faces go. The rim's verts
    are put back on the cut."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for _ in range(rounds):
        flipped = 0
        bm.edges.ensure_lookup_table()
        for e in list(bm.edges):
            if not e.is_valid or len(e.link_faces) != 2:
                continue
            f0, f1 = e.link_faces
            if f0.normal.dot(f1.normal) < math.cos(math.radians(flat)):
                continue
            a, b = e.verts
            c = [x for x in f0.verts if x not in (a, b)][0]
            d = [x for x in f1.verts if x not in (a, b)][0]
            if c is d or any(set(x.verts) == {c, d} for x in c.link_edges):
                continue

            def asp(p, q, r):
                ls = [(p.co - q.co).length, (q.co - r.co).length, (r.co - p.co).length]
                ar = (q.co - p.co).cross(r.co - p.co).length
                return max(ls) ** 2 / max(ar, 1e-12)
            before = max(asp(a, b, c), asp(a, b, d))
            after = max(asp(c, d, a), asp(c, d, b))
            # the new pair must not fold: both sides of the new edge face as the old ones did
            n0 = (d.co - c.co).cross(a.co - c.co)
            n1 = (b.co - c.co).cross(d.co - c.co)
            ref = f0.normal + f1.normal
            if n0.length < 1e-10 or n1.length < 1e-10:
                continue
            if n0.dot(ref) * ((b.co - a.co).cross(c.co - a.co)).dot(ref) == 0:
                continue
            same = (n0.normalized().dot(n1.normalized()) > math.cos(math.radians(flat + 2)))
            if after < 0.8 * before and before > 2.2 and same:
                if bmesh.utils.edge_rotate(e, True) is not None:
                    flipped += 1
        bm.normal_update()
        if not flipped:
            break
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    # a vertex that stands so far out of (or into) its neighbours that one of its faces turns
    # more than 70 degrees from the vertex's own normal is a spike: it joins its neighbours
    # a small triangle folded right over (its normal across or against its vertices') goes first:
    # its shortest edge is drawn together
    for _ in range(40):
        bm.normal_update()
        folded = [f for f in bm.faces if min(f.normal.dot(x.normal) for x in f.verts) < 0.1]
        if not folded:
            break
        f = min(folded, key=lambda g: g.calc_area())
        ok = [e for e in f.edges if e.is_boundary or not (e.verts[0].is_boundary and e.verts[1].is_boundary)]
        e = min(ok or f.edges[:], key=lambda g: g.calc_length())
        bmesh.ops.collapse(bm, edges=[e])
        bmesh.ops.delete(bm, geom=[g for g in bm.faces if g.calc_area() < 1e-10], context="FACES")
    for _ in range(12):
        bm.normal_update()
        moves = []
        for x in bm.verts:
            if not x.is_boundary and any(f.normal.dot(x.normal) < 0.34 for f in x.link_faces):
                near = [e.other_vert(x).co for e in x.link_edges]
                moves.append((x, sum(near[1:], near[0].copy()) / len(near)))
        if not moves:
            break
        for x, co in moves:
            x.co = co
    for x in bm.verts:
        if x.is_boundary:
            x.co.z = BOTTOM
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def collapse(src, target, name, flat=12.0):
    """src collapsed to at most `target` triangles (quadric error), a new object."""
    ob = new_object(name, get_verts(src.data), get_tris(src.data))
    n = len(ob.data.polygons)
    ratio = target / n
    for _ in range(12):
        ob.modifiers.clear()
        m = ob.modifiers.new("decimate", "DECIMATE")
        m.decimate_type = "COLLAPSE"
        m.ratio = ratio
        m.use_collapse_triangulate = True
        out = evaluated(ob, name + "_try", keep=True)
        got = len(out.data.polygons)
        if got <= target:
            remove(ob)
            out.name = name
            mend(out, flat=flat)
            return out
        remove(out)
        ratio *= 0.995 * target / got
    raise RuntimeError("could not reach %d triangles" % target)


def hull_like(skin_ob):
    """The skin with its hollows filled a little: what the far twin is collapsed from, so that
    sixty triangles go to the outline and not to dents."""
    ob = new_object("outline", get_verts(skin_ob.data), get_tris(skin_ob.data))
    m = ob.modifiers.new("smooth", "LAPLACIANSMOOTH")
    m.lambda_factor = 4.0
    m.lambda_border = 0.0
    m.iterations = 3
    m.use_volume_preserve = True
    return evaluated(ob, "outline")


def mark_creases(ob):
    """All faces smooth; edges folded more than CREASE degrees, where they run in a chain of
    CREASE_CHAIN or more, sharp (the exporter splits the vertices there)."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.edges.ensure_lookup_table()
    lim = math.cos(math.radians(CREASE))
    wide = math.cos(math.radians(CREASE_WIDE))
    # each face's normal averaged with its neighbours' (by area): a pit one triangle wide averages
    # out, the two sides of a broken edge do not
    broad = []
    for f in bm.faces:
        n = f.normal * f.calc_area()
        for e in f.edges:
            for g in e.link_faces:
                if g is not f:
                    n = n + g.normal * g.calc_area()
        broad.append(n.normalized() if n.length > 1e-12 else f.normal.copy())
    cand = set()
    for e in bm.edges:
        if len(e.link_faces) == 2:
            f0, f1 = e.link_faces
            if f0.normal.dot(f1.normal) < lim and broad[f0.index].dot(broad[f1.index]) < wide:
                cand.add(e.index)
    sharp, seen = set(), set()
    for start in sorted(cand):
        if start in seen:
            continue
        chain, todo = [], [start]
        seen.add(start)
        while todo:
            k = todo.pop()
            chain.append(k)
            for x in bm.edges[k].verts:
                for e in x.link_edges:
                    if e.index in cand and e.index not in seen:
                        seen.add(e.index)
                        todo.append(e.index)
        if len(chain) >= CREASE_CHAIN:
            sharp.update(chain)
    for e in bm.edges:
        e.smooth = e.index not in sharp
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me)
    bm.free()
    me.update()
    return len(sharp)


def weighted_normals(ob, name):
    """A copy of ob with its corner normals weighted by face area and corner angle; ob stays."""
    m = ob.modifiers.new("normals", "WEIGHTED_NORMAL")
    m.mode = "FACE_AREA_WITH_ANGLE"
    m.weight = 50
    m.keep_sharp = True
    return evaluated(ob, name, keep=True)


def turned_faces(me):
    """Triangles with a corner normal across or against the triangle's own: they would shade as
    a dark speck."""
    cn = np.empty(len(me.loops) * 3)
    me.corner_normals.foreach_get("vector", cn)
    fn = np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("normal", fn)
    d = np.einsum("fkc,fc->fk", cn.reshape(-1, 3, 3), fn.reshape(-1, 3))
    return [int(k) for k in np.flatnonzero(d.min(1) < 0.08)]


def squash(ob, faces):
    """The shortest edge of each of these triangles drawn together."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.faces.ensure_lookup_table()
    edges = []
    for k in faces:
        f = bm.faces[k]
        ok = [e for e in f.edges if e.is_boundary or not (e.verts[0].is_boundary and e.verts[1].is_boundary)]
        e = min(ok or f.edges[:], key=lambda g: g.calc_length())
        if not any(set(e.verts) & set(g.verts) for g in edges):
            edges.append(e)
    bmesh.ops.collapse(bm, edges=edges)
    bmesh.ops.delete(bm, geom=[g for g in bm.faces if g.calc_area() < 1e-10], context="FACES")
    for x in bm.verts:
        if x.is_boundary:
            x.co.z = BOTTOM
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


# ----------------------------------------------------------------------------------------------
# ambient occlusion
# ----------------------------------------------------------------------------------------------
def scan_occlusion(v, f, seed):
    """Ambient occlusion at AO_POINTS of the scan's vertices (all, if it has fewer): the share of
    AO_RAYS rays, spread evenly over the half-ball about the normal, that get AO_REACH metres
    clear of the stone, a near hit counting for more than a far one. Returns (points, ao)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    rng = np.random.default_rng(seed)
    # vertex normals, by area
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    used = np.linalg.norm(vn, axis=1) > 1e-12
    idx = np.flatnonzero(used)
    if len(idx) > AO_POINTS:
        idx = np.sort(rng.choice(idx, AO_POINTS, replace=False))
    n = vn[idx] / np.linalg.norm(vn[idx], axis=1)[:, None]
    p = v[idx] + n * 0.004
    # one fan of rays about +z, turned to each normal (and spun by a random angle about it)
    u1, u2 = (np.arange(AO_RAYS) + 0.5) / AO_RAYS, rng.random(AO_RAYS)
    r, ph = np.sqrt(1 - u1 * u1), 2 * math.pi * u2            # evenly over the half-ball, not by the
    fan = np.stack([r * np.cos(ph), r * np.sin(ph), u1], axis=1)   # cosine: shallow hollows count too
    t1 = np.cross(n, np.where(np.abs(n[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]]))
    t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(n, t1)
    spin = rng.random(len(idx)) * 2 * math.pi
    c, s = np.cos(spin)[:, None], np.sin(spin)[:, None]
    t1, t2 = c * t1 + s * t2, -s * t1 + c * t2
    tree = BVHTree.FromPolygons([tuple(q) for q in v], [tuple(int(a) for a in t) for t in f])
    ao = np.empty(len(idx))
    for k in range(len(idx)):
        o = Vector(p[k])
        dirs = fan[:, 0:1] * t1[k] + fan[:, 1:2] * t2[k] + fan[:, 2:3] * n[k]
        occ = 0.0
        for d in dirs:
            hit = tree.ray_cast(o, Vector(d), AO_REACH)
            if hit[0] is not None:
                occ += math.sqrt(1.0 - hit[3] / AO_REACH)
        ao[k] = 1.0 - occ / AO_RAYS
    return v[idx], ao


def occlusion_at(ob, pts, ao):
    """Per vertex of ob: the scan's occlusion averaged over the scan points within reach of the
    vertex (reach: 0.6 of its mean edge), the nearest point's if none is. Scaled so that the open
    faces come out at 1."""
    me = ob.data
    v = get_verts(me)
    f = get_tris(me)
    # mean edge length at each vertex
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    ln = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    tot, cnt = np.zeros(len(v)), np.zeros(len(v))
    for k in range(2):
        np.add.at(tot, e[:, k], ln)
        np.add.at(cnt, e[:, k], 1)
    reach = 0.6 * tot / np.maximum(cnt, 1)
    out = np.empty(len(v))
    for a in range(0, len(v), 256):
        d = np.linalg.norm(v[a:a + 256, None, :] - pts[None, :, :], axis=2)
        w = np.exp(-0.5 * (d / (0.5 * reach[a:a + 256, None])) ** 2) * (d < reach[a:a + 256, None])
        sw = w.sum(1)
        near = ao[np.argmin(d, axis=1)]
        out[a:a + 256] = np.where(sw > 1e-9, (w * ao[None, :]).sum(1) / np.maximum(sw, 1e-9), near)
    return out


def set_uv(ob, u, height):
    """TEXCOORD_0 = (u, -(1 + h)). The exporter writes v as 1 - (Blender's v), so Blender's is 2 + h."""
    me = ob.data
    v = get_verts(me)
    h = np.clip(v[:, 2] / height, 0.0, 1.0)
    layer = me.uv_layers.new(name="ao_height")
    li = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", li)
    uv = np.stack([u[li], 2.0 + h[li]], axis=1)
    layer.data.foreach_set("uv", uv.ravel())


# ----------------------------------------------------------------------------------------------
# export
# ----------------------------------------------------------------------------------------------
def export(ob, name, smooth):
    ob.name = name
    ob.data.name = name
    me = ob.data
    me.materials.clear()
    me.materials.append(material(STONE, smooth))
    me.polygons.foreach_set("material_index", [0] * len(me.polygons))
    if not smooth:
        me.polygons.foreach_set("use_smooth", [False] * len(me.polygons))
    me.update()
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    path = os.path.join(MODEL_DIR, name + ".glb")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_apply=True,
                              export_yup=True, export_normals=True, export_texcoords=smooth,
                              export_materials="EXPORT", export_animations=False)
    v = get_verts(me)
    lo, hi = v.min(0), v.max(0)
    a = aspects(v, get_tris(me))
    print("wrote %-11s %4d triangles %4d verts  x %.2f..%.2f  height %.2f..%.2f  z %.2f..%.2f  %s  thin: median %.1f, %d over 8" % (
        name, len(me.polygons), len(me.vertices), lo[0], hi[0], lo[2], hi[2], -hi[1], -lo[1],
        me.materials[0].name, float(np.median(a)), int((a > 8).sum())))


def boulder(i):
    name = NAMES[i]
    v, f, box = place(i)
    scan = new_object("scan", v, f)
    sk = skin(scan)
    pts, ao = scan_occlusion(v, f, 9100 + i)
    open_ao = float(np.percentile(ao[pts[:, 2] > 0], 90))
    print("  occlusion on the scan: median %.2f, 5%% under %.2f, open faces %.2f" % (
        float(np.median(ao)), float(np.percentile(ao, 5)), open_ao))
    outline = hull_like(sk)
    for suffix in ("", "_mid", "_far"):
        low = collapse(outline if suffix == "_far" else sk, BUDGET[suffix] - (4 if suffix == "_far" else 20), name + suffix,
                       flat=30.0 if suffix == "_far" else 12.0)
        if suffix == "_far":
            # Smooth-shaded, with the same TEXCOORD_0: flat-shaded, its few faces read as cut gems
            # 10-40 m off, and with no u or v the shader couldn't tell stone from moss. (Its shape
            # is as it always was: the scenery settles and places rocks by it.)
            set_verts(low.data, fit_box(get_verts(low.data), box))
            u = np.clip(occlusion_at(low, pts, ao) / open_ao, 0.0, 1.0)
            set_uv(low, u, box[1])
            export(low, name + suffix, smooth=True)
            continue
        for _ in range(10):
            before = get_verts(low.data)
            set_verts(low.data, fit_box(before, box))
            n = mark_creases(low)
            done = weighted_normals(low, name + suffix)
            turned = turned_faces(done.data)
            if not turned:
                break
            remove(done)
            squash(low, turned)
        else:
            raise RuntimeError("%s: triangles turned against their normals" % (name + suffix))
        set_verts(low.data, before)             # the occlusion is looked up where the scan is
        u = np.clip(occlusion_at(low, pts, ao) / open_ao, 0.0, 1.0)
        remove(low)
        low = done
        set_uv(low, u, box[1])
        print("  %s: %d crease edges; u median %.2f, least %.2f, %d%% under 0.8" % (
            name + suffix, n, float(np.median(u)), float(u.min()), round(100 * float((u < 0.8).mean()))))
        export(low, name + suffix, smooth=True)


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def preview_scene(samples=48):
    """Soft daylight over a mid-grey ground."""
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    try:
        sc.cycles.use_denoising = True
    except Exception:
        pass
    sc.view_settings.view_transform = "Standard"
    sc.render.image_settings.file_format = "PNG"
    world = bpy.data.worlds.get("preview") or bpy.data.worlds.new("preview")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.75, 0.82, 0.95, 1)
    bg.inputs["Strength"].default_value = 0.9
    sc.world = world
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 2.6
    sun.data.angle = math.radians(12)
    sun.rotation_euler = (math.radians(50), 0, math.radians(110))
    sc.collection.objects.link(sun)
    ground = new_object("ground", [(-200, -200, 0), (200, -200, 0), (200, 200, 0), (-200, 200, 0)], [(0, 1, 2, 3)])
    ground.data.materials.append(material("#808080"))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def look_material(kind):
    """For the wire and occlusion sheets: the triangles' edges drawn dark on the stone, or the
    stone shaded by TEXCOORD_0's u alone."""
    mat = bpy.data.materials.get("look_" + kind)
    if mat:
        return mat
    mat = bpy.data.materials.new("look_" + kind)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.85
    if kind == "wire":
        wire = nt.nodes.new("ShaderNodeWireframe")
        wire.use_pixel_size = True
        wire.inputs["Size"].default_value = 1.1
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.inputs["Color1"].default_value = (0.42, 0.41, 0.38, 1)
        mix.inputs["Color2"].default_value = (0.01, 0.01, 0.01, 1)
        nt.links.new(wire.outputs["Fac"], mix.inputs["Fac"])
        nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        uv = nt.nodes.new("ShaderNodeUVMap")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])
        em = nt.nodes.new("ShaderNodeEmission")
        gam = nt.nodes.new("ShaderNodeGamma")       # u as the grey the eye reads, not as light
        gam.inputs["Gamma"].default_value = 2.2
        nt.links.new(sep.outputs["X"], gam.inputs["Color"])
        nt.links.new(gam.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], nt.nodes["Material Output"].inputs["Surface"])
    return mat


def load(name, loc=(0, 0, 0), turn=0.0, scale=1.0, look=None):
    """The exported .glb as the importer reads it: its own normals and shading, nothing changed."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.data.objects if o not in before]
    for o in obs:
        if o.parent is None:
            o.location = loc
            o.rotation_mode = "XYZ"
            o.rotation_euler = (o.rotation_euler[0], o.rotation_euler[1], turn)
            o.scale = (scale, scale, scale)
        if look and o.type == "MESH":
            o.data.materials.clear()
            o.data.materials.append(look_material(look))
    return obs


def aim(cam, pos, target, fov_deg):
    from mathutils import Vector
    cam.location = pos
    d = Vector(target) - Vector(pos)
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam.data.sensor_width = 36
    cam.data.lens = 18 / math.tan(math.radians(fov_deg) / 2)


def render(path, w, h):
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def post(x, y):
    p = new_object("post", [(0.1, 0.1, 0), (-0.1, 0.1, 0), (-0.1, -0.1, 0), (0.1, -0.1, 0),
                            (0.1, 0.1, 1.8), (-0.1, 0.1, 1.8), (-0.1, -0.1, 1.8), (0.1, -0.1, 1.8)],
                   [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)])
    p.location = (x, y, 0)   # a rider's height for scale
    p.data.materials.append(material("#30506a"))


def sheet(kind):
    """sheet: three rows, near in front, mid behind, far at the back, five rocks across.
    wire: the near models, their triangles drawn. ao: near in front and mid behind, shaded by u."""
    reset_scene()
    cam = preview_scene(samples=64)
    n = len(NAMES)
    step = 3.6
    x0 = -step * (n - 1) / 2
    if kind == "sheet":
        for k in range(n):
            load(NAMES[k], (x0 + step * k, 0, 0))
            load(NAMES[k] + "_mid", (x0 + step * k, 4.2, 0))
            load(NAMES[k] + "_far", (x0 + step * k, 8.6, 0))
        post(x0 + step * (n - 1) + 2.2, 4.2)
        aim(cam, (0.0, -16.0, 11.5), (0, 3.4, 0.2), 58)
        size = (2200, 1300)
    elif kind == "wire":
        for k in range(n):
            load(NAMES[k], (x0 + step * k, 0, 0), look="wire")
            load(NAMES[k], (x0 + step * k, 4.2, 0), turn=math.pi, look="wire")
        aim(cam, (0.0, -13.5, 9.5), (0, 1.6, 0.2), 58)
        size = (2600, 1300)
    else:
        for k in range(n):
            load(NAMES[k], (x0 + step * k, 0, 0), look="ao")
            load(NAMES[k] + "_mid", (x0 + step * k, 4.2, 0), look="ao")
        aim(cam, (0.0, -13.5, 9.5), (0, 1.6, 0.2), 58)
        size = (2200, 1100)
    path = os.path.join(PREV, "boulders_%s.png" % kind)
    render(path, *size)
    if os.path.isdir(SHEET_DIR):
        shutil.copyfile(path, os.path.join(SHEET_DIR, "boulders-%s.png" % kind))
    print("preview", path)


def previews(names, sheets=True):
    from PIL import Image
    os.makedirs(PREV, exist_ok=True)
    tmp = os.path.join(PREV, "_tmp.png")
    for name in names:
        reset_scene()
        cam = preview_scene()
        obs = load(name)
        pts = np.concatenate([get_verts(o.data) for o in obs if o.type == "MESH"])
        h = float(pts[:, 1].max())            # the importer leaves the mesh y up, the object turned
        size = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 2]), h))
        tiles = []
        # three-quarter views from two sides and from a rider's eye, then as the game sees it from 20 m
        for az, up in ((35, 1.5), (215, 1.5), (125, 0.9)):
            a = math.radians(az)
            dist = size * 2.2
            aim(cam, (dist * math.cos(a), dist * math.sin(a), up), (0, 0, h * 0.42), 34)
            render(tmp, 560, 560)
            tiles.append(Image.open(tmp).convert("RGB"))
        a = math.radians(35)
        fov = 2 * math.degrees(math.atan(math.tan(math.radians(30)) * 280 / 1920))
        aim(cam, (20 * math.cos(a), 20 * math.sin(a), 1.6), (0, 0, h * 0.5), fov)
        render(tmp, 280, 280)
        tiles.append(Image.open(tmp).convert("RGB").resize((560, 560), Image.NEAREST))
        out = Image.new("RGB", (560 * 4, 560))
        for k, t in enumerate(tiles):
            out.paste(t, (560 * k, 0))
        out.save(os.path.join(PREV, name + ".png"))
        print("preview", name)
    if sheets:
        for kind in ("sheet", "wire", "ao"):
            sheet(kind)
    if os.path.exists(tmp):
        os.remove(tmp)


def main():
    args = sys.argv[1:]
    what = [a for a in args if a in ("models", "previews")] or ["models", "previews"]
    names = [a for a in args if a in NAMES] or NAMES
    if "models" in what:
        os.makedirs(MODEL_DIR, exist_ok=True)
        for name in names:
            reset_scene()
            boulder(NAMES.index(name))
    if "previews" in what:
        shown = []
        for name in names:
            shown += [name, name + "_mid", name + "_far"]
        previews(shown, sheets=len(names) == len(NAMES))


if __name__ == "__main__":
    main()
