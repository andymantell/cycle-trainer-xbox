# build_rocks.py - builds the "Red rock canyon" sandstone models: boulders/outcrops and hoodoos.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/rocks/build_rocks.py              # models + previews
#     python3 -I tools/rocks/build_rocks.py models       # only the .glb files
#     python3 -I tools/rocks/build_rocks.py previews     # only the Cycles previews (needs the models)
#     python3 -I tools/rocks/build_rocks.py models hoodoo_1 redrock_0   # only the named ones
#
# Output (relative to the repo root):
#     game/assets/models/redrock_{0,1,2}.glb       <= 700 triangles  layered sandstone outcrops
#     game/assets/models/redrock_{0,1,2}_far.glb   <= 30 triangles   their far twins (same silhouette)
#     game/assets/models/hoodoo_{0,1}.glb          <= 1500 triangles eroded spires under a caprock
#     game/assets/rocks/previews/*.png             Cycles previews of the exported .glb files
#
# How a model is made: slabs (one per bed of rock: hard beds stand proud, soft beds are eaten back)
# are fused with a voxel remesh, their edges rounded by smoothing, the surface pushed about by
# noise, and the result decimated to the triangle budget. The beds are then cut into the mesh as
# horizontal edge loops, so every triangle lies in one bed and takes that bed's colour.
#
# Conventions (as the other models): Y up, metres, origin at the base centre, no node transform,
# no UVs and no textures (the game lays its rock photo on triplanar and keys it to the colour).
# One primitive per colour with POSITION and NORMAL (flat), the colour as baseColorFactor.
# The walls run 5-8 cm into the ground and there is no underside. All seeds are fixed: the
# build is deterministic. Then check with:  python3 -I tools/rocks/check_rocks.py
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
MODEL_DIR = os.path.join(ROOT, "game", "assets", "models")
PREV = os.path.join(ROOT, "game", "assets", "rocks", "previews")

import bpy  # noqa: E402
import bmesh  # noqa: E402  (after bpy)

# Triangle budgets (game/tests/models_test.cpp budget()).
BUDGET_ROCK, BUDGET_FAR, BUDGET_HOODOO = 700, 30, 1500

# The canyon's palette, as game/blender/biomes.py has it (sRGB hex).
STRATA = ["#b9603a", "#cf7d4c", "#a24f30", "#d99a66", "#c2643a"]
CAP = "#8a4a2a"       # the hoodoos' caprock
SHADE = "#7c3d25"     # under a ledge: a24f30 darkened, desert varnish and its own shadow

# What the models replace (game axes: x, height, z), to keep footprint and height.
OLD = {
    "redrock_0": ((-1.196, 1.496), 0.788, (-0.858, 0.785)),
    "redrock_1": ((-1.431, 1.133), 0.787, (-0.900, 0.971)),
    "redrock_2": ((-1.048, 1.468), 0.781, (-1.000, 1.270)),
    "hoodoo_0": ((-1.379, 1.517), 4.991, (-1.433, 1.306)),
    "hoodoo_1": ((-1.905, 1.853), 7.057, (-1.767, 1.720)),
}


# ----------------------------------------------------------------------------------------------
# colours
# ----------------------------------------------------------------------------------------------
def _rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def tone(h, f):
    return "#" + "".join("%02x" % max(0, min(255, round(c * f * 255))) for c in _rgb(h))


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def material(hex_colour):
    name = "c_" + hex_colour.lstrip("#")
    mat = bpy.data.materials.get(name)
    if mat is None:
        rgb = [srgb_to_linear(c) for c in _rgb(hex_colour)]
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.8
        mat.diffuse_color = (*rgb, 1.0)
    return mat


# ----------------------------------------------------------------------------------------------
# noise
# ----------------------------------------------------------------------------------------------
class Noise:
    """Smooth value noise on a repeating 3D lattice, in [-1, 1]."""

    def __init__(self, seed, n=32):
        self.n = n
        self.g = np.random.default_rng(seed).random((n, n, n)) * 2 - 1

    def __call__(self, p):
        p = np.asarray(p, float)
        i = np.floor(p).astype(int)
        f = p - i
        f = f * f * (3 - 2 * f)
        n, g = self.n, self.g
        x0, y0, z0 = (i[:, k] % n for k in range(3))
        x1, y1, z1 = (x0 + 1) % n, (y0 + 1) % n, (z0 + 1) % n
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]

        def lerp(a, b, t):
            return a + (b - a) * t
        return lerp(lerp(lerp(g[x0, y0, z0], g[x1, y0, z0], fx), lerp(g[x0, y1, z0], g[x1, y1, z0], fx), fy),
                    lerp(lerp(g[x0, y0, z1], g[x1, y0, z1], fx), lerp(g[x0, y1, z1], g[x1, y1, z1], fx), fy), fz)

    def fbm(self, p, octaves=3, gain=0.5):
        p = np.asarray(p, float)
        out, amp, tot = 0.0, 1.0, 0.0
        for k in range(octaves):
            out = out + amp * self(p * (2 ** k) + 7.3 * k)
            tot += amp
            amp *= gain
        return out / tot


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
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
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


def get_normals(me):
    n = np.empty(len(me.vertices) * 3)
    me.vertex_normals.foreach_get("vector", n)
    return n.reshape(-1, 3)


def evaluated(ob, name):
    """A new object holding ob's mesh with its modifiers applied; ob is removed."""
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(old)
    out = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(out)
    return out


def fuse(parts, voxel, smooth):
    """Parts (lists of verts, faces) fused into one skin, edges rounded."""
    verts, faces, base = [], [], 0
    for v, f in parts:
        verts += list(v)
        faces += [tuple(i + base for i in face) for face in f]
        base += len(v)
    ob = new_object("fuse", verts, faces)
    m = ob.modifiers.new("remesh", "REMESH")
    m.mode = "VOXEL"
    m.voxel_size = voxel
    m.adaptivity = 0.0
    if smooth:
        s = ob.modifiers.new("smooth", "SMOOTH")
        s.factor = 0.5
        s.iterations = smooth
    return evaluated(ob, "skin")


def clip_poly(poly, point, normal):
    """The polygon's part on the inner side of a line (Sutherland-Hodgman)."""
    out = []
    d = [(p[0] - point[0]) * normal[0] + (p[1] - point[1]) * normal[1] for p in poly]
    for k in range(len(poly)):
        a, b, da, db = poly[k], poly[(k + 1) % len(poly)], d[k], d[(k + 1) % len(poly)]
        if da <= 0:
            out.append(a)
        if (da < 0) != (db < 0) and da != db:
            t = da / (da - db)
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out if len(out) >= 3 else poly


def blocky_poly(rng, n, rx, ry, power=3.0, jitter=0.1, turn=0.0):
    """An irregular outline between an ellipse and a rectangle: a jointed block seen from above."""
    pts = []
    for k in range(n):
        a = (k + rng.uniform(-0.3, 0.3)) / n * 2 * math.pi
        c, s = math.cos(a), math.sin(a)
        r = (abs(c / rx) ** power + abs(s / ry) ** power) ** (-1 / power) * (1 + rng.uniform(-jitter, jitter))
        x, y = r * c, r * s
        pts.append((x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)))
    return pts


def chop(rng, poly, cuts, depth=(0.72, 0.92), joints=(0.3, 1.87)):
    """Corners broken off along the joints: two sets of cracks, nearly at right angles."""
    r = max(math.hypot(*p) for p in poly)
    for _ in range(cuts):
        a = joints[rng.integers(0, 2)] + rng.uniform(-0.15, 0.15) + math.pi * rng.integers(0, 2)
        n = (math.cos(a), math.sin(a))
        d = r * rng.uniform(*depth)
        poly = clip_poly(poly, (n[0] * d, n[1] * d), n)
    return poly


def prism(poly, z0, z1, shift=(0, 0), tilt=(0, 0)):
    """A slab: the outline from z0 up to z1 (tilt: how the top leans, m per m)."""
    n = len(poly)
    verts = [(x + shift[0], y + shift[1], z0 + tilt[0] * x + tilt[1] * y) for x, y in poly]
    verts += [(x + shift[0], y + shift[1], z1 + tilt[0] * x + tilt[1] * y) for x, y in poly]
    faces = [(k, (k + 1) % n, (k + 1) % n + n, k + n) for k in range(n)]
    faces += [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    return verts, faces


def lathe(radius, centre, z0, z1, nz, nt=96):
    """A closed skin of rings: radius(theta, z) -> r about centre(z) -> (x, y), arrays in and out."""
    th = np.linspace(0, 2 * math.pi, nt, endpoint=False)
    verts, faces = [], []
    for j in range(nz + 1):
        z = z0 + (z1 - z0) * j / nz
        r = radius(th, np.full(nt, z))
        cx, cy = centre(z)
        verts += [(cx + r[k] * math.cos(th[k]), cy + r[k] * math.sin(th[k]), z) for k in range(nt)]
    for j in range(nz):
        for k in range(nt):
            a, b = j * nt + k, j * nt + (k + 1) % nt
            faces.append((a, b, b + nt, a + nt))
    faces += [tuple(range(nt - 1, -1, -1)), tuple(range(nz * nt, nz * nt + nt))]
    return verts, faces


def cut_below(ob, z):
    """Everything under z removed, the cut left open."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-6, plane_co=(0, 0, z),
                           plane_no=(0, 0, 1), clear_inner=True, clear_outer=False)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def fit(v, name, bottom):
    """Verts stretched to the old model's footprint and height (Blender axes: y is the game's -z)."""
    (x0, x1), h, (gz0, gz1) = OLD[name]
    y0, y1 = -gz1, -gz0
    lo, hi = v.min(0), v.max(0)
    out = np.empty_like(v)
    out[:, 0] = x0 + (v[:, 0] - lo[0]) / (hi[0] - lo[0]) * (x1 - x0)
    out[:, 1] = y0 + (v[:, 1] - lo[1]) / (hi[1] - lo[1]) * (y1 - y0)
    out[:, 2] = bottom + (v[:, 2] - lo[2]) / (hi[2] - lo[2]) * (h - bottom)
    return out


def decimated(ob, target):
    src = bpy.data.objects.new("dec", ob.data.copy())
    bpy.context.scene.collection.objects.link(src)
    m = src.modifiers.new("tri", "TRIANGULATE")
    d = src.modifiers.new("dec", "DECIMATE")
    d.ratio = min(1.0, target / (2.0 * len(ob.data.polygons)))
    return evaluated(src, "low")


def cut_beds(ob, beds, snap, bottom):
    """The bed boundaries cut into the mesh as level edge loops. A vertex near a boundary is
    moved onto it rather than leaving a sliver beside it."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for v in bm.verts:  # the open rim stands level in the ground
        if v.is_boundary:
            v.co.z = bottom
    for z in beds:
        for v in bm.verts:
            if abs(v.co.z - z) < snap:
                v.co.z = z
    bmesh.ops.dissolve_degenerate(bm, dist=1e-4, edges=bm.edges[:])
    for z in beds:
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-5, plane_co=(0, 0, z),
                               plane_no=(0, 0, 1), clear_inner=False, clear_outer=False)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.dissolve_degenerate(bm, dist=1e-4, edges=bm.edges[:])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def to_budget(skin, budget, beds, snap, bottom, name):
    """The skin decimated so that, with the beds cut in, it comes just under the budget."""
    target, best = budget * 0.8, None
    for _ in range(8):
        low = decimated(skin, target)
        cut_beds(low, beds, snap, bottom)
        n = len(low.data.polygons)
        if n <= budget and (best is None or n > len(best.data.polygons)):
            if best is not None:
                bpy.data.objects.remove(best, do_unlink=True)
            best = low
        else:
            bpy.data.objects.remove(low, do_unlink=True)
        if budget * 0.96 <= n <= budget:
            break
        target *= (budget * 0.985) / n
    best.name = name
    return best


def paint(ob, colour_of):
    """One material per colour; colour_of(centre, normal) -> hex, arrays of face centres/normals in."""
    me = ob.data
    n = len(me.polygons)
    c, nr = np.empty(n * 3), np.empty(n * 3)
    me.polygons.foreach_get("center", c)
    me.polygons.foreach_get("normal", nr)
    cols = colour_of(c.reshape(-1, 3), nr.reshape(-1, 3))
    order = sorted(set(cols))
    me.materials.clear()
    for h in order:
        me.materials.append(material(h))
    me.polygons.foreach_set("material_index", [order.index(h) for h in cols])
    me.polygons.foreach_set("use_smooth", [False] * n)
    me.update()
    return order


def export(ob, name):
    ob.name = name
    ob.data.name = name
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    path = os.path.join(MODEL_DIR, name + ".glb")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_apply=True,
                              export_yup=True, export_normals=True, export_texcoords=False,
                              export_materials="EXPORT", export_animations=False)
    v = get_verts(ob.data)
    lo, hi = v.min(0), v.max(0)
    print("wrote %-14s %4d triangles  x %.2f..%.2f  height %.2f..%.2f  z %.2f..%.2f  colours %s" % (
        name, len(ob.data.polygons), lo[0], hi[0], lo[2], hi[2], -hi[1], -lo[1],
        " ".join(m.name[2:] for m in ob.data.materials)))


def bed_painter(beds, colours, cap_from=None):
    """Each face takes its bed's colour; the underside of a ledge is in shade."""
    edges = np.asarray(beds)

    def fn(c, n):
        k = np.searchsorted(edges, c[:, 2])
        out = []
        for i in range(len(c)):
            col = colours[min(k[i], len(colours) - 1)]
            if n[i, 2] < -0.3 and (cap_from is None or c[i, 2] < cap_from):
                col = SHADE
            out.append(col)
        return out
    return fn


# ----------------------------------------------------------------------------------------------
# red rock: an outcrop of bedded sandstone
# ----------------------------------------------------------------------------------------------
# Per rock: beds bottom to top as (share of the height, how far it stands out, colour), and the
# blocks beside the main mass as (x, y, radius, how many beds high).
ROCKS = [
    dict(seed=3100, rx=1.3, ry=0.8,
         beds=[(0.20, 0.80, STRATA[2]), (0.26, 1.00, STRATA[0]), (0.13, 0.76, STRATA[3]), (0.21, 0.97, STRATA[4]),
               (0.20, 0.80, STRATA[1])],
         top=(0.62, (-0.28, 0.08)), blocks=[(1.02, -0.38, 0.52, 3)], joints=(0.35, 1.9)),
    dict(seed=3101, rx=1.25, ry=0.92,
         beds=[(0.16, 0.90, STRATA[0]), (0.22, 0.76, STRATA[3]), (0.30, 1.00, STRATA[2]), (0.12, 0.78, STRATA[1]),
               (0.20, 0.90, STRATA[4])],
         top=(0.55, (0.25, -0.12)), blocks=[(-1.0, 0.5, 0.48, 3), (0.75, 0.72, 0.36, 2)], joints=(0.1, 1.65)),
    dict(seed=3102, rx=1.2, ry=1.05,
         beds=[(0.24, 0.92, STRATA[4]), (0.12, 0.75, STRATA[3]), (0.24, 1.00, STRATA[0]), (0.18, 0.80, STRATA[1]),
               (0.22, 0.93, STRATA[2])],
         top=(0.5, (-0.2, -0.25)), blocks=[(1.0, -0.5, 0.56, 4), (-0.3, 1.0, 0.4, 2)], joints=(0.6, 2.2)),
]
ROCK_BOTTOM = -0.05


def redrock_skin(i):
    """The outcrop at full detail, fitted to the old model's footprint; and its bed boundaries."""
    spec = ROCKS[i]
    rng = np.random.default_rng(spec["seed"])
    h = OLD["redrock_%d" % i][1]
    edges = np.cumsum([0.0] + [b[0] for b in spec["beds"]])
    edges = edges / edges[-1] * h
    nb = len(spec["beds"])
    base = blocky_poly(rng, 11, spec["rx"], spec["ry"], power=4.0, jitter=0.10)
    parts = []
    for k, (_, out, _) in enumerate(spec["beds"]):
        s = out * (1 - 0.10 * (edges[k] / h) ** 1.5)
        poly = [(x * s, y * s) for x, y in base]
        if k == nb - 1:  # the top bed is mostly gone: a remnant to one side
            f, off = spec["top"]
            poly = [(x * f / s * 0.9 + off[0], y * f / s * 0.9 + off[1]) for x, y in blocky_poly(rng, 8, spec["rx"], spec["ry"], 3.0, 0.1)]
        poly = chop(rng, poly, 4 if out > 0.9 else 2, depth=(0.62, 0.9), joints=spec["joints"])
        z0 = -0.4 if k == 0 else edges[k] - 0.012
        parts.append(prism(poly, z0, edges[k + 1], shift=rng.uniform(-0.035, 0.035, 2), tilt=rng.uniform(-0.02, 0.02, 2)))
    for bx, by, br, high in spec["blocks"]:  # blocks split off along the joints, the same beds in them
        turn = spec["joints"][0] + rng.uniform(-0.2, 0.2)
        bpoly = blocky_poly(rng, 7, br * 1.15, br * 0.9, power=3.5, jitter=0.08, turn=turn)
        for k in range(high):
            out = spec["beds"][k][1]
            poly = chop(rng, [(x * out, y * out) for x, y in bpoly], 1, joints=spec["joints"])
            top = edges[k + 1] - (0.04 if k == high - 1 else 0)
            parts.append(prism(poly, -0.4 if k == 0 else edges[k] - 0.012, top,
                               shift=(bx + rng.uniform(-0.03, 0.03), by + rng.uniform(-0.03, 0.03)),
                               tilt=rng.uniform(-0.05, 0.05, 2)))
    skin = fuse(parts, 0.022, 5)
    v, n = get_verts(skin.data), get_normals(skin.data)
    lump, grain = Noise(spec["seed"] + 1), Noise(spec["seed"] + 2)
    d = 0.06 * lump.fbm(v / 0.55, 3) + 0.012 * grain.fbm(v * np.array([1, 1, 4.0]) / 0.3, 2)
    # joints: cracks worn into grooves down the faces
    for a in spec["joints"]:
        nrm = np.array([math.cos(a), math.sin(a), 0.0])
        for off in rng.uniform(-0.8, 0.8, 2):
            dist = v @ nrm - off
            d -= 0.09 * np.exp(-(dist / 0.055) ** 2) * (0.5 + 0.5 * lump(v / 0.7 + 3.1))
    v = v + n * d[:, None]
    # the top worn uneven, lowest where the wind and water run off
    v[:, 2] -= np.clip(n[:, 2], 0, 1) * 0.03 * (1 + lump.fbm(v / 0.4 + 11.0, 2)) * (v[:, 2] > 0.2)
    set_verts(skin.data, v)
    cut_below(skin, ROCK_BOTTOM)
    v = fit(get_verts(skin.data), "redrock_%d" % i, ROCK_BOTTOM)
    set_verts(skin.data, v)
    return skin, [float(e) for e in edges[1:-1]], [b[2] for b in spec["beds"]]


def redrock(i):
    name = "redrock_%d" % i
    skin, beds, colours = redrock_skin(i)
    low = to_budget(skin, BUDGET_ROCK, beds, 0.035, ROCK_BOTTOM, name)
    set_verts(low.data, fit(get_verts(low.data), name, ROCK_BOTTOM))
    paint(low, bed_painter(beds, colours))
    export(low, name)
    far = redrock_far(low, beds, name + "_far")
    export(far, name + "_far")


def redrock_far(near, beds, name):
    """The far twin: three six-sided rings and a lid (28 triangles), drawn round the near model."""
    me = near.data
    v = get_verts(me)
    lo, hi = v.min(0), v.max(0)
    c = (lo + hi) / 2
    h = hi[2]
    zmid = beds[1]
    levels = [(lo[2], lo[2] - 1, h * 0.22, 0.97), (zmid, zmid - h * 0.16, zmid + h * 0.12, 0.97), (h, h * 0.5, h + 1, 0.86)]
    dirs = [(k + 0.25) / 6 * 2 * math.pi for k in range(6)]
    verts = []
    for z, a, b, f in levels:
        sel = v[(v[:, 2] >= a) & (v[:, 2] <= b)]
        for t in dirs:
            r = max(float(np.max((sel[:, 0] - c[0]) * math.cos(t) + (sel[:, 1] - c[1]) * math.sin(t))), 0.15) * f
            verts.append((c[0] + r * math.cos(t), c[1] + r * math.sin(t), z))
    faces = []
    for j in range(2):
        for k in range(6):
            a, b = j * 6 + k, j * 6 + (k + 1) % 6
            if (k + j) % 2:
                faces += [(a, b, b + 6), (a, b + 6, a + 6)]
            else:
                faces += [(a, b, a + 6), (b, b + 6, a + 6)]
    faces += [(12, 13, 14), (12, 14, 15), (12, 15, 17), (15, 16, 17)]
    far = new_object(name, verts, faces)
    fv = get_verts(far.data)
    flo, fhi = fv.min(0), fv.max(0)
    fv[:, :2] = lo[:2] + (fv[:, :2] - flo[:2]) / (fhi[:2] - flo[:2]) * (hi[:2] - lo[:2])
    set_verts(far.data, fv)
    # each tier in the colour the near model shows most of there
    n = len(me.polygons)
    pc, area, mi, pn = np.empty(n * 3), np.empty(n), np.empty(n, int), np.empty(n * 3)
    me.polygons.foreach_get("center", pc)
    me.polygons.foreach_get("area", area)
    me.polygons.foreach_get("material_index", mi)
    me.polygons.foreach_get("normal", pn)
    pc, pn = pc.reshape(-1, 3), pn.reshape(-1, 3)
    names = ["#" + m.name[2:] for m in me.materials]

    def most(mask):
        w = np.bincount(mi[mask], weights=area[mask], minlength=len(names))
        w[[k for k, nm in enumerate(names) if nm == SHADE]] = 0
        return names[int(np.argmax(w))]
    side = pn[:, 2] < 0.5
    tiers = [most(side & (pc[:, 2] < zmid)), most(side & (pc[:, 2] >= zmid)), most(~side & (pc[:, 2] > h * 0.6))]

    def fn(cc, nn):
        return [tiers[2] if nn[k, 2] > 0.9 else tiers[0] if cc[k, 2] < zmid else tiers[1] for k in range(len(cc))]
    paint(far, fn)
    return far


# ----------------------------------------------------------------------------------------------
# hoodoo: a spire of soft beds under a hard cap
# ----------------------------------------------------------------------------------------------
HOODOO_BOTTOM = -0.08
SOFT = [STRATA[1], tone(STRATA[4], 1.06), STRATA[3], STRATA[1]]
HARD = [STRATA[0], STRATA[2], STRATA[4], tone(STRATA[0], 0.93)]


def spire(rng, noise, h, r, beds, origin=(0.0, 0.0), neck=0.52, sides=6, voxel_nz=None):
    """One spire as lathe + cap blocks. beds: (z0, z1, hard) bottom to top; the last is the cap
    and the one under it the neck. Returns parts."""
    cap0, cap1 = beds[-1][0], beds[-1][1]
    neck0 = beds[-2][0]
    phase = rng.uniform(0, 6.28, len(beds))
    proud = rng.uniform(0.02, 0.15, len(beds))
    eaten = rng.uniform(0.12, 0.3, len(beds))
    nside = rng.integers(4, 8, len(beds))
    squash, turn = rng.uniform(0.8, 0.92), rng.uniform(0, math.pi)
    lean = rng.uniform(-1, 1, 2) * 0.07 * r
    seed_off = rng.uniform(0, 20, 3)

    def centre(z):
        t = max(z, 0.0) / h
        w = noise(np.array([[z * 0.35 + seed_off[0], 1.7, 4.2], [z * 0.35 + seed_off[1], 8.1, 0.3]]))
        return origin[0] + lean[0] * t + 0.2 * r * w[0] * t, origin[1] + lean[1] * t + 0.2 * r * w[1] * t

    def radius(th, z):
        z0 = z[0]
        t = min(max(z0 / h, 0.0), 1.0)
        env = r * (0.25 + 0.17 * (1 - t) ** 1.2) + r * 0.62 * math.exp(-max(z0, 0.0) / (0.07 * h))
        m, hard, k = 1.0, False, 0
        for k, (a, b, hd) in enumerate(beds[:-1]):
            if a <= z0 < b or (k == len(beds) - 2 and z0 >= a):
                u = min((z0 - a) / (b - a), 1.0)
                hard = hd
                if hd:      # stands proud, its corners rounded
                    m = 1.0 + proud[k] - 0.10 * abs(2 * u - 1) ** 4
                else:       # a slope off the ledge below, eaten back deepest under the bed above
                    m = 1.0 - eaten[k] * u ** 0.75
                if k == len(beds) - 2:  # the neck
                    m = (1.0 - (1 - neck) * math.sin(min(u * 1.25, 1.0) * math.pi / 2) ** 0.8)
                break
        if z0 < 0:
            m = 1.0
        p = np.stack([np.cos(th) * 1.3 + seed_off[0], np.sin(th) * 1.3 + seed_off[1], np.full_like(th, z0 * 0.45)], 1)
        wob = 1 + 0.24 * noise.fbm(p, 2)
        if hard:  # jointed: a rough polygon
            seg = 2 * math.pi / nside[k]
            a = np.mod(th + phase[k], seg) - seg / 2
            wob *= 1 - 0.4 * (1 - math.cos(seg / 2) / np.cos(a))
        else:     # gullied by the rain
            q = np.stack([np.cos(th) * 3.5 + seed_off[2], np.sin(th) * 3.5, np.full_like(th, z0 * 0.25)], 1)
            wob *= 1 + (0.07 + 0.10 * math.exp(-max(z0, 0.0) / (0.12 * h))) * noise(q)
        ell = 1.0 / np.sqrt(np.cos(th - turn) ** 2 + (np.sin(th - turn) / squash) ** 2)
        return env * m * wob * ell

    top = cap0 + 0.02
    parts = [lathe(radius, centre, -0.5, top, int((top + 0.5) / 0.035))]
    # the caprock: a hard slab wider than the neck, and what is left of the bed above it
    cx, cy = centre(cap0)
    rn = float(np.mean(radius(np.linspace(0, 6.28, 24), np.full(24, neck0 + (cap0 - neck0) * 0.9))))
    rc = max(rn * 2.0, 0.40 * r)
    th = cap1 - cap0
    poly = chop(rng, blocky_poly(rng, 9, rc, rc * rng.uniform(0.8, 0.9), 3.0, 0.08, turn=rng.uniform(0, 3)), 2, (0.8, 0.95))
    parts.append(prism(poly, cap0 - 0.03, cap0 + th * 0.62, shift=(cx + rng.uniform(-0.1, 0.1) * rc, cy + rng.uniform(-0.1, 0.1) * rc),
                       tilt=rng.uniform(-0.05, 0.05, 2)))
    poly = chop(rng, blocky_poly(rng, 7, rc * 0.66, rc * 0.52, 3.0, 0.1, turn=rng.uniform(0, 3)), 1, (0.75, 0.9))
    parts.append(prism(poly, cap0 + th * 0.5, cap1, shift=(cx + rng.uniform(-0.2, 0.2) * rc, cy + rng.uniform(-0.2, 0.2) * rc),
                       tilt=rng.uniform(-0.08, 0.08, 2)))
    return parts


def make_beds(rng, h, n, cap, neck, first=0.13):
    """Bed boundaries: a soft apron, n alternating beds, the neck, the cap. Returns (z0, z1, hard)."""
    body = h * (1 - cap - neck - first)
    w = np.array([rng.uniform(0.5, 1.6) * (0.6 if k % 2 == 0 else 1.0) for k in range(n)])
    w = w / w.sum() * body
    z, out = h * first, [(0.0, h * first, False)]
    for k in range(n):
        out.append((z, z + w[k], k % 2 == 0))
        z += w[k]
    out.append((z, z + h * neck, False))
    out.append((h * (1 - cap), h, True))
    return out


def hoodoo(i):
    name = "hoodoo_%d" % i
    rng = np.random.default_rng(2800 + i)
    noise = Noise(2850 + i)
    h = OLD[name][1]
    r = 1.45 if i == 0 else 1.85
    if i == 0:
        beds = make_beds(rng, h, 7, 0.10, 0.10)
        parts = spire(rng, noise, h, r, beds, neck=0.5)
        cap_from = beds[-1][0]
    else:   # a taller one, with a lesser spire standing against it
        beds = make_beds(rng, h, 9, 0.085, 0.08, first=0.11)
        parts = spire(rng, noise, h, r, beds, origin=(-0.22, 0.1), neck=0.5, sides=5)
        k2 = 5
        h2 = beds[k2][1]
        beds2 = beds[:k2 - 1] + [(beds[k2 - 1][0], beds[k2 - 1][1], False), beds[k2]]
        parts += spire(rng, noise, h2 * 1.0, r * 0.62, beds2, origin=(0.95, -0.5), neck=0.55, sides=5)
        cap_from = beds[-1][0]
    skin = fuse(parts, 0.04, 4)
    v, n = get_verts(skin.data), get_normals(skin.data)
    d = 0.08 * noise.fbm(v / 0.7 + 5.0, 3) + 0.02 * noise.fbm(v * np.array([1, 1, 3.5]) / 0.35, 2)
    v = v + n * d[:, None]
    set_verts(skin.data, v)
    cut_below(skin, HOODOO_BOTTOM)
    set_verts(skin.data, fit(get_verts(skin.data), name, HOODOO_BOTTOM))
    edges = [b[1] for b in beds[:-1]]
    # colours: soft beds pale, hard beds dark, the cap darkest; thick beds get a second tone
    colours, ns, nh = [], 0, 0
    for k, (a, b, hd) in enumerate(beds):
        if k == len(beds) - 1:
            colours.append(CAP)
        elif hd:
            colours.append(HARD[nh % 4])
            nh += 1
        else:
            colours.append(SOFT[ns % 4])
            ns += 1
    # the apron in two tones, and a paler streak low in the cap
    z_apron = beds[0][1] * 0.45
    z_cap = beds[-1][0] + (h - beds[-1][0]) * 0.34
    edges = sorted(edges + [z_apron, z_cap])
    colours = [tone(colours[0], 1.05)] + colours[:-1] + [tone(CAP, 1.12), CAP]
    if i == 1:  # the lesser spire's cap sits among the main one's beds: it keeps their colours
        pass
    low = to_budget(skin, BUDGET_HOODOO, edges, 0.07, HOODOO_BOTTOM, name)
    set_verts(low.data, fit(get_verts(low.data), name, HOODOO_BOTTOM))
    paint(low, bed_painter(edges, colours, cap_from=None))
    export(low, name)


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def preview_scene(samples=40):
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
    bg.inputs["Color"].default_value = (0.42, 0.62, 0.95, 1)
    bg.inputs["Strength"].default_value = 0.45
    sc.world = world
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 5.0
    sun.data.angle = math.radians(2)
    sun.rotation_euler = (math.radians(58), 0, math.radians(100))
    sc.collection.objects.link(sun)
    ground = new_object("ground", [(-200, -200, 0), (200, -200, 0), (200, 200, 0), (-200, 200, 0)], [(0, 1, 2, 3)])
    ground.data.materials.append(material("#c98f62"))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def photo_look(ob):
    """Stand in for the game's triplanar rock photo: mottling and a little bump on each colour."""
    for mat in ob.data.materials:
        nt = mat.node_tree
        if nt.nodes.get("mottle"):
            continue
        bsdf = nt.nodes["Principled BSDF"]
        col = tuple(bsdf.inputs["Base Color"].default_value)
        coord = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.name = "mottle"
        noise.inputs["Scale"].default_value = 9.0
        noise.inputs["Detail"].default_value = 6.0
        nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY_ADD"
        mul.inputs[1].default_value = 0.7
        mul.inputs[2].default_value = 0.65
        nt.links.new(noise.outputs["Fac"], mul.inputs[0])
        sc = nt.nodes.new("ShaderNodeVectorMath")
        sc.operation = "SCALE"
        sc.inputs[0].default_value = col[:3]
        nt.links.new(mul.outputs[0], sc.inputs["Scale"])
        nt.links.new(sc.outputs["Vector"], bsdf.inputs["Base Color"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.25
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def load(name, loc=(0, 0, 0), turn=0.0, folder=MODEL_DIR):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(folder, name + ".glb"))
    obs = [o for o in bpy.data.objects if o not in before]
    for o in obs:
        if o.parent is None:
            o.location = loc
            o.rotation_mode = "XYZ"
            o.rotation_euler = (o.rotation_euler[0], o.rotation_euler[1], turn)
        if o.type == "MESH":
            for p in o.data.polygons:
                p.use_smooth = False
            if "rock" in name:
                photo_look(o)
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


def previews(names, folder=MODEL_DIR, out=PREV, lineup=True):
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, "_tmp.png")
    for name in names:
        reset_scene()
        cam = preview_scene()
        load(name, folder=folder)
        (x0, x1), h, (z0, z1) = OLD[name.replace("_far", "")]
        size = max(x1 - x0, z1 - z0, h)
        tiles = []
        # two sides close up, then as the game sees it from 20 m and 50 m (60 degree lens, 1920 wide)
        for k, az in enumerate((35, 215)):
            a = math.radians(az)
            dist = size * 2.1
            aim(cam, (dist * math.cos(a), dist * math.sin(a), 1.6 if h < 2 else h * 0.45), (0, 0, h * 0.45), 34)
            render(tmp, 560, 560)
            tiles.append(Image.open(tmp).convert("RGB"))
        for dist in (20, 50):
            a = math.radians(35)
            # a 280-pixel window (560 for a hoodoo) of the 1920-pixel frame, shown at 560
            win = 280 if h < 2 else 560
            fov = 2 * math.degrees(math.atan(math.tan(math.radians(30)) * win / 1920))
            aim(cam, (dist * math.cos(a), dist * math.sin(a), 1.6), (0, 0, h * 0.5), fov)
            render(tmp, win, win)
            tiles.append(Image.open(tmp).convert("RGB").resize((560, 560), Image.NEAREST))
        sheet = Image.new("RGB", (560 * 4, 560))
        for k, t in enumerate(tiles):
            sheet.paste(t, (560 * k, 0))
        sheet.save(os.path.join(out, name + ".png"))
        print("preview", name)
    if lineup:
        reset_scene()
        cam = preview_scene(samples=48)
        spots = [("hoodoo_1", (-9, 6), 0.4), ("hoodoo_0", (7.5, 9), 2.0), ("hoodoo_0", (-15, 14), 4.0),
                 ("redrock_0", (-3.5, -2), 0.3), ("redrock_1", (1.5, 1.5), 1.2), ("redrock_2", (5, -3), 2.2),
                 ("redrock_1", (-7, -4), 3.0), ("redrock_2", (-1.5, 6), 5.0), ("redrock_0", (9, 2), 4.1),
                 ("redrock_0_far", (-12, 22), 0.3), ("redrock_1_far", (-4, 24), 1.2), ("redrock_2_far", (4, 22), 2.2),
                 ("redrock_0_far", (12, 26), 2.3), ("redrock_2_far", (18, 20), 0.2), ("hoodoo_1", (16, 30), 2.4)]
        for nm, (x, y), turn in spots:
            load(nm, (x, y, 0), turn, folder=folder)
        # a rider's height for scale: a 1.8 m post
        post = new_object("post", *prism([(0.12, 0.12), (-0.12, 0.12), (-0.12, -0.12), (0.12, -0.12)], 0, 1.8, shift=(0, -1)))
        post.data.materials.append(material("#30506a"))
        aim(cam, (0, -26, 1.7), (0, 4, 2.2), 60)
        render(os.path.join(out, "lineup.png"), 1600, 900)
        print("preview lineup")
    if os.path.exists(tmp):
        os.remove(tmp)


NAMES = ["redrock_0", "redrock_1", "redrock_2", "hoodoo_0", "hoodoo_1"]


def main():
    args = sys.argv[1:]
    what = [a for a in args if a in ("models", "previews")] or ["models", "previews"]
    names = [a for a in args if a in NAMES] or NAMES
    if "models" in what:
        os.makedirs(MODEL_DIR, exist_ok=True)
        for name in names:
            reset_scene()
            kind, i = name.rsplit("_", 1)
            (redrock if kind == "redrock" else hoodoo)(int(i))
    if "previews" in what:
        shown = []
        for name in names:
            shown += [name, name + "_far"] if name.startswith("redrock") else [name]
        previews(shown, lineup=len(names) == len(NAMES))


if __name__ == "__main__":
    main()
