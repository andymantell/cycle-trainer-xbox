# build_mossrocks.py - builds the rainforest's mossy stream boulders: mossrock_{0,1,2} and their far twins.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/rocks/build_mossrocks.py              # models + previews
#     python3 -I tools/rocks/build_mossrocks.py models       # only the .glb files
#     python3 -I tools/rocks/build_mossrocks.py previews     # only the Cycles previews (needs the models)
#     python3 -I tools/rocks/build_mossrocks.py models mossrock_1   # only the named ones
#
# Output (relative to the repo root):
#     game/assets/models/mossrock_{0,1,2}.glb       <= 300 triangles  water-worn boulders, smooth-shaded
#     game/assets/models/mossrock_{0,1,2}_far.glb   <= 30 triangles   their far twins (same silhouette, flat)
#     game/assets/rocks/previews/mossrock_*.png     Cycles previews of the exported .glb files
#     game/assets/rocks/previews/mossrocks_sheet.png  all six side by side (also copied to /tmp/mossrocks_sheet.png)
#
# How a model is made: a dense sphere is pulled into a squashed, lopsided ovoid by low-frequency
# noise (a broken face is pressed flat and its rim smoothed to a soft ridge), cut off a little
# under the ground, fitted to the footprint and height of the model it replaces, and drawn again
# in about 268 even triangles. Each triangle then takes a colour from how much it faces the sky, plus 3D noise:
# moss as a cap that drapes down one side, bare grey stone under it, a damp dark band at the foot.
#
# Conventions (as build_rocks.py): Y up, metres, origin at the base centre, no node transform, no
# UVs and no textures; one primitive per colour with POSITION and NORMAL, the colour as
# baseColorFactor (linear). What is new here: the near models carry SMOOTH per-vertex normals and
# their materials are named "smooth:<what>_<hex>"; the game's loader (core/meshes.cpp) keys on
# that prefix to keep the normals. A vertex on the border of two colours has the same normal in
# both primitives, so no seam shows. The far twins are flat, materials "c_<hex>".
# The sides run 12 cm into the ground and there is no underside. All seeds are fixed: the build
# is deterministic. Then check with:  python3 -I tools/rocks/check_rocks.py
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
MODEL_DIR = os.path.join(ROOT, "game", "assets", "models")
PREV = os.path.join(ROOT, "game", "assets", "rocks", "previews")
SHEET_COPY = "/tmp/mossrocks_sheet.png"

import bpy  # noqa: E402
import bmesh  # noqa: E402  (after bpy)

BUDGET_NEAR, BUDGET_FAR = 110, 20
BOTTOM = -0.08             # how far the sides run into the ground

# The palette (sRGB hex): moss olive to yellow-green, never lime; stone grey, damp at the foot.
MOSS = ["#6b7a3e", "#7d8a45", "#5c6a36"]     # the body of the moss, its sunlit crown, its shaded skirts
STONE = ["#7b7d76", "#6d6f69"]
DAMP = "#55574f"
EDGE = "#6a7150"                              # thin moss over stone, where the one gives way to the other
KIND = {MOSS[0]: "moss", MOSS[1]: "moss", MOSS[2]: "moss", STONE[0]: "stone", STONE[1]: "stone", DAMP: "damp", EDGE: "edge"}

# What the models replace (game axes: x, height, z): game/blender/lands.py moss_rock().
OLD = {
    "mossrock_0": ((-1.25, 1.73), 0.96, (-0.84, 1.03)),
    "mossrock_1": ((-1.10, 1.38), 1.10, (-0.98, 1.15)),
    "mossrock_2": ((-1.41, 1.94), 0.80, (-1.04, 1.02)),
}

# Per rock (Blender axes: z up, y is the game's -z):
#   radii   the ovoid's half-axes before fitting (only their proportions and the noise matter)
#   lift    how high the ovoid's middle sits, as a share of its half-height: low = a dome, high = a ball
#   power   superellipse exponent: 2 an ellipsoid, more = boxier (a slab)
#   lumps   (amplitude, wavelength) of the low-frequency noise that makes it lopsided
#   faces   broken faces: (unit-ish normal, distance out as a share of the radius, how flat 0..1)
#   moss    share of the surface under moss; side: the direction the moss drapes down
ROCKS = [
    dict(seed=8400, radii=(1.5, 0.95, 0.62), lift=0.42, power=2.3, lumps=(0.16, 1.5), tilt=(0.06, -0.04),
         faces=[((0.2, 0.5, 0.85), 0.80, 0.55)], moss=0.54, side=(-0.7, -0.7)),
    dict(seed=8411, radii=(1.22, 1.05, 0.80), lift=0.52, power=2.2, lumps=(0.14, 1.3), tilt=(-0.05, 0.03),
         faces=[((0.82, -0.5, 0.28), 0.62, 0.86), ((-0.3, 0.6, 0.75), 0.84, 0.5)], moss=0.47, side=(-0.8, -0.3)),
    dict(seed=8422, radii=(1.7, 1.02, 0.50), lift=0.36, power=2.7, lumps=(0.13, 1.7), tilt=(0.07, 0.05),
         faces=[((0.0, 0.1, 1.0), 0.80, 0.7), ((-0.75, -0.6, 0.3), 0.80, 0.6)], moss=0.41, side=(0.6, 0.8)),
]


# ----------------------------------------------------------------------------------------------
# colours
# ----------------------------------------------------------------------------------------------
def _rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def material(hex_colour, smooth=False):
    """Near models: "smooth:<kind>_<hex>" (the loader keeps their normals); far: "c_<hex>"."""
    h = hex_colour.lstrip("#")
    name = "smooth:%s_%s" % (KIND.get(hex_colour, "rock"), h) if smooth else "c_" + h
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


def icosphere(subdiv):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    me = bpy.data.meshes.new("ball")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("ball", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def cut_below(ob, z):
    """Everything under z removed, the cut left open."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-6, plane_co=(0, 0, z),
                           plane_no=(0, 0, 1), clear_inner=True, clear_outer=False)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def fit(v, name):
    """Verts stretched to the old model's width, depth and height, centred on the origin."""
    (x0, x1), h, (gz0, gz1) = OLD[name]
    lo, hi = v.min(0), v.max(0)
    out = np.empty_like(v)
    out[:, 0] = ((v[:, 0] - lo[0]) / (hi[0] - lo[0]) - 0.5) * (x1 - x0)
    out[:, 1] = ((v[:, 1] - lo[1]) / (hi[1] - lo[1]) - 0.5) * (gz1 - gz0)
    out[:, 2] = BOTTOM + (v[:, 2] - lo[2]) / (hi[2] - lo[2]) * (h - BOTTOM)
    return out


def reskin(skin, target=105, rim_n=13):
    """The skin drawn again in even triangles: points spread evenly over a ball (a Fibonacci
    spiral, so in no rows), each sent out from the middle of the rock to the skin, plus a ring
    of points on the open rim; the triangles are those of the points' hull on the ball.
    (A decimation of the dense skin leaves long splinters on the flatter faces, and rings of
    latitude show as bands, since the colours follow the triangles.)"""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    v = get_verts(skin.data)
    lo, hi = v.min(0), v.max(0)
    mid = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + 0.38 * (hi[2] - lo[2])])
    half = (hi - lo) / 2
    unit = (v - mid) / half                       # the skin about a unit ball: the points come out even
    tree = BVHTree.FromPolygons([tuple(p) for p in unit], [tuple(p.vertices) for p in skin.data.polygons])
    # the rim: the skin's open edge, a point every 1/rim_n of the way round
    bm = bmesh.new()
    bm.from_mesh(skin.data)
    edge = np.array([unit[x.index] for x in bm.verts if x.is_boundary])
    bm.free()
    ang = np.arctan2(edge[:, 1], edge[:, 0])
    rim = []
    for k in range(rim_n):
        t = 2 * math.pi * (k + 0.5) / rim_n - math.pi
        rim.append(edge[int(np.argmin(np.abs((ang - t + math.pi) % (2 * math.pi) - math.pi)))])
    rim_z = float(np.mean([p[2] for p in rim]))
    best = None
    for n in range(20, 260):
        pts = []
        for k in range(n):
            z = 1 - 2 * (k + 0.5) / n
            r, ph = math.sqrt(1 - z * z), k * math.pi * (3 - math.sqrt(5))
            d = Vector((r * math.cos(ph), r * math.sin(ph), z))
            got = tree.ray_cast(d * 4.0, -d)[0]   # from outside in; a miss is the open underside
            if got is not None and got[2] > rim_z + 0.13:
                pts.append(np.array(got))
        tris = 2 * len(pts) + rim_n - 2
        if tris <= target:
            best = pts
        else:
            break
    pts = best + rim
    bm = bmesh.new()
    for p in pts:
        bm.verts.new(tuple(p / np.linalg.norm(p)))
    bm.verts.ensure_lookup_table()
    bmesh.ops.convex_hull(bm, input=bm.verts[:])
    bm.verts.index_update()
    first_rim = len(best)
    under = [f for f in bm.faces if all(x.index >= first_rim for x in f.verts)]
    bmesh.ops.delete(bm, geom=under, context="FACES")
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if sum(e.is_boundary for e in bm.edges) != rim_n or len(bm.verts) != len(pts):
        raise RuntimeError("the rim did not come out as one ring")
    for x in bm.verts:
        p = pts[x.index] * half + mid
        x.co = (p[0], p[1], lo[2] if x.index >= first_rim else p[2])
    me = bpy.data.meshes.new("low")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("low", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def face_data(me):
    n = len(me.polygons)
    c, nr, area = np.empty(n * 3), np.empty(n * 3), np.empty(n)
    me.polygons.foreach_get("center", c)
    me.polygons.foreach_get("normal", nr)
    me.polygons.foreach_get("area", area)
    return c.reshape(-1, 3), nr.reshape(-1, 3), area


def assign(ob, cols, smooth):
    """One material per colour, in a fixed order."""
    me = ob.data
    order = [h for h in MOSS + [EDGE] + STONE + [DAMP] if h in set(cols)]
    me.materials.clear()
    for h in order:
        me.materials.append(material(h, smooth))
    me.polygons.foreach_set("material_index", [order.index(h) for h in cols])
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    if smooth:  # no sharp edges anywhere: the exporter writes one normal per vertex
        for e in me.edges:
            e.use_edge_sharp = False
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
    print("wrote %-15s %4d triangles %4d verts  x %.2f..%.2f  height %.2f..%.2f  z %.2f..%.2f  %s" % (
        name, len(ob.data.polygons), len(ob.data.vertices), lo[0], hi[0], lo[2], hi[2], -hi[1], -lo[1],
        " ".join(m.name for m in ob.data.materials)))


# ----------------------------------------------------------------------------------------------
# the boulder
# ----------------------------------------------------------------------------------------------
def boulder_skin(i):
    """The boulder at full detail, fitted to the old model's size."""
    spec = ROCKS[i]
    noise = Noise(spec["seed"])
    ob = icosphere(5)
    d = get_verts(ob.data)
    d /= np.linalg.norm(d, axis=1)[:, None]
    # a superellipsoid: the radius along each direction
    a, b, c = spec["radii"]
    p = spec["power"]
    r = (np.abs(d[:, 0] / a) ** p + np.abs(d[:, 1] / b) ** p + np.abs(d[:, 2] / c) ** p) ** (-1.0 / p)
    # lopsided: broad swells and hollows, a second finer set a third as strong
    amp, wave = spec["lumps"]
    q = d * np.array([a, b, c])
    r *= 1 + amp * noise.fbm(q / wave + 3.7, 2, 0.4) + amp * 0.3 * noise(q / (wave * 0.45) + 11.0)
    v = d * r[:, None]
    # broken faces: what stands beyond the plane is pressed nearly flat (still a little convex)
    for nrm, dist, flat in spec["faces"]:
        nrm = np.asarray(nrm, float)
        nrm /= np.linalg.norm(nrm)
        ext = float(np.max(v @ nrm))
        s = v @ nrm - dist * ext
        v -= np.outer(np.clip(s, 0, None) * flat, nrm)
    # the top a little out of level
    v[:, 2] += spec["tilt"][0] * v[:, 0] + spec["tilt"][1] * v[:, 1]
    set_verts(ob.data, v)
    # the rims of the broken faces worn to soft ridges
    m = ob.modifiers.new("smooth", "SMOOTH")
    m.factor = 0.5
    m.iterations = 30
    ob = evaluated(ob, "skin")
    v = get_verts(ob.data)
    lo, hi = v.min(0), v.max(0)
    # sit it in the ground: the middle of the ovoid at `lift` of its half-height above the cut
    half = (hi[2] - lo[2]) / 2
    cut = (lo[2] + hi[2]) / 2 - spec["lift"] * half
    cut_below(ob, cut)
    set_verts(ob.data, fit(get_verts(ob.data), "mossrock_%d" % i))
    return ob


def moss_colours(ob, i):
    """Per triangle: moss where it faces the sky and down one side, in patches; stone below;
    the damp band round the foot; a thin in-between tone where moss gives way to stone."""
    spec = ROCKS[i]
    noise = Noise(spec["seed"] + 5)
    me = ob.data
    c, n, area = face_data(me)
    h = OLD["mossrock_%d" % i][1]
    size = max(OLD["mossrock_%d" % i][0][1] - OLD["mossrock_%d" % i][0][0], 1.0)
    side = np.asarray(spec["side"], float)
    side /= np.linalg.norm(side)
    drape = n[:, :2] @ side                     # facing the mossy side
    where = (c[:, :2] @ side) / (size / 2)      # standing on the mossy side
    patch = noise.fbm(c / 0.55 + 2.3, 2, 0.5)
    low = np.clip((0.26 * h - c[:, 2]) / (0.26 * h), 0, 1)       # the foot stays bare
    score = n[:, 2] + 0.34 * drape + 0.22 * where + 0.5 * patch - 1.6 * low
    seen = c[:, 2] > 0                          # what stands above the ground
    # the threshold that puts the wanted share of the visible surface under moss
    order = np.argsort(-score)
    cum = np.cumsum((area * seen)[order]) / float((area * seen).sum())
    thr = float(score[order][np.searchsorted(cum, spec["moss"])])
    tone = noise.fbm(c / 0.8 + 9.1, 2, 0.5)
    grey = noise.fbm(c / 0.9 + 17.0, 2, 0.4)
    damp_top = h * (0.13 + 0.05 * noise(c / 0.6 + 4.0))
    cols = []
    for k in range(len(c)):
        s = score[k] - thr
        if s >= 0:
            if s > 0.34 and tone[k] > -0.1 and n[k, 2] > 0.55:
                col = MOSS[1]                   # the crown: thick, yellow-green in the light
            elif s < 0.2 and (n[k, 2] < 0.45 or tone[k] < -0.2):
                col = MOSS[2]                   # the skirts: darker where it hangs
            else:
                col = MOSS[0]
        elif s > -0.13 and c[k, 2] > damp_top[k]:
            col = EDGE
        elif c[k, 2] < damp_top[k]:
            col = DAMP
        else:
            col = STONE[0] if grey[k] + 0.5 * (n[k, 2] - 0.3) > 0 else STONE[1]
        cols.append(col)
    # a lone triangle of one colour among others only costs vertices: it joins its neighbours
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    for _ in range(2):
        new = list(cols)
        for f in bm.faces:
            near = [cols[g.index] for e in f.edges for g in e.link_faces if g is not f]
            if near and cols[f.index] not in near and cols[f.index] != DAMP:
                kinds = sorted(set(near), key=lambda x: (-near.count(x), x))
                new[f.index] = kinds[0]
        cols = new
    bm.free()
    moss = sum(a for a, col, s in zip(area, cols, seen) if s and col in MOSS) / float((area * seen).sum())
    print("  moss on %.0f%% of what shows" % (100 * moss))
    return cols


def far_twin(near, cols, name):
    """Two six-sided rings and a point (18 triangles) drawn round the near model: stone below,
    moss above."""
    me = near.data
    v = get_verts(me)
    lo, hi = v.min(0), v.max(0)
    h = hi[2]
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    apex = v[int(np.argmax(v[:, 2]))]
    apex = (cx + 0.5 * (apex[0] - cx), cy + 0.5 * (apex[1] - cy), h)
    levels = [(lo[2], lo[2] - 1, h * 0.2, 0.98), (h * 0.62, h * 0.45, h + 1, 0.94)]
    dirs = [(k + 0.25) / 6 * 2 * math.pi for k in range(6)]
    verts = []
    for z, a, b, f in levels:
        sel = v[(v[:, 2] >= a) & (v[:, 2] <= b)]
        for t in dirs:
            r = max(float(np.max((sel[:, 0] - cx) * math.cos(t) + (sel[:, 1] - cy) * math.sin(t))), 0.1) * f
            verts.append((cx + r * math.cos(t), cy + r * math.sin(t), z))
    verts.append(apex)
    faces = []
    for j in range(1):
        for k in range(6):
            a, b = j * 6 + k, j * 6 + (k + 1) % 6
            if (k + j) % 2:
                faces += [(a, b, b + 6), (a, b + 6, a + 6)]
            else:
                faces += [(a, b, a + 6), (b, b + 6, a + 6)]
    faces += [(6 + k, 6 + (k + 1) % 6, 12) for k in range(6)]
    far = new_object(name, verts, faces)
    fv = get_verts(far.data)
    flo, fhi = fv.min(0), fv.max(0)
    fv[:, :2] = lo[:2] + (fv[:, :2] - flo[:2]) / (fhi[:2] - flo[:2]) * (hi[:2] - lo[:2])
    set_verts(far.data, fv)
    # the near model's commonest moss and commonest stone
    _, _, area = face_data(me)

    def most(kinds):
        w = {}
        for a, col in zip(area, cols):
            if col in kinds:
                w[col] = w.get(col, 0.0) + a
        return max(sorted(w), key=lambda x: w[x]) if w else kinds[0]
    moss, stone = most(MOSS), most(STONE)
    fc, _, _ = face_data(far.data)
    assign(far, [moss if z > h * 0.36 else stone for z in fc[:, 2]], smooth=False)
    return far


def mossrock(i):
    name = "mossrock_%d" % i
    skin = boulder_skin(i)
    low = reskin(skin)
    set_verts(low.data, fit(get_verts(low.data), name))
    cols = moss_colours(low, i)
    assign(low, cols, smooth=True)
    export(low, name)
    far = far_twin(low, cols, name + "_far")
    export(far, name + "_far")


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


def load(name, loc=(0, 0, 0), turn=0.0, scale=1.0):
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


def previews(names, sheet=True):
    from PIL import Image
    os.makedirs(PREV, exist_ok=True)
    tmp = os.path.join(PREV, "_tmp.png")
    for name in names:
        reset_scene()
        cam = preview_scene()
        load(name)
        (x0, x1), h, (z0, z1) = OLD[name.replace("_far", "")]
        size = max(x1 - x0, z1 - z0, h)
        tiles = []
        # three-quarter views from two sides and from a rider's eye, then as the game sees it from 20 m
        for az, up in ((35, 1.5), (215, 1.5), (125, 0.9)):
            a = math.radians(az)
            dist = size * 1.75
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
    if sheet:
        # all six: the near models in front, their far twins behind, and a strewn bank beside them
        reset_scene()
        cam = preview_scene(samples=64)
        for k in range(3):
            load("mossrock_%d" % k, (-4.0 + 4.0 * k, 0, 0), 0.0)
            load("mossrock_%d_far" % k, (-4.0 + 4.0 * k, 4.5, 0), 0.0)
        rng = np.random.default_rng(8499)
        for k in range(16):  # cobbles to boulders, as the game strews them: partSize 0.2..2 m
            s = float(rng.uniform(0.2, 1.2)) / 3.0
            load("mossrock_%d" % (k % 3), (float(rng.uniform(-6.5, 6.5)), float(rng.uniform(-5.2, -2.6)), 0),
                 float(rng.uniform(0, 6.28)), s)
        post = new_object("post", [(0.1, 0.1, 0), (-0.1, 0.1, 0), (-0.1, -0.1, 0), (0.1, -0.1, 0),
                                   (0.1, 0.1, 1.8), (-0.1, 0.1, 1.8), (-0.1, -0.1, 1.8), (0.1, -0.1, 1.8)],
                          [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)])
        post.location = (6.6, 0.5, 0)   # a rider's height for scale
        post.data.materials.append(material("#30506a"))
        aim(cam, (0.5, -13.5, 5.2), (0, 0.4, 0.3), 52)
        path = os.path.join(PREV, "mossrocks_sheet.png")
        render(path, 1600, 900)
        shutil.copyfile(path, SHEET_COPY)
        print("preview sheet", SHEET_COPY)
    if os.path.exists(tmp):
        os.remove(tmp)


NAMES = ["mossrock_0", "mossrock_1", "mossrock_2"]


def main():
    args = sys.argv[1:]
    what = [a for a in args if a in ("models", "previews")] or ["models", "previews"]
    names = [a for a in args if a in NAMES] or NAMES
    if "models" in what:
        os.makedirs(MODEL_DIR, exist_ok=True)
        for name in names:
            reset_scene()
            mossrock(int(name.rsplit("_", 1)[1]))
    if "previews" in what:
        shown = []
        for name in names:
            shown += [name, name + "_far"]
        previews(shown, sheet=len(names) == len(NAMES))


if __name__ == "__main__":
    main()
