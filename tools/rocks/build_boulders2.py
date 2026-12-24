# build_boulders2.py - the savanna's granite kopjes (kopje_0..2) and the rainforest's stream boulders
# (mossrock_0..2) from photo-scanned rocks, in exactly the format of build_boulders.py's rock_0..4 (whose
# functions this imports): three levels (near <= 2600, _mid <= 600, _far <= 60 triangles), smooth-shaded,
# material "smooth:stone_<hex>", TEXCOORD_0 = (ambient occlusion, -(1 + height share)), the sides 12 cm into
# the ground, no underside, the base colour as baseColorFactor.
#
#   kopje_0     a whale-back: one big rounded dome of granite with two exfoliation sheets (the outer shell
#               standing a few centimetres proud of the stone under it, as where a sheet has peeled away)
#   kopje_1     a small stack: a jointed block, a rounded one resting on it, a third leaning at its foot
#   kopje_2     a long low whale-back with one sheet, and a rounded block lying against its end
#               base colour KOPJE: a neutral warm grey-tan (the shader does the rest)
#   mossrock_0..2   stream boulders, squat and worn round by water; base colour MOSSROCK, a neutral dark
#               grey: the game's shader lays the moss on them
# Each fills the footprint and height of the faceted model of the same name that it replaces (OLD below,
# measured from those .glb files), so the scenery's placement holds.
#
# How these differ from build_boulders.py's: the scan's skin of 2 cm voxels is worn round (ROUND passes of
# smoothing: a kopje's corners are weathered off, a stream boulder's more so), sheets are raised on it
# (SHEETS), and the occlusion is cast on that worn skin, not on the raw scan, so that it darkens the joints
# the model has and not grit that was smoothed away. A stack is several scans set together before the skin
# is drawn (the voxels join them into one stone).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/rocks/build_boulders2.py              # models + line-up
#     python3 -I tools/rocks/build_boulders2.py models       # only the .glb files
#     python3 -I tools/rocks/build_boulders2.py models kopje_1   # only the named ones
#     python3 -I tools/rocks/build_boulders2.py lineup       # the line-up (needs the models; the old ones
#                                                            # are drawn beside them if OLD_DIR holds copies)
# then  python3 -I tools/rocks/check_rocks.py
#
# Sources: Poly Haven scans (polyhaven.com), all CC0 (polyhaven.com/license), see SCANS and
# game/assets/rocks/CREDITS.md. Only the mesh of the 1k glTF is used, read as plain data by
# build_boulders.py's own glTF reader, cached under CACHE (one folder per scan). Fixed seeds: deterministic.
import math
import os
import shutil
import sys
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_boulders as bb  # noqa: E402

import bpy  # noqa: E402,F401  (build_boulders has loaded it)

CACHE = "/tmp/phrocks2"                       # these scans' own cache
LINEUP = os.path.join(bb.PREV, "boulders2_lineup.jpg")
LINEUP_COPY = "/mnt/project-files/leftovers/boulders2-lineup.jpg"   # (a shared folder: written when it is there)
OLD_DIR = "/tmp/boulders2_old"                # copies of the faceted models these replace, for the line-up
KOPJE = "#978c7b"                             # neutral warm grey-tan
MOSSROCK = "#5d5e5a"                          # neutral dark grey

# What they replace (game axes: x, height, z), measured from the old .glb files.
OLD = {
    "kopje_0": ((-1.24, 1.73), 1.17, (-0.96, 0.99)),
    "kopje_1": ((-1.06, 1.46), 1.45, (-1.11, 1.18)),
    "kopje_2": ((-1.47, 1.95), 1.02, (-1.10, 1.08)),
    "mossrock_0": ((-1.49, 1.49), 0.96, (-0.94, 0.94)),
    "mossrock_1": ((-1.24, 1.24), 1.10, (-1.07, 1.07)),
    "mossrock_2": ((-1.67, 1.67), 0.80, (-1.03, 1.03)),
}
OLD_TRIS = {"kopje_0": 90, "kopje_1": 90, "kopje_2": 90, "mossrock_0": 105, "mossrock_1": 103, "mossrock_2": 105}

# Per model, as build_boulders.SCANS (scan, node, bury, yaw, tilt), and besides:
#   round   passes of smoothing on the 2 cm skin (some 2 cm x sqrt(passes / 2) is worn off a corner)
#   sheets  exfoliation: (azimuth and elevation in degrees of the sheet's edge plane's normal, where along
#           that normal the edge lies as a share of the stone's extent, thickness in metres)
#   soft_mid  True: the mid level too is collapsed from the outline with its hollows filled a little (where
#           the worn skin's own would leave it too many splinters)
#   parts   instead of scan: a stack; each (scan, node, tilt x, tilt y, yaw, long side in metres,
#           (x, y, z) of its middle's foot in metres before the whole is fitted to the box)
SCANS = {
    "kopje_0": dict(scan="moon_rock_02", node=None, bury=0.34, yaw=None, tilt=(0, 0), round=10,
                    sheets=[(200, 38, 0.56, 0.07), (20, 62, 0.74, 0.055)]),
    "kopje_1": dict(parts=[("rock_moss_set_01", "rock_moss_set_01_rock03", 0, 0, 20, 2.45, (0.0, 0.0, -0.30)),
                           ("moon_rock_02", None, 6, -8, 115, 1.55, (-0.22, 0.12, 0.60)),
                           ("rock_moss_set_02", "rock_moss_set_02_rock12", 0, 12, 250, 1.15, (1.02, -0.62, -0.22))],
                    round=26, sheets=[]),
    "kopje_2": dict(parts=[("moon_rock_02", None, -10, 5, 205, 3.9, (0.1, 0.0, -1.95)),
                           ("rock_moss_set_02", "rock_moss_set_02_rock11", 0, 0, 70, 1.5, (-1.0, 0.2, -0.15))],
                    round=24, sheets=[(250, 50, 0.6, 0.06), (60, 58, 0.72, 0.05)]),
    "mossrock_0": dict(scan="rock_moss_set_02", node="rock_moss_set_02_rock10", bury=0.24, yaw=None, tilt=(0, 0), round=70, sheets=[]),
    "mossrock_1": dict(scan="rock_moss_set_02", node="rock_moss_set_02_rock12", bury=0.26, yaw=None, tilt=(0, 0), round=115, soft_mid=True, sheets=[]),
    "mossrock_2": dict(scan="rock_moss_set_01", node="rock_moss_set_01_rock05", bury=0.28, yaw=None, tilt=(0, 0), round=60, sheets=[]),
}
NAMES = list(SCANS)


def colour_of(name):
    return KOPJE if name.startswith("kopje") else MOSSROCK


def fetch(url, path):
    """As build_boulders.fetch, with a generic User-Agent."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; asset-fetch/1.0)"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        return f.read()


def hook():
    """build_boulders works from its module's tables: these are put in their place."""
    bb.CACHE, bb.fetch = CACHE, fetch
    bb.NAMES, bb.OLD = NAMES, OLD
    bb.SCANS = [SCANS[n] for n in NAMES]


# ----------------------------------------------------------------------------------------------
# placing: one scan (build_boulders.place) or a stack
# ----------------------------------------------------------------------------------------------
def place_stack(name):
    """The parts set together, then the whole scaled (each axis by itself) on to the old model's box."""
    vs, fs, n = [], [], 0
    for scan, node, tx, ty, yaw, across, at in SCANS[name]["parts"]:
        v, f = bb.scan_mesh(scan, node)
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
        v = v @ bb.rot("x", tx).T @ bb.rot("y", ty).T @ bb.rot("z", yaw).T
        v -= (v.min(0) + v.max(0)) / 2
        v *= across / max(np.ptp(v[:, 0]), np.ptp(v[:, 1]))
        v[:, 2] -= v[:, 2].min()
        v, f = close_foot(*weld(v + np.array(at), f))
        vs.append(v)
        fs.append(f + n)
        n += len(v)
    v, f = np.concatenate(vs), np.concatenate(fs)
    (x0, x1), h, (z0, z1) = OLD[name]
    up = v[v[:, 2] >= bb.BOTTOM]
    lo, hi = up.min(0), up.max(0)
    s = np.array([(x1 - x0) / (hi[0] - lo[0]), (z1 - z0) / (hi[1] - lo[1]), h / hi[2]])
    v = (v - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])) * s
    ox, oy = (x0 + x1) / 2, -(z0 + z1) / 2
    v[:, 0] += ox
    v[:, 1] += oy
    print("%s: a stack of %d; fitted by x %+.0f%%, z %+.0f%%, height %+.0f%%" % (name, len(vs), *(100 * (s - 1))))
    return v, f, ((x0, x1), h, (oy - (z1 - z0) / 2, oy + (z1 - z0) / 2))


def weld(v, f):
    """Vertices at one place made one (a scan's UV seams split them; the voxel skin wants a closed stone)."""
    _, first, inv = np.unique(np.round(v, 5), axis=0, return_index=True, return_inverse=True)
    f = inv.ravel()[f]
    return v[first], f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]


def close_foot(v, f):
    """A scan is open underneath: its rim is drawn together to a point a metre under it (cut away later), so
    that the voxel skin finds an inside and an outside wherever the rim lies."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    rim = e[cnt[inv.ravel()] == 1]
    if not len(rim):
        return v, f
    ends = v[np.unique(rim)]
    apex = np.array([ends[:, 0].mean(), ends[:, 1].mean(), v[:, 2].min() - 1.0])
    cone = np.stack([rim[:, 1], rim[:, 0], np.full(len(rim), len(v))], axis=1)
    return np.concatenate([v, apex[None]]), np.concatenate([f, cone])


def worn(scan, rounds, sheets, box):
    """The scan's even 2 cm skin, worn round, with its exfoliation sheets raised, cut under the ground."""
    ob = bb.new_object("skin", bb.get_verts(scan.data), bb.get_tris(scan.data))
    m = ob.modifiers.new("remesh", "REMESH")
    m.mode = "VOXEL"
    m.voxel_size = bb.VOXEL
    m.adaptivity = 0.0
    m.use_smooth_shade = True
    m = ob.modifiers.new("smooth", "SMOOTH")
    m.factor = 0.5
    m.iterations = max(2, rounds)
    ob = bb.evaluated(ob, "skin")
    me = ob.data
    v = bb.get_verts(me)
    if sheets:
        nrm = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("normal", nrm)
        nrm = nrm.reshape(-1, 3)
        up = v[v[:, 2] > 0]
        c, ext = (up.min(0) + up.max(0)) / 2, (up.max(0) - up.min(0)) / 2
        rise = np.zeros(len(v))
        for az, el, where, thick in sheets:
            a, e = math.radians(az), math.radians(el)
            d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
            # the sheet lies on the side of its edge plane that d points away from: the edge wanders a little
            t = (v - c) @ d / float(np.abs(ext * d).sum())
            side = np.cross(d, [0.0, 0.0, 1.0])
            side /= max(np.linalg.norm(side), 1e-9)
            wob = 0.035 * np.sin(5.0 * ((v - c) @ side) + az) + 0.02 * np.sin(11.0 * ((v - c) @ side) + 2.0 * az)
            edge = np.clip(((where - 0.5) * 2 + wob - t) / 0.03, 0.0, 1.0)
            rise = np.maximum(rise, thick * edge * edge * (3 - 2 * edge))
        v = v + nrm * (rise * np.clip(v[:, 2] / 0.15, 0.0, 1.0))[:, None]
        bb.set_verts(me, v)
    bb.cut_below(ob, bb.BOTTOM)
    largest(ob)
    return ob


def largest(ob):
    """Only the biggest connected piece is kept (the voxels may leave a crumb in a deep cleft)."""
    me = ob.data
    v, f = bb.get_verts(me), bb.get_tris(me)
    lab = np.arange(len(v))
    while True:
        low = lab.copy()
        m = lab[f].min(1)
        for k in range(3):
            np.minimum.at(low, f[:, k], m)
        low = low[low]
        if (low == lab).all():
            break
        lab = low
    ids, cnt = np.unique(lab, return_counts=True)
    if len(ids) == 1:
        return
    keep = lab == ids[np.argmax(cnt)]
    new = np.cumsum(keep) - 1
    nv, nf = v[keep], new[f[keep[f[:, 0]]]]
    old = ob.data
    ob.data = bb.new_object("tmp", nv, nf).data
    tmp = bpy.data.objects["tmp"]
    bpy.data.objects.remove(tmp, do_unlink=True)
    bpy.data.meshes.remove(old)


def collapse_to(src, budget, name, flat, box):
    """build_boulders.collapse, asked for a little more where its mending of folded triangles (in the joints
    of a stack) would leave the model well under its budget, or a little less where the result has too many
    splinters once it is fitted to its box: the fullest sound result within the budget."""
    best, score = None, None
    for more in (1.0, 1.08, 1.17, 1.27, 1.4, 1.6, 1.85, 0.96, 0.92, 0.88):
        ob = bb.collapse(src, int(budget * more), name, flat=flat)
        n = len(ob.data.polygons)
        thin = float((bb.aspects(bb.fit_box(bb.get_verts(ob.data), box), bb.get_tris(ob.data)) > 8).mean())
        sound = thin <= (0.06 if name.endswith("_far") else 0.024)
        sc = (sound, n if sound else -thin)
        if n <= budget and (best is None or sc > score):
            if best is not None:
                bb.remove(best)
            best, score = ob, sc
        else:
            bb.remove(ob)
        if score is not None and score[0] and score[1] >= 0.95 * budget:
            break
    best.name = name
    return best


def far_sound(low, box):
    """The far twin's few faces: one whose corner normal would face away from it (a fold in a joint) is drawn
    together."""
    for _ in range(12):
        v, f = bb.fit_box(bb.get_verts(low.data), box), bb.get_tris(low.data)
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        vn = np.zeros_like(v)
        for k in range(3):
            np.add.at(vn, f[:, k], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None]
        fu = fn / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)[:, None]
        bad = np.flatnonzero(np.einsum("fkc,fc->fk", vn[f], fu).min(1) < 0.1)
        if not len(bad):
            return
        bb.squash(low, [int(k) for k in bad])


def worn_stone(name, rounds=None):
    """The model's worn skin, fitted to its box; and the box. rounds: passes of smoothing, instead of its own."""
    spec = SCANS[name]
    v, f, box = place_stack(name) if "parts" in spec else bb.place(NAMES.index(name))
    (ox0, ox1), oh, (oz0, oz1) = OLD[name]        # the old model's box exactly (Blender's y is the game's -z)
    want = ((ox0, ox1), oh, (-oz1, -oz0))
    print("  to the old box: x %+.0f%%, z %+.0f%%, height %+.0f%%" % (
        100 * ((ox1 - ox0) / (box[0][1] - box[0][0]) - 1), 100 * ((oz1 - oz0) / (box[2][1] - box[2][0]) - 1), 100 * (oh / box[1] - 1)))
    box = want
    scan = bb.new_object("scan", *close_foot(*weld(v, f)))
    sk = worn(scan, rounds or spec["round"], spec["sheets"], box)
    # the worn skin's verts fill the box a little less than the scan did: it is fitted first
    sv = bb.get_verts(sk.data)
    lo, hi = sv.min(0), sv.max(0)
    (x0, x1), h, (y0, y1) = box
    k = np.array([(x1 - x0) / (hi[0] - lo[0]), (y1 - y0) / (hi[1] - lo[1]), h / hi[2]])
    sv = (sv - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0])) * k + np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0])
    sv[:, 2] = np.maximum(sv[:, 2], bb.BOTTOM)
    bb.set_verts(sk.data, sv)
    return sk, box, k


def boulder(name):
    """As build_boulders.boulder, from the worn skin."""
    spec = SCANS[name]
    bb.STONE = colour_of(name)
    sk, box, k = worn_stone(name)
    sv = bb.get_verts(sk.data)
    st = bb.get_tris(sk.data)
    pts, ao = bb.scan_occlusion(sv, st, 9200 + NAMES.index(name))
    open_ao = float(np.percentile(ao[pts[:, 2] > 0], 90))
    print("  skin: %d triangles, worn by %d passes (regrown x %+.0f%%, z %+.0f%%, height %+.0f%%); occlusion: median %.2f, 5%% under %.2f, open %.2f"
          % (len(st), spec["round"], *(100 * (k - 1)), float(np.median(ao)), float(np.percentile(ao, 5)), open_ao))
    outline = bb.hull_like(sk)
    for suffix in ("", "_mid", "_far"):
        low = collapse_to(outline if suffix == "_far" or (suffix == "_mid" and spec.get("soft_mid")) else sk, bb.BUDGET[suffix] - (4 if suffix == "_far" else 20), name + suffix,
                          flat=30.0 if suffix == "_far" else 12.0, box=box)
        if suffix == "_far":
            far_sound(low, box)
            bb.set_verts(low.data, bb.fit_box(bb.get_verts(low.data), box))
            u = np.clip(bb.occlusion_at(low, pts, ao) / open_ao, 0.0, 1.0)
            bb.set_uv(low, u, box[1])
            bb.export(low, name + suffix, smooth=True)
            continue
        for _ in range(40):
            before = bb.get_verts(low.data)
            bb.set_verts(low.data, bb.fit_box(before, box))
            n = bb.mark_creases(low)
            done = bb.weighted_normals(low, name + suffix)
            turned = bb.turned_faces(done.data)
            if not turned:
                break
            bb.remove(done)
            bb.squash(low, turned)
        else:
            raise RuntimeError("%s: triangles turned against their normals" % (name + suffix))
        bb.set_verts(low.data, before)
        u = np.clip(bb.occlusion_at(low, pts, ao) / open_ao, 0.0, 1.0)
        bb.remove(low)
        low = done
        bb.set_uv(low, u, box[1])
        print("  %s: %d crease edges; u median %.2f, least %.2f, %d%% under 0.8" % (
            name + suffix, n, float(np.median(u)), float(u.min()), round(100 * float((u < 0.8).mean()))))
        bb.export(low, name + suffix, smooth=True)


# ----------------------------------------------------------------------------------------------
# the line-up: old beside new, a 1.75 m post, the three levels
# ----------------------------------------------------------------------------------------------
def ao_look(hex_colour):
    """The stone's base colour darkened by TEXCOORD_0's u, roughly as the game's shader has it."""
    name = "lineup_" + hex_colour.lstrip("#")
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.85
    uv = nt.nodes.new("ShaderNodeUVMap")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = 0.0, 1.0
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 0.3, 1.0
    nt.links.new(sep.outputs["X"], ramp.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs["Fac"].default_value = 1.0
    mix.inputs["Color1"].default_value = (*[bb.srgb_to_linear(c) for c in bb._rgb(hex_colour)], 1.0)
    nt.links.new(ramp.outputs["Result"], mix.inputs["Color2"])
    nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def banded_post(x, y, h=1.75):
    for k in range(7):
        z0, z1 = 0.25 * k, 0.25 * (k + 1)
        p = bb.new_object("post", [(0.05, 0.05, z0), (-0.05, 0.05, z0), (-0.05, -0.05, z0), (0.05, -0.05, z0),
                                   (0.05, 0.05, z1), (-0.05, 0.05, z1), (-0.05, -0.05, z1), (0.05, -0.05, z1)],
                          [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)])
        p.location = (x, y, 0)
        p.data.materials.append(bb.material("#c02418" if k % 2 == 0 else "#e6e6e6"))


def lineup(width=2400, samples=40):
    """Two pictures, one above the other (kopjes, stream boulders): per model, left to right, the old faceted
    one, the new near, mid and far; a banded 1.75 m post at the left; seen from a rider's eye height."""
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(bb.PREV, exist_ok=True)
    try:
        font = ImageFont.load_default(size=17)
    except TypeError:
        font = ImageFont.load_default()
    rows = []
    for kind in ("kopje", "mossrock"):
        for turn, what in ((0.0, "front"), (math.pi * 0.6, "turned 108 degrees")):
            bb.reset_scene()
            cam = bb.preview_scene(samples=samples)
            bpy.data.materials["c_808080"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (
                (0.30, 0.20, 0.10, 1) if kind == "kopje" else (0.10, 0.11, 0.06, 1))
            x, labels = 0.9, []
            banded_post(0.0, 0.0)
            saved = bb.MODEL_DIR
            for i in range(3):
                name = "%s_%d" % (kind, i)
                wide = max(OLD[name][0][1] - OLD[name][0][0], OLD[name][2][1] - OLD[name][2][0])
                for suffix in ("old", "", "_mid", "_far"):
                    x += wide / 2
                    if suffix == "old":
                        if os.path.exists(os.path.join(OLD_DIR, name + ".glb")):
                            bb.MODEL_DIR = OLD_DIR
                            bb.load(name, (x, 0, 0), turn=turn)
                            bb.MODEL_DIR = saved
                        labels.append((x, name + " old  %d" % OLD_TRIS[name]))
                    else:
                        obs = bb.load(name + suffix, (x, 0, 0), turn=turn)
                        tris = 0
                        for o in obs:
                            if o.type == "MESH":
                                tris += len(o.data.polygons)
                                o.data.materials.clear()
                                o.data.materials.append(ao_look(colour_of(name)))
                        labels.append((x, "%s  %d" % (name + suffix, tris)))
                    x += wide / 2 + 0.25
                x += 0.5
            x0, x1 = -0.5, x
            cam.data.type = "ORTHO"
            cam.data.ortho_scale = x1 - x0
            e = math.radians(7.0)
            hgt = 2.6
            cam.location = ((x0 + x1) / 2, -40 * math.cos(e), hgt * 0.5 - 0.35 + 40 * math.sin(e))
            cam.rotation_euler = (math.pi / 2 - e, 0, 0)
            cam.data.clip_end = 200
            tmp = os.path.join(bb.PREV, "_tmp.png")
            bb.render(tmp, width, int(width * hgt / (x1 - x0)) // 2 * 2)
            im = Image.open(tmp).convert("RGB")
            dr = ImageDraw.Draw(im)
            for k, (lx, text) in enumerate(labels):
                tw = dr.textlength(text, font=font)
                px = (lx - x0) / (x1 - x0) * im.width
                dr.text((min(max(px - tw / 2, 2), im.width - tw - 2), im.height - 24 - 20 * (k % 2)), text, fill=(255, 255, 255), font=font,
                        stroke_width=2, stroke_fill=(0, 0, 0))
            dr.text((8, 6), "%s, %s: a 1.75 m post; per model the old one, then near, mid, far (triangles); base colour %s, darkened by the baked occlusion"
                    % (kind, what, colour_of(kind)), fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            rows.append(im)
            os.remove(tmp)
    out = Image.new("RGB", (width, sum(r.height for r in rows)), (20, 20, 20))
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    out.save(LINEUP, quality=88)
    print("wrote", LINEUP)
    if os.path.isdir(os.path.dirname(LINEUP_COPY)):
        shutil.copyfile(LINEUP, LINEUP_COPY)
        print("wrote", LINEUP_COPY)


def main():
    args = sys.argv[1:]
    what = [a for a in args if a in ("models", "lineup")] or ["models", "lineup"]
    names = [a for a in args if a in NAMES] or NAMES
    hook()
    if "models" in what:
        os.makedirs(bb.MODEL_DIR, exist_ok=True)
        for name in names:
            bb.reset_scene()
            boulder(name)
    if "lineup" in what:
        lineup()


if __name__ == "__main__":
    main()
