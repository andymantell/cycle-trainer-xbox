"""Cycles previews of the assembled rider and bike, put together as
game/core/rider.cpp does, with materials that work as the game's shader
does: atlas texel x (base colour / the atlas's mean), the normal map
(DirectX green), roughness, and the mask as a cut-out."""
import math
import os

import numpy as np

K_CRANK, K_THIGH, K_SHIN = 0.17, 0.44, 0.45
HIPS = {False: (-0.25, 1.0), True: (-0.270, 1.042)}      # rider.cpp's kRoad.hip and kMtb.hip


def game_to_blender(m):
    from mathutils import Matrix
    c = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    return Matrix((c @ m @ np.linalg.inv(c)).tolist())


def T(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def RZ(a):
    m = np.eye(4)
    c, s = math.cos(a), math.sin(a)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def placements(s, crank=0.9, wheel=0.3):
    """(part, matrix) as Rider::draw places them."""
    b = s["bike"]
    HIP = HIPS[bool(b.mtb)]
    # at rest, bars straight: the front end, the arms and the suspension's parts sit where they were made
    out = [(s["frame"], np.eye(4)), (s["body"], np.eye(4)), (s["front"], np.eye(4))]
    out += [(n, np.eye(4)) for n in (*s["arms"], *s.get("moving", ()))]
    for ax in (b.rear, b.front):
        out.append((s["wheel"], T(ax[0], ax[1], 0) @ RZ(-wheel)))
    out.append((s["crank"], T(b.bb[0], b.bb[1], 0) @ RZ(-crank)))
    for leg in range(2):
        side = 1.0 if leg == 0 else -1.0
        a = -crank + (0.0 if leg == 0 else math.pi)
        px, py = b.bb[0] + K_CRANK * math.sin(a), b.bb[1] - K_CRANK * math.cos(a)
        out.append((s["pedal"], T(px, py, side * 0.125)))
        ax, ay = px - 0.065, py + 0.075
        dx, dy = ax - HIP[0], ay - HIP[1]
        ln = min(max(math.hypot(dx, dy), abs(K_THIGH - K_SHIN) + 0.01), K_THIGH + K_SHIN - 0.002)
        base = math.atan2(dy, dx)
        alpha = math.acos(max(-1, min(1, (K_THIGH ** 2 + ln ** 2 - K_SHIN ** 2) / (2 * K_THIGH * ln))))
        kx, ky = HIP[0] + K_THIGH * math.cos(base + alpha), HIP[1] + K_THIGH * math.sin(base + alpha)
        limb = lambda p, q: math.atan2(q[0] - p[0], -(q[1] - p[1]))
        z = side * 0.09
        out.append((s["thigh"], T(HIP[0], HIP[1], z) @ RZ(limb(HIP, (kx, ky)))))
        out.append((s["shin"], T(kx, ky, z * 1.1) @ RZ(limb((kx, ky), (ax, ay)))))
        out.append((s["foot"], T(ax, ay, side * 0.125)))
    return out


def atlas_mean(tex, atlas):
    from PIL import Image
    a = np.asarray(Image.open(os.path.join(tex, atlas + "_albedo.jpg")).convert("RGB"), dtype=np.float32) / 255
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return lin.reshape(-1, 3).mean(0)


def game_material(mat, tex, atlas, mean, images):
    import bpy
    nt = mat.node_tree
    old = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]
    base = tuple(old[0].inputs["Base Color"].default_value)[:3] if old else (1, 1, 1)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    def img(suffix, srgb):
        key = atlas + suffix
        if key not in images:
            images[key] = bpy.data.images.load(os.path.join(tex, key))
            if not srgb:
                images[key].colorspace_settings.name = "Non-Color"
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = images[key]
        return n
    alb = img("_albedo.jpg", True)
    mul = nt.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = [min(4.0, base[i] / max(mean[i], 0.01)) for i in range(3)]
    nt.links.new(alb.outputs["Color"], mul.inputs[0])
    nt.links.new(mul.outputs[0], bsdf.inputs["Base Color"])
    rough = img("_rough.jpg", False)
    clamp = nt.nodes.new("ShaderNodeMath")
    clamp.operation = "MAXIMUM"
    clamp.inputs[1].default_value = 0.35
    nt.links.new(rough.outputs["Color"], clamp.inputs[0])
    nt.links.new(clamp.outputs[0], bsdf.inputs["Roughness"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(img("_normal.png", False).outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs[0], comb.inputs[0])
    nt.links.new(sep.outputs[1], inv.inputs[1])            # DirectX -> OpenGL green for Blender
    nt.links.new(inv.outputs[0], comb.inputs[1])
    nt.links.new(sep.outputs[2], comb.inputs[2])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(comb.outputs[0], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.5
    nt.links.new(img("_mask.png", False).outputs["Color"], gt.inputs[0])
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    cut = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(gt.outputs[0], cut.inputs[0])
    nt.links.new(clear.outputs[0], cut.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], cut.inputs[2])
    nt.links.new(cut.outputs[0], out.inputs["Surface"])


def look_at(cam, target):
    from mathutils import Vector
    d = Vector(target) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def render_set(name, s, models, tex, out_dir, views, samples=48, res=(1280, 960)):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    means = {a: atlas_mean(tex, a) for a in ("rider", "rider2", "bike", "bike2")}
    images, meshes = {}, {}
    for part, m in placements(s):
        if part not in meshes:
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=os.path.join(models, part + ".glb"))
            ob = [o for o in bpy.data.objects if o not in before and o.type == "MESH"][0]
            for mat in ob.data.materials:
                atlas = mat.name.split(":")[1].split(".")[0]       # "plant:<atlas>", perhaps with Blender's .001
                game_material(mat, tex, atlas, means[atlas], images)
            meshes[part] = ob
        else:
            ob = meshes[part].copy()
            sc.collection.objects.link(ob)
        ob.matrix_world = game_to_blender(m)
    # a road to stand on, a sun, a sky
    bpy.ops.mesh.primitive_plane_add(size=60)
    g = bpy.data.materials.new("ground")
    g.use_nodes = True
    gb = g.node_tree.nodes["Principled BSDF"]
    gb.inputs["Base Color"].default_value = (0.16, 0.16, 0.17, 1)
    gb.inputs["Roughness"].default_value = 0.9
    bpy.context.active_object.data.materials.append(g)
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 4.0
    sun.angle = math.radians(2)
    so = bpy.data.objects.new("sun", sun)
    sc.collection.objects.link(so)
    so.location = (-2.5, -3.5, 6.0)                         # behind, to the right, high: the chase and drive sides are lit
    look_at(so, (0, 0, 0.8))
    world = bpy.data.worlds.new("w")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.55, 0.68, 0.9, 1)
    bg.inputs["Strength"].default_value = 0.9
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.image_settings.file_format = "PNG"
    try:
        sc.view_settings.view_transform = "Standard"
    except Exception:
        pass
    for view, (pos, target, lens, *near) in views.items():
        gb2 = lambda q: (q[0], -q[2], q[1])
        cam.data.clip_start = near[0] if near and near[0] else 0.05
        cam.location = gb2(pos)
        cam.data.lens = lens
        look_at(cam, gb2(target))
        sc.render.filepath = os.path.join(out_dir, "%s_%s.png" % (name, view))
        crop = near[1] if len(near) > 1 else None
        if crop:                                            # the game's own frame, and the piece of it round the rider
            cam.data.sensor_fit, cam.data.sensor_height = "VERTICAL", 24.0
            sc.render.resolution_x, sc.render.resolution_y = GAME_FRAME
        else:
            cam.data.sensor_fit = "AUTO"
            sc.render.resolution_x, sc.render.resolution_y = res
        bpy.ops.render.render(write_still=True)
        if crop:
            from PIL import Image
            (cx, cy), (w, h), up = crop
            im = Image.open(sc.render.filepath).convert("RGB").crop((cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2))
            im.resize((w * up, h * up), Image.NEAREST).save(sc.render.filepath)
        print("rendered", sc.render.filepath, flush=True)


VIEWS = {
    "chase": ((-4.3, 2.1, 2.0), (0.05, 0.78, 0.0), 66),      # behind, a little above, off to one side
    "side": ((0.0, 0.95, 4.4), (0.0, 0.84, 0.0), 64),        # the drive side
}
# The game's own cameras (game/core/camera.cpp, roadShot): the chase camera 6.5 m back and 2.95 m up looking at a
# point 6 m ahead and 1.1 m up, drawn here through a longer lens so the rider fills the picture (the angle is the
# game's; in the game he is about a seventh of the screen high); and the cockpit's eye, 0.35 m ahead of the bike's
# origin and 1.45 m up, here moved up to the rider's eyes and tipped down to take in the bars and his arms.
GAME_VIEWS = {
    "chase": ((-6.5, 2.95, 0.0), (0.0, 1.03, 0.0), 122),     # (framed to take in the helmet)
    "side": ((0.0, 0.95, 4.4), (0.0, 0.84, 0.0), 64),
    "cockpit": ((0.26, 1.63, 0.0), (0.95, 0.62, 0.0), 15, 0.2),     # from the rider's eyes, the head itself clipped away
    "rear34": ((-2.6, 1.55, 1.5), (-0.02, 1.02, 0.0), 62),   # close, behind and to the drive side: the kit's cloth
    "head34": ((1.05, 1.74, 0.85), (0.14, 1.50, 0.0), 70),   # head and shoulders, from ahead and the drive side
    "face34": ((0.86, 1.66, 0.40), (0.235, 1.628, 0.0), 95),  # the face alone, from ahead and a little to the drive side
}
# What the player sees all ride: the chase camera exactly (6.5 m back, 2.95 m up, looking at a point 6 m ahead and
# 1.1 m up, 55 degrees top to bottom, a 1920 x 1080 frame), and from that frame the 480 x 270 round the rider, shown
# at twice the size with its pixels left square. The rider is about 130 pixels from saddle to helmet.
GAME_FRAME = (1920, 1080)
GAME_VIEWS["chasegame"] = ((-6.5, 2.95, 0.0), (6.0, 1.1, 0.0), 12.0 / math.tan(math.radians(55.0 / 2)), None, ((960, 700), (480, 270), 2))
CLOSE = {
    "front": ((2.6, 1.5, -1.6), (0.1, 1.0, 0.0), 70),
    "rear": ((-2.4, 1.5, 0.0), (0.0, 1.05, 0.0), 60),
    "left": ((0.0, 1.0, -3.4), (0.0, 0.9, 0.0), 60),
    "head": ((0.9, 1.6, 0.9), (0.3, 1.5, 0.0), 80),
    "drive": ((-0.3, 0.5, 1.5), (-0.3, 0.35, 0.0), 50),
    "back": ((-1.9, 1.75, 0.5), (-0.05, 1.25, 0.0), 75),     # the jersey's back and the seat, close
    "hip": ((-0.9, 1.25, 1.5), (-0.2, 1.1, 0.0), 70),        # where jersey, shorts and thigh meet
}


def render_all(sets, models, tex, out_dir, quick=False, extra=None, game=None):
    os.makedirs(out_dir, exist_ok=True)
    for name, s in sets.items():
        if game:
            os.makedirs(game, exist_ok=True)
            render_set(name, s, models, tex, game, GAME_VIEWS, samples=16 if quick else 64, res=(960, 720) if quick else (1600, 1200))
        elif extra:
            render_set(name, s, models, tex, extra, CLOSE, samples=24, res=(960, 720))
        else:
            render_set(name, s, models, tex, out_dir, VIEWS, samples=16 if quick else 64, res=(960, 720) if quick else (1600, 1200))
