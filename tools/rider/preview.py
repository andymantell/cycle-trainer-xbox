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


def RX(a):
    m = np.eye(4)
    c, s = math.cos(a), math.sin(a)
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    return m


def RY(a):
    m = np.eye(4)
    c, s = math.cos(a), math.sin(a)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def head_matrix(s, look=(0.0, 0.0, 0.0)):
    """Where Rider::draw puts the head: turned about the neck's pivot by look (yaw + to the right, pitch + up, roll + its
    top to the right; radians), as rider.cpp's MatrixRotateZ(pitch) * MatrixRotateY(-yaw) * MatrixRotateX(roll)."""
    yaw, pitch, roll = look
    px, py = s["pivot"]
    return T(px, py, 0) @ RX(roll) @ RY(-yaw) @ RZ(pitch)


def placements(s, crank=0.9, wheel=0.3, look=(0.0, 0.0, 0.0)):
    """(part, matrix) as Rider::draw places them."""
    b = s["bike"]
    HIP = HIPS[bool(b.mtb)]
    # at rest, bars straight: the front end, the arms and the suspension's parts sit where they were made
    out = [(s["frame"], np.eye(4)), (s["body"], np.eye(4)), (s["head"], head_matrix(s, look)), (s["front"], np.eye(4))]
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


def smooth01(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def splash(p, n):
    """rider.cpp's Rider::splash, for arrays of points and normals in the bike's space: how much of what the wheels
    throw up lands there, 0..1."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    nx, ny = n[:, 0], n[:, 1]
    mid = np.exp(-(z * z) / (0.14 * 0.14))
    low = 1 - smooth01(0.30, 0.95, y)
    back = np.clip(0.35 - 0.75 * nx - 0.25 * ny, 0, 1)
    rise = smooth01(0.98, 1.42, y)
    half = 0.085 - 0.05 * rise
    roost = np.exp(-(z * z) / (half * half)) * back * (1 - smooth01(-0.15, 0.10, x)) * (1 - 0.95 * rise)
    fore = np.clip(0.25 + 0.6 * nx - 0.6 * ny, 0, 1)
    front = mid * fore * smooth01(-0.25, 0.0, x) * (1 - smooth01(0.5, 1.25, y))
    return np.clip(0.05 + 0.85 * low + 0.9 * roost + 0.5 * front, 0, 1)


# Splash as rider.cpp's Rider::load works it out for each part: each as it stands on the bike at rest (the legs about
# mid-stroke, the head about its pivot), the wheels by how far out from the axle.
def rest_matrix(part, s):
    b = s["bike"]
    if part == s["head"]:
        return head_matrix(s)
    if part == s["crank"]:
        return T(b.bb[0], b.bb[1], 0)
    if part == s["pedal"]:
        return T(b.bb[0], b.bb[1], 0.125)
    if part == s["thigh"]:
        h = HIPS[bool(b.mtb)]
        return T(h[0], h[1], 0.09) @ RZ(0.73)
    if part == s["shin"]:
        return T(0.023, 0.714, 0.1) @ RZ(-0.67)
    if part == s["foot"]:
        return T(-0.247, 0.372, 0.125)
    return np.eye(4)


def paint_splash(ob, part, s):
    """The part's splash into a colour attribute "splash" on its points (the game's per-vertex blend weight)."""
    me = ob.data
    P = np.array([v.co[:] for v in me.vertices])
    N = np.array([v.normal[:] for v in me.vertices])
    # (glTF import: Blender's Z up is the game's Y; back to game axes)
    P = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)
    N = np.stack([N[:, 0], N[:, 2], -N[:, 1]], 1)
    if part == s["wheel"]:
        w = 0.5 + 0.5 * smooth01(0.2, 0.34, np.hypot(P[:, 0], P[:, 1]))
    else:
        m = rest_matrix(part, s)
        w = splash(P @ m[:3, :3].T + m[:3, 3], N @ m[:3, :3].T)
    a = me.color_attributes.new("splash", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.repeat(w[:, None], 4, 1).ravel().astype(np.float32))


# world_ps's rider mud as OSL, line for line (game/d3d12/world_ps.hlsl, the riderLayers branch): q is the part's own
# position in the game's axes and metres (world_vs puts it in matA), pix about two pixels' width there (the HLSL's
# length(ddx) + length(ddy) of the world position).
MUD_OSL = r"""
float frac1(float x) { return x - floor(x); }
float hash21(float x, float y) {
    float a = frac1(x * 0.1031), b = frac1(y * 0.1031), c = frac1(x * 0.1031);
    float d = a * (b + 33.33) + b * (c + 33.33) + c * (a + 33.33);
    a += d; b += d; c += d;
    return frac1((a + b) * c);
}
float noise2(float x, float y) {
    float ix = floor(x), iy = floor(y), fx = x - ix, fy = y - iy;
    float ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy);
    return mix(mix(hash21(ix, iy), hash21(ix + 1, iy), ux), mix(hash21(ix, iy + 1), hash21(ix + 1, iy + 1), ux), uy);
}
float hash31(float x, float y, float z) {
    float a = frac1(x * 0.1031), b = frac1(y * 0.1031), c = frac1(z * 0.1031);
    float d = a * (c + 31.32) + b * (b + 31.32) + c * (a + 31.32);
    a += d; b += d; c += d;
    return frac1((a + b) * c);
}
float noise3(point q) {
    float cx = floor(q[0]), cy = floor(q[1]), cz = floor(q[2]);
    float fx = q[0] - cx, fy = q[1] - cy, fz = q[2] - cz;
    float ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy), uz = fz * fz * (3 - 2 * fz);
    float lo = mix(mix(hash31(cx, cy, cz), hash31(cx + 1, cy, cz), ux), mix(hash31(cx, cy + 1, cz), hash31(cx + 1, cy + 1, cz), ux), uy);
    float hi = mix(mix(hash31(cx, cy, cz + 1), hash31(cx + 1, cy, cz + 1), ux), mix(hash31(cx, cy + 1, cz + 1), hash31(cx + 1, cy + 1, cz + 1), ux), uy);
    return mix(lo, hi, uz);
}
float sstep(float a, float b, float x) { float t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }
shader mud(float Splash = 0, float Amount = 0, point Obj = 0, color Mud = color(0.07, 0.05, 0.03),
           float Wet = 0.8, float Soft = 0.10, float Hide = 0.95,
           output float Caked = 0, output color Colour = 0, output float Rough = 0.9) {
    point q = point(Obj[0], Obj[2], -Obj[1]);       // Blender's axes back to the game's
    float pix = length(Dx(P)) + length(Dy(P));
    float mw = Splash * Amount;
    float along = 0.55 * q[0] + 0.835 * q[1], across = 0.835 * q[0] - 0.55 * q[1];
    float u1 = clamp(pix * 200.0 - 0.5, 0, 1), u2 = clamp(pix * 80.0 - 0.5, 0, 1);
    float f1 = mix(noise3(point(across * 200.0, along * 65.0, q[2] * 200.0)), 0.5, u1);
    float f2 = mix(noise3(point(across * 80.0 + 7.3, along * 28.0 + 7.3, q[2] * 80.0 + 7.3)), 0.5, u2);
    float clump = noise2(q[2] * 24.0 + across * 13.0 + 4.1, along * 10.0 + 4.1);
    float dots = mix(noise2((q[2] - 0.6 * across) * 300.0, along * 140.0), 0.5, clamp(pix * 300.0 - 0.5, 0, 1));
    float soft = Soft * 0.6 + 0.25 * u1;
    float spat = clamp((f1 * 0.55 + f2 * 0.25 + clump * 0.2 - 0.5) * 3.0 + 0.5, 0, 1);
    float d = mw * 1.1 - 0.1 - spat;
    float wash = sstep(0.0, soft, mw * 0.8 - 0.1 - clamp((dots - 0.5) * 3.0 + 0.5, 0, 1)) * 0.6;
    Caked = mw > 0 ? max(sstep(0.0, soft, d), wash) * Hide : 0;
    float thick = clamp(d / (soft * 3.0 + 0.1), 0, 1);
    Colour = Mud * (mix(1.5, 0.95, thick) * mix(0.88, 1.12, clump));
    Rough = mix(0.92, mix(0.7, 0.35, thick), Wet);
}
"""


def mud_colour(tint=(0x4e, 0x4a, 0x46), wet=1.0):
    """rider_dirt.cpp's mud colour off a trail of this colour (sRGB), as RiderDirt::shade gives it."""
    lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    e = np.array([lin(c / 255.0) for c in tint])
    m = e + (np.array([0.045, 0.032, 0.022]) - e) * 0.35
    l = 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]
    m = m + (l * np.array([1.55, 0.95, 0.55]) - m) * 0.7
    return tuple(m * (1 - 0.35 * wet))


def add_mud(mat, amount_nodes, colour=None, soft=0.10, hide=0.95, wet=1.0):
    """world_ps's rider mud, emulated exactly (MUD_OSL; Cycles on the CPU with OSL on): the splash weight times the
    amount over the spatter in the part's own space, and where caked, mud's colour, matt or wet."""
    import bpy
    import sys
    oq = os.path.join(bpy.utils.resource_path("LOCAL"), "python", "lib", "python%d.%d" % sys.version_info[:2], "site-packages")
    if os.path.isdir(oq) and oq not in sys.path:
        sys.path.append(oq)                                 # (oslquery, which the script node needs)
    bpy.context.scene.cycles.shading_system = True
    text = bpy.data.texts.get("mud.osl") or bpy.data.texts.new("mud.osl")
    if not text.as_string():
        text.write(MUD_OSL)
    colour = colour or mud_colour(wet=wet)
    nt = mat.node_tree
    bsdf = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"][0]
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "splash"
    amt = nt.nodes.new("ShaderNodeValue")
    amount_nodes.append(amt)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sn = nt.nodes.new("ShaderNodeScript")
    sn.mode = "INTERNAL"
    sn.script = text
    if "Splash" not in sn.inputs:                            # (not yet compiled: Cycles compiles it when it's the engine)
        from cycles import osl
        osl.update_script_node(sn, lambda kind, msg: print("osl:", kind, msg))
    nt.links.new(attr.outputs["Fac"], sn.inputs["Splash"])
    nt.links.new(amt.outputs[0], sn.inputs["Amount"])
    nt.links.new(tc.outputs["Object"], sn.inputs["Obj"])
    sn.inputs["Mud"].default_value = tuple(colour) + (1.0,)
    sn.inputs["Wet"].default_value, sn.inputs["Soft"].default_value, sn.inputs["Hide"].default_value = wet, soft, hide
    for socket, out in (("Base Color", "Colour"), ("Roughness", "Rough")):
        link = bsdf.inputs[socket].links[0]
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA" if socket == "Base Color" else "FLOAT"
        ins = [i for i in mix.inputs if i.enabled]
        nt.links.new(sn.outputs["Caked"], ins[0])
        nt.links.new(link.from_socket, ins[1])
        nt.links.new(sn.outputs[out], ins[2])
        outs = [o for o in mix.outputs if o.enabled]
        nt.links.new(outs[0], bsdf.inputs[socket])


def look_at(cam, target):
    from mathutils import Vector
    d = Vector(target) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def build_scene(s, models, tex, samples, res, look=(0.0, 0.0, 0.0), mud=None):
    """The rider and bike put together, on a road under a sun and sky, and a camera. mud: a list to fill with the
    nodes that say how much mud is on him (add_mud), to emulate the game's; None, none."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    means = {a: atlas_mean(tex, a) for a in ("rider", "rider2", "bike", "bike2")}
    images, meshes = {}, {}
    for part, m in placements(s, look=look):
        if part not in meshes:
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=os.path.join(models, part + ".glb"))
            ob = [o for o in bpy.data.objects if o not in before and o.type == "MESH"][0]
            if mud is not None:
                paint_splash(ob, part, s)
            for mat in ob.data.materials:
                atlas = mat.name.split(":")[1].split(".")[0]       # "plant:<atlas>", perhaps with Blender's .001
                game_material(mat, tex, atlas, means[atlas], images)
                if mud is not None:
                    add_mud(mat, mud)
            meshes[part] = ob
        else:
            ob = meshes[part].copy()
            sc.collection.objects.link(ob)
        ob.matrix_world = game_to_blender(m)
        ob["part"] = part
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
    return sc, cam


def render_set(name, s, models, tex, out_dir, views, samples=48, res=(1280, 960)):
    import bpy
    sc, cam = build_scene(s, models, tex, samples, res)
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


def render_headmud(s, models, tex, out, views=("chase", "side", "head"), yaws=(-30, 30), amounts=(0.0, 0.5, 1.0), samples=32,
                   res=(800, 600)):
    """The head turned (yaws, degrees) by the mud on him (amounts), as the game's shader lays it (add_mud): one sheet
    of pictures for each view, a column a turn and a row an amount, written to out % view."""
    import bpy
    from PIL import Image, ImageDraw
    mud = []
    sc, cam = build_scene(s, models, tex, samples, res, mud=mud)
    head = [o for o in sc.objects if o.get("part") == s["head"]][0]
    all_views = {**VIEWS, **CLOSE}
    tmp = out % "tile"
    for view in views:
        pos, target, lens = all_views[view][:3]
        gb2 = lambda q: (q[0], -q[2], q[1])
        cam.location = gb2(pos)
        cam.data.lens = lens
        cam.data.clip_start = 0.05
        look_at(cam, gb2(target))
        sheet = Image.new("RGB", (res[0] * len(yaws), res[1] * len(amounts)), "white")
        for c, yaw in enumerate(yaws):
            head.matrix_world = game_to_blender(head_matrix(s, (math.radians(yaw), 0.0, 0.0)))
            for r, amount in enumerate(amounts):
                for n in mud:
                    n.outputs[0].default_value = amount
                sc.render.filepath = tmp
                bpy.ops.render.render(write_still=True)
                im = Image.open(tmp).convert("RGB")
                ImageDraw.Draw(im).text((12, 10), "head %+d deg, mud %.1f" % (yaw, amount), fill=(0, 0, 0))
                sheet.paste(im, (c * res[0], r * res[1]))
        sheet.save(out % view)
        print("rendered", out % view, flush=True)
    os.remove(tmp)
