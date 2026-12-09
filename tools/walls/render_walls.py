# render_walls.py - an offline look (Blender Cycles) at the walls round where one first meets
# the trail, from the .ply files scenery.cpp writes with WALLS_DEBUG=1 WALLS_DUMP=<dir>:
# <base>-core.ply (the core, under the drystone photo), <base>-stones.ply (the stones, under a
# rock photo, box-projected) and <base>-land.ply. Not the game's shader: for shapes and layout.
#
# Run:  python -I tools/walls/render_walls.py -- <dir>/walls-moor-8-mtb out.png <heading x> <heading z> [back] [side] [look]
#       (heading: the trail's, as the dump prints it; back/side: the camera's metres from the crossing)
import bpy, sys, math, mathutils
argv=sys.argv[sys.argv.index('--')+1:]
base,out,hx,hz=argv[0],argv[1],float(argv[2]),float(argv[3])
back=float(argv[4]) if len(argv)>4 else 12
side=float(argv[5]) if len(argv)>5 else 0
look=float(argv[6]) if len(argv)>6 else 0
import os
ROOT=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))
DRY=os.path.join(ROOT,'game','assets','plants','textures','drystone_albedo.jpg')
ROCK=os.environ.get('ROCK_ALBEDO','/tmp/tex/lichen_rock.jpg')  # Poly Haven lichen_rock (the "granite" layer), 1k diffuse
bpy.ops.wm.read_factory_settings(use_empty=True)
def mean(path):
    im=bpy.data.images.load(path); px=im.pixels[:]; n=len(px)//4
    r=sum(px[0::4*97])/len(px[0::4*97]); g=sum(px[1::4*97])/len(px[1::4*97]); b=sum(px[2::4*97])/len(px[2::4*97]); return im,(r,g,b)
def mat(name, img=None, box=None):
    m=bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree; bsdf=nt.nodes['Principled BSDF']
    bsdf.inputs['Roughness'].default_value=0.9
    vc=nt.nodes.new('ShaderNodeVertexColor')
    if img is None:
        nt.links.new(vc.outputs['Color'],bsdf.inputs['Base Color']); return m
    im,mn=img
    tx=nt.nodes.new('ShaderNodeTexImage'); tx.image=im
    if box:
        tc=nt.nodes.new('ShaderNodeTexCoord'); mp=nt.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(1/box,)*3
        nt.links.new(tc.outputs['Object'],mp.inputs['Vector']); nt.links.new(mp.outputs['Vector'],tx.inputs['Vector']); tx.projection='BOX'; tx.projection_blend=0.3
    else:
        uv=nt.nodes.new('ShaderNodeUVMap'); nt.links.new(uv.outputs['UV'],tx.inputs['Vector'])
    dv=nt.nodes.new('ShaderNodeMix'); dv.data_type='RGBA'; dv.blend_type='DIVIDE'; dv.inputs['Factor'].default_value=1
    nt.links.new(vc.outputs['Color'],dv.inputs['A']); dv.inputs['B'].default_value=(mn[0],mn[1],mn[2],1)
    mu=nt.nodes.new('ShaderNodeMix'); mu.data_type='RGBA'; mu.blend_type='MULTIPLY'; mu.inputs['Factor'].default_value=1
    nt.links.new(tx.outputs['Color'],mu.inputs['A']); nt.links.new(dv.outputs['Result'],mu.inputs['B'])
    nt.links.new(mu.outputs['Result'],bsdf.inputs['Base Color'])
    return m
dry=mean(DRY); rock=mean(ROCK)
landm=bpy.data.materials.new('landm'); landm.use_nodes=True; landm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(0.25,0.27,0.12,1)
for part,m in (('core',mat('core',dry)),('stones',mat('stones',rock,5)),('land',landm)):
    bpy.ops.wm.ply_import(filepath=base+'-'+part+'.ply')
    o=bpy.context.selected_objects[0]; o.data.materials.append(m)
    if part=='land':
        import bmesh
        bm=bmesh.new(); bm.from_mesh(o.data); bmesh.ops.reverse_faces(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free()
    if part=='stones' or part=='core':
        for p in o.data.polygons: p.use_smooth=True
sc=bpy.context.scene
sc.render.engine='CYCLES'; sc.cycles.samples=32; sc.cycles.device='CPU'
sc.render.resolution_x=1280; sc.render.resolution_y=720
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True
w.node_tree.nodes['Background'].inputs['Color'].default_value=(0.55,0.65,0.8,1); w.node_tree.nodes['Background'].inputs['Strength'].default_value=0.8
sun=bpy.data.objects.new('sun',bpy.data.lights.new('sun','SUN')); sun.data.energy=4; sun.rotation_euler=(math.radians(50),0,math.radians(140)); sc.collection.objects.link(sun)
dx,dy=hx,-hz
cam=bpy.data.objects.new('cam',bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera=cam
cam.data.lens=24
px,py=-dx*back - dy*side, -dy*back + dx*side
dg=bpy.context.evaluated_depsgraph_get()
hit,loc,n,i,ob,mt=sc.ray_cast(dg,mathutils.Vector((px,py,100)),mathutils.Vector((0,0,-1)))
pz=(loc.z if hit else 0)+1.7
cam.location=(px,py,pz)
target=mathutils.Vector((dy*look,-dx*look,0.6))
cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
sc.render.filepath=out
bpy.ops.render.render(write_still=True)
