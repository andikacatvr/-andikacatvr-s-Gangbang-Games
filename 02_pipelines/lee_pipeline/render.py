"""blender -b -P render.py -- model.glb out_prefix [view,view,...]"""
import bpy, sys, math
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; glb, out = a[0], a[1]; want = a[2].split(',') if len(a) > 2 else None
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb)
s = bpy.context.scene; s.render.engine = 'BLENDER_EEVEE'; s.view_settings.view_transform = 'Standard'; s.eevee.taa_render_samples = 8
w = bpy.data.worlds.new('W'); s.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (.75, .75, .75, 1)
cam = bpy.data.objects.new('C', bpy.data.cameras.new('C')); s.collection.objects.link(cam); s.camera = cam; cam.data.type = 'ORTHO'
d = bpy.data.lights.new('k', 'SUN'); d.energy = 1.5; L = bpy.data.objects.new('k', d); s.collection.objects.link(L)
L.parent = cam; L.rotation_euler = (math.radians(-35), math.radians(-25), 0)
s.render.film_transparent = True
F = (.86, 1.8, 560, 900); C = (1.55, .42, 560, 560)
V = dict(front=(0, *F), threeq=(-40, *F), side=(-90, *F), backq=(-145, *F), back=(180, *F), side2=(90, *F),
         h_front=(0, *C), h_3q=(-38, *C), h_side=(-90, *C), h_3q2=(38, *C), h_side2=(90, *C), h_bq=(-125, *C), h_bq2=(125, *C), h_b=(180, *C), h_back=(150, *C), feet=(-50, .12, .5, 560, 560),
         hand=(-60, .8, .3, 560, 560), hip=(160, 1.0, .6, 560, 560), hipf=(-20, .9, .5, 560, 560), chest=(-25, 1.2, .62, 560, 560),
         frame=(0, (1868 - 960) * 169.85 / 1824 / 100, 1920 * 169.85 / 1824 / 100, 1080, 1920))   # the prep frame exactly (1080 x 1920, soles y 1868)
for k, (ang, z, sc, rx, ry) in V.items():
    if want and k not in want: continue
    t = math.radians(ang); dr = Vector((math.sin(t), -math.cos(t), 0 if k == 'frame' else .06)); cx = Vector((-.36 if k == 'hand' else 0, 0, z))
    cam.location = cx + dr * 5; cam.rotation_euler = (-dr).to_track_quat('-Z', 'Y').to_euler(); cam.data.ortho_scale = sc
    s.render.resolution_x, s.render.resolution_y = rx, ry
    s.render.filepath = out + '_' + k + '.png'; bpy.ops.render.render(write_still=True)
