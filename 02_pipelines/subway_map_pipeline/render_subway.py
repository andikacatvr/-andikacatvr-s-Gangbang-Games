"""blender -b -P render_subway.py -- map.glb out_prefix stills|video [p1.glb p2.glb]"""
import bpy, sys, math
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; glb, out, mode = a[:3]; chars = a[3:]
bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.fps = 24
bpy.ops.import_scene.gltf(filepath=glb)
# Blender's importer ignores the baked vertex light on unlit materials: texture x COLOR_0 -> emission
for m in bpy.data.materials:
    n = m.node_tree.nodes; l = m.node_tree.links; im = next(q.image for q in n if q.type == 'TEX_IMAGE'); n.clear()
    tx = n.new('ShaderNodeTexImage'); tx.image = im; vc = n.new('ShaderNodeVertexColor'); vc.layer_name = next(o for o in bpy.data.meshes if o.color_attributes).color_attributes[0].name
    mx = n.new('ShaderNodeVectorMath'); mx.operation = 'MULTIPLY'; l.new(tx.outputs[0], mx.inputs[0]); l.new(vc.outputs[0], mx.inputs[1]); em = n.new('ShaderNodeEmission'); l.new(mx.outputs[0], em.inputs[0]); tr = n.new('ShaderNodeBsdfTransparent'); ms = n.new('ShaderNodeMixShader')
    if im.channels == 4: gt = n.new('ShaderNodeMath'); gt.operation = 'GREATER_THAN'; gt.inputs[1].default_value = .5; l.new(tx.outputs[1], gt.inputs[0]); l.new(gt.outputs[0], ms.inputs[0])
    else: ms.inputs[0].default_value = 1
    l.new(tr.outputs[0], ms.inputs[1]); l.new(em.outputs[0], ms.inputs[2]); l.new(ms.outputs[0], n.new('ShaderNodeOutputMaterial').inputs[0]); m.use_backface_culling = m.name != 'subway_car'
def load(p, x, y, rot):
    old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=p); new = [o for o in bpy.data.objects if o not in old]
    e = bpy.data.objects.new('P', None); s.collection.objects.link(e)
    for o in new:
        if o.parent is None: o.parent = e
    e.location = (x, y, 0); e.rotation_euler = (0, 0, math.radians(rot))
# blender space = (x, -Z_gltf, Y_gltf) -> y is the same depth axis as in build_subway.py
if len(chars) > 0: load(chars[0], -1.0, -3.6, 62)
if len(chars) > 1: load(chars[1], 1.0, -3.6, -62)
s.render.engine = 'BLENDER_EEVEE'; s.eevee.taa_render_samples = 8; s.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('W'); s.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.62, .60, .52, 1)
d = bpy.data.lights.new('k', 'SUN'); d.energy = 2.2; d.use_shadow = False; L = bpy.data.objects.new('k', d); s.collection.objects.link(L); L.rotation_euler = (math.radians(38), math.radians(8), 0)
cam = bpy.data.objects.new('C', bpy.data.cameras.new('C')); s.collection.objects.link(cam); s.camera = cam; cam.data.clip_end = 300
def look(p, t, lens): cam.location = p; cam.rotation_euler = (Vector(t) - Vector(p)).to_track_quat('-Z', 'Y').to_euler(); cam.data.lens = lens
V = dict(fight=((0, -7.6, 1.75), (0, 0, 1.25), 24, 12.), wide=((-11.5, -7.3, 2.5), (4, .5, .9), 22, 12.), tunnel=((9.5, -5.2, 1.7), (-14, 1.2, 1.1), 24, 4.6), door=((1.6, -2.9, 1.6), (.1, 1.8, 1.15), 24, 12.),
         back=((2.5, -1.3, 1.7), (5.5, -8, 1.2), 20, 0.), stairs=((11.5, -2.2, 1.7), (18, -8.5, 1.4), 24, 0.), far=((-4, -4.5, 1.7), (3, 7.8, 1.0), 22, 0.), top=((-19, -7.4, 3.2), (6, -1, .2), 18, 11.6))
if mode == 'stills':
    s.render.resolution_x, s.render.resolution_y = 960, 540
    for k, (p, t, lens, sec) in V.items(): look(p, t, lens); s.frame_set(int(round(sec * s.render.fps))); s.render.filepath = f'{out}_{k}.png'; bpy.ops.render.render(write_still=True)
else:
    s.render.resolution_x, s.render.resolution_y = 854, 480; s.eevee.taa_render_samples = 4; s.render.image_settings.file_format = 'JPEG'; s.render.image_settings.quality = 92; s.render.filepath = out + '_f_'; s.frame_start, s.frame_end, s.frame_step = 0, 575, 2
    look((-5.5, -7.4, 2.0), (1.2, .3, 1.15), 22); bpy.ops.render.render(animation=True)
