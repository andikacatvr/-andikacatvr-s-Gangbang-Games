"""blender -b -P render_train.py -- map.glb out_prefix stills|video [p1.glb p2.glb]"""
import bpy, sys, math
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; glb, out, mode = a[:3]; chars = a[3:]
bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.fps = 24
bpy.ops.import_scene.gltf(filepath=glb)
# the importer skips the baked vertex light on unlit materials: texture x COLOR_0 -> emission, alpha kept
for m in bpy.data.materials:
    n = m.node_tree.nodes; l = m.node_tree.links; im = next(q.image for q in n if q.type == 'TEX_IMAGE'); n.clear(); blend = m.name in ('train_glass',)
    tx = n.new('ShaderNodeTexImage'); tx.image = im; vc = n.new('ShaderNodeVertexColor'); vc.layer_name = 'Color'
    mx = n.new('ShaderNodeVectorMath'); mx.operation = 'MULTIPLY'; l.new(tx.outputs[0], mx.inputs[0]); l.new(vc.outputs[0], mx.inputs[1]); em = n.new('ShaderNodeEmission'); l.new(mx.outputs[0], em.inputs[0]); tr = n.new('ShaderNodeBsdfTransparent'); ms = n.new('ShaderNodeMixShader')
    if im.channels == 4 and blend: l.new(tx.outputs[1], ms.inputs[0])
    elif im.channels == 4: gt = n.new('ShaderNodeMath'); gt.operation = 'GREATER_THAN'; gt.inputs[1].default_value = .5; l.new(tx.outputs[1], gt.inputs[0]); l.new(gt.outputs[0], ms.inputs[0])
    else: ms.inputs[0].default_value = 1
    l.new(tr.outputs[0], ms.inputs[1]); l.new(em.outputs[0], ms.inputs[2]); l.new(ms.outputs[0], n.new('ShaderNodeOutputMaterial').inputs[0]); m.use_backface_culling = True
    try: m.surface_render_method = 'BLENDED' if blend else 'DITHERED'
    except Exception: pass
for o in bpy.data.objects:
    if o.type == 'MESH':
        for lay in o.data.color_attributes: lay.name = 'Color'
def load(p, x, y, rot):
    old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=p); new = [o for o in bpy.data.objects if o not in old]
    e = bpy.data.objects.new('P', None); s.collection.objects.link(e)
    for o in new:
        if o.parent is None: o.parent = e
    e.location = (x, y, 0); e.rotation_euler = (0, 0, math.radians(rot))
if len(chars) > 0: load(chars[0], -1.0, -3.5, -90)
if len(chars) > 1: load(chars[1], 1.0, -3.5, 90)
s.render.engine = 'BLENDER_EEVEE'; s.eevee.taa_render_samples = 8; s.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('W'); s.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.42, .45, .40, 1)
d = bpy.data.lights.new('k', 'SUN'); d.energy = 1.8; d.use_shadow = False; L = bpy.data.objects.new('k', d); s.collection.objects.link(L); L.rotation_euler = (math.radians(30), math.radians(8), 0)
cam = bpy.data.objects.new('C', bpy.data.cameras.new('C')); s.collection.objects.link(cam); s.camera = cam; cam.data.clip_end = 300
def look(p, t, lens): cam.location = p; cam.rotation_euler = (Vector(t) - Vector(p)).to_track_quat('-Z', 'Y').to_euler(); cam.data.lens = lens
V = dict(inside=((-10.3, -3.5, 1.55), (4, -3.2, 1.1), 16, 3.), cut=((0, -8.5, 1.9), (0, -2.6, 1.15), 20, 3.), cut_go=((0, -8.5, 1.9), (0, -2.6, 1.15), 20, 13.), cut_other=((2, -8.5, 1.9), (2, -2.6, 1.15), 20, 23.), side=((4, -4.6, 1.5), (-2, -1.6, 1.2), 18, 26.), door=((1.5, -4.9, 1.4), (5, -1.5, 1.0), 18, 3.))
if mode == 'stills':
    s.render.resolution_x, s.render.resolution_y = 960, 540
    for k, (p, t, lens, sec) in V.items(): look(p, t, lens); s.frame_set(int(round(sec * s.render.fps))); s.render.filepath = f'{out}_{k}.png'; bpy.ops.render.render(write_still=True)
else:
    s.render.resolution_x, s.render.resolution_y = 854, 480; s.eevee.taa_render_samples = 4; s.render.image_settings.file_format = 'JPEG'; s.render.image_settings.quality = 92; s.render.filepath = out + '_f_'; s.frame_start, s.frame_end, s.frame_step = 0, 959, 2
    look((0, -8.5, 1.9), (0, -2.6, 1.15), 20); bpy.ops.render.render(animation=True)
