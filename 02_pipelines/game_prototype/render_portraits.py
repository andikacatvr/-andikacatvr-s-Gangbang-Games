"""Render uniform 512x512 studio portraits from newest rigged HD GLBs.

Usage:
  blender -b -P 02_pipelines/game_prototype/render_portraits.py -- [out_dir] [name1,name2,...]
"""
import bpy
import math
import os
import re
import sys
from mathutils import Vector

ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RIG_DIR = os.path.join(ROOT, '09_Rigged_Characters')
OUT_DIR = os.path.abspath(ARGS[0]) if len(ARGS) > 0 else os.path.join(os.path.dirname(__file__), 'portraits_preview')
ONLY = set(ARGS[1].split(',')) if len(ARGS) > 1 and ARGS[1] else None

os.makedirs(OUT_DIR, exist_ok=True)


def newest_hd_glb(char_dir):
    best_v, best_path = -1, None
    for f in os.listdir(char_dir):
        m = re.search(r'_RIGGED_V(\d+)_HD\.glb$', f, re.IGNORECASE)
        if m:
            v = int(m.group(1))
            if v > best_v:
                best_v, best_path = v, os.path.join(char_dir, f)
    return best_path


def find_head_target(arm_objs, mesh_objs):
    """Find consistent head center using Head bone, falling back to mesh bbox."""
    for arm in arm_objs:
        pb = arm.pose.bones.get('Head') or arm.pose.bones.get('head')
        if pb:
            head_world = arm.matrix_world @ pb.head
            tail_world = arm.matrix_world @ pb.tail
            # Aim near eye/nose level slightly above bone head
            mid = head_world.lerp(tail_world, 0.58)
            return Vector((mid.x, mid.y, mid.z))
    # Fallback: top-most vertices bbox
    xs, ys, zs = [], [], []
    for o in mesh_objs:
        for corner in o.bound_box:
            p = o.matrix_world @ Vector(corner)
            xs.append(p.x); ys.append(p.y); zs.append(p.z)
    if not zs:
        return Vector((0, 0, 1.55))
    z_max = max(zs)
    z_min = min(zs)
    h = z_max - z_min
    return Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, z_max - h * 0.115))


def render_character(name, glb_path, out_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)

    s = bpy.context.scene
    s.render.engine = 'BLENDER_EEVEE'
    s.view_settings.view_transform = 'Standard'
    s.view_settings.exposure = -0.15
    s.eevee.taa_render_samples = 16
    s.render.resolution_x = 512
    s.render.resolution_y = 512
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = 'PNG'
    s.render.image_settings.color_mode = 'RGBA'
    s.render.film_transparent = False

    # Uniform dark charcoal-blue studio background (#181a1f in sRGB -> ~linear)
    w = bpy.data.worlds.new('StudioWorld')
    s.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes.get('Background')
    if bg:
        bg.inputs[0].default_value = (0.011, 0.013, 0.018, 1.0)
        bg.inputs[1].default_value = 1.0

    # Keep materials clean & matte so hair/skin don't blow out or turn shiny
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type == 'BSDF_PRINCIPLED':
                if 'Roughness' in node.inputs and not node.inputs['Roughness'].is_linked:
                    node.inputs['Roughness'].default_value = max(node.inputs['Roughness'].default_value, 0.78)
                if 'Metallic' in node.inputs and not node.inputs['Metallic'].is_linked:
                    node.inputs['Metallic'].default_value = 0.0

    arm_objs = [o for o in s.objects if o.type == 'ARMATURE']
    mesh_objs = [o for o in s.objects if o.type == 'MESH']

    # Clear imported animation action & reset pose so arms stay neutral (not raised fighting guard)
    for arm in arm_objs:
        if arm.animation_data:
            arm.animation_data.action = None
        for pb in arm.pose.bones:
            pb.rotation_mode = 'QUATERNION'
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.location = (0, 0, 0)
            pb.scale = (1, 1, 1)
    # Hide hand meshes if any are raised near the collar
    for o in mesh_objs:
        if o.name.lower().endswith('_hands') or o.name.lower() == 'hands':
            o.hide_render = True
    bpy.context.view_layer.update()

    target = find_head_target(arm_objs, mesh_objs)
    # Balanced headroom and clean chest/shoulder crop
    aim = Vector((target.x, target.y, target.z + 0.018))

    cam_data = bpy.data.cameras.new('PortraitCam')
    cam_data.type = 'PERSP'
    cam_data.lens = 85  # flattering portrait focal length
    cam = bpy.data.objects.new('PortraitCam', cam_data)
    s.collection.objects.link(cam)
    s.camera = cam

    ang = math.radians(-5)  # subtle 5 deg turn for natural depth
    dist = 0.96
    dr = Vector((math.sin(ang), -math.cos(ang), 0.02))
    cam.location = aim + dr * dist
    cam.rotation_euler = (-dr).to_track_quat('-Z', 'Y').to_euler()

    # 3-point soft studio lighting (balanced to avoid overexposure on bright skin tones)
    def add_area(lname, loc, energy, size, color):
        ld = bpy.data.lights.new(lname, 'AREA')
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(lname, ld)
        s.collection.objects.link(lo)
        lo.location = loc
        direction = (aim - loc)
        lo.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

    # Soft front-left key light (warm neutral)
    add_area('Key', aim + Vector((-0.85, -1.25, 0.55)), 24.0, 1.5, (1.0, 0.96, 0.92))
    # Soft front-right fill light (cool neutral)
    add_area('Fill', aim + Vector((1.05, -1.15, 0.20)), 16.0, 1.8, (0.86, 0.91, 1.0))
    # Soft back-top rim light (separates dark hair cleanly from #181a1f background)
    add_area('Rim', aim + Vector((0.45, 1.10, 0.72)), 38.0, 1.2, (0.95, 0.95, 1.0))
    # Subtle lower bounce so chin/neck never go pitch black
    add_area('Bounce', aim + Vector((0.0, -1.10, -0.55)), 6.0, 1.6, (0.92, 0.90, 0.88))

    s.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f'[OK] {name} -> {out_path} (aim={tuple(round(v, 3) for v in aim)})')


entries = []
for name in sorted(os.listdir(RIG_DIR)):
    if name in ('NPC', 'preview'):
        continue
    if ONLY and name not in ONLY:
        continue
    cdir = os.path.join(RIG_DIR, name)
    if not os.path.isdir(cdir):
        continue
    glb = newest_hd_glb(cdir)
    if not glb:
        print(f'[SKIP] {name}: no *_RIGGED_V*_HD.glb')
        continue
    entries.append((name, glb))

print(f'Rendering {len(entries)} portraits to {OUT_DIR}')
for name, glb in entries:
    render_character(name, glb, os.path.join(OUT_DIR, f'{name}.png'))
print('DONE')
