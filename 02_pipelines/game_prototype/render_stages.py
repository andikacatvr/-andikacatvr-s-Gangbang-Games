"""Render 640x360 hero thumbnails for all 6 arenas from their GLB files."""
import bpy
import os
from mathutils import Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT_DIR = os.path.join(os.path.dirname(__file__), 'stages')
os.makedirs(OUT_DIR, exist_ok=True)

# Camera positions converted from Three.js TOUR.shots (x, y, z) -> Blender (x, -z, y)
MAPS = [
    ('subway', '08_Map_Subway/SUBWAY_MAP_V1.glb', (-5.5, -6.2, 1.8), (-1.5, -1.0, 1.3), (0.04, 0.04, 0.05), 1.6),
    ('sewer',  '12_Map_Sewer/SEWER_MAP_V1.glb',   (-4.5, -7.2, 3.1), (0.5, -2.0, 0.7),  (0.03, 0.05, 0.04), 1.8),
    ('train',  '13_Map_Train/TRAIN_MAP_V1.glb',   (-6.0, -4.3, 1.6), (5.5, -3.5, 1.4),  (0.03, 0.03, 0.05), 1.8),
    ('snow',   '14_Map_Snow/SNOW_MAP_V1.glb',     (-3.5, -8.2, 2.3), (0.0, 0.0, 2.2),   (0.04, 0.05, 0.09), 1.9),
    ('church', '15_Map_Church/CHURCH_MAP_V1.glb', (0.0, -7.5, 2.0),  (0.0, 0.0, 2.5),   (0.05, 0.04, 0.07), 1.7),
    ('camp',   '23_Map_Camp/CAMP_MAP_V1.glb',     (-4.5, -7.3, 1.8), (-1.0, 2.0, 2.0),  (0.06, 0.04, 0.03), 1.8),
]

for key, rel, cam_pos, target, bg_col, sun_e in MAPS:
    path = os.path.join(ROOT, rel)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    s = bpy.context.scene
    s.render.engine = 'BLENDER_EEVEE'
    s.view_settings.view_transform = 'Standard'
    s.view_settings.exposure = 0.25
    s.eevee.taa_render_samples = 12
    s.render.resolution_x = 640
    s.render.resolution_y = 360
    s.render.image_settings.file_format = 'PNG'
    s.render.film_transparent = False

    w = bpy.data.worlds.new('W')
    s.world = w
    bg = w.node_tree.nodes.get('Background')
    if bg:
        bg.inputs[0].default_value = (*bg_col, 1.0)
        bg.inputs[1].default_value = 1.6

    # Soft directional + ambient fill so dark arenas read clearly as stage cards
    ld = bpy.data.lights.new('Sun', 'SUN')
    ld.energy = sun_e
    ld.color = (1.0, 0.96, 0.90)
    lo = bpy.data.objects.new('Sun', ld)
    s.collection.objects.link(lo)
    lo.location = Vector(cam_pos)
    lo.rotation_euler = (Vector(target) - Vector(cam_pos)).to_track_quat('-Z', 'Y').to_euler()

    cd = bpy.data.cameras.new('C')
    cd.lens = 24
    co = bpy.data.objects.new('C', cd)
    s.collection.objects.link(co)
    s.camera = co
    co.location = Vector(cam_pos)
    co.rotation_euler = (Vector(target) - Vector(cam_pos)).to_track_quat('-Z', 'Y').to_euler()

    out = os.path.join(OUT_DIR, f'{key}.png')
    s.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print(f'[OK] {key} -> {out}')

print('DONE')
