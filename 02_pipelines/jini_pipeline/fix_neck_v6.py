"""Shorten and gently widen Jini's neck inside JINI_RIGGED_V6_HD.glb without breaking animations/UVs."""
import bpy
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
GLB_IN = os.path.join(ROOT, '09_Rigged_Characters', 'Jini', 'JINI_RIGGED_V6_HD.glb')
GLB_OUT = os.path.join(ROOT, '09_Rigged_Characters', 'Jini', 'JINI_RIGGED_V6_HD.glb')

# Neck compression zone (world Z):
#   z <= Z_BOT  : untouched (seamless with torso/shirt collar)
#   Z_BOT..Z_TOP: smoothly compressed vertically (shortens neck) and subtly widened in X
#   z >= Z_TOP  : shifted straight down by -DROP (face & hair undistorted)
Z_BOT = 1.363
Z_TOP = 1.455
DROP = 0.055       # 5.5 cm shorter neck
NECK_WIDEN = 0.14  # +14% X width at neck mid-band

def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)

def deform_mesh(obj):
    if not obj or obj.type != 'MESH':
        return 0
    me = obj.data
    mw = obj.matrix_world
    mwi = mw.inverted()
    moved = 0
    for v in me.vertices:
        p = mw @ v.co
        if p.z <= Z_BOT:
            continue
        if p.z >= Z_TOP:
            p.z -= DROP
            moved += 1
        else:
            u = (p.z - Z_BOT) / (Z_TOP - Z_BOT)
            p.z -= DROP * smoothstep(u)
            # Smooth bell curve widening strictly inside neck band
            w_bell = (u * (1.0 - u) * 4.0) ** 1.0
            p.x *= (1.0 + NECK_WIDEN * w_bell)
            moved += 1
        v.co = mwi @ p
    me.update()
    return moved

if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    src = args[0] if len(args) > 0 else GLB_IN
    dst = args[1] if len(args) > 1 else GLB_OUT

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)

    for name in ('Jini_Head', 'Jini_Hair'):
        obj = bpy.data.objects.get(name)
        n = deform_mesh(obj)
        print(f'[OK] {name}: moved {n} verts')

    bpy.ops.export_scene.gltf(
        filepath=dst,
        export_format='GLB',
        export_apply=False,
        export_yup=True,
        export_skins=True,
        export_animations=True,
        export_texcoords=True,
        export_normals=True,
        export_materials='EXPORT',
    )
    print(f'[EXPORTED] {dst}')
