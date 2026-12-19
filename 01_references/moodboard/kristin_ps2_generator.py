"""
PS2-style low-poly character "Kristin" (Bully / Def Jam aesthetic).
Built from scratch: edge-skeletons + Skin modifier -> genuine volumetric
low-poly. z-up, front = -Y. Solid flat PS2 material colors.
"""
import bpy, bmesh, math, os
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
FINAL = []

# ------------------------------------------------- materials
def make_mat(name, rgb, rough=0.95, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m

MAT = {
    'skin':   make_mat('skin',   (0.86, 0.67, 0.56)),
    'hair':   make_mat('hair',   (0.11, 0.08, 0.075)),
    'hair2':  make_mat('hair2',  (0.17, 0.115, 0.10)),
    'navy':   make_mat('navy',   (0.085, 0.095, 0.17)),
    'tank':   make_mat('tank',   (0.82, 0.82, 0.80)),
    'jeans':  make_mat('jeans',  (0.34, 0.41, 0.51)),
    'shoe':   make_mat('shoe',   (0.90, 0.90, 0.88)),
    'sole':   make_mat('sole',   (0.13, 0.13, 0.14)),
    'eye':    make_mat('eye',    (0.07, 0.05, 0.05)),
    'white':  make_mat('white',  (0.93, 0.93, 0.93)),
    'brow':   make_mat('brow',   (0.13, 0.09, 0.08)),
    'mouth':  make_mat('mouth',  (0.58, 0.33, 0.33)),
    'lid':    make_mat('lid',    (0.80, 0.62, 0.52)),
    'badge':  make_mat('badge',  (0.74, 0.75, 0.80), rough=0.5, metal=0.3),
}

# ------------------------------------------------- helpers
def bake(ob, mat, smooth=True):
    bpy.context.view_layer.update()
    mw = ob.matrix_world.copy()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    me.transform(mw)   # apply object transform into mesh (new_from_object drops it)
    nob = bpy.data.objects.new(ob.name + "_F", me)
    scene.collection.objects.link(nob)
    me.materials.append(mat)
    for p in me.polygons:
        p.use_smooth = smooth
    bpy.data.objects.remove(ob, do_unlink=True)
    FINAL.append(nob)
    return nob

def skin_object(name, joints, edges, mat, subsurf=1, smooth=True, cull=None):
    """joints: (pos,(rx,ry),is_root). cull(face_center)->True to delete face."""
    me = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    bm = bmesh.new()
    vs = [bm.verts.new(j[0]) for j in joints]
    bm.verts.ensure_lookup_table()
    for a, b in edges:
        bm.edges.new((vs[a], vs[b]))
    bm.to_mesh(me); bm.free()
    sk = ob.modifiers.new("Skin", 'SKIN'); sk.use_smooth_shade = smooth
    skd = me.skin_vertices[0].data
    for i, j in enumerate(joints):
        skd[i].radius = j[1]
        if j[2]: skd[i].use_root = True
    if subsurf:
        ss = ob.modifiers.new("Sub", 'SUBSURF'); ss.levels = subsurf; ss.render_levels = subsurf
    nob = bake(ob, mat, smooth)
    if cull:
        bm = bmesh.new(); bm.from_mesh(nob.data)
        dead = [f for f in bm.faces if cull(f.calc_center_median())]
        bmesh.ops.delete(bm, geom=dead, context='FACES')
        bm.to_mesh(nob.data); bm.free()
    return nob

def sphere(name, pos, scale, mat, subdiv=2, smooth=True):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); scene.collection.objects.link(ob)
    ob.scale = scale; ob.location = pos
    bpy.context.view_layer.update()
    return bake(ob, mat, smooth)

def box(name, pos, ext, mat, smooth=False):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); scene.collection.objects.link(ob)
    ob.scale = ext; ob.location = pos
    bpy.context.view_layer.update()
    return bake(ob, mat, smooth)

# ================================================= BODY (skin, mostly covered)
body_j = [
    ((0,0,0.92),(0.150,0.130),True),    #0 pelvis
    ((0,0,1.03),(0.112,0.100),False),   #1 waist
    ((0,-0.012,1.30),(0.160,0.118),False), #2 chest
    ((0,0,1.45),(0.058,0.058),False),   #3 neck low
    ((0,-0.004,1.52),(0.052,0.052),False), #4 neck high
    ((0.085,0,0.90),(0.108,0.108),False),  #5 hipL
    ((0.10,-0.01,0.47),(0.082,0.088),False), #6 kneeL
    ((0.10,0.0,0.12),(0.058,0.066),False),  #7 ankleL
    ((0.10,-0.10,0.05),(0.062,0.080),False), #8 footL
    ((-0.085,0,0.90),(0.108,0.108),False),  #9 hipR
    ((-0.10,-0.01,0.47),(0.082,0.088),False),#10
    ((-0.10,0.0,0.12),(0.058,0.066),False), #11
    ((-0.10,-0.10,0.05),(0.062,0.080),False),#12
    ((0.165,0,1.40),(0.066,0.066),False),  #13 shoulderL
    ((0.30,0.01,1.14),(0.047,0.047),False),#14 elbowL
    ((0.37,0.01,0.90),(0.038,0.040),False),#15 wristL
    ((0.40,-0.015,0.82),(0.050,0.030),False),#16 handL
    ((-0.165,0,1.40),(0.066,0.066),False), #17 shoulderR
    ((-0.30,0.01,1.14),(0.047,0.047),False),#18
    ((-0.37,0.01,0.90),(0.038,0.040),False),#19
    ((-0.40,-0.015,0.82),(0.050,0.030),False),#20
]
body_e = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
          (0,9),(9,10),(10,11),(11,12),(2,13),(13,14),(14,15),(15,16),
          (2,17),(17,18),(18,19),(19,20)]
skin_object("Body", body_j, body_e, MAT['skin'], subsurf=1)

# ================================================= HEAD (rounder skull)
sphere("Head", (0,-0.01,1.615), (0.098,0.105,0.115), MAT['skin'], subdiv=2)

# ---- face features (front = -Y). head front surface ~ y=-0.114. keep flush.
for s in (-1, 1):
    sphere(f"eye{s}", (s*0.040, -0.100, 1.628), (0.019,0.013,0.015), MAT['eye'], subdiv=2)
    sphere(f"lid{s}", (s*0.040, -0.094, 1.637), (0.028,0.012,0.008), MAT['lid'], subdiv=2)
    box(f"brow{s}", (s*0.043, -0.100, 1.648), (0.046,0.010,0.009), MAT['brow'])
sphere("nose", (0,-0.106,1.603), (0.016,0.016,0.024), MAT['skin'], subdiv=2)
box("mouth", (0,-0.100,1.573), (0.040,0.011,0.011), MAT['mouth'])

# ================================================= HAIR (wolf cut, volumetric)
# back volume + length down the nape toward shoulders
hair_back_j = [
    ((0,-0.005,1.73),(0.120,0.120),True), #0 crown
    ((0,0.060,1.60),(0.138,0.112),False), #1 back of head (volume)
    ((0,0.050,1.44),(0.128,0.085),False), #2 nape
    ((0,0.030,1.30),(0.110,0.060),False), #3 length tip (to shoulders)
]
skin_object("HairBack", hair_back_j, [(0,1),(1,2),(2,3)], MAT['hair'], subsurf=1)
# top cap over skull
sphere("HairTop", (0,0.0,1.705), (0.108,0.112,0.082), MAT['hair'], subdiv=2)
# face-framing layers: thin, hug the head, hang DOWN past the jaw (wolf cut)
for s in (-1,1):
    lock = [
        ((s*0.092,-0.035,1.665),(0.038,0.055),True), # at temple, thin in x
        ((s*0.098,-0.040,1.52),(0.034,0.052),False), # along cheek
        ((s*0.090,-0.020,1.38),(0.026,0.045),False), # tapering past jaw
    ]
    skin_object(f"HairSide{s}", lock, [(0,1),(1,2)], MAT['hair'], subsurf=1)
# bangs / curtain fringe across forehead
for i,x in enumerate((-0.080,-0.027,0.027,0.080)):
    sphere(f"bang{i}", (x,-0.085,1.690-abs(x)*0.12), (0.038,0.040,0.050), MAT['hair'], subdiv=2)

# ================================================= TANK TOP (white, cropped)
tank_j = [
    ((0,-0.012,1.09),(0.128,0.112),True),
    ((0,-0.016,1.28),(0.168,0.132),False),
    ((0,-0.012,1.40),(0.140,0.112),False),
]
skin_object("Tank", tank_j, [(0,1),(1,2)], MAT['tank'], subsurf=1)

# ================================================= JACKET (navy, open front, sleeves)
jack_j = [
    ((0,-0.012,1.07),(0.150,0.138),True), #0 hem
    ((0,-0.016,1.30),(0.192,0.150),False),#1 chest
    ((0,-0.008,1.44),(0.108,0.108),False),#2 collar
    ((0.165,0,1.40),(0.090,0.090),False), #3 shL
    ((0.30,0.01,1.14),(0.062,0.062),False),#4 elL
    ((0.37,0.01,0.895),(0.055,0.058),False),#5 wrL
    ((-0.165,0,1.40),(0.090,0.090),False),#6 shR
    ((-0.30,0.01,1.14),(0.062,0.062),False),#7 elR
    ((-0.37,0.01,0.895),(0.055,0.058),False),#8 wrR
]
jack_e = [(0,1),(1,2),(1,3),(3,4),(4,5),(1,6),(6,7),(7,8)]
# open the front: delete faces that are front (y<-0.05) AND central (|x|<0.075) on torso (z 1.05..1.42)
def jacket_cull(c):
    return (c.y < -0.045) and (abs(c.x) < 0.072) and (1.05 < c.z < 1.43)
skin_object("Jacket", jack_j, jack_e, MAT['navy'], subsurf=1, cull=jacket_cull)
# collar flaps (two small navy wedges at neck opening)
for s in (-1,1):
    box(f"collar{s}", (s*0.06,-0.055,1.40), (0.085,0.05,0.09), MAT['navy'])
# chest badge/patch (echoes reference) on wearer's left chest, on the navy panel
box("badge", (0.128,-0.165,1.335), (0.040,0.012,0.044), MAT['badge'])

# ================================================= JEANS (baggy wide-leg, low-rise)
for s,xs in (("L",1),("R",-1)):
    jj = [
        ((xs*0.075,0,0.96),(0.165,0.150),True),
        ((xs*0.10,-0.01,0.62),(0.150,0.155),False),
        ((xs*0.11,-0.01,0.40),(0.150,0.160),False),
        ((xs*0.115,0.0,0.16),(0.170,0.185),False),  # flare
        ((xs*0.115,-0.03,0.075),(0.165,0.195),False),# cuff
    ]
    skin_object(f"Jeans{s}", jj, [(0,1),(1,2),(2,3),(3,4)], MAT['jeans'], subsurf=1)
# jeans hip/seat bridging both legs (replaces floating waistband plank)
hip_j = [
    ((0.098,0.01,0.94),(0.160,0.140),True),
    ((0,0.015,0.965),(0.172,0.145),False),
    ((-0.098,0.01,0.94),(0.160,0.140),False),
]
skin_object("JeansHip", hip_j, [(0,1),(1,2)], MAT['jeans'], subsurf=1)

# ================================================= SNEAKERS (white chunky + sole)
for s,xs in (("L",1),("R",-1)):
    snk = [
        ((xs*0.10,0.050,0.078),(0.076,0.088),True),  # heel
        ((xs*0.10,-0.05,0.062),(0.086,0.082),False), # mid
        ((xs*0.10,-0.145,0.058),(0.078,0.066),False),# toe
    ]
    skin_object(f"Shoe{s}", snk, [(0,1),(1,2)], MAT['shoe'], subsurf=1)
    # dark sole hugging the shoe footprint (flattened skin chain)
    sol = [
        ((xs*0.10,0.055,0.028),(0.080,0.030),True),
        ((xs*0.10,-0.05,0.022),(0.090,0.030),False),
        ((xs*0.10,-0.150,0.026),(0.082,0.028),False),
    ]
    skin_object(f"Sole{s}", sol, [(0,1),(1,2)], MAT['sole'], subsurf=1)

# ================================================= JOIN + EXPORT
# join all parts into a single mesh object for a clean game-ready asset
for o in bpy.context.selected_objects: o.select_set(False)
for o in FINAL: o.select_set(True)
bpy.context.view_layer.objects.active = FINAL[0]
bpy.ops.object.join()
merged = bpy.context.view_layer.objects.active
merged.name = "Kristin_PS2"
merged.data.name = "Kristin_PS2_Mesh"

OUT = r"kristin_v2.glb"
bpy.ops.export_scene.gltf(filepath=OUT, use_selection=True, export_format='GLB')
tris = len(merged.data.polygons)
print("EXPORTED", OUT, os.path.getsize(OUT), "faces", tris, "mats", len(merged.data.materials))
