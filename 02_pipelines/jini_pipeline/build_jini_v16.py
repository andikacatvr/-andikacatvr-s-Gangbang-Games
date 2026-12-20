"""Jini V16: the V15 body (proportions evened out, boots, shirt, skirt) with the V2 head, face and loose curly hair, and no hood.
The V15 head had been reshaped (fix_face.py warp + HEADK scale) and wrapped in a hood that the rig's fix_shading turned into a black
helmet, so in game the face no longer looked like V2.
usage (repo root): python 02_pipelines/jini_pipeline/build_jini_v16.py
How: the V2 Head + Hair meshes are moved rigidly (one uniform scale + offset) so their neck ring lands exactly on V15's neck ring (same
19-vertex ring in both files); both atlases go side by side into one image (V15 left, V2 right) so the file keeps one texture, which
fix_shading.py and the game expect."""
import sys, io, os, json, struct, numpy as np
from PIL import Image, ImageFilter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rig_pipeline')); import glb
R = os.path.join(os.path.dirname(__file__), '..', '..') + '/'
SRC_BODY, SRC_HEAD = 'Characters_Female/11_Version_Jini/v15/JINI_PS2_V15', '99_Archive/11_Version_Jini/v2/JINI_PS2_V2'
DST = 'Characters_Female/11_Version_Jini/v16/JINI_PS2_V16'
FROM_HEAD = ('Head', 'Hair')
# V2's photo face reads as a smudge at game distance (the face is ~230 px in the atlas, ~35 px on screen, so the GPU samples a mip ~6x
# smaller and the squinting eyes vanish): a wide unsharp mask lifts the contrast of eyes, brows, nose and teeth at that scale, a fine one
# keeps the close-up crisp. (radius px of the HD atlas, percent, threshold); scaled down for the 512 file
SHARPEN = ((5, 75, 0), (1.5, 55, 1))                                                   # V2 brings these; V15's Hair carries the hood, so it goes too

def parts(j, B):
    out = {}
    for n in j['nodes']:
        if 'mesh' not in n: continue
        pr = j['meshes'][n['mesh']]['primitives']; assert len(pr) == 1, n['name']; p = pr[0]; a = p['attributes']
        out[n['name'].split('_')[1]] = dict(P=glb.acc(j, B, a['POSITION']).astype('<f4').copy(), N=glb.acc(j, B, a['NORMAL']).astype('<f4').copy(),
            UV=glb.acc(j, B, a['TEXCOORD_0']).astype('<f4').copy(), I=glb.acc(j, B, p['indices']).astype('<u4').copy(), mat=p['material'])
    return out

def image(j, B):
    v = j['bufferViews'][j['images'][0]['bufferView']]; o = v.get('byteOffset', 0); return Image.open(io.BytesIO(B[o:o + v['byteLength']])).convert('RGBA')

def ring(P): return P[P[:, 1] < P[:, 1].min() + .004]

def build(suf):
    jb, Bb = glb.load(R + SRC_BODY + suf + '.glb'); jh, Bh = glb.load(R + SRC_HEAD + suf + '.glb')
    body, head = parts(jb, Bb), parts(jh, Bh); order = [n['name'].split('_')[1] for n in jb['nodes'] if 'mesh' in n]
    # rigid fit: V2 neck ring -> V15 neck ring
    rb, rh = ring(body['Head']['P']), ring(head['Head']['P']); assert len(rb) == len(rh), (len(rb), len(rh))
    s = float(np.mean([np.ptp(rb[:, k]) / np.ptp(rh[:, k]) for k in (0, 2)]))
    cb, ch = (rb.min(0) + rb.max(0)) / 2, (rh.min(0) + rh.max(0)) / 2
    for k in FROM_HEAD: q = head[k]; q['P'] = ((q['P'] - ch) * s + cb).astype('<f4'); body[k] = q
    # one atlas: V15 on the left half, V2 on the right half
    ib, ih = image(jb, Bb), image(jh, Bh); k = ih.size[0] / 1024; a = ih.getchannel('A'); ih = ih.convert('RGB')
    for r, pc, th in SHARPEN: ih = ih.filter(ImageFilter.UnsharpMask(radius=r * k, percent=pc, threshold=th))
    ih.putalpha(a); assert ib.size == ih.size; W, H = ib.size; at = Image.new('RGBA', (W * 2, H)); at.paste(ib, (0, 0)); at.paste(ih, (W, 0))
    for k, q in body.items(): q['UV'] = q['UV'].copy(); q['UV'][:, 0] = q['UV'][:, 0] * .5 + (.5 if k in FROM_HEAD else 0)
    png = io.BytesIO(); at.save(png, 'PNG', optimize=True); png = png.getvalue()
    # write a fresh GLB (same node / material layout as V15)
    buf = bytearray(); views, accs = [], []
    def add(data, target=None):
        while len(buf) % 4: buf.append(0)
        views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(data), **({'target': target} if target else {}))); buf.extend(data); return len(views) - 1
    def acc(a, typ, ct, target, mm=False):
        d = dict(bufferView=add(a.tobytes(), target), componentType=ct, count=len(a), type=typ)
        if mm: d['min'], d['max'] = a.min(0).tolist(), a.max(0).tolist()
        accs.append(d); return len(accs) - 1
    nodes, meshes = [], []
    for k in order:
        q = body[k]; I = q['I'].astype('<u2') if q['I'].max() < 65535 else q['I']
        prim = dict(attributes=dict(POSITION=acc(q['P'], 'VEC3', 5126, 34962, True), NORMAL=acc(q['N'], 'VEC3', 5126, 34962), TEXCOORD_0=acc(q['UV'], 'VEC2', 5126, 34962)),
                    indices=acc(I, 'SCALAR', 5123 if I.dtype == np.dtype('<u2') else 5125, 34963), material=q['mat'])
        meshes.append(dict(name='Jini_' + k, primitives=[prim])); nodes.append(dict(name='Jini_' + k, mesh=len(meshes) - 1))
    nodes.append(dict(name='Jini_PS2_V16', children=list(range(len(order)))))
    js = dict(asset=dict(version='2.0', generator='build_jini_v16.py'), scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=meshes, materials=jb['materials'],
              textures=jb['textures'], samplers=jb['samplers'], images=[dict(bufferView=add(png), mimeType='image/png')], accessors=accs, bufferViews=views)
    if jb.get('extensionsUsed'): js['extensionsUsed'] = jb['extensionsUsed']
    while len(buf) % 4: buf.append(0)
    js['buffers'] = [dict(byteLength=len(buf))]; h = json.dumps(js, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    os.makedirs(os.path.dirname(R + DST), exist_ok=True)
    with open(R + DST + suf + '.glb', 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
    print(DST + suf + '.glb', 'head scale %.4f  offset %s cm  atlas %dx%d  %d KB' % (s, ((cb - ch) * 100).round(2), W * 2, H, os.path.getsize(R + DST + suf + '.glb') // 1024))

for suf in ('_HD', ''): build(suf)
