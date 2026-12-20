"""Kristin V17: the hair on her right side (-X, viewer's left from the front) puffed out ~1.5 cm further than her left side; pull it in.
usage (from this folder): python slim_side.py ../../Characters_Female/03_Version_Kristin/v16/KRISTIN_PS2_V16 ../../Characters_Female/03_Version_Kristin/v17/KRISTIN_PS2_V17
V16 hair half width from the head centre (x .006) at ear height: -X 12.4 cm, +X 10.9 cm. Only the overhang beyond W (outside the head)
is shrunk, by K, faded in below the crown (Y0 -> Y1) and out above the ends that tame_hair.py already straightened (Y2 -> Y3).
Moves Hair vertices only (no new geometry); the face lock wisps (relock.py, appended last) are left alone."""
import sys, os, json, struct, numpy as np
sys.path.insert(0, '../rig_pipeline'); import glb
C, W, K = .006, .072, .40
Y0, Y1, Y2, Y3 = 1.68, 1.63, 1.48, 1.43
LOCK_V = 208                                                                 # relock.py wisp verts
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def run(src, dst):
    j, B = glb.load(src); buf = bytearray(B[:j['buffers'][0]['byteLength']])
    hair = [n for n in j['nodes'] if n.get('name', '').endswith('_Hair')][0]; pr = j['meshes'][hair['mesh']]['primitives'][0]
    a = j['accessors'][pr['attributes']['POSITION']]; bv = j['bufferViews'][a['bufferView']]
    assert bv.get('byteStride', 12) == 12; o = bv.get('byteOffset', 0) + a.get('byteOffset', 0); n = a['count']
    P = np.frombuffer(bytes(buf[o:o + n * 12]), '<f4').reshape(-1, 3).astype(float); Q = P.copy()
    k = ss(Y0, Y1, P[:, 1]) * (1 - ss(Y2, Y3, P[:, 1])) * K; k[n - LOCK_V:] = 0
    d = C - P[:, 0]; out = np.maximum(d - W, 0); Q[:, 0] = P[:, 0] + out * k     # -X side only
    buf[o:o + n * 12] = Q.astype('<f4').tobytes(); a['min'], a['max'] = Q.min(0).tolist(), Q.max(0).tolist()
    print(os.path.basename(dst), 'moved %d of %d hair verts, max %.1f cm' % ((np.abs(Q - P).max(1) > 1e-5).sum(), n, np.abs(Q - P).max() * 100))
    h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    with open(dst, 'wb') as fo: fo.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
if __name__ == '__main__':
    os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True)
    for suf in ('_HD.glb', '.glb'): run(sys.argv[1] + suf, sys.argv[2] + suf)
