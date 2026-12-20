"""Kristin V15: the ends of her hair no longer flare out over the jacket collar: below the chin the sides hang straight down.
usage (from this folder): python tame_hair.py ../../Characters_Female/03_Version_Kristin/v14/KRISTIN_PS2_V14 ../../Characters_Female/03_Version_Kristin/v15/KRISTIN_PS2_V15
Moves Hair vertices only (no new geometry, UVs and textures untouched). V14 hair half width: 9.6 cm at the chin (y 1.47 m), flaring to 13.8 cm at the ends (1.42).
Below Y0 every vertex further out than W (sideways) or ZB (behind) is pulled back towards that limit, fully from Y1 down.
glTF space: +Y up, character looks at +Z, character's left = +X."""
import sys, os, json, struct, numpy as np
sys.path.insert(0, '../rig_pipeline'); import glb
Y0, Y1, W, ZB, KEEP = 1.52, 1.47, .094, -.100, 0.0          # KEEP: share of the overhang left (0 = ends hang straight down)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def run(src, dst):
    j, B = glb.load(src); buf = bytearray(B[:j['buffers'][0]['byteLength']])
    hair = [n for n in j['nodes'] if n.get('name', '').endswith('_Hair')][0]
    for pr in j['meshes'][hair['mesh']]['primitives']:
        a = j['accessors'][pr['attributes']['POSITION']]; bv = j['bufferViews'][a['bufferView']]
        assert bv.get('byteStride', 12) == 12; o = bv.get('byteOffset', 0) + a.get('byteOffset', 0); n = a['count']
        P = np.frombuffer(bytes(buf[o:o + n * 12]), '<f4').reshape(-1, 3).astype(float); Q = P.copy()
        k = ss(Y0, Y1, P[:, 1]) * (1 - KEEP)
        ax = np.abs(P[:, 0]); out = np.maximum(ax - W, 0); Q[:, 0] = np.sign(P[:, 0]) * (ax - out * k)
        bz = np.maximum(ZB - P[:, 2], 0); Q[:, 2] = P[:, 2] + bz * k
        buf[o:o + n * 12] = Q.astype('<f4').tobytes(); a['min'], a['max'] = Q.min(0).tolist(), Q.max(0).tolist()
        print(os.path.basename(dst), 'moved %d of %d hair verts, max %.1f cm' % ((np.abs(Q - P).max(1) > 1e-5).sum(), n, np.abs(Q - P).max() * 100))
    h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    with open(dst, 'wb') as fo: fo.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
if __name__ == '__main__':
    os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True)
    for suf in ('_HD.glb', '.glb'): run(sys.argv[1] + suf, sys.argv[2] + suf)
