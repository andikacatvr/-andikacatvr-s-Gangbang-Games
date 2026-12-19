"""Clean-up pass for the rigged characters, edits a GLB in place (sizes do not change, so the buffer layout stays).
usage: fix_shading.py a.glb [b.glb ...]      (build.py also runs it on every file it writes)
1. Triangles whose winding disagrees with their vertex normals get their winding flipped. The materials are double-sided, so three.js
   decides front/back from the winding and flips the normal on the back side: a mismatch there renders a strand pitch black.
2. Hair triangles whose UVs land on a bright, colourless patch of the atlas (a shell textured from the shirt/skin area, seen as a white rim
   round the head) are re-mapped onto the middle of the hair's own strand texture."""
import sys, io, json, struct, numpy as np
from PIL import Image
import glb

def fix(path, log=print):
    j, B = glb.load(path); buf = bytearray(B[:j['buffers'][0]['byteLength']])
    def raw(i):                                                                        # (array, byte offset) of a tightly packed accessor
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; assert not v.get('byteStride') or v['byteStride'] == np.dtype(glb.CT[a['componentType']]).itemsize * glb.NC[a['type']]
        return glb.acc(j, buf, i).copy(), v.get('byteOffset', 0) + a.get('byteOffset', 0)
    def put(arr, off): b = arr.tobytes(); buf[off:off + len(b)] = b
    tex = None
    if j.get('images'):
        v = j['bufferViews'][j['images'][0]['bufferView']]; o = v.get('byteOffset', 0); tex = np.asarray(Image.open(io.BytesIO(bytes(buf[o:o + v['byteLength']]))).convert('RGBA')).astype(np.float32)
    flipped = remapped = 0
    for m in j['meshes']:
        for p in m['primitives']:
            at = p['attributes']; P = glb.acc(j, buf, at['POSITION']).astype(float); N = glb.acc(j, buf, at['NORMAL']).astype(float)
            I, io_ = raw(p['indices']); T = I.reshape(-1, 3).copy()
            F = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-12
            bad = (N[T].mean(1) * F).sum(1) < -.2
            if bad.any(): T[bad] = T[bad][:, [0, 2, 1]]; put(T.reshape(I.shape).astype(I.dtype), io_); flipped += int(bad.sum())
            if tex is None or 'Hair' not in m['name'] or 'TEXCOORD_0' not in at: continue
            UV, uo = raw(at['TEXCOORD_0']); H, W = tex.shape[:2]
            c = UV[T].mean(1); px = np.clip((c * (W, H)).astype(int), 0, (W - 1, H - 1)); s = tex[px[:, 1], px[:, 0]]; lum = s[:, :3].mean(1); solid = s[:, 3] > 128
            ref = np.median(lum[solid]) if solid.any() else 0
            hot = solid & (lum > max(2.6 * ref, ref + 70))
            sat = (s[:, :3].max(1) - s[:, :3].min(1)) / np.maximum(s[:, :3].max(1), 1); hot &= sat < .45     # a coloured patch is an accessory (Louisa's hibiscus), keep it
            if not hot.any() or hot.mean() > .45: continue
            good = np.unique(T[~hot]); vh = np.setdiff1d(np.unique(T[hot]), good)    # vertices used only by the bright shell
            if not len(vh): continue
            g = UV[good]; lo, hi = np.percentile(g, 30, 0), np.percentile(g, 70, 0)   # the body of the strand texture, away from the cut-out tips
            a0, a1 = UV[vh].min(0), UV[vh].max(0)
            UV[vh] = lo + (UV[vh] - a0) / np.maximum(a1 - a0, 1e-6) * (hi - lo); put(UV.astype('<f4'), uo); remapped += len(vh)
    h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    while len(buf) % 4: buf.append(0)
    with open(path, 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
    log('%s: %d triangles re-wound, %d hair vertices re-mapped' % (path.replace('\\', '/').split('/')[-1], flipped, remapped))

if __name__ == '__main__':
    for p in sys.argv[1:]: fix(p)
