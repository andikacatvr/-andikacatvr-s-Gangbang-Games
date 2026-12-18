"""Centre and level a face that was modelled turned / tilted.
usage: fix_face.py src.glb out.glb eLx,eLy eRx,eRy noseX,noseY mouthX,mouthY [k]
Landmarks are pixels of a 600x680 front render (ortho .26 m wide, centred on the Head mesh bounding box, 0.02 m above its middle).
The front of the head mesh is warped (thin-plate spline) so the nose and mouth sit on x = 0 and the eyes are level and symmetric;
the texture moves with the vertices, the neck ring, the back of the head and the hair do not move."""
import sys, json, struct, numpy as np, glb
src, out = sys.argv[1:3]; L = np.array([[float(v) for v in a.split(',')] for a in sys.argv[3:7]]); K = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
j, B = glb.load(src); B = bytearray(B[:j['buffers'][0]['byteLength']])
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
node = next(x for x in j['nodes'] if 'mesh' in x and x['name'].split('_')[1] == 'Head'); prim = j['meshes'][node['mesh']]['primitives'][0]; ai = prim['attributes']['POSITION']; P = glb.acc(j, B, ai).astype(float).copy()
lo, hi = P.min(0), P.max(0); cx, cz = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2 + .02; px = .26 / 600
W = np.c_[cx + (L[:, 0] - 300) * px, cz - (L[:, 1] - 340) * px]                 # eye L, eye R, nose, mouth in (x, y) metres
half = abs(W[1, 0] - W[0, 0]) / 2; ye = W[:2, 1].mean()
T = np.array([[-half if W[0, 0] < W[1, 0] else half, ye], [half if W[0, 0] < W[1, 0] else -half, ye], [0, W[2, 1]], [0, W[3, 1]]])
D = (T - W) * K
# anchors that must not move: above the head and below the neck
ny = lo[1]; A_ = np.array([[x, hi[1] + .03] for x in (-.08, 0, .08)] + [[x, ny - .01] for x in (-.06, 0, .06)])     # no side anchors: the whole front shifts, nothing gets stretched across the cheek
C = np.r_[W, A_]; V = np.r_[D, np.zeros_like(A_)]
def U(r): return np.where(r > 0, r * r * np.log(r + 1e-12), 0)
n = len(C); Kmat = U(np.linalg.norm(C[:, None] - C[None], axis=-1)); Pm = np.c_[np.ones(n), C]; M = np.zeros((n + 3, n + 3)); M[:n, :n] = Kmat; M[:n, n:] = Pm; M[n:, :n] = Pm.T
coef = np.linalg.solve(M, np.r_[V, np.zeros((3, 2))])
zc = (lo[2] + hi[2]) / 2; mx = 0
# the same field moves the front of the hair, hood and earrings, so bangs stay where they were painted relative to the eyes
for x in j['nodes']:
    if 'mesh' not in x or x['name'].split('_')[1] not in ('Head', 'Hair', 'Earrings', 'Hood'): continue
    for pr in j['meshes'][x['mesh']]['primitives']:
        ai = pr['attributes']['POSITION']; Q = glb.acc(j, B, ai).astype(float).copy(); q = Q[:, :2]
        disp = U(np.linalg.norm(q[:, None] - C[None], axis=-1)) @ coef[:n] + np.c_[np.ones(len(q)), q] @ coef[n:]
        w = ss(zc - .035, zc + .03, Q[:, 2]) * ss(ny + .012, ny + .05, Q[:, 1])          # front only; the neck seam stays put
        Q[:, :2] += disp * w[:, None]; mx = max(mx, np.abs(disp * w[:, None]).max())
        a = j['accessors'][ai]; v = j['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); B[o:o + Q.size * 4] = Q.astype('<f4').tobytes(); a['min'], a['max'] = Q.min(0).tolist(), Q.max(0).tolist()
print('moved: nose %.1f cm  eyes level by %.1f cm  max %.1f cm' % (D[2, 0] * 100, (W[1, 1] - W[0, 1]) * 100, mx * 100))
h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
while len(B) % 4: B.append(0)
with open(out, 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(B)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(B), 0x004E4942) + bytes(B))
