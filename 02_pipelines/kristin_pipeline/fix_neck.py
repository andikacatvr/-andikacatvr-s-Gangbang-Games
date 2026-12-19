"""Kristin V10 = V9 with a repaired neck base; face, hair shape, clothes untouched. usage: fix_neck.py V9.glb out.glb
1 the neck flares into the shoulders, 2 neck and chest share one welded ring, 3 skin colour runs through the seam, 4 a hole in the side hair that showed the neck is closed"""
import sys, json, struct, numpy as np, cv2
sys.path.insert(0, '../rig_pipeline'); sys.dont_write_bytecode = True; import glb
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
src, out = sys.argv[1:3]; J, B = glb.load(src); node = {x['name'][8:]: J['meshes'][x['mesh']]['primitives'][0] for x in J['nodes'] if 'mesh' in x}
def get(n): q = node[n]; a = q['attributes']; return [glb.acc(J, B, a[k]).astype(float).copy() for k in ('POSITION', 'NORMAL', 'TEXCOORD_0')] + [glb.acc(J, B, q['indices']).astype(int).reshape(-1, 3).copy()]
hP, hN, hU, hI = get('Head'); tP, tN, tU, tI = get('Torso'); C = np.array([0, 0, -.030]); ys = hP[:, 1].min()
lo = hP[:, 1] < 1.4325                                                                             # rows 1.43 / 1.409 / 1.403: flare
k = 1 + .03 * ss(1.432, 1.426, hP[:, 1]) + .07 * ss(1.4275, 1.409, hP[:, 1]) + .06 * ss(1.4095, 1.4035, hP[:, 1]); k = np.where(lo, k, 1)
front = ss(-.075, -.03, hP[:, 2]); hP[:, 0] *= 1 + (k - 1) * front; hP[:, 2] = np.where(hP[:, 2] > C[2], C[2] + (hP[:, 2] - C[2]) * k, hP[:, 2]); seam = np.abs(hP[:, 1] - ys) < 1e-3; hP[seam, 1] -= .003
# ---- chest: drop the two old rows, zip the first remaining row to the neck ring
old = tP[:, 1] > 1.394; r0 = tP[tP[:, 1] > 1.4015]; u0 = tU[tP[:, 1] > 1.4015]; o = np.argsort(r0[:, 0]); r0, u0 = r0[o], u0[o]; tI = tI[~old[tI].any(1)]
row = lambda y: np.where(np.abs(tP[:, 1] - y) < 2e-3)[0]
a = row(1.3880); a3 = row(1.3780); left, right = tP[a, 0].min(), tP[a, 0].max()
if abs(left + right) > .003:                                                                       # V9 lost the last point of this row on one shoulder
    s = -1 if right > -left else 1; m = a[np.argmax(-s * tP[a, 0])]; p = tP[m] * [-1, 1, 1]; w = tU[a3[np.argmax(s * tP[a3, 0])]]; tP = np.r_[tP, [p]]; tN = np.r_[tN, [tN[m] * [-1, 1, 1]]]; tU = np.r_[tU, [[w[0], tU[m, 1]]]]; n = len(tP) - 1
    b = a[np.argmax(s * tP[a, 0])]; d = a3[np.argsort(s * tP[a3, 0])[-2:]]; tI = np.r_[tI, [[b, n, d[1]], [b, d[1], d[0]]]]; a = np.r_[a, n]
uniq = lambda i, P: np.array(sorted({tuple(P[q].round(5)): q for q in i}.values(), key=lambda q: np.arctan2(P[q, 0] - C[0], P[q, 2] - C[2])))
a = uniq(a, tP); f = uniq(np.where(seam & (hP[:, 2] > -.045))[0], hP); n0 = len(tP); x = hP[f, 0]; u = np.interp(x, np.r_[-.056, r0[:, 0] * 1.16, .056], np.r_[833.07 / 1024, u0[:, 0], 958.93 / 1024])
tP = np.r_[tP, hP[f]]; tN = np.r_[tN, hN[f]]; tU = np.r_[tU, np.c_[u, np.full(len(f), 3 / 1024)]]; ring = np.arange(n0, n0 + len(f)); ang = lambda i: np.arctan2(tP[i, 0], tP[i, 2] - C[2]); i = j = 0; new = []
while i < len(a) - 1 or j < len(ring) - 1:
    if j == len(ring) - 1 or (i < len(a) - 1 and ang(a[i + 1]) < ang(ring[j + 1])): new.append([a[i], a[i + 1], ring[j]]); i += 1
    else: new.append([a[i], ring[j + 1], ring[j]]); j += 1
tI = np.r_[tI, new]
def face(P, I): return np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
for q in range(len(tI)):                                                                           # one winding: outwards
    nrm = face(tP, tI[q:q + 1])[0]
    if tI[q].max() >= len(tP) - len(f) - 1 and nrm @ (tP[tI[q]].mean(0) - [0, 1.36, -.03]) < 0: tI[q] = tI[q][::-1]
tot = {}
for P, I in ((hP, hI), (tP, tI)):
    for t, fn in zip(I, face(P, I)):
        for v in t: key = tuple(P[v].round(4)); tot[key] = tot.get(key, 0) + fn
for P, N, m in ((hP, hN, hP[:, 1] < 1.4325), (tP, tN, tP[:, 1] > 1.37)):
    for v in np.where(m)[0]:
        g = tot.get(tuple(P[v].round(4)))
        if g is not None and np.linalg.norm(g) > 0: N[v] = g / np.linalg.norm(g)
# ---- texture
iv = J['images'][0]['bufferView']; bv = J['bufferViews'][iv]; im = cv2.imdecode(np.frombuffer(B, np.uint8, bv['byteLength'], bv.get('byteOffset', 0)), -1); s = im.shape[0] / 1024; px = lambda v: int(round(v * s)); T = im[..., :3].astype(np.float32)
nk = T[:px(352), :px(384)]; bl = cv2.GaussianBlur(nk, (0, 0), sigmaX=9 * s, sigmaY=5 * s, borderType=cv2.BORDER_REPLICATE); yy, xx = np.mgrid[0:nk.shape[0], 0:nk.shape[1]] / s; w = (ss(288, 312, yy) * ss(70, 95, xx) * ss(312, 288, xx))[..., None]; nk[:] = nk * (1 - w) + bl * w
ch = T[:px(100), px(768):px(1024)]; cb = cv2.GaussianBlur(ch, (0, 0), 7 * s, borderType=cv2.BORDER_REPLICATE); X = np.arange(ch.shape[1]) / s + 768; order = np.argsort(u); hu = np.interp(X / 1024, u[order], hU[f][order, 0]) * 1024; want = np.stack([np.interp(hu, np.arange(nk.shape[1]) / s, nk[px(344):px(350)].mean(0)[:, c]) for c in range(3)], -1)
want = cv2.GaussianBlur(want[None], (0, 0), 4 * s, borderType=cv2.BORDER_REPLICATE)[0]; Y = (np.arange(ch.shape[0]) / s)[:, None, None]; fade = ss(62, 4, Y); soft = ch * (1 - .6 * ss(50, 8, Y)) + cb * .6 * ss(50, 8, Y); ch[:] = np.where(Y < 72, soft + (want - cb[px(4)])[None] * fade, ch)
al = im[px(208):px(352), px(384):px(768), 3]; n, lb, st, _ = cv2.connectedComponentsWithStats((al < 128).astype(np.uint8), connectivity=4); hh, ww = al.shape; fill = np.zeros(al.shape, bool)
for c in range(1, n):
    x0, y0, w0, h0, ar = st[c]
    if x0 > 0 and y0 > 0 and x0 + w0 < ww and y0 + h0 < hh: fill |= lb == c; print('hole', np.array([x0, y0, w0, h0, ar]) / s)
al[fill] = 255; hr = T[px(208):px(352), px(384):px(768)]
if fill.any(): hr[:] = cv2.inpaint(np.clip(hr, 0, 255).astype(np.uint8), cv2.dilate(fill.astype(np.uint8), np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)
print('weld pts', len(f), 'new tris', len(new))
im[..., :3] = np.clip(T, 0, 255); png = cv2.imencode('.png', im)[1].tobytes()
# ---- write
BV, AC, buf = [], [], bytearray()
def put(d):
    while len(buf) % 4: buf.append(0)
    BV.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(d))); buf.extend(d); return len(BV) - 1
def ac(x, typ, ct):
    x = np.ascontiguousarray(x); d = dict(bufferView=put(x.tobytes()), componentType=ct, count=len(x), type=typ); d['min'], d['max'] = np.atleast_1d(x.min(0)).tolist(), np.atleast_1d(x.max(0)).tolist(); AC.append(d); return len(AC) - 1
edit = dict(Head=(hP, hN, hU, hI), Torso=(tP, tN, tU, tI)); data = {n: edit.get(n) or get(n) for n in node}
for n, (P, N, U, I) in data.items(): q = node[n]; I = I[(I[:, 0] != I[:, 1])]; q['attributes'] = dict(POSITION=ac(P.astype('<f4'), 'VEC3', 5126), NORMAL=ac(N.astype('<f4'), 'VEC3', 5126), TEXCOORD_0=ac(U.astype('<f4'), 'VEC2', 5126)); q['indices'] = ac(I.reshape(-1).astype('<u2'), 'SCALAR', 5123)
J['images'][0]['bufferView'] = put(png)
while len(buf) % 4: buf.append(0)
J['bufferViews'], J['accessors'], J['buffers'] = BV, AC, [dict(byteLength=len(buf))]; h = json.dumps(J, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
open(out, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf)); cv2.imwrite(out[:-4] + '_texture.png', im)
