"""Kristin V16: the loose lock down the right side of her face (add_lock.py, V13/V14) rebuilt as four thin tapered wisps.
usage (from this folder): python relock.py ../../Characters_Female/03_Version_Kristin/v15/KRISTIN_PS2_V15 ../../Characters_Female/03_Version_Kristin/v16/KRISTIN_PS2_V16
The V14 lock was two flat 2.6-3 cm ribbons on a 2 % slice of the atlas: in 3/4 view they read as stiff dark bands with hard straight edges.
Here the last 72 verts / 96 tris of the Hair primitive (the old lock) are dropped and replaced by four wisps: ~1 cm wide at the root,
tapering to a few mm, staggered lengths, each on a wide slice of the strand texture (fine strands, pointed alpha tips at the end),
roots tucked between the hair cap and the scalp, normals bent towards the nearby hair shell so they shade like the rest of the hair."""
import sys, os, json, struct, numpy as np
sys.path.insert(0, '../rig_pipeline'); import glb
from add_lock import surf
DX = .014                                                                    # V14 head re-centre (add_lock.py LOCK_DX)
OLD_V, OLD_T = 72, 96                                                        # add_lock.py: 2 strands x 9 rows x 4 cols / 2 x 8 x 3 x 2
IN = np.array([(-.004, 1.688), (-.016, 1.660), (-.032, 1.628), (-.043, 1.596), (-.049, 1.562), (-.052, 1.528), (-.056, 1.494), (-.061, 1.460), (-.065, 1.430)])
OU = np.array([(-.020, 1.684), (-.034, 1.652), (-.050, 1.622), (-.061, 1.588), (-.067, 1.552), (-.070, 1.516), (-.073, 1.480), (-.075, 1.446), (-.076, 1.416)])
# wisp: base path, sideways shift at the root -> at the tip (m, + = toward the face centre), length share, root width, tip width, u slice
WISPS = [(IN, (.000, .002), 1.00, .011, .0025, (.400, .470)),
         (IN, (-.006, -.011), .80, .009, .0020, (.520, .580)),
         (OU, (.000, -.002), 1.00, .012, .0025, (.600, .680)),
         (OU, (.007, .010), .86, .008, .0020, (.690, .740))]
OUT, V0, V1, ROWS = .006, .020, .195, 13
cols = (-.5, -.17, .17, .5); nc = len(cols)

def resample(path, share, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; s = np.linspace(0, d[-1] * share, n)
    return np.c_[np.interp(s, d, path[:, 0]), np.interp(s, d, path[:, 1])]

def run(src, dst):
    j, B = glb.load(src); buf = bytearray(B[:j['buffers'][0]['byteLength']])
    nd = {n['name'].split('_')[1]: n for n in j['nodes'] if 'mesh' in n}
    hp = j['meshes'][nd['Head']['mesh']]['primitives'][0]; HP = glb.acc(j, B, hp['attributes']['POSITION']).astype(float); T = HP[glb.acc(j, B, hp['indices']).reshape(-1, 3).astype(int)]
    pr = j['meshes'][nd['Hair']['mesh']]['primitives'][0]; at = pr['attributes']
    P0, N0, UV0 = (glb.acc(j, B, at[k]).astype(float) for k in ('POSITION', 'NORMAL', 'TEXCOORD_0')); I0 = glb.acc(j, B, pr['indices']).reshape(-1, 3).astype(int)
    keep = len(P0) - OLD_V                                                   # drop the V14 lock (it was appended last)
    assert np.allclose(UV0[keep, 1], V0) and I0[-OLD_T:].min() == keep and I0[:-OLD_T].max() < keep, 'old lock not where add_lock.py put it'
    P0, N0, UV0, I0 = P0[:keep], N0[:keep], UV0[:keep], I0[:-OLD_T]
    TH = P0[I0]                                                              # hair shell
    V, UV, F = [], [], []
    for wi, (PATH, (s0, s1), share, w0, w1, (U0, U1)) in enumerate(WISPS):
        C = resample(PATH + [DX, 0], share, ROWS); base = len(V); rows = []
        for i in range(ROWS):
            t = C[min(i + 1, ROWS - 1)] - C[max(i - 1, 0)]; t /= np.linalg.norm(t); side = np.array([t[1], -t[0]])   # side points toward -x (outward)
            q = i / (ROWS - 1); c = C[i] - side * (s0 + (s1 - s0) * q * q); wid = w1 + (w0 - w1) * (1 - q) ** .8
            xy = [c + side * f * wid for f in cols]; zf_ = [surf(T, *p) for p in xy]; zh_ = [surf(TH, *p) for p in xy]
            zf_ = max([z for z in zf_ if z is not None] or [-1]); zh_ = max([z for z in zh_ if z is not None] or [-1])
            under = zh_ > zf_ + .008                                         # still under the hair cap: root tucked between cap and scalp
            rows.append((xy, (zh_ + max(zf_, zh_ - .02)) / 2 - OUT if under else zf_))
        zr = np.array([r[1] for r in rows]); zs = zr.copy()
        for _ in range(4): zs[1:-1] = np.maximum(zr[1:-1] - .002, .25 * zs[:-2] + .5 * zs[1:-1] + .25 * zs[2:])   # no kinks, never inside the face
        for i, (xy, _) in enumerate(rows):
            q = i / (ROWS - 1)
            for k, f in enumerate(cols):
                lift = .0015 * wi * (i > 0) + .0015 * (1 - abs(f) * 2) ** 2 + .003 * q * q   # wisps layered, rounded across, tips lift off the cheek a little
                V.append((xy[k][0], xy[k][1], zs[i] + OUT + lift)); UV.append((U0 + (U1 - U0) * (f + .5), V0 + (V1 - V0) * q))
        for i in range(ROWS - 1):
            for k in range(nc - 1):
                a = base + i * nc + k; F += [(a, a + nc, a + 1), (a + 1, a + nc, a + nc + 1)]
    V, UV, F = np.array(V), np.array(UV), np.array(F)
    N = np.zeros_like(V)
    for a, b, c in F: N[[a, b, c]] += np.cross(V[b] - V[a], V[c] - V[a])
    N /= np.linalg.norm(N, axis=1, keepdims=True); N *= np.sign(N[:, 2:3] + 1e-9)               # card faces out of the face
    near = np.argmin(((V[:, None] - P0[None]) ** 2).sum(2), 1); N = N + .8 * N0[near]             # bend toward the hair shell's shading
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    tn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); bad = (tn * N[F].mean(1)).sum(1) < 0; F[bad] = F[bad][:, [0, 2, 1]]   # winding agrees with normals
    P = np.r_[P0, V]; NN = np.r_[N0, N]; U = np.r_[UV0, UV]; I = np.r_[I0.reshape(-1), F.reshape(-1) + len(P0)]
    def add(arr, ctype, typ, target):
        while len(buf) % 4: buf.append(0)
        o = len(buf); dt = '<u4' if ctype == 5125 else '<f4'; by = np.ascontiguousarray(arr).astype(dt).tobytes(); buf.extend(by)
        j['bufferViews'].append(dict(buffer=0, byteOffset=o, byteLength=len(by), target=target)); acc = dict(bufferView=len(j['bufferViews']) - 1, componentType=ctype, count=len(arr), type=typ)
        if typ == 'VEC3': acc['min'], acc['max'] = arr.min(0).tolist(), arr.max(0).tolist()
        j['accessors'].append(acc); return len(j['accessors']) - 1
    at['POSITION'] = add(P, 5126, 'VEC3', 34962); at['NORMAL'] = add(NN, 5126, 'VEC3', 34962); at['TEXCOORD_0'] = add(U, 5126, 'VEC2', 34962); pr['indices'] = add(I, 5125, 'SCALAR', 34963)
    while len(buf) % 4: buf.append(0)
    j['buffers'][0]['byteLength'] = len(buf); h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    with open(dst, 'wb') as fo: fo.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
    print(dst, '-%d/+%d verts, -%d/+%d tris' % (OLD_V, len(V), OLD_T, len(F)))

if __name__ == '__main__':
    os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True)
    for suf in ('_HD.glb', '.glb'): run(sys.argv[1] + suf, sys.argv[2] + suf)
