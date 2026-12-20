"""Kristin V13: a loose lock of hair down the right side of her face (viewer's left), to balance the bang over her left eye.
usage (from this folder): python add_lock.py src_stem out_stem      e.g. (V14) LOCK_DX=.014 python add_lock.py <fix_head.py output stem> ../../Characters_Female/03_Version_Kristin/v14/KRISTIN_PS2_V14
A ribbon of hair-card quads that follows the face surface ~7 mm out, appended to the Hair primitive (so the rig weights it like hair);
UVs reuse a strand column of the hair atlas whose alpha ends in pointed tips."""
import sys, json, struct, numpy as np
sys.path.insert(0, '../rig_pipeline'); import glb
# two thin strands (inner one crosses the outer eye corner, outer one hides the cheek edge): path (x, y), width, u column
STRANDS = [
    (np.array([(-.004, 1.688), (-.016, 1.660), (-.032, 1.628), (-.043, 1.596), (-.049, 1.562), (-.052, 1.528), (-.056, 1.494), (-.061, 1.460), (-.065, 1.430)]), np.linspace(.026, .012, 9), (.450, .470)),
    (np.array([(-.020, 1.684), (-.034, 1.652), (-.050, 1.622), (-.061, 1.588), (-.067, 1.552), (-.070, 1.516), (-.073, 1.480), (-.075, 1.446), (-.076, 1.416)]), np.linspace(.030, .014, 9), (.600, .624))]
OUT, V0, V1 = .006, .020, .190
import os; DX = float(os.environ.get('LOCK_DX', '0'))                  # V14: the head was re-centred (fix_head.py), so the strands follow it
STRANDS = [(p + [DX, 0], w, u) for p, w, u in STRANDS]

def surf(T, x, y):
    """front-most z of the head triangles T (n,3,3) at (x, y)"""
    a, b, c = T[:, 0, :2], T[:, 1, :2], T[:, 2, :2]; p = np.array([x, y])
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1]); ok = np.abs(d) > 1e-12
    l1 = ((b[:, 1] - c[:, 1]) * (p[0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[1] - c[:, 1])) / np.where(ok, d, 1)
    l2 = ((c[:, 1] - a[:, 1]) * (p[0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[1] - c[:, 1])) / np.where(ok, d, 1); l3 = 1 - l1 - l2
    m = ok & (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
    return (l1 * T[:, 0, 2] + l2 * T[:, 1, 2] + l3 * T[:, 2, 2])[m].max() if m.any() else None

def run(src, dst):
    j, B = glb.load(src); buf = bytearray(B[:j['buffers'][0]['byteLength']])
    nd = {n['name'].split('_')[1]: n for n in j['nodes'] if 'mesh' in n}
    hp = j['meshes'][nd['Head']['mesh']]['primitives'][0]; HP = glb.acc(j, B, hp['attributes']['POSITION']).astype(float); HI = glb.acc(j, B, hp['indices']).reshape(-1, 3).astype(int); T = HP[HI]
    pr = j['meshes'][nd['Hair']['mesh']]['primitives'][0]; at = pr['attributes']
    P0, N0, UV0 = (glb.acc(j, B, at[k]).astype(float) for k in ('POSITION', 'NORMAL', 'TEXCOORD_0')); I0 = glb.acc(j, B, pr['indices']).reshape(-1).astype(int)
    TH = P0[I0.reshape(-1, 3)]                                                             # hair shell
    cols = (-.5, -.17, .17, .5); nc = len(cols); V, UV, F = [], [], []
    for si, (PATH, WID, (U0, U1)) in enumerate(STRANDS):
        n = len(PATH); base = len(V); rows = []
        for i in range(n):
            t = PATH[min(i + 1, n - 1)] - PATH[max(i - 1, 0)]; t /= np.linalg.norm(t); s_ = np.array([t[1], -t[0]])
            xy = [PATH[i] + s_ * f * WID[i] for f in cols]; zf_ = [surf(T, *p) for p in xy]; zh_ = [surf(TH, *p) for p in xy]
            zf_ = max(z for z in zf_ if z is not None) if any(z is not None for z in zf_) else -1; zh_ = max([z for z in zh_ if z is not None] or [-1])
            under = zh_ > zf_ + .008                                                    # still under the hair cap: root tucked between cap and scalp
            rows.append((xy, (zh_ + max(zf_, zh_ - .02)) / 2 - OUT if under else zf_))
        zr = np.array([r[1] for r in rows]); zf = zr.copy()
        for _ in range(3): zf[1:-1] = np.maximum(zr[1:-1] - .002, .25 * zf[:-2] + .5 * zf[1:-1] + .25 * zf[2:])   # no kinks, never inside the face
        for i, (xy, _) in enumerate(rows):
            for k, f in enumerate(cols):
                V.append((xy[k][0], xy[k][1], zf[i] + OUT + .002 * si * (i > 0) + .002 * (1 - abs(f) * 2) ** 2)); UV.append((U0 + (U1 - U0) * (f + .5), V0 + (V1 - V0) * i / (n - 1)))
        for i in range(n - 1):
            for k in range(nc - 1):
                a = base + i * nc + k; F += [(a, a + nc, a + 1), (a + 1, a + nc, a + nc + 1)]
    V, UV = np.array(V), np.array(UV)
    F = np.array(F); N = np.zeros_like(V)
    for a, b, c in F: nn = np.cross(V[b] - V[a], V[c] - V[a]); N[[a, b, c]] += nn
    N /= np.linalg.norm(N, axis=1, keepdims=True); N *= np.sign(N[:, 2:3] + 1e-9)               # face out of the face
    P = np.r_[P0, V]; NN = np.r_[N0, N]; U = np.r_[UV0, UV]; I = np.r_[I0, F.reshape(-1) + len(P0)]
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
    print(dst, '+%d verts %d tris' % (len(V), len(F)))

if __name__ == '__main__':
    import os; os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True)
    for suf in ('_HD.glb', '.glb'): run(sys.argv[1] + suf, sys.argv[2] + suf)
