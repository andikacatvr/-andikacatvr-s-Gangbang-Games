"""Ruth V8 = V7 with a tidier hoodie and long black track pants instead of the red shorts.
usage (from this folder): python ruth_v8.py ../../Characters_Female/06_Version_Ruth/v7/RUTH_PS2_V7 ../../Characters_Female/06_Version_Ruth/v8/RUTH_PS2_V8
  * hood: pulled in towards the head (it stood ~4 cm above the crown and far out behind), never closer than GAP to the head / hair
  * hoodie fabric: the blotchy mid-scale mottling is filtered out; fine knit, seams, ribbing and the big shading stay
  * Shorts, Legs, Socks removed; new 'Pants' = one loose tube per leg, waist (under the hoodie) to the shoe top, the two tubes meet flat
    at the centre above the crotch. rig.py weights every one-sided Pants component like a leg, so the knees bend.
    Painted into the atlas space the shorts and bare legs used.
glTF space: +Y up, character looks at +Z, character's left = +X."""
import sys, os, json, struct, numpy as np, cv2
sys.path.insert(0, '../rig_pipeline'); import glb
def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
GAP, HK = .014, .45                      # hood: min distance outside head/hair, share of the extra room kept
PR = (450, 674, 1022, 1022)              # pants atlas rect (px in the 1024 atlas): old shorts + bare legs

def parts(j, B):
    out = []
    for n in j['nodes']:
        if 'mesh' not in n: continue
        for q in j['meshes'][n['mesh']]['primitives']:
            a = q['attributes']; out.append(dict(name=n['name'], mat=q.get('material', 0), P=glb.acc(j, B, a['POSITION']).astype(float), N=glb.acc(j, B, a['NORMAL']).astype(float),
                                                 U=glb.acc(j, B, a['TEXCOORD_0']).astype(float), I=glb.acc(j, B, q['indices']).astype(np.int64).reshape(-1)))
    return out

def tame_hood(pt, skull):
    """radial shrink about the head centre, measured against the head+hair surface in the same direction"""
    C = np.array([.008, 1.565, -.008]); S = skull - C; rs = np.linalg.norm(S, axis=1); ds = S / rs[:, None]
    P = pt['P']; D = P - C; r = np.linalg.norm(D, axis=1); d = D / r[:, None]
    near = d @ ds.T > np.cos(np.radians(16))                                   # skull points within 9 degrees of each hood vertex
    r0 = np.where(near.any(1), np.where(near, rs[None], 0).max(1), np.nan)
    w = ss(1.47, 1.55, P[:, 1]) * (~np.isnan(r0))
    t = r - np.nan_to_num(r0); g = np.where(t > GAP, GAP + HK * (t - GAP), t)       # monotone: shell layers keep their order
    Q = P.copy(); m = w > 0; Q[m] = C + d[m] * (np.nan_to_num(r0) + g)[m, None]
    D_ = (Q - P) * w[:, None]; F = pt['I'].reshape(-1, 3); E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; E = np.r_[E, E[:, ::-1]]
    for _ in range(12):                                                         # no single vertex left behind: smooth the move over the shell
        acc = np.zeros_like(D_); cnt = np.zeros(len(P)); np.add.at(acc, E[:, 0], D_[E[:, 1]]); np.add.at(cnt, E[:, 0], 1)
        D_ = np.where((w > 0)[:, None], .4 * D_ + .6 * acc / np.maximum(cnt, 1)[:, None], 0)
    pt['P'] = P + D_
    return np.abs(pt['P'] - P).max()

def clean_fabric(img, rects):
    """remove the blotchy 6-30 px mottling from dark fabric, keep fine detail and big shading"""
    f = img[..., :3].astype(np.float32); lum = f.mean(2); sat = f.max(2) - f.min(2)
    m = np.zeros(lum.shape, np.float32)
    for x0, y0, x1, y1 in rects: m[y0:y1, x0:x1] = 1
    m *= ((lum < 85) & (sat < 22)).astype(np.float32); m = cv2.erode(m, np.ones((3, 3), np.uint8))
    nb = lambda sg: cv2.GaussianBlur(f * m[..., None], (0, 0), sg) / np.maximum(cv2.GaussianBlur(m, (0, 0), sg), 1e-3)[..., None]   # fabric-only blur: skin / red never leak in
    band = nb(5) - nb(28); band -= band.mean(2, keepdims=True) * 0 ; band = band.mean(2, keepdims=True)            # luminance only, no colour shift
    img[..., :3] = np.clip(f - band * .9 * m[..., None], 0, 255).astype(np.uint8)

def leg_profile(G, sg):
    """per height: x_in, x_out, z_back, z_front of one leg, eased out for loose track pants"""
    L = np.concatenate([G['Legs'], G['Socks']]); L = L[L[:, 0] * sg > 0]; Sh = G['Shorts']; Sh = Sh[Sh[:, 0] * sg > 0]
    def rings(P):                                                                # the source meshes are ring lofts: extents per ring, interpolated in y
        ys = np.unique(np.round(P[:, 1], 3)); R = []
        for y in ys:
            s = P[np.abs(P[:, 1] - y) < .002]
            if len(s) >= 8: R.append((y, np.abs(s[:, 0]).min(), np.abs(s[:, 0]).max(), s[:, 2].min(), s[:, 2].max()))
        return np.array(R)
    RL, RS = rings(L), rings(Sh)
    def ext(P, y, h=None):
        R = RL if P is L else RS; return np.array([np.interp(y, R[:, 0], R[:, k]) for k in range(1, 5)])
    Y = np.round(np.arange(.12, .965, .01), 3); T = []
    for y in Y:
        if y <= .74: e = ext(L, min(max(y, .20), .74)); e = e + np.array([-.014, .014, -.014, .013]) * (1 + .25 * (y < .3))   # calf a bit looser
        else: e = None
        h = ext(Sh, max(min(y, .93), .80), .035)
        if h is not None: h = h + np.array([0, -.004, .004, -.004])                # the shorts were a bit loose over the hips
        if e is None: e = h
        elif y > .74: pass
        T.append(e if y <= .74 else h)
    T = np.array(T, float)
    lo = T[Y <= .74][-1]
    for i, y in enumerate(Y):                                                    # crotch: blend legs -> hips, inner side reaches the centre
        if .74 < y < .84: k = ss(.74, .84, y); T[i] = lo * (1 - k) + T[i] * k
    T[:, 0] *= 1 - ss(.745, .785, Y)
    lo_ = np.array([.112, .212, -.066, .060]); k = ss(.24, .14, Y)[:, None]     # hem rests round the shoe collar
    T = T * (1 - k) + lo_ * k
    for _ in range(4): T[1:-1] = .25 * T[:-2] + .5 * T[1:-1] + .25 * T[2:]
    return Y, T

def make_pants(G, sg, u0, u1):
    Y, T = leg_profile(G, sg); NA = 20
    Y = np.r_[Y[:1] + .012, Y]; T = np.r_[T[:1] * np.array([1.06, .97, .97, .97]) if sg > 0 else T[:1] * np.array([1.06, .97, .97, .97]), T]   # hem turned in: inner ring
    T[0, 0] = T[1, 0] + .006; T[0, 1] = T[1, 1] - .006; T[0, 2] = T[1, 2] + .006; T[0, 3] = T[1, 3] - .006
    V, UV = [], []
    for i, (y, (xi, xo, zb, zf)) in enumerate(zip(Y, T)):
        cx, rx, cz, rz = (xi + xo) / 2, (xo - xi) / 2, (zb + zf) / 2, (zf - zb) / 2; flat = ss(.745, .80, y)
        for a in range(NA + 1):
            t = a / NA; th = np.pi + 2 * np.pi * t; c, s = np.cos(th), np.sin(th)
            e = 2.3 + 4 * flat * (c < 0) * min(1, -c * 3)                         # inner half goes flat where the legs meet
            x = cx + rx * np.sign(c) * abs(c) ** (2 / e); z = cz + rz * np.sign(s) * abs(s) ** (2 / e)
            V.append((sg * x, y, z)); v = 0 if i == 0 else (i - 1) / (len(Y) - 2)
            UV.append((u0 + (u1 - u0) * (t if sg > 0 else 1 - t), PR[3] - 3 - (PR[3] - PR[1] - 6) * v if i else PR[3] - 3))
    V = np.array(V); UV = np.array(UV) / 1024.; F = []
    for i in range(len(Y) - 1):
        for a in range(NA):
            p = i * (NA + 1) + a; q = p + NA + 1
            F += [(p, p + 1, q), (p + 1, q + 1, q)] if sg > 0 else [(p, q, p + 1), (p + 1, q, q + 1)]
    F = np.array(F)
    return V, UV, F, Y

def normals(V, F):
    N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)

def paint_pants(img, Y, s):
    """black track pants: soft vertical folds, knee / hip creases, ribbed cuff, a thin grey piping down the outer seam"""
    x0, y0, x1, y1 = [int(round(v * s)) for v in PR]; h, w = y1 - y0, x1 - x0
    rng = np.random.default_rng(8); yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n1 = cv2.resize(rng.normal(0, 1, (h // 45 + 2, w // 7 + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)       # long vertical folds
    n2 = cv2.resize(rng.normal(0, 1, (h // 2 + 1, w // 2 + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)       # knit
    v = 1 - yy / h; yv = Y[1] + (Y[-1] - Y[1]) * v                                   # height on the body for each texel row
    crease = np.exp(-((yv - .49) / .03) ** 2) * (.6 + .4 * np.sin(xx / w * 2 * np.pi * 7 + 1.3)) + .7 * np.exp(-((yv - .80) / .03) ** 2) * (.5 + .5 * np.sin(xx / w * 2 * np.pi * 5))
    lum = 30 + 3.5 * n1 + 1.6 * n2 - 6 * crease
    hw = w // 2; uo = (xx % hw) / hw                                                 # each leg: u .5 = outer side
    pip = np.exp(-((uo - .5) * hw / max(1.2, 1.6 * s)) ** 2)
    lum = lum * (1 - .85 * pip) + 92 * .85 * pip
    cuff = ss(.17, .16, yv); rib = .5 + .5 * np.sin(xx * 2 * np.pi / max(2.2, 3.2 * s))
    lum = lum * (1 - cuff) + (24 + 9 * rib) * cuff
    lum = lum - 5 * ss(.93, .965, yv)                                                # waist (under the hoodie anyway)
    col = np.stack([lum * 1.04, lum * 1.0, lum * .97], -1)                           # BGR, a hint of cool black
    img[y0:y1, x0:x1, :3] = np.clip(col, 0, 255).astype(np.uint8); img[y0:y1, x0:x1, 3] = 255

def write(dst, j0, P, png):
    """fresh GLB: same materials / samplers, one node per part under the root"""
    buf = bytearray(); views, accs, meshes, nodes = [], [], [], []
    def add(arr, ctype, typ, target=None):
        while len(buf) % 4: buf.append(0)
        by = np.ascontiguousarray(arr).astype('<u4' if ctype == 5125 else '<f4').tobytes(); v = dict(buffer=0, byteOffset=len(buf), byteLength=len(by))
        if target: v['target'] = target
        buf.extend(by); views.append(v); a = dict(bufferView=len(views) - 1, componentType=ctype, count=len(arr), type=typ)
        if typ == 'VEC3': a['min'], a['max'] = arr.min(0).tolist(), arr.max(0).tolist()
        accs.append(a); return len(accs) - 1
    for p in P:
        meshes.append(dict(name=p['name'], primitives=[dict(attributes=dict(POSITION=add(p['P'], 5126, 'VEC3', 34962), NORMAL=add(p['N'], 5126, 'VEC3', 34962), TEXCOORD_0=add(p['U'], 5126, 'VEC2', 34962)), indices=add(p['I'], 5125, 'SCALAR', 34963), material=p['mat'])]))
        nodes.append(dict(name=p['name'], mesh=len(meshes) - 1))
    while len(buf) % 4: buf.append(0)
    views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(png))); buf.extend(png)
    while len(buf) % 4: buf.append(0)
    root = [n for n in j0['nodes'] if 'children' in n][0]; nodes.append(dict({k: v for k, v in root.items() if k != 'children'}, children=list(range(len(nodes)))))
    j = dict(asset=dict(j0['asset'], generator='ruth_v8'), extensionsUsed=j0.get('extensionsUsed', []), scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=meshes,
             accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))], materials=j0['materials'], textures=j0['textures'], images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=j0['samplers'])
    h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    with open(dst, 'wb') as fo: fo.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))

def run(src, dst):
    j, B = glb.load(src); P = parts(j, B); G = {p['name'][5:]: p['P'] for p in P}
    bv = j['bufferViews'][j['images'][0]['bufferView']]; o = bv.get('byteOffset', 0)
    img = cv2.imdecode(np.frombuffer(B[o:o + bv['byteLength']], np.uint8), -1); s = img.shape[0] / 1024.
    skull = np.concatenate([G['Head'], G['Hair']])
    for p in P:
        if p['name'].endswith('_Hoodie'): mv = tame_hood(p, skull); p['N'] = normals(p['P'], p['I'].reshape(-1, 3)) * np.sign((normals(p['P'], p['I'].reshape(-1, 3)) * p['N']).sum(1, keepdims=True) + 1e-9)
    hood = [(0, 146, 1024, 672)]                                                       # hoodie atlas rect (hood, body, sleeves)
    clean_fabric(img, [tuple(int(round(v * s)) for v in r) for r in hood])
    keep = [p for p in P if p['name'][5:] not in ('Shorts', 'Legs', 'Socks')]; mat = [p for p in P if p['name'].endswith('_Shorts')][0]['mat']
    mid = (PR[0] + PR[2]) / 2
    for sg, (u0, u1) in ((1, (PR[0] + 3, mid - 3)), (-1, (mid + 3, PR[2] - 3))):
        V, UV, F, Y = make_pants(G, sg, u0, u1); keep.append(dict(name=P[0]['name'][:5] + 'Pants', mat=mat, P=V, N=normals(V, F), U=UV, I=F.reshape(-1)))
    # both legs as one Pants mesh (two components): rig.py weights each one-sided component as a leg
    pl = [p for p in keep if p['name'].endswith('_Pants')]; a, b = pl
    merged = dict(name=a['name'], mat=a['mat'], P=np.r_[a['P'], b['P']], N=np.r_[a['N'], b['N']], U=np.r_[a['U'], b['U']], I=np.r_[a['I'], b['I'] + len(a['P'])])
    keep = [p for p in keep if not p['name'].endswith('_Pants')]; sh = [i for i, p in enumerate(keep) if p['name'].endswith('_Shoes')][0]; keep.insert(sh, merged)
    paint_pants(img, Y, s)
    ok, png = cv2.imencode('.png', img); write(dst, j, keep, png.tobytes())
    print(os.path.basename(dst), 'hood moved max %.1f cm,' % (mv * 100), 'pants %d verts %d tris' % (len(merged['P']), len(merged['I']) // 3), 'TOTAL %d tris' % sum(len(p['I']) // 3 for p in keep))
    cv2.imwrite(dst[:-4] + '_texture.png', img)

if __name__ == '__main__':
    os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True)
    for suf in ('_HD.glb', '.glb'): run(sys.argv[1] + suf, sys.argv[2] + suf)
