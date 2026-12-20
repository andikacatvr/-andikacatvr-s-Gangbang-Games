"""Rig + bake every clip. usage: build.py outdir  -> <Name>/<NAME>_RIGGED_V1.glb / _HD + moves.json"""
import sys, json, struct, os, numpy as np, glb, rig, moves, fix_shading
R = '../../'; OUT = sys.argv[1]; FPS = 30; os.makedirs(OUT, exist_ok=True)
CAST = dict(Kristin='Characters_Female/03_Version_Kristin/v17/KRISTIN_PS2_V17', Sherlyn='Characters_Female/04_Version_Sherlyn/v2/SHERLYN_PS2_V2', Brittany='Characters_Female/05_Version_Brittany/v3/BRITTANY_PS2_V3', Ruth='Characters_Female/06_Version_Ruth/v8/RUTH_PS2_V8', Jini='Characters_Female/11_Version_Jini/v17/JINI_PS2_V17', Tifa='Characters_Female/18_Version_Tifa/v1/TIFA_PS2_V1', Nina='Characters_Female/17_Version_Nina/v5/NINA_PS2_V5', Cindy='Characters_Female/20_Version_Cindy/v6/CINDY_PS2_V6', Louisa='Characters_Female/21_Version_Louisa/v1/LOUISA_PS2_V1', Roxxane='Characters_Female/19_Version_Roxxane/v4/ROXXANE_PS2_V4', Lucius='Characters_Male/24_Version_Lucius/v1/LUCIUS_PS2_V1', Mikell='Characters_Male/25_Version_Mikell/v1/MIKELL_PS2_V1', Lee='Characters_Male/26_Version_Lee/v1/LEE_PS2_V1', Steve='Characters_Male/27_Version_Steve/v1/STEVE_PS2_V1', Kirana='Characters_Female/22_Version_Kirana/v1/KIRANA_PS2_V1', Jacob='Characters_Male/29_Version_Jacob/v1/JACOB_PS2_V1')   # proportions evened out (proportion_pipeline/fix_proportions.py); Kristin/Ruth faces centred on top (rig_pipeline/fix_face.py); Jini V17 = V15 body + V2 head at cast proportions (jini_pipeline/build_jini_v16.py, build_jini_v17.py)
def pchip(x, Y, xi, per=False, tin=None, t0=None):
    """smooth monotone spline: eases in and out of every key and never overshoots"""
    x, Y = np.array(x, float), np.array(Y, float)
    if per: T = x[-1] - x[0]; x = np.r_[x[:-1] - T, x, x[1:] + T]; Y = np.r_[Y[:-1], Y, Y[1:]]
    h = np.diff(x); d = np.diff(Y, axis=0) / h[:, None]; m = np.zeros_like(Y)
    if len(x) > 2:
        w1, w2 = (2 * h[1:] + h[:-1])[:, None], (h[1:] + 2 * h[:-1])[:, None]; ok = d[:-1] * d[1:] > 0
        with np.errstate(divide='ignore', invalid='ignore'): g = (w1 + w2) / (w1 / d[:-1] + w2 / d[1:])
        m[1:-1] = np.where(ok, g, 0)
    for i, f in (tin or {}).items(): m[i] = f * d[i - 1]                          # strike keys: arrive accelerating instead of easing in
    if t0: m[0] = t0 * d[0]                                                      # hit reactions: jolt out of the first pose
    i = np.clip(np.searchsorted(x, xi, 'right') - 1, 0, len(h) - 1); t = np.clip((xi - x[i]) / h[i], 0, 1)[:, None]; H = h[i][:, None]
    return Y[i] * (2 * t ** 3 - 3 * t ** 2 + 1) + m[i] * H * (t ** 3 - 2 * t ** 2 + t) + Y[i + 1] * (3 * t ** 2 - 2 * t ** 3) + m[i + 1] * H * (t ** 3 - t ** 2)
def flat(ch, p):
    q = dict(p)
    for k in ('lh', 'rh'):
        if q[k][0] == 'w': q[k] = tuple(rig.to_chest(ch, p, q[k][1:]))
    return np.concatenate([np.atleast_1d(np.array(q[k], float)) for k in moves.KEYS])
SL = {}; o = 0
for k in moves.KEYS: n = len(moves.D0[k]) if isinstance(moves.D0[k], tuple) else 1; SL[k] = slice(o, o + n); o += n
# overlap: the hips lead, the arms and the head trail a frame or two behind (seconds; + = earlier)
LAG = dict(hip=.025, hr=.025, sp=.012, lh=-.022, rh=-.022, le=-.022, re=-.022, lt=-.022, rt=-.022, lw=-.022, rw=-.022, lg=-.012, rg=-.012, hd=-.04, lk=-.04)
CLAMP01 = ('lk', 'lg', 'rg')
def through(X, F, hits):
    """every contact key moves to the hit time, is reached at speed and carried 10 % past (follow-through)"""
    tin = {}
    for h in sorted(hits):
        c = [i for i in range(1, len(X)) if abs(X[i] - h - .01) < .05]
        if not c: continue
        i = min(c, key=lambda i: abs(X[i] - h - .01)); tc = h - .01
        if i in tin or tc <= X[i - 1] + .03 or (i + 1 < len(X) and tc >= X[i + 1] - .05): continue
        X[i] = tc; tin[i] = 1.6
        if i + 1 < len(X) and X[i + 1] > tc + .09:
            e = F[i] + .10 * (F[i] - F[i - 1])
            for k in CLAMP01: e[SL[k]] = np.clip(e[SL[k]], 0, 1)
            X.insert(i + 1, tc + .04); F.insert(i + 1, e); tin = {j + (j > i): f for j, f in tin.items()}
    return tin
def bake(ch, c):
    ks = []
    for t, p in c['keys']:
        if ks and t <= ks[-1][0] + 1e-3: ks[-1] = (ks[-1][0], p)
        else: ks.append((t, p))
    x = [t for t, _ in ks]; F = [flat(ch, p) for _, p in ks]; loop = c.get('loop'); tin = None if loop else through(x, F, [h['t'] for h in c.get('hits', [])]); T = x[-1]
    n = int(round(T * FPS)); ti = np.arange(n + 1) * T / n; V = None
    for off in sorted(set(LAG.values()) | {0}):
        xi = (ti + off) % T if loop else np.clip(ti + off, 0, T); Vo = pchip(x, F, xi, loop, tin, None if loop else c.get('jolt'))
        if V is None: V = Vo.copy()
        for k, s_ in SL.items():
            if LAG.get(k, 0) == off: V[:, s_] = Vo[:, s_]
    if loop: V[-1] = V[0]
    Q, H = [], []
    for v in V: q, h = rig.solve(ch, {k: (v[s] if s.stop - s.start > 1 else v[s][0]) for k, s in SL.items()}); Q.append(q); H.append(h)
    Q = np.array(Q)
    for i in range(1, len(Q)): f = (Q[i] * Q[i - 1]).sum(-1) < 0; Q[i][f] *= -1
    ro = None
    if c.get('root'): rk = c['root']; ro = pchip([k[0] for k in rk], [k[1:] for k in rk], np.clip(ti, rk[0][0], rk[-1][0]))
    return ti, Q, np.array(H), ro
def write(ch, src, clips, out):
    j, B = glb.load(src); buf = bytearray(B[:j['buffers'][0]['byteLength']]); js = json.loads(json.dumps(j)); V, Ac = js['bufferViews'], js['accessors']
    def acc(a, typ, ct, mm=False):
        while len(buf) % 4: buf.append(0)
        V.append(dict(buffer=0, byteOffset=len(buf), byteLength=a.nbytes)); buf.extend(a.tobytes()); d = dict(bufferView=len(V) - 1, componentType=ct, count=len(a), type=typ)
        if mm: d['min'], d['max'] = np.atleast_1d(a.min(0)).tolist(), np.atleast_1d(a.max(0)).tolist()
        Ac.append(d); return len(Ac) - 1
    meshn = [i for i, x in enumerate(js['nodes']) if 'mesh' in x]; it = iter(ch.parts); b0 = len(js['nodes']); kids = {b: [c for c in rig.BONES if rig.PAR.get(c) == b] for b in rig.BONES}
    for i in meshn:
        for q in js['meshes'][js['nodes'][i]['mesh']]['primitives']: p = next(it); q['attributes']['JOINTS_0'] = acc(p['ji'], 'VEC4', 5121); q['attributes']['WEIGHTS_0'] = acc(p['jw'], 'VEC4', 5126)
        js['nodes'][i]['skin'] = 0
    old = [i for i, x in enumerate(js['nodes']) if 'children' in x]                # the source files group the meshes under a plain node: the rig node replaces it
    for i in old: assert not set(js['nodes'][i]) & {'translation', 'rotation', 'scale', 'matrix', 'mesh'}; js['nodes'][i] = dict(name='unused_%d' % i)
    for b in rig.BONES:
        pa = rig.PAR.get(b); nd = dict(name=b, translation=[float(x) for x in ch.J[b] - (ch.J[pa] if pa else 0)])
        if kids[b]: nd['children'] = [b0 + rig.BI[c] for c in kids[b]]
        js['nodes'].append(nd)
    top = len(js['nodes']); js['nodes'].append(dict(name=ch.name + '_Rig', children=[b0] + meshn)); js['scenes'] = [dict(nodes=[top])]; js['scene'] = 0
    ib = np.tile(np.eye(4, dtype='<f4'), (len(rig.BONES), 1, 1)); ib[:, 3, :3] = [-ch.J[b] for b in rig.BONES]; js['skins'] = [dict(name=ch.name, joints=[b0 + i for i in range(len(rig.BONES))], skeleton=b0, inverseBindMatrices=acc(ib.reshape(-1, 16), 'MAT4', 5126))]; js['animations'] = []
    for n, (ti, Q, H, ro) in clips.items():
        sa, cn = [], []; tA = acc(ti.astype('<f4'), 'SCALAR', 5126, True)
        def tr(node, path, a): sa.append(dict(input=tA, output=acc(np.ascontiguousarray(a.astype('<f4')), 'VEC4' if path == 'rotation' else 'VEC3', 5126), interpolation='LINEAR')); cn.append(dict(sampler=len(sa) - 1, target=dict(node=node, path=path)))
        tr(b0, 'translation', H)
        for i, b in enumerate(rig.BONES): tr(b0 + i, 'rotation', Q[:, i])
        if ro is not None: a = np.radians(ro[:, 2]) / 2; tr(top, 'translation', np.c_[ro[:, 0], 0 * a, ro[:, 1]]); tr(top, 'rotation', np.c_[0 * a, np.sin(a), 0 * a, np.cos(a)])
        js['animations'].append(dict(name=n, samplers=sa, channels=cn))
    while len(buf) % 4: buf.append(0)
    js['buffers'] = [dict(byteLength=len(buf))]; h = json.dumps(js, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    with open(out, 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
ONLY = [n for n in os.environ.get('ONLY', '').split(',') if n]   # ONLY=Jacob python build.py ../../09_Rigged_Characters : rig just these, keep the rest of moves.json
if ONLY: CAST = {k: v for k, v in CAST.items() if k in ONLY}
META = {}; CHK = ('Foot_L', 'Foot_R', 'Hand_L', 'Hand_R', 'Head', 'LowerLeg_L', 'LowerLeg_R', 'LowerArm_L', 'LowerArm_R')
if ONLY and os.path.exists(OUT + '/moves.json'): META = json.load(open(OUT + '/moves.json'))
VER = dict(Kristin=9, Sherlyn=3, Brittany=4, Ruth=7, Jini=6, Tifa=1, Nina=1, Cindy=1, Roxxane=1, Louisa=1, Lucius=1, Mikell=1, Lee=1, Steve=1, Kirana=1, Jacob=1)   # bump when a character file changes; pack.mjs reads the newest
for who, src in CAST.items():
    ch = rig.Char(R + src + '_HD.glb', who); D = moves.clips(who); B = {n: bake(ch, c) for n, c in D.items()}; bad = [n for n, b in B.items() if not np.isfinite(b[1]).all()]; low = {}
    for n, (ti, Q, H, ro) in B.items():                                        # anything under the floor?
        X = [rig.world(ch, q, h)[1] for q, h in zip(Q[::3], H[::3])]; m, w = min((x[b][1], b) for x in X for b in CHK)
        if m < .03 and n != 'climb': low[n] = (w, round(float(m), 3))
    d = OUT + '/' + who; os.makedirs(d, exist_ok=True); fn = f'{d}/{who.upper()}_RIGGED_V{VER.get(who, 1)}'; write(ch, R + src + '_HD.glb', B, fn + '_HD.glb'); write(rig.Char(R + src + '.glb', who), R + src + '.glb', B, fn + '.glb'); META[who] = {}
    for x in (fn + '_HD.glb', fn + '.glb'): fix_shading.fix(x)                    # flipped strands, white hair shells
    for n, c in D.items():
        e = dict(dur=round(float(B[n][0][-1]), 4), **{k: v for k, v in c.items() if k not in ('keys', 'root')})
        if B[n][3] is not None: e['root'] = [[round(float(x), 4) for x in r] for r in B[n][3]]
        META[who][n] = e
    print(who, len(D), 'clips  NaN:', bad, ' below floor:', low, os.path.getsize(fn + '_HD.glb') // 1024, 'KB', flush=True)
json.dump(META, open(OUT + '/moves.json', 'w'), separators=(',', ':'))
