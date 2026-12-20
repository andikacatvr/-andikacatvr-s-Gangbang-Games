"""Re-bake only the animations into the rigged GLBs that are already there; meshes, skins, textures and any hand fixes made to
those files afterwards (Jini's neck, stylize passes ...) stay untouched.  Use this when moves.py / build.py timing changes.
usage: python reanim.py OUTDIR [Name,Name]      e.g.  python reanim.py ../../09_Rigged_Characters Kristin,Jini
       DRY=1 ... : bake and compare with what the files hold, write nothing."""
import sys, os, json, struct, numpy as np
OUT = sys.argv[1]; NAMES = sys.argv[2].split(',') if len(sys.argv) > 2 else None; DRY = os.environ.get('DRY')
sys.argv = ['build.py', OUT]; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build.py'), encoding='utf-8').read()
exec(src[:src.index('ONLY = [')])                                                # bake(), CAST, rig, moves, glb, FPS ... without running the build
exec(src[src.index('VER = dict('):].split('\n')[0])                              # the file version pack.mjs reads

def anim_arrays(J, Bin):
    """name -> {(node name, path): values}"""
    nm = [n.get('name') for n in J['nodes']]; out = {}
    for a in J['animations']: out[a['name']] = {(nm[c['target']['node']], c['target']['path']): glb.acc(J, Bin, a['samplers'][c['sampler']]['output']) for c in a['channels']}
    return out

def swap(path, clips, who):
    J, Bin = glb.load(path); Bin = bytes(Bin[:J['buffers'][0]['byteLength']]); nodes = {n.get('name'): i for i, n in enumerate(J['nodes'])}
    for b in rig.BONES:                                                          # the clip data assumes this exact skeleton
        if b not in nodes: raise SystemExit(f'{path}: no bone {b}')
    rig_node = nodes.get(who + '_Rig'); assert rig_node is not None, path + ': no ' + who + '_Rig node'
    dead = {s[k] for a in J['animations'] for s in a['samplers'] for k in ('input', 'output')}
    keepA = [i for i in range(len(J['accessors'])) if i not in dead]; amap = {o: n for n, o in enumerate(keepA)}
    usedV = {J['accessors'][i]['bufferView'] for i in keepA if 'bufferView' in J['accessors'][i]} | {im['bufferView'] for im in J.get('images', []) if 'bufferView' in im}
    keepV = sorted(usedV); vmap = {}; buf = bytearray(); V = []
    for o in keepV:
        while len(buf) % 4: buf.append(0)
        v = dict(J['bufferViews'][o]); s = v.get('byteOffset', 0); v['byteOffset'] = len(buf); buf += Bin[s:s + v['byteLength']]; vmap[o] = len(V); V.append(v)
    A = []
    for i in keepA:
        a = dict(J['accessors'][i])
        if 'bufferView' in a: a['bufferView'] = vmap[a['bufferView']]
        A.append(a)
    for im in J.get('images', []):
        if 'bufferView' in im: im['bufferView'] = vmap[im['bufferView']]
    for m in J['meshes']:
        for p in m['primitives']:
            p['attributes'] = {k: amap[v] for k, v in p['attributes'].items()}
            if 'indices' in p: p['indices'] = amap[p['indices']]
            if 'targets' in p: p['targets'] = [{k: amap[v] for k, v in t.items()} for t in p['targets']]
    for s in J.get('skins', []):
        if 'inverseBindMatrices' in s: s['inverseBindMatrices'] = amap[s['inverseBindMatrices']]
    def acc(a, typ, mm=False):
        while len(buf) % 4: buf.append(0)
        a = np.ascontiguousarray(a.astype('<f4')); V.append(dict(buffer=0, byteOffset=len(buf), byteLength=a.nbytes)); buf.extend(a.tobytes()); d = dict(bufferView=len(V) - 1, componentType=5126, count=len(a), type=typ)
        if mm: d['min'], d['max'] = np.atleast_1d(a.min(0)).tolist(), np.atleast_1d(a.max(0)).tolist()
        A.append(d); return len(A) - 1
    anims = []
    for n, (ti, Q, H, ro) in clips.items():                                     # same channel layout as build.write
        sa, cn = [], []; tA = acc(ti, 'SCALAR', True)
        def tr(node, p, a): sa.append(dict(input=tA, output=acc(a, 'VEC4' if p == 'rotation' else 'VEC3'), interpolation='LINEAR')); cn.append(dict(sampler=len(sa) - 1, target=dict(node=node, path=p)))
        tr(nodes['Hips'], 'translation', H)
        for i, b in enumerate(rig.BONES): tr(nodes[b], 'rotation', Q[:, i])
        if ro is not None: a = np.radians(ro[:, 2]) / 2; tr(rig_node, 'translation', np.c_[ro[:, 0], 0 * a, ro[:, 1]]); tr(rig_node, 'rotation', np.c_[0 * a, np.sin(a), 0 * a, np.cos(a)])
        anims.append(dict(name=n, samplers=sa, channels=cn))
    J['accessors'], J['bufferViews'], J['animations'] = A, V, anims
    while len(buf) % 4: buf.append(0)
    J['buffers'] = [dict(byteLength=len(buf))]; h = json.dumps(J, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
    os.replace(tmp, path)

META = json.load(open(OUT + '/moves.json'))
for who, srcp in CAST.items():
    if NAMES and who not in NAMES: continue
    fn = f'{OUT}/{who}/{who.upper()}_RIGGED_V{VER.get(who, 1)}'; files = [f for f in (fn + '_HD.glb', fn + '.glb') if os.path.exists(f)]
    if not files: print(who, ': no rigged file, skipped (run build.py for it)'); continue
    ch = rig.Char(R + srcp + '_HD.glb', who); J0, B0 = glb.load(files[0]); jn = {n['name']: n for n in J0['nodes']}
    off = max(np.abs(np.array(jn[b].get('translation', [0, 0, 0])) - (ch.J[b] - (ch.J[rig.PAR[b]] if rig.PAR.get(b) else 0))).max() for b in rig.BONES)
    if off > 1e-3: print(f'{who}: the file skeleton differs from the source by {off:.4f} m, skipped'); continue
    D = moves.clips(who); B = {n: bake(ch, c) for n, c in D.items()}; bad = [n for n, b in B.items() if not np.isfinite(b[1]).all()]
    old = anim_arrays(J0, B0); diff = {}
    for n, (ti, Q, H, ro) in B.items():
        o = old.get(n)
        if o is None: diff[n] = 'new'; continue
        q0 = np.array([o[(b, 'rotation')] for b in rig.BONES]).transpose(1, 0, 2)
        if q0.shape != Q.shape: diff[n] = f'{len(q0)}->{len(Q)} frames'; continue
        d = np.degrees(2 * np.arccos(np.clip(np.abs((q0 * Q).sum(-1)), 0, 1))).max()
        if d > .5: diff[n] = round(float(d), 1)
    print(f'{who}: {len(B)} clips, NaN {bad}, changed (max deg) {len(diff)}: {dict(list(diff.items())[:8])}{" ..." if len(diff) > 8 else ""}', flush=True)
    if DRY or bad: continue
    for f in files: swap(f, B, who)
    META[who] = {}
    for n, c in D.items():
        e = dict(dur=round(float(B[n][0][-1]), 4), **{k: v for k, v in c.items() if k not in ('keys', 'root')})
        if B[n][3] is not None: e['root'] = [[round(float(x), 4) for x in r] for r in B[n][3]]
        META[who][n] = e
if not DRY: json.dump(META, open(OUT + '/moves.json', 'w'), separators=(',', ':'))
