"""Mocap file -> fight clip.  BVH (CMU, Bandai ...) is read here; FBX (Mixamo ...) goes through Blender in the background.

  python import_mocap.py FILE --scan                       list the strikes in a long take, with times, to pick cuts
  python import_mocap.py FILE NAME --start s --end s       cut one move out and make it a clip
      [--face auto|pelvis|deg] [--loop] [--mirror] [--grip 0..1] [--smooth f] [--who A,B] [--blend in out] [--hits ...]

NAME: an existing clip (light1, light2, light4, heavy, skill, runAtk, taunt, idle, win ...) is replaced, keeping its damage and
reactions; its contact frames move to where the recording's fists and feet land (or --hits).  A new name adds a clip.
--blend IN OUT (s, default .12 .22): the first and last moments ease from / into the fighter's own stance, so the move
leaves and rejoins the game's idle without a pop.  0 0 keeps the recording's own start and end.

The skeleton is matched by joint names (Mixamo "mixamorig:LeftForeArm", CMU "LeftForeArm", most others alike),
turned into the same landmarks the video path uses, and converted by video2clip.convert: shared code, shared fixes.
"""
import sys, os, re, json, argparse, subprocess, tempfile, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import video2clip as V

# ------------------------------------------------------------------ BVH
def euler_m(order, ang):                                                          # BVH: rotations in the listed order, intrinsic -> R = R1 R2 R3
    R = np.tile(np.eye(3), (len(ang), 1, 1))
    for k, ax in enumerate(order):
        a = np.radians(ang[:, k]); c, s = np.cos(a), np.sin(a); M = np.tile(np.eye(3), (len(a), 1, 1))
        i, j = {'X': (1, 2), 'Y': (2, 0), 'Z': (0, 1)}[ax]; M[:, i, i] = c; M[:, i, j] = -s; M[:, j, i] = s; M[:, j, j] = c; R = R @ M
    return R
def read_bvh(path):
    tok = open(path).read().split(); i = 0; J = []; stack = []
    while tok[i] != 'MOTION':
        w = tok[i]
        if w in ('ROOT', 'JOINT'): J.append(dict(name=tok[i + 1], parent=stack[-1] if stack else -1, ch=[])); i += 2
        elif w == 'End': J.append(dict(name=J[stack[-1]]['name'] + '_End', parent=stack[-1], ch=[])); i += 2
        elif w == '{': stack.append(len(J) - 1); i += 1
        elif w == '}': stack.pop(); i += 1
        elif w == 'OFFSET': J[stack[-1]]['off'] = np.array(tok[i + 1:i + 4], float); i += 4
        elif w == 'CHANNELS': c = int(tok[i + 1]); J[stack[-1]]['ch'] = tok[i + 2:i + 2 + c]; i += 2 + c
        else: i += 1
    n = int(tok[i + 2]); dt = float(tok[i + 5]); vals = np.array(tok[i + 6:], float); nc = sum(len(j['ch']) for j in J); D = vals[:n * nc].reshape(n, nc)
    P, R, o = {}, {}, 0
    for j in J:
        ch = j['ch']; c = D[:, o:o + len(ch)]; o += len(ch); rot = [k for k, x in enumerate(ch) if x.endswith('rotation')]; pos = [k for k, x in enumerate(ch) if x.endswith('position')]
        lr = euler_m(''.join(ch[k][0] for k in rot), c[:, rot]) if rot else np.tile(np.eye(3), (n, 1, 1)); lp = np.tile(j.get('off', np.zeros(3)), (n, 1))
        if pos: lp = c[:, pos]
        if j['parent'] < 0: P[j['name']], R[j['name']] = lp, lr
        else: pn = J[j['parent']]['name']; P[j['name']] = P[pn] + (R[pn] @ lp[..., None])[..., 0]; R[j['name']] = R[pn] @ lr
    rest = {};
    for j in J: rest[j['name']] = j.get('off', np.zeros(3)) + (rest[J[j['parent']]['name']] if j['parent'] >= 0 else 0)
    return np.arange(n) * dt, P, R, {k: np.eye(3) for k in R}, rest

# ------------------------------------------------------------------ FBX through Blender
BLEND = r'''
import bpy, sys, numpy as np
src, out = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=src, automatic_bone_orientation=False)
arm = [o for o in bpy.context.scene.objects if o.type == 'ARMATURE'][0]; act = arm.animation_data.action; f0, f1 = map(int, act.frame_range); sc = bpy.context.scene; fps = sc.render.fps / sc.render.fps_base
C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)                           # Blender z up -> y up
names = [b.name for b in arm.pose.bones]; P = np.zeros((f1 - f0 + 1, len(names), 3)); R = np.zeros((f1 - f0 + 1, len(names), 3, 3))
for k, f in enumerate(range(f0, f1 + 1)):
    sc.frame_set(f); M = arm.matrix_world
    for i, b in enumerate(arm.pose.bones): W = M @ b.matrix; P[k, i] = C @ np.array(W.translation); R[k, i] = C @ np.array(W.to_3x3()) @ C.T
RP = np.array([C @ np.array(arm.matrix_world @ b.head_local) for b in arm.data.bones]); RR = np.array([C @ np.array((arm.matrix_world @ b.matrix_local).to_3x3()) @ C.T for b in arm.data.bones])
TP = np.array([C @ np.array(arm.matrix_world @ b.tail_local) for b in arm.data.bones])
np.savez(out, names=np.array(names), P=P, R=R, RP=RP, RR=RR, TP=TP, fps=fps)
'''
def blender_exe():
    for d in sorted(os.listdir('C:/Program Files/Blender Foundation'), reverse=True) if os.path.isdir('C:/Program Files/Blender Foundation') else []:
        e = os.path.join('C:/Program Files/Blender Foundation', d, 'blender.exe')
        if os.path.exists(e): return e
    return 'blender'
def read_fbx(path):
    with tempfile.TemporaryDirectory() as d:
        sc, out = os.path.join(d, 'dump.py'), os.path.join(d, 'dump.npz'); open(sc, 'w').write(BLEND)
        r = subprocess.run([blender_exe(), '-b', '--factory-startup', '--python', sc, '--', os.path.abspath(path), out], capture_output=True, text=True)
        if not os.path.exists(out): sys.exit('Blender could not read the FBX:\n' + r.stdout[-1500:] + r.stderr[-1500:])
        z = np.load(out); names = [str(x) for x in z['names']]
    n = len(z['P']); P = {b: z['P'][:, i] for i, b in enumerate(names)}; R = {b: z['R'][:, i] for i, b in enumerate(names)}
    rest = {b: z['RP'][i] for i, b in enumerate(names)}; RR = {b: z['RR'][i] for i, b in enumerate(names)}
    for i, b in enumerate(names):                                                 # bone tails stand in for BVH end sites (toe tip, head top)
        P[b + '_End'] = P[b] + np.einsum('nij,j->ni', R[b], RR[b].T @ (z['TP'][i] - z['RP'][i])); rest[b + '_End'] = z['TP'][i]
    return np.arange(n) / float(z['fps']), P, R, RR, rest

# ------------------------------------------------------------------ skeleton -> the 33 landmarks
WANT = dict(hips='Hips', head='Head', lsh='LeftArm', rsh='RightArm', lel='LeftForeArm', rel='RightForeArm', lwr='LeftHand', rwr='RightHand',
            lhip='LeftUpLeg', rhip='RightUpLeg', lkn='LeftLeg', rkn='RightLeg', lan='LeftFoot', ran='RightFoot', lto='LeftToeBase', rto='RightToeBase')
def find(names, want):
    def key(n): return re.sub(r'[^a-z]', '', n.split(':')[-1].lower())
    k = {key(n): n for n in names}; w = key(want)
    if w in k: return k[w]
    alt = dict(leftarm=['leftupperarm', 'lupperarm', 'lshoulder'], rightarm=['rightupperarm', 'rupperarm', 'rshoulder'], leftforearm=['leftlowerarm', 'lforearm'], rightforearm=['rightlowerarm', 'rforearm'],
               lefthand=['lhand', 'leftwrist'], righthand=['rhand', 'rightwrist'], leftupleg=['leftupperleg', 'leftthigh', 'lthigh'], rightupleg=['rightupperleg', 'rightthigh', 'rthigh'],
               leftleg=['leftlowerleg', 'leftshin', 'lshin'], rightleg=['rightlowerleg', 'rightshin', 'rshin'], leftfoot=['lfoot', 'leftankle'], rightfoot=['rfoot', 'rightankle'], lefttoebase=['lefttoe', 'ltoe', 'lefttoes'], righttoebase=['righttoe', 'rtoe', 'righttoes'], hips=['pelvis', 'root'])
    for a in alt.get(w, []):
        if a in k: return k[a]
    raise SystemExit(f'no joint like "{want}" in the file: ' + ', '.join(sorted(names)[:60]))
def landmarks(T, P, R, RR, rest):
    names = [n for n in P if not n.endswith('_End')]; J = {k: find(names, v) for k, v in WANT.items()}; n = len(T)
    g = lambda k: P[J[k]]; up = np.array([0, 1., 0])
    # size: the rest skeleton's hip height -> metres (so the thresholds in convert mean what they say)
    lo = min(rest[J['lto']][1], rest[J['rto']][1], rest.get(J['lto'] + '_End', rest[J['lto']])[1]); s = .92 / max(rest[J['lhip']][1] - lo, 1e-6)
    A = np.zeros((n, 33, 3))
    for m, k in ((V.LSH, 'lsh'), (V.RSH, 'rsh'), (V.LEL, 'lel'), (V.REL, 'rel'), (V.LWR, 'lwr'), (V.RWR, 'rwr'), (V.LHIP, 'lhip'), (V.RHIP, 'rhip'), (V.LKN, 'lkn'), (V.RKN, 'rkn'), (V.LAN, 'lan'), (V.RAN, 'ran')): A[:, m] = g(k)
    # rest-pose directions of the body: left, up, forward
    left = V.nz(rest[J['lsh']] - rest[J['rsh']]); left[1] = 0; left = V.nz(left); fwd = np.cross(left, up)
    def carry(b, v): return np.einsum('nij,j->ni', R[b] @ RR[b].T, v)             # a rest-space vector carried by bone b (world now = R(t) R(rest)^T)
    for side, an, to, he in (('l', V.LAN, V.LTO, V.LHE), ('r', V.RAN, V.RTO, V.RHE)):
        f, tb = J[side + 'an'], J[side + 'to']; tip = tb + '_End' if tb + '_End' in P else tb
        A[:, to] = P[tip]; ah = rest[f][1] - min(rest[tip][1], rest[tb][1]); back = rest[f] - (rest[tip] - rest[f]) * np.array([1, 0, 1]) * .28
        A[:, he] = P[f] + carry(f, np.array([back[0], rest[f][1] - ah, back[2]]) - rest[f])
    hb = J['head']; top = P[hb + '_End'] if hb + '_End' in P else P[hb] + carry(hb, up * .18 / s)
    c = (P[hb] + top) / 2; L_, F_ = carry(hb, left), carry(hb, fwd); L_ = V.nz(L_); F_ = V.nz(F_ - L_ * (F_ * L_).sum(-1, keepdims=True)); u = .1 / s
    for m, k in ((V.LEAR, .7), (V.REAR, -.7)): A[:, m] = c + L_ * k * u
    for m, k in ((V.LEYE, .3), (V.REYE, -.3)): A[:, m] = c + L_ * k * u + F_ * .9 * u
    A[:, V.NOSE] = c + F_ * u
    return A * s

# ------------------------------------------------------------------
def load(path):
    T, P, R, RR, rest = (read_bvh if path.lower().endswith('.bvh') else read_fbx)(path)
    return T, landmarks(T, P, R, RR, rest)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('file'); ap.add_argument('name', nargs='?'); ap.add_argument('--scan', action='store_true'); ap.add_argument('--start', type=float, default=0.); ap.add_argument('--end', type=float)
    ap.add_argument('--face', default='auto'); ap.add_argument('--loop', action='store_true'); ap.add_argument('--mirror', action='store_true'); ap.add_argument('--grip', type=float, default=1.); ap.add_argument('--smooth', type=float, default=.8)
    ap.add_argument('--who'); ap.add_argument('--hits'); ap.add_argument('--blend', type=float, nargs=2, default=[.12, .22]); ap.add_argument('--out', default=os.path.join(HERE, 'clips'))
    a = ap.parse_args(); T, A = load(a.file); fps = 1 / np.median(np.diff(T)); print(f'{os.path.basename(a.file)}: {len(T)} frames at {fps:.0f} fps, {T[-1]:.1f}s')
    if a.scan or not a.name:
        t, B = V.resample(T, V.gauss(A, .5 * fps / V.FPS) if fps > 40 else A); hip = (B[:, V.LHIP] + B[:, V.RHIP]) / 2; fl = np.percentile(B[:, [V.LAN, V.RAN, V.LTO, V.RTO], 1].min(1), 3); H0 = np.percentile(hip[:, 1] - fl, 90)
        arm = np.median(np.linalg.norm(B[:, V.LSH] - B[:, V.LEL], axis=1) + np.linalg.norm(B[:, V.LEL] - B[:, V.LWR], axis=1))
        ft = (B[:, V.LAN] - B[:, V.RAN]); fw = V.nz(np.cross(B[:, V.LHIP] - B[:, V.RHIP], [0, 1, 0])); lf = (ft * fw).sum(1) > 0   # left foot ahead, frame by frame
        print('  (lead/rear from the feet at that moment; each fighter gets the clip mirrored to their own lead foot)')
        for k, l, d, s in V.strikes(B, arm, H0):
            e, r = V.LIMBS[l]; v = B[k, e] - B[k, r]; ext = np.linalg.norm(v) / arm; lead = (l[0] == 'l') == lf[k]
            kind = ('kick' if 'kick' in l else 'straight' if ext > .88 else 'uppercut' if v[1] > .1 * arm else 'hook') + (' (lead)' if lead else ' (rear)')
            print(f'  {t[k]:7.2f}s  {l:7s} {kind:17s} power {s:4.1f}')
        print('cut one with: --start (a bit before) --end (after the recovery)'); return
    k = (T >= a.start) & (T <= (a.end if a.end is not None else T[-1])); T, A = T[k] - T[k][0], A[k]
    keys, root, contacts = V.convert(T, A, mirror=a.mirror, face=a.face, grip=a.grip, smooth=a.smooth, absolute=True)
    if a.loop: keys = V.make_loop(keys)
    clip = dict(mocap=True, src=os.path.basename(a.file) + f' {a.start:.2f}-{T[-1] + a.start:.2f}s', keys=keys, root=root, loop=bool(a.loop), contacts=contacts, blend=[0, 0] if a.loop else a.blend)
    if a.hits: clip['hits'] = [dict(t=float(h[0]), dmg=float(h[1]), range=.95, react=h[2] if len(h) > 2 else 'head', fx=h[3] if len(h) > 3 else 'punch', push=.15) for h in (s.split(':') for s in a.hits.split(','))]
    if a.who: clip['who'] = a.who.split(',')
    os.makedirs(a.out, exist_ok=True); p = os.path.join(a.out, a.name + '.json'); json.dump(clip, open(p, 'w'), separators=(',', ':')); print('  ->', p)
if __name__ == '__main__': main()
