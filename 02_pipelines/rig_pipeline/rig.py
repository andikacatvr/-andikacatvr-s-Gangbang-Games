"""Skeleton, skin weights and pose solver shared by the whole cast.
glTF space: +Y up, character looks at +Z, character's left = +X. All bones have an identity rest rotation, so one clip layout fits everyone."""
import numpy as np, glb
A = np.array
BONES = ['Hips', 'Spine', 'Chest', 'Neck', 'Head'] + [b + s for s in ('_L', '_R') for b in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand', 'Fingers1', 'Fingers2', 'Fingers3', 'Thumb', 'Thumb2', 'UpperLeg', 'LowerLeg', 'Foot', 'Toes')]
PAR = dict(Spine='Hips', Chest='Spine', Neck='Chest', Head='Neck')
for s in ('_L', '_R'): PAR.update({'Shoulder' + s: 'Chest', 'UpperArm' + s: 'Shoulder' + s, 'LowerArm' + s: 'UpperArm' + s, 'Hand' + s: 'LowerArm' + s, 'Fingers1' + s: 'Hand' + s, 'Fingers2' + s: 'Fingers1' + s, 'Fingers3' + s: 'Fingers2' + s, 'Thumb' + s: 'Hand' + s, 'Thumb2' + s: 'Thumb' + s, 'UpperLeg' + s: 'Hips', 'LowerLeg' + s: 'UpperLeg' + s, 'Foot' + s: 'LowerLeg' + s, 'Toes' + s: 'Foot' + s})
BI = {b: i for i, b in enumerate(BONES)}
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def nz(v): return v / (np.linalg.norm(v) + 1e-9)

# ------------------------------------------------------------------ character = joints + weights
class Char:
    def __init__(self, path, name):
        self.name, self.path = name, path; self.j, self.B = glb.load(path); self.parts = []
        for x in self.j['nodes']:
            if 'mesh' not in x: continue
            for q in self.j['meshes'][x['mesh']]['primitives']:
                P = glb.acc(self.j, self.B, q['attributes']['POSITION']).astype(float); I = glb.acc(self.j, self.B, q['indices']).reshape(-1, 3).astype(int); self.parts.append(dict(name=x['name'].split('_')[1], P=P, I=I, c=glb.comps(len(P), I), q=q))
        self.joints(); self.weights()
    def part(self, *n): return [p for p in self.parts if p['name'] in n]
    def joints(self):
        J = dict(Hips=A([0, .955, -.012]), Spine=A([0, 1.045, -.012]), Chest=A([0, 1.185, -.015]), Neck=A([0, 1.405, -.028]), Head=A([0, 1.478, -.012]))
        top = self.part('Jacket', 'Shirt', 'Hoodie')[0]; legs = self.part('Jeans', 'Legs', 'Pants')[0]
        for s, sg in (('_L', 1), ('_R', -1)):
            # sleeve = the component that reaches furthest out sideways
            arms = top if (top['P'][:, 0] * sg).max() > .2 else self.part('Arms')[0]        # sleeveless top: the bare arm mesh gives the elbow
            k = max(np.unique(arms['c']), key=lambda k: (arms['P'][arms['c'] == k][:, 0] * sg).max() + .001 * min((arms['c'] == k).sum(), 60)); sl = arms['P'][arms['c'] == k]; ax = nz(sl[sl[:, 1] < sl[:, 1].min() + .05].mean(0) - sl[sl[:, 1] > 1.28].mean(0)); u = sl @ ax
            S = A([sg * .145, 1.345, -.018])
            hp = self.part('Hands')[0]; hm = hp['P'][:, 0] * sg > 0; rod = lambda c: (lambda e: e[2] > .06 and e[1] < .03)(np.ptp(hp['P'][hp['c'] == c], 0)); ids = [c for c in np.unique(hp['c'][hm]) if not rod(c)]; self.props = getattr(self, 'props', set()) | {c for c in np.unique(hp['c'][hm]) if c not in ids}; palm = max(ids, key=lambda c: (hp['c'] == c).sum()); pp = hp['P'][hp['c'] == palm]; W = pp[pp[:, 1] > pp[:, 1].max() - .02].mean(0); fi = [c for c in ids if c != palm]
            th = max(fi, key=lambda c: hp['P'][hp['c'] == c][:, 1].max()); fv = [hp['P'][hp['c'] == c] for c in fi if c != th]; K = np.mean([f[f[:, 1] > f[:, 1].max() - .012].mean(0) for f in fv], 0); T = np.mean([f[f[:, 1] < f[:, 1].min() + .012].mean(0) for f in fv], 0); tv = hp['P'][hp['c'] == th]
            m = np.abs((sl - S) @ ax - .5 * ((W - S) @ ax)) < .035; E = sl[m].mean(0) if m.any() else (S + W) / 2; E[2] -= .006
            J.update({'Shoulder' + s: A([sg * .035, 1.372, -.02]), 'UpperArm' + s: S, 'LowerArm' + s: E, 'Hand' + s: W, 'Fingers1' + s: K + (T - K) * F1, 'Fingers2' + s: K + (T - K) * F2, 'Fingers3' + s: K + (T - K) * F3, 'Thumb' + s: tv[tv[:, 1] > tv[:, 1].max() - .02].mean(0)}); tb = J['Thumb' + s]; tp = tv[tv[:, 1] < tv[:, 1].min() + .012].mean(0); J['Thumb2' + s] = tb + (tp - tb) * T2; kn = np.array([f[f[:, 1] > f[:, 1].max() - .012].mean(0) for f in fv]); self.kax = getattr(self, 'kax', {}); self.kax[s] = nz(np.linalg.svd(kn - kn.mean(0))[2][0]); self.tdir = getattr(self, 'tdir', {}); self.tdir[s] = nz(tv[tv[:, 1] < tv[:, 1].min() + .012].mean(0) - tv[tv[:, 1] > tv[:, 1].max() - .02].mean(0)); self.th = getattr(self, 'th', {}); self.th[s] = th; self.ftip = getattr(self, 'ftip', {}); self.ftip[s] = T
            # kax = the knuckle line, the real hinge of the four fingers (a guessed hinge 30 deg off made them cross into a claw)
            sh = self.part('Sneakers', 'Boots', 'Shoes')[0]['P']; sh = sh[(sh[:, 0] * sg > 0) & (sh[:, 1] < .07)]; fx = sh[sh[:, 2] < 0][:, 0].mean(); tx = sh[sh[:, 2] > .08][:, 0].mean()
            H, An = A([sg * .085, .925, -.012]), A([fx, .092, -.035]); lg = legs['P'][(legs['P'][:, 0] * sg > 0)]; mm = np.abs(lg[:, 1] - .50) < max(.05, np.abs(lg[:, 1] - .50).min() + .03); Kn = A([lg[mm][:, 0].mean(), .50, lg[mm][:, 2].mean() + .012]); d = nz(An - H); Kn = H + d * ((Kn - H) @ d) * 1.0 + .6 * ((Kn - H) - d * ((Kn - H) @ d))
            J.update({'UpperLeg' + s: H, 'LowerLeg' + s: Kn, 'Foot' + s: An, 'Toes' + s: A([tx, .022, .075])})
        self.J = J
    def weights(self):
        J = self.J
        def blank(n): return np.zeros((n, len(BONES)))
        def spine(P, W, thigh=.35):
            y = P[:, 1]; a = ss(.985, 1.075, y); b = ss(1.10, 1.23, y); n = ss(1.395, 1.45, y); W[:, BI['Hips']] = 1 - a; W[:, BI['Spine']] = a * (1 - b); W[:, BI['Chest']] = b * (1 - n); W[:, BI['Neck']] = n
            for s, sg in (('_L', 1), ('_R', -1)):
                x = P[:, 0] * sg; c = .75 * ss(.055, .135, x) * ss(1.22, 1.33, y); u = .30 * ss(.115, .165, x) * ss(1.20, 1.32, y); W[:, BI['Chest']] *= 1 - np.clip(c, 0, 1); W[:, BI['Neck']] *= 1 - np.clip(c, 0, 1); W[:, BI['Shoulder' + s]] += c * (1 - u); W[:, BI['UpperArm' + s]] += c * u
            pelvis(P, W, thigh)
        def pelvis(P, W, k=1.0, own=None):
            y = P[:, 1]; t = ss(.975, .835, y) * k; h = W[:, BI['Hips']].copy(); side = ss(-.035, .035, P[:, 0])
            if own is not None: o = ss(.90, .80, y); side = side * (1 - o) + (own > 0) * o
            W[:, BI['Hips']] = h * (1 - t); W[:, BI['UpperLeg_L']] += h * t * side; W[:, BI['UpperLeg_R']] += h * t * (1 - side)
        def arm(P, W, s, sg):
            S, E, H = [J[b + s] for b in ('UpperArm', 'LowerArm', 'Hand')]; ax = nz(H - S); u = (P - S) @ ax; e = (E - S) @ ax; h = (H - S) @ ax; c = ss(.03, -.06, u) * .8; l = ss(e - .06, e + .06, u); hd = ss(h - .015, h + .03, u); W[:, BI['Shoulder' + s]] = c; W[:, BI['UpperArm' + s]] = (1 - c) * (1 - l); W[:, BI['LowerArm' + s]] = l * (1 - hd); W[:, BI['Hand' + s]] = l * hd
        def leg(P, W, s, sg):
            W[:, BI['Hips']] = 1; pelvis(P, W, 1, np.full(len(P), sg)); y = P[:, 1]; k = J['LowerLeg' + s][1]; l = ss(k + .075, k - .075, y); u = W[:, BI['UpperLeg' + s]].copy(); W[:, BI['UpperLeg' + s]] = u * (1 - l); W[:, BI['LowerLeg' + s]] += u * l
        def foot(P, W, s):
            y, z = P[:, 1], P[:, 2]; l = ss(.095, .165, y); t = ss(.055, .10, z) * ss(.11, .07, y); W[:, BI['LowerLeg' + s]] = l; W[:, BI['Toes' + s]] = (1 - l) * t; W[:, BI['Foot' + s]] = (1 - l) * (1 - t)
        for p in self.parts:
            W = blank(len(p['P'])); n = p['name']
            for k in np.unique(p['c']):
                m = p['c'] == k; P = p['P'][m]; w = blank(len(P)); lo, hi = P.min(0), P.max(0); sg = 1 if P[:, 0].mean() > 0 else -1; s = '_L' if sg > 0 else '_R'; oneside = lo[0] * hi[0] > -.0005 and abs(P[:, 0].mean()) > .05
                if n in ('Head', 'Earrings', 'Hair') or (n == 'Hoodie' and hi[1] > 1.6):
                    y = P[:, 1] + np.maximum(P[:, 2] - .015, 0) * .9 * (n == 'Head')
                    if n == 'Earrings' or (n == 'Head' and len(P) < 200): w[:, BI['Head']] = 1
                    elif n == 'Head': h = ss(1.435, 1.492, y); b = ss(P[:, 1].min() + .045, P[:, 1].min() + .003, P[:, 1]); w[:, BI['Head']] = h; w[:, BI['Chest']] = (1 - h) * b; w[:, BI['Neck']] = (1 - h) * (1 - b)   # the lowest ring is all Chest, exactly like the skin of the torso: no gap
                    elif n == 'Hair': h = ss(1.31, 1.50, y); w[:, BI['Head']] = h; w[:, BI['Chest']] = 1 - h
                    else: h = ss(1.40, 1.53, y); w[:, BI['Head']] = h; w[:, BI['Chest']] = 1 - h
                elif n == 'Hands' and k in self.props: w[:, BI['Fingers1' + s]] = 1          # something held between the fingers (Jini's cigarette)
                elif n == 'Hands':
                    ax = nz(J['Fingers1' + s] - J['Hand' + s])
                    if len(P) > 40: h = ss(-.02, .012, (P - J['Hand' + s]) @ ax); w[:, BI['Hand' + s]] = h; w[:, BI['LowerArm' + s]] = 1 - h
                    elif k == self.th[s]:
                        ta = nz(J['Thumb2' + s] - J['Thumb' + s]); L2 = np.linalg.norm(J['Thumb2' + s] - J['Thumb' + s]); u = (P - J['Thumb' + s]) @ ta; t = ss(.0, .02, u); t2 = ss(L2 - .005, L2 + .005, u)
                        w[:, BI['Hand' + s]] = 1 - t; w[:, BI['Thumb' + s]] = t * (1 - t2); w[:, BI['Thumb2' + s]] = t * t2
                    else:
                        k0 = P[P[:, 1] > hi[1] - .012].mean(0); t0 = P[P[:, 1] < lo[1] + .012].mean(0); ax = nz(t0 - k0); f = (P - k0) @ ax / max(np.linalg.norm(t0 - k0), .01); e = .11
                        a, b, c = ss(F1 - e, F1 + e, f), ss(F2 - e, F2 + e, f), ss(F3 - e, F3 + e, f); w[:, BI['Hand' + s]] = 1 - a; w[:, BI['Fingers1' + s]] = a - b; w[:, BI['Fingers2' + s]] = b - c; w[:, BI['Fingers3' + s]] = c
                elif n in ('Arms', 'Accessories') or (n in ('Jacket', 'Shirt', 'Hoodie', 'Fur') and abs(P[:, 0]).max() > .22): arm(P, w, s, sg)
                elif n == 'Torso': spine(P, w); w[:, BI['Chest']] += w[:, BI['Neck']]; w[:, BI['Neck']] = 0
                elif n in ('Jacket', 'Shirt', 'Hoodie', 'Fur', 'Bag'): spine(P, w)          # Bag: a shoulder bag and its strap ride on the torso
                elif n in ('Jeans', 'Pants', 'Shorts', 'Legs', 'Socks') and oneside: leg(P, w, s, sg)
                elif n in ('Jeans', 'Pants', 'Shorts', 'Belt'): w[:, BI['Hips']] = 1; pelvis(P, w, 1)
                elif n == 'Skirt': w[:, BI['Hips']] = 1; pelvis(P, w, .9)
                elif n in ('Sneakers', 'Boots', 'Shoes'): (leg if lo[1] > .30 else foot)(P, w, *((s, sg) if lo[1] > .30 else (s,)))
                else: raise SystemExit('no rule for ' + n)
                W[m] = w
            i = np.argsort(-W, 1)[:, :4]; v = np.take_along_axis(W, i, 1); v /= v.sum(1, keepdims=True); p['ji'] = np.where(v > 0, i, 0).astype('u1'); p['jw'] = v.astype('<f4')

# ------------------------------------------------------------------ pose solver
def E(yaw, pitch, roll):
    y, p, r = np.radians([yaw, pitch, roll]); cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    return A([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ A([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ A([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
def axis(v, a): v = nz(v); K = A([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
def quat(R):
    t = np.trace(R)
    if t > 0: s = np.sqrt(t + 1) * 2; q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3; s = np.sqrt(max(1 + R[i, i] - R[j, j] - R[k, k], 1e-9)) * 2; q = [0] * 4; q[i] = s / 4; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s; q[3] = (R[k, j] - R[j, k]) / s
    return nz(A(q))
def slerpR(Ra, Rb, t):
    D = Ra.T @ Rb; a = np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1))
    if a < 1e-5: return Ra
    v = A([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]); return Ra @ axis(v, a * t) if np.linalg.norm(v) > 1e-6 else Ra
def frame(d, n): d = nz(d); n = nz(n - d * (n @ d)); return np.c_[d, n, np.cross(d, n)]
def ik(a, c, l1, l2, pole):
    d = c - a; L = np.linalg.norm(d); L2 = np.clip(L, abs(l1 - l2) + .02, (l1 + l2) * .998); d = d / (L + 1e-9); p = pole - d * (pole @ d); p = nz(p) if np.linalg.norm(p) > 1e-4 else nz(np.cross(d, [1, 0, 0])); x = (l1 * l1 - l2 * l2 + L2 * L2) / (2 * L2); return a + d * x + p * np.sqrt(max(l1 * l1 - x * x, 0)), a + d * L2, np.cross(d, p)
# fingers: one chain for the four fingers, three joints like a real hand (Def Jam rigs give every finger three), the thumb two.
# joint positions as fractions of knuckle -> tip; CURL = (open, + fist) degrees per joint for the grip 0..1 (lg / rg)
F1, F2, F3, T2 = .03, .43, .72, .5
CURL = ((4, 86), (6, 96), (4, 64)); TH2 = 25
CO = A([0, 1.36, 0])                                                             # origin of the "chest space" used for hands
def body(ch, p):
    """pelvis, spine, chest transforms"""
    J = ch.J; Rh = E(*p['hr']); H = A(p['hip'], float); s = A(p['sp']) / 2; Rs = Rh @ E(*s); Rc = Rs @ E(*s); Ps = H + Rh @ (J['Spine'] - J['Hips']); Pc = Ps + Rs @ (J['Chest'] - J['Spine']); return Rh, H, Rs, Ps, Rc, Pc
def to_chest(ch, p, w): Rh, H, Rs, Ps, Rc, Pc = body(ch, p); return Rc.T @ (A(w, float) - Pc) + ch.J['Chest'] - CO
def solve(ch, p):
    J = ch.J; p = dict(p); R, X = {}, {}; L = lambda a, b: np.linalg.norm(J[a] - J[b]); feet = {}
    for s, f, r in (('_L', 'lf', 'lfr'), ('_R', 'rf', 'rfr')):
        x, y, z = p[f]; yaw, pit = p[r]; Rf = E(yaw, pit, 0); ank = A([x, y + J['Foot' + s][1], z]); b = A([0, -J['Foot' + s][1], .10])
        if pit > 0: ank = ank + E(yaw, 0, 0) @ b - Rf @ b
        feet[s] = (ank, Rf, pit if y < .03 else pit * ss(.2, .03, y))
    for _ in range(4):                                                           # keep planted feet reachable: sink the pelvis instead of stretching
        Rh, H, Rs, Ps, Rc, Pc = body(ch, p); ex = 0
        for s, f in (('_L', 'lf'), ('_R', 'rf')):
            if p[f][1] < .02 and abs(p['hr'][1]) < 50:
                h = H + Rh @ (J['UpperLeg' + s] - J['Hips']); d = feet[s][0] - h; M = (L('UpperLeg' + s, 'LowerLeg' + s) + L('LowerLeg' + s, 'Foot' + s)) * .992; q = np.linalg.norm(d)
                if q > M: hz = np.hypot(d[0], d[2]); ex = max(ex, -d[1] - np.sqrt(max(M * M - hz * hz, .01)))
        if ex < 1e-4: break
        p['hip'] = (p['hip'][0], p['hip'][1] - ex, p['hip'][2])
    R.update(Hips=Rh, Spine=Rs, Chest=Rc); X['Hips'] = H
    hd = slerpR(Rc @ E(*p['hd']), E(*p['hd']), float(p['lk'])); R['Head'] = hd; R['Neck'] = slerpR(Rc, hd, .5)
    for s, sg, hk, ek, tk, wk, gk in (('_L', 1, 'lh', 'le', 'lt', 'lw', 'lg'), ('_R', -1, 'rh', 're', 'rt', 'rw', 'rg')):
        tgt = Pc + Rc @ (A(p[hk]) + CO - J['Chest']); C = Pc + Rc @ (J['Shoulder' + s] - J['Chest']); S0 = C + Rc @ (J['UpperArm' + s] - J['Shoulder' + s]); l1, l2 = L('UpperArm' + s, 'LowerArm' + s), L('LowerArm' + s, 'Hand' + s)
        v = tgt - S0; q = np.linalg.norm(v); up = Rc[:, 1]; S1 = S0 + nz(v) * .055 * ss(.75, 1.05, q / (l1 + l2)) + up * .045 * ss(.0, .40, v @ up); Rq = np.eye(3); a, b = nz(S0 - C), nz(S1 - C); ang = np.arccos(np.clip(a @ b, -1, 1))
        if ang > 1e-4: Rq = axis(np.cross(a, b), ang)
        Rcl = Rq @ Rc; S = C + Rcl @ (J['UpperArm' + s] - J['Shoulder' + s]); pole = Rc @ nz(A(p[ek], float)); El, Wr, n = ik(S, tgt, l1, l2, pole)
        bS, bE, bW = J['UpperArm' + s], J['LowerArm' + s], J['Hand' + s]; nb = np.cross(nz(bW - bS), A([0, 0, -1.])); R['Shoulder' + s] = Rcl; R['UpperArm' + s] = frame(El - S, n) @ frame(bE - bS, nb).T; Rf = frame(Wr - El, n) @ frame(bW - bE, nb).T; fa = nz(Wr - El); tw = np.radians(p[tk]) * sg
        R['LowerArm' + s] = axis(fa, tw * .5) @ Rf; Rw = axis(fa, tw) @ Rf; fd = nz(J['Fingers1' + s] - bW); pd = nz(A([-sg, 0, 0]) - fd * (A([-sg, 0, 0]) @ fd)); fx = np.cross(fd, pd); Rw = Rw @ axis(fx, np.radians(p[wk])); R['Hand' + s] = Rw; g = p[gk]
        c1, c2, c3 = CURL; fx = ch.kax[s] * np.sign(ch.kax[s] @ fx); R['Fingers1' + s] = Rw @ axis(fx, np.radians(c1[0] + c1[1] * g)); R['Fingers2' + s] = R['Fingers1' + s] @ axis(fx, np.radians(c2[0] + c2[1] * g)); R['Fingers3' + s] = R['Fingers2' + s] @ axis(fx, np.radians(c3[0] + c3[1] * g))
        td = ch.tdir[s]; sd = nz(td - fd * (td @ fd) - pd * (td @ pd)); tt = nz(.85 * fd + .30 * pd - .45 * sd); ca = np.cross(td, tt); Rt = axis(ca, np.arccos(np.clip(td @ tt, -1, 1)) * g); R['Thumb' + s] = Rw @ Rt; R['Thumb2' + s] = Rw @ axis(np.cross(tt, -sd), np.radians(TH2 * g)) @ Rt
    for s, sg, kk in (('_L', 1, 'lk_'), ('_R', -1, 'rk_')):
        ank, Rf, pit = feet[s]; h = H + Rh @ (J['UpperLeg' + s] - J['Hips']); pole = nz(Rh @ A([sg * .22, 0, 1.]) + .5 * E(p['lfr' if sg > 0 else 'rfr'][0], 0, 0)[:, 2] * max(0, Rh[1, 1]) + A(p[kk], float) * 3); bh, bk, ba = J['UpperLeg' + s], J['LowerLeg' + s], J['Foot' + s]; Kn, An, n = ik(h, ank, L('UpperLeg' + s, 'LowerLeg' + s), L('LowerLeg' + s, 'Foot' + s), pole); nb = np.cross(nz(ba - bh), A([0, 0, 1.]))
        R['UpperLeg' + s] = frame(Kn - h, n) @ frame(bk - bh, nb).T; R['LowerLeg' + s] = frame(An - Kn, n) @ frame(ba - bk, nb).T; R['Foot' + s] = Rf; R['Toes' + s] = Rf @ E(0, -max(pit, 0) * .85, 0)
    out = np.zeros((len(BONES), 4))
    for b in BONES: out[BI[b]] = quat(R[PAR[b]].T @ R[b] if b in PAR else R[b])
    return out, X['Hips']
def world(ch, q, hips):
    """bone world rotations/positions from local quaternions (for checks)"""
    def m(q): x, y, z, w = q; return A([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    R, X = {}, {}
    for b in BONES:
        if b not in PAR: R[b], X[b] = m(q[BI[b]]), A(hips)
        else: pa = PAR[b]; R[b] = R[pa] @ m(q[BI[b]]); X[b] = X[pa] + R[pa] @ (ch.J[b] - ch.J[pa])
    return R, X
