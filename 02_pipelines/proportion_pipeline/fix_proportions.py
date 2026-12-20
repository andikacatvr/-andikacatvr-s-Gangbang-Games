"""Even out cast proportions without touching any face texture or UV.
usage: python fix_proportions.py            (run from this folder)
Reads each character's current model GLB (512 + _HD), moves vertices only, writes the next version.
  * arm length (shoulder->wrist along the bone chain)  -> ARM cm, stretched along the arm axis (sleeves, bare arms, cuffs, watches, hands follow)
  * hand length (wrist->fingertip)                    -> HAND cm, scaled about the wrist; a held prop only moves with the fingers
  * Jini: head + hair + hood scaled uniformly (HEADK) above the chin and lifted so the crown stays at 1.70 m; the neck takes up the lift
  * Jini: boot toes lengthened to FOOT cm
glTF space: +Y up, character looks at +Z, character's left = +X."""
import sys, os, json, struct, numpy as np
sys.path.insert(0, '../rig_pipeline'); import glb, rig
R = '../../'
ARM, HAND, FOOT, HEADK = .410, .175, .250, .90
JOBS = dict(
    Kristin=('99_Archive/03_Version_Kristin/v10/KRISTIN_PS2_V10', '99_Archive/03_Version_Kristin/v11/KRISTIN_PS2_V11'),
    Sherlyn=('99_Archive/04_Version_Sherlyn/v1/SHERLYN_PS2_V1', 'Characters_Female/04_Version_Sherlyn/v2/SHERLYN_PS2_V2'),
    Brittany=('99_Archive/05_Version_Brittany/v2/BRITTANY_PS2_V2', 'Characters_Female/05_Version_Brittany/v3/BRITTANY_PS2_V3'),
    Ruth=('99_Archive/06_Version_Ruth/v4/RUTH_PS2_V4', '99_Archive/06_Version_Ruth/v5/RUTH_PS2_V5'),
    Jini=('99_Archive/11_Version_Jini/v13/JINI_PS2_V13', '99_Archive/11_Version_Jini/v14/JINI_PS2_V14'))
ss, nz = rig.ss, rig.nz

def hand_len(ch, s):
    hp = ch.part('Hands')[0]; sg = 1 if s == '_L' else -1; P = hp['P'][(hp['P'][:, 0] * sg > 0) & ~np.isin(hp['c'], list(ch.props))]
    c = P - P.mean(0); ax = np.linalg.svd(c, full_matrices=False)[2][0]; u = c @ ax; return np.ptp(u)

def arm_len(J, s): return np.linalg.norm(J['LowerArm' + s] - J['UpperArm' + s]) + np.linalg.norm(J['Hand' + s] - J['LowerArm' + s])

def plan(ch):
    """per side: (S, axis, wrist u, stretch f, hand scale) from the HD model"""
    out = {}
    for s in ('_L', '_R'):
        J = ch.J; S, W = J['UpperArm' + s], J['Hand' + s]; ax = nz(W - S); f = ARM / arm_len(J, s); k = HAND / hand_len(ch, s)
        out[s] = dict(S=S, ax=ax, uw=(W - S) @ ax, f=f, W=W, hx=nz(ch.ftip[s] - W), k=k)
    return out

US = .04                                                                         # shoulder cap left alone

def deform(ch, who, pl, P, N, part, comp):
    """returns new positions/normals for one primitive"""
    P, N = P.copy(), N.copy() if N is not None else None
    def tn(m, A):                                                                # normals through the inverse transpose of a linear map
        if N is not None and m.any(): N[m] = np.array([nz(np.linalg.inv(A).T @ n) for n in N[m]])
    for s, sg in (('_L', 1), ('_R', -1)):
        q = pl[s]; side = P[:, 0] * sg > 0
        top = part in ('Jacket', 'Shirt', 'Hoodie')
        arm = np.zeros(len(P), bool)
        for c in np.unique(comp[side]):
            m = comp == c; X = P[m][:, 0] * sg
            if (part in ('Arms', 'Accessories', 'Hands')) or (top and X.min() > .05 and X.max() > .2): arm |= m
        arm &= side
        if not arm.any(): continue
        u = (P[arm] - q['S']) @ q['ax']; d = (q['f'] - 1) * np.clip(u - US, 0, q['uw'] - US)
        mid = (u > US) & (u < q['uw']); A = np.eye(3) + (q['f'] - 1) * np.outer(q['ax'], q['ax'])
        idx = np.where(arm)[0]; P[idx] += d[:, None] * q['ax']; mm = np.zeros(len(P), bool); mm[idx[mid]] = True; tn(mm, A)
        if part == 'Hands':
            W2 = q['W'] + (q['f'] - 1) * (q['uw'] - US) * q['ax']
            for c in np.unique(comp[side]):
                m = (comp == c) & side; Q = P[m] - W2
                if c in ch.props: P[m] += (q['k'] - 1) * (Q.mean(0) - .0) * ss(-.01, .03, Q.mean(0) @ q['hx'])   # the cigarette rides along, same size
                else: g = 1 + (q['k'] - 1) * ss(-.01, .03, Q @ q['hx']); P[m] = W2 + Q * g[:, None]
    if who == 'Jini' and part in ('Head', 'Hair', 'Earrings'):
        # one uniform scale about the chin (C, 1.40 m: her chin sits right on the collar) for everything above 1.47, lifted so the crown stays at TOP.
        # Below that the lift fades out: for the head only in the neck under the chin (1.365-1.40), so the face is never stretched;
        # for hair + hood over 1.40-1.47, so the hood's seam on the shirt (<= 1.40) does not move.
        zc = ch.part('Head')[0]['P']; zc = zc[zc[:, 1] > 1.5][:, 2].mean(); C, TOP, HI = 1.40, 1.698, 1.47; lift = (1 - HEADK) * (TOP - C)
        YB, YC = (1.365, 1.40) if part == 'Head' else (1.40, HI)
        y = P[:, 1]; T = lambda yy: C + lift + (yy - C) * HEADK                  # full transform of a height
        full = y >= YC; g = np.where(full, 1., ss(YB, YC, y))
        ny = np.where(full, T(y), y + (T(y) - y) * g)
        k = 1 - (1 - HEADK) * g
        P[:, 0] *= k; P[:, 2] = zc + (P[:, 2] - zc) * k; P[:, 1] = ny
    if who == 'Jini':
        if part == 'Boots':
            za = -.035; zmax = P[:, 2].max(); cur = zmax - P[P[:, 1] < .05][:, 2].min()
            kf = 1 + (FOOT - cur) / (zmax - za); fw = (P[:, 2] > za); w = ss(.16, .09, P[:, 1]) * fw; kk = 1 + (kf - 1) * w
            A = np.diag([1, 1, kf]); P[:, 2] = np.where(fw, za + (P[:, 2] - za) * kk, P[:, 2]); tn(w > .99, A)
    return P, N

def run(who, src, dst):
    ch = rig.Char(R + src + '_HD.glb', who); pl = plan(ch)
    print(who, {s: dict(arm_cm=round(arm_len(ch.J, s) * 100, 1), f=round(pl[s]['f'], 3), hand_cm=round(hand_len(ch, s) * 100, 1), k=round(pl[s]['k'], 3)) for s in pl})
    os.makedirs(os.path.dirname(R + dst), exist_ok=True)
    for suf in ('_HD', ''):
        j, B = glb.load(R + src + suf + '.glb'); buf = bytearray(B[:j['buffers'][0]['byteLength']]); done = set()
        for nd in j['nodes']:
            if 'mesh' not in nd: continue
            part = nd['name'].split('_')[1]
            for pr in j['meshes'][nd['mesh']]['primitives']:
                ai = pr['attributes']['POSITION']
                if ai in done: continue
                done.add(ai); P = glb.acc(j, B, ai).astype(float); I = glb.acc(j, B, pr['indices']).reshape(-1, 3).astype(int); comp = glb.comps(len(P), I)
                ni = pr['attributes'].get('NORMAL'); N = glb.acc(j, B, ni).astype(float) if ni is not None else None
                P2, N2 = deform(ch, who, pl, P, N, part, comp)
                for a, V in ((ai, P2), (ni, N2)):
                    if a is None: continue
                    ac = j['accessors'][a]; bv = j['bufferViews'][ac['bufferView']]; o = bv.get('byteOffset', 0) + ac.get('byteOffset', 0)
                    assert bv.get('byteStride', 12) == 12; buf[o:o + V.size * 4] = V.astype('<f4').tobytes()
                    if a == ai: ac['min'] = P2.min(0).tolist(); ac['max'] = P2.max(0).tolist()
        h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
        while len(buf) % 4: buf.append(0)
        with open(R + dst + suf + '.glb', 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
    ch2 = rig.Char(R + dst + '_HD.glb', who)
    print('   ->', {s: dict(arm_cm=round(arm_len(ch2.J, s) * 100, 1), hand_cm=round(hand_len(ch2, s) * 100, 1)) for s in pl})

if __name__ == '__main__':
    for who in (sys.argv[1:] or JOBS):
        run(who, *JOBS[who])
