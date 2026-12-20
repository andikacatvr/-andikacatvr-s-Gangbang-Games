"""Jini V17: V16 brought to the cast's standard female proportions (measured against Kristin, Sherlyn, Brittany, Ruth, Tifa, Nina, Cindy,
Louisa, Roxxane, Kirana). V16's V2 head was ~15-20 % too big (face width .152 m vs ~.126, chin-to-crown .258 vs ~.205), sat 8 cm low
(chin on the collar, no neck) and left her 2.9 cm under the cast's 1.699 m; her bare thighs were ~25 % thicker than Tifa's / Louisa's.
usage (repo root): python 02_pipelines/jini_pipeline/build_jini_v17.py
  * Head + Hair (+ the earrings in the head mesh): one uniform scale HEADK about the chin, lifted so the crown lands on CROWN (the cast
    median). The neck under the chin (NECK0 -> CHIN) stretches to meet it without getting thinner, so the seam on the torso does not
    move; the hair below the chin stretches the same way, so its tips stay on the shoulders. After proportion_pipeline/fix_proportions.py.
  * Legs: thighs scaled THIGHK across each leg's own axis between the knee and the skirt, fading out over the knee.
Vertices only; UVs, texture, node layout unchanged."""
import sys, os, json, struct, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rig_pipeline')); import glb
R = os.path.join(os.path.dirname(__file__), '..', '..') + '/'
SRC, DST = 'Characters_Female/11_Version_Jini/v16/JINI_PS2_V16', 'Characters_Female/11_Version_Jini/v17/JINI_PS2_V17'
HEADK, CROWN, CHIN, NECK0 = .88, 1.675, 1.40, 1.363        # CHIN: V16's chin height (front profile drops there); NECK0: head mesh seam on the torso
THIGHK, KNEE0, KNEE1 = .85, .50, .62                       # full thigh scale from KNEE1 up, none below KNEE0
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def head_map(P, top, zc, part):
    lift = CROWN - (CHIN + (top - CHIN) * HEADK)                 # so T(top) = CROWN
    T = lambda y: CHIN + lift + (y - CHIN) * HEADK
    # height: the neck (head mesh, NECK0 -> CHIN) and the hair hanging below the chin (its tips -> CHIN) stretch, so the seam on the torso
    # stays put and the curls still fall onto the shoulders; everything above the chin takes the full move.
    # width: only the head itself shrinks (fading in just above the chin); the neck keeps its thickness instead of turning into a stalk
    y = P[:, 1]; y0 = NECK0 if part == 'Head' else P[:, 1].min(); g = ss(y0, CHIN, y)
    k = 1 - (1 - HEADK) * (ss(CHIN - .01, CHIN + .02, y) if part == 'Head' else g); Q = P.copy()
    Q[:, 0] = P[:, 0] * k; Q[:, 2] = zc + (P[:, 2] - zc) * k; Q[:, 1] = y + (T(y) - y) * g
    return Q, lift

def thigh_map(P, N):
    Q, M = P.copy(), N.copy(); k = 1 - (1 - THIGHK) * ss(KNEE0, KNEE1, P[:, 1])
    for sg in (1, -1):
        side = P[:, 0] * sg > 0
        for y0 in np.unique(np.round(P[side, 1], 2)):                      # each leg's centre at this height (1 cm bins)
            m = side & (np.round(P[:, 1], 2) == y0); c = P[m][:, [0, 2]].mean(0)
            Q[m, 0] = c[0] + (P[m, 0] - c[0]) * k[m]; Q[m, 2] = c[1] + (P[m, 2] - c[1]) * k[m]
        M[side, 0] /= k[side]; M[side, 2] /= k[side]
    M /= np.linalg.norm(M, axis=1, keepdims=True); return Q, M

def build(suf):
    j, B = glb.load(R + SRC + suf + '.glb'); buf = bytearray(B[:j['buffers'][0]['byteLength']])
    nd = {n['name'].split('_')[1]: n for n in j['nodes'] if 'mesh' in n}
    prim = lambda n: j['meshes'][nd[n]['mesh']]['primitives'][0]
    H = glb.acc(j, buf, prim('Head')['attributes']['POSITION']).astype(float); top = H[:, 1].max(); zc = H[H[:, 1] > 1.5][:, 2].mean()
    def put(ai, V):
        a = j['accessors'][ai]; v = j['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); assert v.get('byteStride', 12) == 12
        buf[o:o + V.size * 4] = V.astype('<f4').tobytes()
        if 'min' in a: a['min'], a['max'] = V.min(0).tolist(), V.max(0).tolist()
    for part in ('Head', 'Hair'):
        at = prim(part)['attributes']; P = glb.acc(j, buf, at['POSITION']).astype(float); Q, lift = head_map(P, top, zc, part); put(at['POSITION'], Q)
    at = prim('Legs')['attributes']; P = glb.acc(j, buf, at['POSITION']).astype(float); N = glb.acc(j, buf, at['NORMAL']).astype(float); Q, M = thigh_map(P, N); put(at['POSITION'], Q); put(at['NORMAL'], M)
    for n in j['nodes']:
        if n.get('children'): n['name'] = 'Jini_PS2_V17'
    h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    while len(buf) % 4: buf.append(0)
    os.makedirs(os.path.dirname(R + DST), exist_ok=True)
    with open(R + DST + suf + '.glb', 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
    print(DST + suf + '.glb', 'crown %.3f -> %.3f  chin -> %.3f  lift %.1f cm' % (top, CROWN, CHIN + lift, lift * 100))
    return top, zc, lift

if __name__ == '__main__':
    for suf in ('_HD', ''): r = build(suf)
    top, zc, lift = r
    T = lambda p: np.array([p[0] * HEADK, CHIN + lift + (p[1] - CHIN) * HEADK, zc + (p[2] - zc) * HEADK])
    print('puff lip target (V16 0,1.4655,.0995) ->', ','.join('%.4f' % v for v in T(np.array([0, 1.4655, .0995]))))
