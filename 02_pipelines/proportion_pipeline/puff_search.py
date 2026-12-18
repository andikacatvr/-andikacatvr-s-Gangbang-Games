"""Re-find Jini's puff hand target (moves.puff rh) so the cigarette touches the lips at the same spot of the face as before the head change.
usage (from rig_pipeline): python ../proportion_pipeline/puff_search.py OLD_HD.glb NEW_HD.glb"""
import sys, numpy as np, rig, moves
sys.path.insert(0, '../proportion_pipeline'); import fix_proportions as fp
A = np.array
def cig(ch, p):
    q, h = rig.solve(ch, p); R, X = rig.world(ch, q, h); hp = ch.part('Hands')[0]; m = np.isin(hp['c'], list(ch.props)); V = hp['P'][m]
    return (V - ch.J['Fingers1_R']) @ R['Fingers1_R'].T + X['Fingers1_R'], R, X

old, new = rig.Char(sys.argv[1], 'Jini'), rig.Char(sys.argv[2], 'Jini')
p0 = moves.puff(moves.STAND)
V, R, X = cig(old, p0)
loc = (V - X['Head']) @ R['Head']                                               # head-local, = rest offset from the head joint
d = np.linalg.norm(loc + old.J['Head'] - A([0, 1.49, .09]), axis=1); tip = V[np.argmin(np.linalg.norm(V - (X['Head'] + R['Head'] @ A([0, .0, .09])), axis=1))]
lip = loc[np.argmin(np.linalg.norm(V - tip, axis=1))] + old.J['Head']           # rest-space point on the lips
zc = old.part('Head')[0]['P']; zc = zc[zc[:, 1] > 1.5][:, 2].mean(); C, TOP, K = 1.40, 1.698, fp.HEADK; lift = (1 - K) * (TOP - C)
lip2 = A([lip[0] * K, C + lift + (lip[1] - C) * K, zc + (lip[2] - zc) * K])
print('lip rest old', lip.round(4), '-> new', lip2.round(4))
def err(rh):
    p = dict(p0); p['rh'] = tuple(rh); V, R, X = cig(new, p); t = X['Head'] + R['Head'] @ (lip2 - new.J['Head']); return np.min(np.linalg.norm(V - t, axis=1))
def minimize(f, x):                                                              # pattern search (no scipy here)
    x = A(x, float); fx = f(x); h = .01
    while h > 2e-5:
        better = False
        for i in range(3):
            for sg in (1, -1):
                y = x.copy(); y[i] += sg * h; fy = f(y)
                if fy < fx: x, fx, better = y, fy, True
        if not better: h /= 2
    class Rr: pass
    r = Rr(); r.x, r.fun = x, fx; return r
r = minimize(err, A(p0['rh']))
print('old rh', p0['rh'], 'err old-model', round(err(A(p0['rh'])) * 100, 2), 'cm -> new rh', tuple(np.round(r.x, 4)), 'err', round(r.fun * 100, 3), 'cm')
