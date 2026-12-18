"""Minimal GLB reader used by the rig pipeline."""
import json, struct, numpy as np
CT = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; NC = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)
def load(p):
    b = open(p, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; return json.loads(b[20:20 + n]), b[28 + n:]
def acc(j, B, i):
    a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; d = np.dtype(CT[a['componentType']]); c = NC[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); st = v.get('byteStride', 0)
    if st and st != d.itemsize * c: return np.stack([np.frombuffer(B, d, c, o + k * st) for k in range(a['count'])])
    r = np.frombuffer(B, d, a['count'] * c, o); return r.reshape(-1, c) if c > 1 else r
def comps(n, idx):
    p = np.arange(n)
    for _ in range(200):
        m = p[idx].min(1); q = p.copy()
        for k in range(3): np.minimum.at(q, idx[:, k], m)
        q = q[q]
        if (q == p).all(): break
        p = q
    return p
