"""Straighten a head that was modelled shifted / turned / tilted, rigidly, so its shape is right from every angle (fix_face.py only shears the front).
usage: fix_head.py src.glb out.glb dx yaw_deg roll_deg [pitch_deg]
Head + Earrings get the full rigid move above the neck (faded in over 1.41-1.47 m); Hair gets it only in front of the ears (its back stays centred).
glTF: +Y up, +Z forward; yaw > 0 turns the face toward +X, roll > 0 lifts the -X side... see code."""
import sys, os, json, struct, numpy as np, glb
src, out = sys.argv[1:3]; dx, yaw, roll = (float(v) for v in sys.argv[3:6]); pitch = float(sys.argv[6]) if len(sys.argv) > 6 else 0
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def rot(yaw, roll, pitch):
    a, b, c = np.radians([yaw, roll, pitch])
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); Rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]]); return Rz @ Rx @ Ry
j, B = glb.load(src); buf = bytearray(B[:j['buffers'][0]['byteLength']])
nd = {n['name'].split('_')[1]: n for n in j['nodes'] if 'mesh' in n}
H = glb.acc(j, B, j['meshes'][nd['Head']['mesh']]['primitives'][0]['attributes']['POSITION']).astype(float)
s = H[np.abs(H[:, 1] - 1.57) < .03]; piv = np.array([(s[:, 0].min() + s[:, 0].max()) / 2, 1.55, (s[:, 2].min() + s[:, 2].max()) / 2])
R = rot(yaw, roll, pitch); done = set()
for part in ('Head', 'Earrings', 'Hair'):
    if part not in nd: continue
    for pr in j['meshes'][nd[part]['mesh']]['primitives']:
        for key in ('POSITION', 'NORMAL'):
            ai = pr['attributes'].get(key)
            if ai is None or ai in done: continue
            done.add(ai); A = glb.acc(j, B, ai).astype(float); P = glb.acc(j, B, pr['attributes']['POSITION']).astype(float)
            w = ss(1.41, 1.47, P[:, 1])
            if part == 'Hair' and not os.environ.get('HAIRFULL'): w = w * ss(-.02, .04, P[:, 2])     # HAIRFULL=1: the hair was modelled shifted with the head
            if key == 'POSITION': full = (A - piv) @ R.T + piv + [dx, 0, 0]
            else: full = A @ R.T
            V = A + (full - A) * w[:, None]
            if key == 'NORMAL': V /= np.linalg.norm(V, axis=1, keepdims=True)
            if key == 'POSITION' and part == 'Hair' and os.environ.get('CLAMP_IN') in nd:      # keep the moved hair inside a hood: radius from the pivot <= the hood's, minus 12 mm
                Hd = glb.acc(j, B, j['meshes'][nd[os.environ['CLAMP_IN']]['mesh']]['primitives'][0]['attributes']['POSITION']).astype(float); Hd = Hd[Hd[:, 1] > 1.45] - piv
                hr = np.linalg.norm(Hd, axis=1); hu = Hd / hr[:, None]; d = V - piv; r = np.linalg.norm(d, axis=1); u = d / r[:, None]
                near = (u @ hu.T) > np.cos(np.radians(16)); lim = np.where(near, hr[None], 9).min(1) - .012
                k = (r > lim) & (V[:, 1] > 1.45) & (lim < 8); V[k] = piv + u[k] * lim[k, None]; print('clamped', k.sum(), 'hair verts')
            ac = j['accessors'][ai]; bv = j['bufferViews'][ac['bufferView']]; o = bv.get('byteOffset', 0) + ac.get('byteOffset', 0); buf[o:o + V.size * 4] = V.astype('<f4').tobytes()
            if key == 'POSITION': ac['min'], ac['max'] = V.min(0).tolist(), V.max(0).tolist()
h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
while len(buf) % 4: buf.append(0)
with open(out, 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('pivot', piv.round(3), 'dx', dx, 'yaw', yaw, 'roll', roll, 'pitch', pitch)
