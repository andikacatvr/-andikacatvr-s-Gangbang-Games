"""Walk masks: where a fighter can stand on each map, rasterised top-down from the map GLB.
usage: bake_walk.py            (writes 24_Walk_Masks/<map>.png + walk.json, from the repo root or anywhere)
Every mask pixel is a CELL x CELL m square of floor, glTF X to the right, glTF Z downwards:
  white = floor (top surface within FLOOR_TOL of the floor height), black = blocked (anything from knee to head height: walls, props, fences),
  red = a drop (well below the floor: the subway tracks). Only the floor connected to the spawn point counts.
The game reads them in pack.mjs / main.js; a mask can be touched up by hand in any paint program (keep the three colours)."""
import json, struct, os, sys, numpy as np
from PIL import Image
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); CELL = .25
MAPS = dict(subway='08_Map_Subway/SUBWAY_MAP_V1.glb', sewer='12_Map_Sewer/SEWER_MAP_V1.glb', train='13_Map_Train/TRAIN_MAP_V1.glb', snow='14_Map_Snow/SNOW_MAP_V1.glb', church='15_Map_Church/CHURCH_MAP_V1.glb', camp='23_Map_Camp/CAMP_MAP_V1.glb')
BOX = (-40., 40., -8., 18.)                   # glTF X range, Z range searched
FLOOR = dict(sewer=None)                      # floor height override (None = measured under the spawn point)
CT = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; NC = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)
def load(p):
    b = open(p, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; return json.loads(b[20:20 + n]), b[28 + n:]
def acc(j, B, i):
    a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; d = np.dtype(CT[a['componentType']]); c = NC[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); st = v.get('byteStride', 0)
    if st and st != d.itemsize * c: return np.stack([np.frombuffer(B, d, c, o + k * st) for k in range(a['count'])])
    r = np.frombuffer(B, d, a['count'] * c, o); return r.reshape(-1, c) if c > 1 else r
def mat(n):
    if 'matrix' in n: return np.array(n['matrix'], float).reshape(4, 4).T
    M = np.eye(4); x, y, z, w = n.get('rotation', [0, 0, 0, 1])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M[:3, :3] = R * np.array(n.get('scale', [1, 1, 1])); M[:3, 3] = n.get('translation', [0, 0, 0]); return M
def tris(path):
    j, B = load(path); out = []
    def walk(i, M):
        n = j['nodes'][i]; M = M @ mat(n)
        if 'mesh' in n:
            for p in j['meshes'][n['mesh']]['primitives']:
                if p.get('mode', 4) != 4: continue
                mt = j['materials'][p['material']] if 'material' in p else {}
                if mt.get('alphaMode') == 'BLEND' and not any(k in mt.get('name', '') for k in ('glass', 'fence')): continue      # light shafts, halos, water sheets, neon: not solid
                P = acc(j, B, p['attributes']['POSITION']).astype(float); P = P @ M[:3, :3].T + M[:3, 3]
                I = acc(j, B, p['indices']).reshape(-1, 3) if 'indices' in p else np.arange(len(P)).reshape(-1, 3); out.append(P[I])
        for c in n.get('children', []): walk(c, M)
    for r in j['scenes'][j.get('scene', 0)]['nodes']: walk(r, np.eye(4))
    return np.concatenate(out)
def bake(name, path):
    T = tris(os.path.join(ROOT, path)); x0, x1, z0, z1 = BOX; W, H = int((x1 - x0) / CELL), int((z1 - z0) / CELL)
    top = np.full((H, W), -9.0); wall = np.zeros((H, W), bool)
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); L = np.linalg.norm(N, axis=1); ok = L > 1e-9; T, N, L = T[ok], N[ok], L[ok]; ny = np.abs(N[:, 1]) / L
    # 1) sample every triangle densely; points between knee and head height block, flat-ish points raise the top surface
    area = L / 2; k = np.clip(np.ceil(np.sqrt(area) / (CELL * .35)), 1, 400).astype(int)
    for n in np.unique(k):
        sel = k == n; t = T[sel]; u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1)); m = (u + v) <= 1; u, v = u[m], v[m]
        P = t[:, None, 0] + u[None, :, None] * (t[:, None, 1] - t[:, None, 0]) + v[None, :, None] * (t[:, None, 2] - t[:, None, 0])
        flat = np.broadcast_to((ny[sel] > .55)[:, None], P.shape[:2]); P = P.reshape(-1, 3); flat = flat.reshape(-1)
        ci = ((P[:, 0] - x0) / CELL).astype(int); ri = ((P[:, 2] - z0) / CELL).astype(int); inb = (ci >= 0) & (ci < W) & (ri >= 0) & (ri < H); y = P[:, 1]
        s = inb & flat & (y < 2.0); np.maximum.at(top, (ri[s], ci[s]), y[s])
        s = inb & ~flat & (y > .25) & (y < 1.7); wall[ri[s], ci[s]] = True
    # 2) classify around the floor under the spawn (glTF 0, 3.6)
    sr, sc = int((3.6 - z0) / CELL), int((0 - x0) / CELL); fl = FLOOR.get(name) if FLOOR.get(name) is not None else np.median(top[sr - 2:sr + 3, sc - 8:sc + 9])
    floor = (np.abs(top - fl) < .16) & ~wall; drop = (top < fl - .5) & ~wall
    # 3) only the floor connected to the spawn (4-neighbour flood fill)
    keep = np.zeros_like(floor); st = [(sr, sc)]; keep[sr, sc] = floor[sr, sc]
    while st:
        r, c = st.pop()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = r + dr, c + dc
            if 0 <= a < H and 0 <= b < W and floor[a, b] and not keep[a, b]: keep[a, b] = True; st.append((a, b))
    img = np.zeros((H, W, 3), np.uint8); img[keep] = 255; img[drop & ~keep] = (200, 30, 30)
    rr, cc = np.where(keep); bb = [float(x0 + cc.min() * CELL), float(x0 + (cc.max() + 1) * CELL), float(z0 + rr.min() * CELL), float(z0 + (rr.max() + 1) * CELL)]
    return img, dict(floor=float(fl), x=bb[:2], z=bb[2:], cells=int(keep.sum()))
if __name__ == '__main__':
    out = os.path.join(ROOT, '24_Walk_Masks'); os.makedirs(out, exist_ok=True); meta = dict(cell=CELL, x0=BOX[0], z0=BOX[2], maps={})
    for n, p in MAPS.items():
        if len(sys.argv) > 1 and n not in sys.argv[1:]: continue
        img, m = bake(n, p); Image.fromarray(img).save(os.path.join(out, n + '.png')); meta['maps'][n] = m; print(n, m, flush=True)
    old = os.path.join(out, 'walk.json')
    if len(sys.argv) > 1 and os.path.exists(old): o = json.load(open(old)); o['maps'].update(meta['maps']); meta = o
    json.dump(meta, open(old, 'w'), indent=1)
