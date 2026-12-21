"""Jini, skin 2 ("All Black"): black fitted collared shirt with long sleeves and a peplum hem, black wide-leg jeans with the light
blue embroidery on the right thigh, white low sneakers.  Reference: Characters_Female/11_Version_Jini/references/skin2_front.png
usage (repo root): python 02_pipelines/jini_pipeline/build_jini_skin2.py [ref.png]
Head, hair, hands and the bare torso (under the V neck) are V18's, unchanged, so she is the same person; everything she wears is
rebuilt: lofted rings (PS2/PS3 style, ~3k triangles for the outfit) with painted textures in a new lower half of the atlas
(top half = V18's atlas as it was). Part names follow the rig pipeline's rules: Shirt (torso), Arms (sleeves), Jeans, Sneakers.
Space: metres, y up, she faces +z, her left is +x."""
import sys, os, json, struct, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rig_pipeline')); import glb
R = os.path.join(os.path.dirname(__file__), '..', '..') + '/'
SRC = R + 'Characters_Female/11_Version_Jini/v18/JINI_PS2_V18_HD.glb'
REF = sys.argv[1] if len(sys.argv) > 1 else R + 'Characters_Female/11_Version_Jini/references/skin2_front.png'
OUT = R + 'Characters_Female/11_Version_Jini/skin2/JINI_SKIN2_PS2_V1_HD.glb'
AW, AH = 2048, 2048; rng = np.random.default_rng(7)
def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

# ------------------------------------------------------------------ V18 parts kept as they are
j, B = glb.load(SRC); B = bytes(B[:j['buffers'][0]['byteLength']])
old = {}
for n in j['nodes']:
    if 'mesh' not in n: continue
    p = j['meshes'][n['mesh']]['primitives'][0]; a = p['attributes']
    old[n['name'].split('_')[1]] = dict(P=glb.acc(j, B, a['POSITION']).astype(float), N=glb.acc(j, B, a['NORMAL']).astype(float), U=glb.acc(j, B, a['TEXCOORD_0']).astype(float),
                                       I=glb.acc(j, B, p['indices']).reshape(-1, 3).astype(int), mat=p.get('material', 0))
iv = j['bufferViews'][j['images'][0]['bufferView']]; atlas0 = cv2.imdecode(np.frombuffer(B[iv.get('byteOffset', 0):iv.get('byteOffset', 0) + iv['byteLength']], np.uint8), -1)   # BGRA 2048x1024

# ------------------------------------------------------------------ geometry helpers
def loft(rings, u0, u1, v0, v1, cap_v=None):
    """rings: list of (n+1, 3) arrays (last point = first, for the UV seam), top to bottom. UV: u across the ring, v down the rings (atlas px)."""
    n = len(rings[0]); m = len(rings); P = np.concatenate(rings); U = np.zeros((m * n, 2)); I = []
    for r in range(m):
        U[r * n:(r + 1) * n, 0] = u0 + (u1 - u0) * np.arange(n) / (n - 1); U[r * n:(r + 1) * n, 1] = v0 + (v1 - v0) * r / (m - 1)
    for r in range(m - 1):
        for k in range(n - 1):
            a, b, c, d = r * n + k, r * n + k + 1, (r + 1) * n + k, (r + 1) * n + k + 1; I += [(a, c, b), (b, c, d)]
    return P, U, np.array(I)
def ring(c, ax, az, n=24, front=1.0, back=1.0, rot=0.0):
    """horizontal ellipse ring at centre c: half width ax, half depth az (front / back scaled), theta 0 = front (+z)."""
    t = np.linspace(-np.pi, np.pi, n + 1) + rot; z = np.cos(t); zz = np.where(z > 0, z * front, z * back)
    return np.c_[c[0] + ax * np.sin(t), np.full(n + 1, c[1]), c[2] + az * zz]
def normals(P, I):
    N = np.zeros_like(P); f = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    for k in range(3): np.add.at(N, I[:, k], f)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)
def weld(P, N):   # same position on a UV seam: average the normals so the seam does not show in the light
    key = np.round(P / 1e-5).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); S = np.zeros((inv.max() + 1, 3)); np.add.at(S, inv, N)
    S = S[inv]; return S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)

parts = {}   # name -> P, U (atlas px), I
# ---- shirt: rings from her measured shape (V18's shirt, read with the ruffles left out), plus 1.2 cm of cloth, then a peplum
#        y      half width  back   front
SHIRT = [(1.400, .075, -.075, .020), (1.370, .130, -.085, .045), (1.340, .128, -.088, .075), (1.300, .122, -.085, .085), (1.260, .116, -.078, .105), (1.220, .112, -.074, .108),
         (1.180, .104, -.066, .095), (1.130, .100, -.062, .082), (1.080, .104, -.068, .084), (1.045, .112, -.080, .090),
         (1.000, .135, -.095, .104), (.955, .153, -.105, .114), (.925, .165, -.111, .120)]   # last three: the peplum flaring over the hips
CL = .012; rings = [ring([0, y, 0], x + CL, 1, n=24, front=f + CL, back=-b + CL) for y, x, b, f in SHIRT]
P, U, I = loft(rings, 0, 1024, 0, 512)
parts['Shirt'] = [P, U, I]                                                     # buttoned up to the collar, as in the picture
# ---- collar: a band round the back of the neck folding outward, and two flat points lying on the chest
NK = old['Head']['P']; nk = NK[NK[:, 1] < 1.40]; nc = np.array([0, 1.40, nk[:, 2].mean()]); nr = np.hypot(*(nk - nc)[:, [0, 2]].T).mean() + .016
tc = np.linspace(.55, 2 * np.pi - .55, 19)
band = lambda y, rr: np.c_[nc[0] + rr * np.sin(tc), np.full(len(tc), y), nc[2] + rr * np.cos(tc)]
cP, cU, cI = loft([band(1.418, nr), band(1.398, nr + .014), band(1.380, nr + .040)], 1536, 1792, 0, 128)
fz = lambda y: np.interp(y, [1.30, 1.34, 1.37, 1.40], [.097, .087, .057, .032]) + .007   # the shirt's front surface, plus a little
flaps = []
for sg in (1, -1):
    a = np.array([sg * nr * np.sin(.55), 1.414, nc[2] + nr * np.cos(.55)]); b = np.array([sg * .092, 1.375, fz(1.375) - .02]); tip = np.array([sg * .040, 1.318, fz(1.318)]); inner = np.array([sg * .012, 1.372, fz(1.372)])
    flaps.append([a, b, tip, inner])
F = np.array(flaps).reshape(-1, 3); n0 = len(cP); cP = np.r_[cP, F]; cU = np.r_[cU, np.tile([[1550, 140], [1780, 140], [1780, 250], [1550, 250]], (2, 1))]
cI = np.r_[cI, [[n0, n0 + 1, n0 + 2], [n0, n0 + 2, n0 + 3], [n0 + 4, n0 + 6, n0 + 5], [n0 + 4, n0 + 7, n0 + 6]]]
parts['Collar'] = [cP, cU, cI]
# ---- sleeves: V18's bare arms pushed out 1.3 cm about each arm's own axis; cylindrical UV round that axis
A = old['Arms']; P = A['P'].copy(); U = np.zeros((len(P), 2))
for sg in (1, -1):
    m = P[:, 0] * sg > 0; Q = P[m]; S = np.array([sg * .145, 1.345, -.018]); hw = old['Hands']['P']; hw = hw[(hw[:, 0] * sg > 0) & (hw[:, 1] > .93)].mean(0)
    ax = (hw - S) / np.linalg.norm(hw - S); u = (Q - S) @ ax; foot = S + np.outer(u, ax); d = Q - foot; rr = np.linalg.norm(d, axis=1, keepdims=True)
    cuff = ss(.0, .05, u) * ss(np.ptp(u) + .01, np.ptp(u) - .03, u)           # not where the sleeve meets the shirt, a little more at the cuff
    Q = foot + d / (rr + 1e-9) * (rr + .010 + .006 * (1 - cuff)[:, None] * (u > .2)[:, None]); P[m] = Q
    e1 = np.cross(ax, [0, 0, 1]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1); ang = np.arctan2(d @ e1, d @ e2)
    U[m, 0] = (1024 if sg > 0 else 1280) + (ang + np.pi) / (2 * np.pi) * 256; U[m, 1] = np.clip(u / (u.max() + 1e-6), 0, 1) * 512
parts['Arms'] = [P, U, A['I']]
# ---- jeans: a pelvis loft and two wide legs that hang straight from the hips
pel = [ring([0, 1.035, .004], .128, .084, front=1.0, back=.95), ring([0, .99, .002], .134, .088), ring([0, .94, 0], .142, .091), ring([0, .895, -.003], .144, .092)]   # ends where the legs take over: no step at the hips
parts['Pelvis'] = loft(pel, 1024, 1536, 512, 768)
LEG = [(.93, .070, .003, .078), (.86, .078, .004, .084), (.78, .080, .0, .086), (.66, .085, -.006, .086), (.52, .092, -.014, .088), (.40, .098, -.022, .092), (.27, .104, -.030, .097), (.15, .108, -.036, .101), (.06, .110, -.040, .104), (.03, .110, -.040, .105)]   # y, centre x, centre z, radius: wide and straight
for sg, nm, u0 in ((1, 'JeansL', 0), (-1, 'JeansR', 512)):
    rs = [ring([sg * x, y, z], r, r * .96, n=20) for y, x, z, r in LEG]
    parts[nm] = loft(rs, u0, u0 + 512, 512, 1024)
# ---- sneakers: V18's boots below the shaft (the foot), whitened; the jeans' hem hides the cut
Bo = old['Boots']; keep = Bo['P'][Bo['I']][:, :, 1].max(1) < .125; I = Bo['I'][keep]; used = np.unique(I); remap = -np.ones(len(Bo['P']), int); remap[used] = np.arange(len(used))
P = Bo['P'][used].copy(); I = remap[I]; U = np.zeros((len(P), 2))
for sg in (1, -1):
    m = P[:, 0] * sg > 0; c = P[m].mean(0); ang = np.arctan2(P[m, 0] - c[0], P[m, 2] - c[2]); U[m, 0] = 1536 + (ang + np.pi) / (2 * np.pi) * 512; U[m, 1] = 512 + np.clip(1 - P[m, 1] / .125, 0, 1) * 256
parts['Sneakers'] = [P, U, I]

# ------------------------------------------------------------------ textures (lower half of the atlas, painted)
def noise(h, w, s, oct=4):
    out = np.zeros((h, w), np.float32); amp = 1.0
    for o in range(oct):
        g = rng.standard_normal((max(2, h // (s >> o or 1)), max(2, w // (s >> o or 1)))).astype(np.float32); out += cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) * amp; amp *= .5
    return out / 1.9
TX = np.zeros((1024, 2048, 3), np.float32)
def fabric(h, w, base, grain=7.0, folds=0.0):
    t = np.ones((h, w, 3), np.float32) * np.array(base, np.float32); n = noise(h, w, 64) * grain + noise(h, w, 8, 2) * grain * .5
    if folds: n += cv2.GaussianBlur(np.sin(np.linspace(0, 40, w))[None, :].repeat(h, 0).astype(np.float32) * noise(h, w, 128, 2), (0, 0), 3) * folds
    return np.clip(t + n[..., None], 0, 255)
# shirt: black, a button placket down the front (u = .5), darts, darker under the arms and at the peplum seam
sh = fabric(512, 1024, (24, 23, 26), 6, 5); u = np.arange(1024)
for x0 in (512,): sh[:, x0 - 3:x0 + 3] *= .7; sh[:, x0 + 10:x0 + 12] *= .75
for k in range(6):                                                               # buttons
    yb = 60 + k * 52; cv2.circle(sh, (518, yb), 6, (12, 12, 14), -1); cv2.circle(sh, (517, yb - 1), 3, (40, 40, 44), -1)
for xs in (256, 768): sh[:, xs - 1:xs + 1] *= .75                               # side seams
sh[380:386] *= .6                                                                # waist seam above the peplum
TX[0:512, 0:1024] = sh
sl = fabric(512, 512, (24, 23, 26), 6, 3); sl[470:478] *= .65; sl[478:] *= .9; TX[0:512, 1024:1536] = sl           # sleeves, cuff seam near the wrist
cl = fabric(256, 256, (20, 20, 23), 4); cl[124:132] *= .55; cl[244:252] *= .6; TX[0:256, 1536:1792] = cl             # collar, edge stitching
# jeans: black denim, twill, a lighter wash on the thighs and knees, side seams, hem
def denim(h, w):
    t = fabric(h, w, (30, 30, 35), 7); yy, xx = np.mgrid[0:h, 0:w]; tw = ((xx + yy) % 6 < 2) * 5.0; t += tw[..., None]
    wash = noise(h, w, 96, 2) * 6 + 10 * np.exp(-((xx - w / 2) / (w * .16)) ** 2) * (ss(0, 160, yy) * ss(330, 220, yy))   # faded front
    t += wash[..., None] * np.array([.9, .95, 1.1]); t[:, [w // 4 - 1, w // 4, 3 * w // 4, 3 * w // 4 + 1]] *= .7; t[h - 14:] *= .8
    return np.clip(t, 0, 255)
for x0 in (0, 512): TX[512:1024, x0:x0 + 512] = denim(512, 512)
pv = denim(256, 512); pv[0:16] *= .75; [cv2.rectangle(pv, (x, 0), (x + 10, 30), (18, 18, 20), -1) for x in (120, 250, 380)]   # waistband, belt loops
cv2.line(pv, (256, 16), (256, 200), (18, 18, 22), 2); TX[512:768, 1024:1536] = pv                                         # fly
# embroidery, lifted from the reference picture: light blue strokes, onto the front of the right thigh
ref = cv2.imread(REF); emb = ref[617:732, 437:549].astype(np.float32); lum = emb.mean(2); bg = cv2.GaussianBlur(lum, (0, 0), 9)
mask = np.clip((lum - bg - 4) / 22, 0, 1) * (emb[..., 0] > emb[..., 2] - 4)   # brighter than the denim round it, and blue-ish
EW, EH = 130, 90; emb = cv2.resize(emb, (EW, EH)); mask = cv2.resize(mask, (EW, EH))[..., None]
x0, y0 = 512 + 256 - 30 - EW // 2, 512 + 20                                         # right leg (her right = -x), front, upper thigh
TX[y0:y0 + EH, x0:x0 + EW] = TX[y0:y0 + EH, x0:x0 + EW] * (1 - mask) + np.maximum(emb[..., ::-1] * 1.15, 0) * mask
# sneakers: white leather, grey sole band at the bottom, laces on top at the front
sn = fabric(256, 512, (226, 226, 222), 5); vv = np.arange(256)[:, None]; sn[200:] = fabric(56, 512, (190, 190, 186), 4); sn[196:200] *= .8
for k in range(5): cv2.line(sn, (236, 40 + k * 16), (276, 40 + k * 16), (205, 205, 200), 3)
sn[:12] *= .85; TX[512:768, 1536:2048] = sn
TXb = cv2.cvtColor(np.clip(TX, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
atlas = np.zeros((AH, AW, 4), np.uint8); atlas[:1024] = atlas0; atlas[1024:, :, :3] = TXb; atlas[1024:, :, 3] = 255

# ------------------------------------------------------------------ assemble: old parts squeeze into the top half, new into the bottom
out = []
for n in ('Head', 'Hair', 'Hands', 'Torso'):
    o = old[n]; U = o['U'].copy(); U[:, 1] *= .5; out.append((n, o['P'], o['N'], U, o['I'], o['mat']))
merge = {'Shirt': ['Shirt', 'Collar'], 'Jeans': ['Pelvis', 'JeansL', 'JeansR'], 'Arms': ['Arms'], 'Sneakers': ['Sneakers']}
for n, lst in merge.items():
    Ps, Us, Is, off = [], [], [], 0
    for k in lst: P, U, I = parts[k]; Ps.append(P); Us.append(U); Is.append(I + off); off += len(P)
    P, U, I = np.concatenate(Ps), np.concatenate(Us), np.concatenate(Is); N = weld(P, normals(P, I))
    U = np.c_[U[:, 0] / AW, (1024 + U[:, 1]) / AH]; out.append((n, P, N, U, I, 0))
order = ['Head', 'Hair', 'Shirt', 'Torso', 'Arms', 'Hands', 'Jeans', 'Sneakers']; out.sort(key=lambda x: order.index(x[0]))

# ------------------------------------------------------------------ write the GLB
buf = bytearray(); views, accs, meshes, nodes = [], [], [], []
def add(arr, target=None, minmax=False):
    while len(buf) % 4: buf.append(0)
    a = np.ascontiguousarray(arr); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=a.nbytes, **({'target': target} if target else {}))); buf.extend(a.tobytes())
    ct = 5125 if a.dtype == np.uint32 else 5126; tp = 'SCALAR' if a.ndim == 1 else {2: 'VEC2', 3: 'VEC3'}[a.shape[1]]
    acc = dict(bufferView=len(views) - 1, componentType=ct, count=len(a), type=tp)
    if minmax: acc['min'] = a.min(0).tolist(); acc['max'] = a.max(0).tolist()
    accs.append(acc); return len(accs) - 1
for n, P, N, U, I, mat in out:
    pa = add(P.astype('<f4'), 34962, True); na = add(N.astype('<f4'), 34962); ua = add(U.astype('<f4'), 34962); ia = add(I.astype('<u4').ravel(), 34963)
    meshes.append(dict(name='Jini_' + n, primitives=[dict(attributes=dict(POSITION=pa, NORMAL=na, TEXCOORD_0=ua), indices=ia, material=mat)])); nodes.append(dict(name='Jini_' + n, mesh=len(meshes) - 1))
ok, png = cv2.imencode('.png', atlas); png = png.tobytes()
while len(buf) % 4: buf.append(0)
views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(png))); buf.extend(png)
nodes.append(dict(name='Jini', children=list(range(len(meshes)))))
J = dict(asset=dict(version='2.0', generator='build_jini_skin2.py'), scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views,
         buffers=[dict(byteLength=len(buf))], materials=j['materials'], textures=j['textures'], samplers=j['samplers'], images=[dict(bufferView=len(views) - 1, mimeType='image/png')], extensionsUsed=j.get('extensionsUsed', []))
js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); buf += b'\0' * (-len(buf) % 4)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print(OUT, sum(len(o[4]) for o in out), 'triangles,', os.path.getsize(OUT) // 1024, 'KB')
