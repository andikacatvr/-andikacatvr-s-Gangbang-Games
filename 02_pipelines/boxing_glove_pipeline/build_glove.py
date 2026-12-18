"""Boxing gloves (pair, separate asset): lofted PS2-style mesh + procedural texture, no reference image.
usage: build_glove.py out.glb [atlas_res]
Local space per glove, in cm: origin = wrist, z up = along the hand, f forward = back of the hand, thumb on the inner side."""
import sys, json, struct
import numpy as np, cv2
OUT = sys.argv[1]; RES = int(sys.argv[2]) if len(sys.argv) > 2 else 512
A = np.array; rng = np.random.default_rng(5); PY = lambda z: z
LEATHER, CREAM = A([158, 20, 18.]), A([206, 196, 176.])

def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def tab(x, pts):
    p = sorted(pts); return np.interp(x, [q[0] for q in p], [q[1] for q in p])
def G(x, c, s): return np.exp(-((x - c) / s) ** 2)
def unit(v): return v / np.linalg.norm(v)


# ------------------------------------------------------------------ grids
class Grid:
    """rows x cols of points + an atlas rectangle (in 1024 units) + a paint function"""
    def __init__(s, part, P, rect, paint, inward=False, uw=None, group=0, mat=0, ref=None):
        s.part, s.P, s.rect, s.paint, s.inward = part, np.asarray(P, float), rect, paint, inward
        s.group, s.mat, s.ref = group, mat, ref
        d = np.linalg.norm(np.diff(s.P, axis=1), axis=2).mean(0)
        if uw is not None: d = d * uw
        s.U = np.r_[0, np.cumsum(d)] / d.sum()
        d = np.linalg.norm(np.diff(s.P, axis=0), axis=2).mean(1)
        s.V = np.r_[0, np.cumsum(d)] / d.sum()

    def faces(s):
        r, c = s.P.shape[:2]; i = np.arange(r * c).reshape(r, c)
        a, b, d, e = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        T = np.concatenate([np.c_[a, b, d], np.c_[a, d, e]]); V = s.P.reshape(-1, 3)
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        ok = np.linalg.norm(n, axis=1) > 1e-5; T, n = T[ok], n[ok]
        if hasattr(s, 'cull'): k = ~s.cull(V[T].mean(1)); T, n = T[k], n[k]
        cen = s.P.mean(1)[T[:, 0] // c] if s.ref is None else A(s.ref)
        o = (n * (V[T].mean(1) - cen)).sum()
        if (o < 0) != s.inward: T = T[:, ::-1]
        return T

    def uv(s, pad=2.5):
        x0, y0, x1, y1 = s.rect
        u = x0 + pad + s.U * (x1 - x0 - 2 * pad); v = y0 + pad + s.V * (y1 - y0 - 2 * pad)
        r, c = s.P.shape[:2]
        return np.stack([np.tile(u, (r, 1)), np.tile(v[:, None], (1, c))], 2) / 1024

    def dense(s, res, pad=2.5, P=None):
        """3D position of every texel of the rectangle"""
        P = s.P if P is None else P
        k = res / 1024; x0, y0, x1, y1 = [int(round(q * k)) for q in s.rect]; p = pad * k
        tu = np.clip((np.arange(x1 - x0) + .5 - p) / (x1 - x0 - 2 * p), 0, 1)
        tv = np.clip((np.arange(y1 - y0) + .5 - p) / (y1 - y0 - 2 * p), 0, 1)
        ci = np.clip(np.searchsorted(s.U, tu, 'right') - 1, 0, len(s.U) - 2)
        ri = np.clip(np.searchsorted(s.V, tv, 'right') - 1, 0, len(s.V) - 2)
        fu = ((tu - s.U[ci]) / np.maximum(s.U[ci + 1] - s.U[ci], 1e-9))[None, :, None]
        fv = ((tv - s.V[ri]) / np.maximum(s.V[ri + 1] - s.V[ri], 1e-9))[:, None, None]
        g = lambda a, b: P[a][:, b]
        Q = (g(ri, ci) * (1 - fu) + g(ri, ci + 1) * fu) * (1 - fv) + (g(ri + 1, ci) * (1 - fu) + g(ri + 1, ci + 1) * fu) * fv
        uu, vv = np.meshgrid(tu, tv)
        return (x0, y0, x1, y1), dict(P=Q, x=Q[..., 0], f=Q[..., 1], z=Q[..., 2], py=PY(Q[..., 2]), u=uu, v=vv, grid=s)


grids = []
def add(*a, **k): grids.append(Grid(*a, **k)); return grids[-1]



def noise(shape, s, amp):
    n = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), max(s * RES / 1024, .35)); return n / (n.std() + 1e-6) * amp
def seam(c, d, w=.10): return c * (1 - .50 * G(d, 0, w) + .16 * (G(d, 2.6 * w, w) + G(d, -2.6 * w, w)))[..., None]
def worn(sh, base, amt=1):
    n = noise(sh, 26, 1) + noise(sh, 9, .6); c = base * (1 + .07 * n + .035 * noise(sh, 1.6, 1))[..., None]
    sc = ss(2.0, 3.4, noise(sh, 5, 1) + .5 * noise(sh, 2, 1)) * amt; return c * (1 - .30 * sc)[..., None] + A([120, 84, 74.]) * (.30 * sc)[..., None]

N = 16; psi = np.linspace(-np.pi, np.pi, N + 1)                                    # 0 = back of the hand (+f), seam on the palm
def loft(T, p=2.2):
    """z, centre x, centre f, half width, front depth, back depth, tilt (z change per cm of f)"""
    R = []
    for z, cx, cf, w, df, db, tl in T:
        c, s = np.cos(psi), np.sin(psi); e = 2 / p; x = cx + w * np.sign(s) * np.abs(s) ** e; f = np.sign(c) * np.abs(c) ** e * np.where(c > 0, df, db)
        R.append(np.stack([x, cf + f, z + tl * f], -1))
    R = A(R); R[:, -1] = R[:, 0]; return R
BODY = [(-.8, 0, 0, 4.35, 3.9, 3.8, 0), (.6, 0, .1, 4.7, 4.3, 4.0, 0), (2.6, 0, .3, 5.4, 5.0, 4.3, 0), (5, 0, .4, 6.2, 5.6, 4.6, 0), (7.6, 0, .3, 6.75, 6.0, 4.9, 0), (10.2, 0, 0, 6.9, 6.0, 5.2, -.03),
        (12.6, 0, -.5, 6.6, 5.5, 5.3, -.06), (14.6, 0, -1.1, 5.8, 4.6, 4.9, -.08), (16.1, 0, -1.8, 4.5, 3.4, 3.8, -.08), (17.0, 0, -2.4, 2.6, 2.0, 2.3, -.05), (17.25, 0, -2.6, 0, 0, 0, 0)]
FOLD = [(15.6, 0, -4.2, 0, 0, 0, 0), (15.3, 0, -4.3, 3.2, 1.6, 1.5, 0), (14.3, 0, -4.6, 5.0, 2.4, 2.6, 0), (12.4, 0, -4.9, 5.9, 2.8, 3.3, 0), (10.2, 0, -4.9, 6.0, 2.8, 3.4, 0), (8.2, 0, -4.6, 5.6, 2.6, 2.9, 0), (6.9, 0, -4.2, 4.6, 2.2, 1.9, 0), (6.3, 0, -3.8, 0, 0, 0, 0)]
CUFF = [(-9.2, 0, 0, 4.75, 4.35, 4.25, 0), (-8.9, 0, 0, 5.0, 4.6, 4.5, 0), (-8.2, 0, 0, 4.95, 4.55, 4.45, 0), (-5.6, 0, 0, 4.8, 4.4, 4.3, 0), (-2.4, 0, 0, 4.6, 4.2, 4.1, 0), (-.5, 0, 0, 4.65, 4.25, 4.15, 0), (-.1, 0, 0, 4.4, 4.0, 3.9, 0)]
def thumb():
    C = A([[4.0, -.6, .6], [5.5, -1.3, 2.4], [6.9, -2.4, 4.8], [7.3, -3.5, 7.4], [6.8, -4.5, 9.6], [5.9, -5.2, 11.1]]); rad = [1.6, 2.2, 2.5, 2.45, 2.1, 1.25]; b = np.linspace(0, 2 * np.pi, 11); R = []
    for i, p in enumerate(C):
        T = unit(C[min(i + 1, 5)] - C[max(i - 1, 0)]); e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2); R.append(p + rad[i] * (np.cos(b)[:, None] * e1 + np.sin(b)[:, None] * e2))
    R.append(np.tile(C[-1] + unit(C[-1] - C[-2]) * .75, (11, 1))); return A(R)

def paint_body(d):
    x, f, z = d['x'], d['f'], d['z']; sh = x.shape; c = worn(sh, LEATHER, .5 + .9 * G(z, 12, 3.2) * (f > 0))
    c = c * (1 + .20 * G(z, 10.8, 3.4) * ss(0, 5, f) - .30 * ss(2.2, -.6, z) - .34 * ss(-1.5, -4.2, f) * ss(15, 12, z))[..., None]          # soft bake: light on the knuckles, dark by the wrist and fold
    c = seam(c, np.where(f > 0, z - 4.2 - .05 * x ** 2, 9)); c = seam(c, np.where(z > 4.2, np.abs(x) - 5.6, 9))
    w = G(z, 1.6, .30) + G(z, 2.7, .22); return c * (1 - .16 * w * np.abs(np.sin(x * 1.4)))[..., None]                                         # wrinkles at the wrist
def paint_fold(d):
    x, f, z = d['x'], d['f'], d['z']; c = worn(x.shape, LEATHER * .93, .5); c = seam(c, z - 10.4 - .03 * x ** 2); return c * (1 - .42 * ss(8.2, 6.4, z) + .10 * G(z, 12.6, 1.5))[..., None]
def paint_thumb(d):
    v = d['v']; c = worn(v.shape, LEATHER, .8); s = np.abs(((d['u'] - .25 + .5) % 1) - .5) * 14; return seam(c, s) * (1 - .40 * ss(.28, .05, v) + .10 * G(v, .62, .14))[..., None]
def paint_cuff(d):
    x, f, z, u, v = d['x'], d['f'], d['z'], d['u'], d['v']; sh = x.shape; c = worn(sh, CREAM, .9) * (1 - .12 * ss(-2.2, -.4, z))[..., None]
    trim = (z < -8.15) | (z > -.75); c = np.where(trim[..., None], worn(sh, LEATHER * .72, .4), c); c = seam(c, z + 8.1, .07); return seam(c, z + .8, .07)
def paint_strap(d):
    u, v = d['u'], d['v']; c = worn(u.shape, LEATHER * .86, .6); e = np.minimum(v, 1 - v) * 3.6; st = (np.abs(e - .35) < .06) & (np.sin(u * 190) > -.2); c[st] = c[st] * .5 + 92
    pad = (np.abs(u - .60) < .012); c = np.where(pad[..., None], c * .35, c); return c * (1 - .35 * ss(.12, 0, e))[..., None]
def paint_dark(d): return A([34, 27, 25.]) + noise(d['x'].shape, 3, 2)[..., None]

for sg, part in ((-1, 'Glove_Right'), (1, 'Glove_Left')):                            # image-left (-x) = the character's right hand
    m = A([-sg, 1, 1])                                                              # thumb points to the body centre
    add(part, loft(BODY) * m, (0, 0, 640, 576), paint_body, group=1); add(part, loft(FOLD, 2.4) * m, (640, 0, 1024, 320), paint_fold, group=2)
    add(part, thumb() * m, (640, 320, 1024, 576), paint_thumb, group=3)
    cf = loft(CUFF); add(part, cf * m, (0, 576, 1024, 832), paint_cuff, group=4)
    st = loft([(-6.5, 0, 0, 4.8, 4.4, 4.3, 0), (-6.4, 0, 0, 5.12, 4.72, 4.62, 0), (-3.0, 0, 0, 4.92, 4.52, 4.42, 0), (-2.9, 0, 0, 4.6, 4.2, 4.1, 0)]); add(part, st * m, (0, 832, 1024, 944), paint_strap, group=5)
    e = cf[0]; add(part, A([e, e * A([.90, .90, 1]), e * A([.84, .84, 1]) + A([0, 0, 6.]), np.tile(A([0, 0, -2.]), (N + 1, 1))]) * m, (0, 944, 1024, 1024), paint_dark, inward=True, group=6)

# ------------------------------------------------------------------ bake
atlas = np.zeros((RES, RES, 4), np.float32); atlas[..., :3] = LEATHER; atlas[..., 3] = 255; done = set()
for g in grids:
    if g.rect in done: continue
    done.add(g.rect); (x0, y0, x1, y1), d = g.dense(RES)
    c = np.asarray(g.paint(d), np.float32); atlas[y0:y1, x0:x1, :c.shape[-1]] = c
atlas = np.clip(atlas, 0, 255).astype(np.uint8)
png = OUT.replace('.glb', '_texture.png'); cv2.imwrite(png, cv2.cvtColor(atlas, cv2.COLOR_RGBA2BGRA))

# ------------------------------------------------------------------ glb
buf = bytearray(); views, accs, meshes, nodes = [], [], [], []; total = 0
def push(a, target, typ, ct, mm=False):
    while len(buf) % 4: buf.append(0)
    views.append(dict(buffer=0, byteOffset=len(buf), byteLength=a.nbytes, target=target)); buf.extend(a.tobytes())
    ac = dict(bufferView=len(views) - 1, componentType=ct, count=a.size if typ == 'SCALAR' else len(a), type=typ)
    if mm: ac['min'], ac['max'] = a.min(0).tolist(), a.max(0).tolist()
    accs.append(ac); return len(accs) - 1
for name in ['Glove_Right', 'Glove_Left']:
    Ps, UVs, Ts, Ks, n0 = [], [], [], [], 0
    for g in [g for g in grids if g.part == name]:
        P = g.P.reshape(-1, 3); Ps.append(P); UVs.append(g.uv().reshape(-1, 2)); Ts.append(g.faces() + n0); Ks.append(np.full(len(P), g.group)); n0 += len(P); mat = g.mat
    P, UV, T, K = np.concatenate(Ps), np.concatenate(UVs), np.concatenate(Ts), np.concatenate(Ks)
    # smooth normals, welded by position inside a smoothing group (no visible UV seams)
    inv = np.unique(np.c_[np.round(P, 2), K], axis=0, return_inverse=True)[1].ravel()
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N = np.zeros((inv.max() + 1, 3))
    for j in range(3): np.add.at(N, inv[T[:, j]], fn)
    N = N[inv]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    _, first, back = np.unique(np.c_[np.round(P, 3), np.round(UV, 5), K], axis=0, return_index=True, return_inverse=True); T = back.ravel()[T]
    used = np.unique(T); rm = np.full(len(first), -1); rm[used] = np.arange(len(used)); T = rm[T]; sel = first[used]
    P, N, UV = P[sel], N[sel], UV[sel]; N[np.linalg.norm(N, axis=1) < .5] = [0, 0, 1]
    # (x, f, z) -> glTF (x, z, f) swaps two axes, so reverse the winding
    T = T[:, ::-1]; gl = lambda a: np.ascontiguousarray(a[:, [0, 2, 1]].astype('<f4')); total += len(T)
    at = dict(POSITION=push(gl(P / 100), 34962, 'VEC3', 5126, True), NORMAL=push(gl(N), 34962, 'VEC3', 5126), TEXCOORD_0=push(UV.astype('<f4'), 34962, 'VEC2', 5126))
    meshes.append(dict(name=name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name=name, mesh=len(meshes) - 1, translation=[.12 if name == 'Glove_Left' else -.12, 0, 0]))      # 24 cm apart for viewing; the mesh origin is the wrist; print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Boxing_Gloves', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_glove'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Glove_Leather')], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
