"""Lee V1 (third male fighter): Japanese delinquent in a black gakuran. Tall spiky black hair with a few strands over the brow, a scowl, a silver
stud in his right ear and a cross on a chain; black stand-collar school jacket worn open, six silver buttons down its right front, cut at the hip;
a dark pinstriped shirt under it, untucked to the belt; very wide black trousers pooling over chunky black shoes.
Same grid pipeline as Lucius / Mikell, the cast's 1.70 m frame + rig proportions, so rig_pipeline/rig.py rules apply:
  Head (face, neck, ears), Hair (shell + spike cards, one alpha-masked material), Jacket (body + stand collar + buttons + two sleeves), Shirt,
  Hands, Belt, Pants (hip piece + one tube per leg), Shoes.
prep_lee.py makes the frames: Lee_fb.png (front), Lee_bk.png (back, figure's left on the image left), Lee_face.png (the face close-up, levelled
and laid over the frame). Black clothes on a dark grey backdrop: shapes are measured tables, the photos are paint.
usage: build_lee.py Lee_fb.png out.glb [atlas_res]
Work space: x = image right (= the figure's left), f = forward, z = up, all in cm. 1 frame pixel = PX cm."""
import sys, os, json, struct
import numpy as np, cv2
REF, OUT = sys.argv[1:3]
RES = int(sys.argv[3]) if len(sys.argv) > 3 else 512
BOT, CHIN = 1868, 275
PX = 169.85 / (BOT - 44)
Z = lambda py: (BOT - np.asarray(py, float)) * PX
PY = lambda z: BOT - np.asarray(z, float) / PX
A = np.array
rng = np.random.default_rng(26)
rd = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32)
img = rd(REF); bk = rd(REF.replace('_fb.png', '_bk.png')); FC_ = rd(REF.replace('_fb.png', '_face.png'))
fmask = cv2.imread(REF.replace('Lee_fb.png', 'mask_face.png'), 0) > 0
H, W = img.shape[:2]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
lum = img.mean(2)
ENV = lambda k, d: float(os.environ.get(k, d))
CX = BCX = 540.0                                                              # prep_lee.py puts both views' centre lines on x 540


def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def tab(x, pts):
    p = sorted(pts); return np.interp(x, [q[0] for q in p], [q[1] for q in p])
def G(x, c, s): return np.exp(-((x - c) / s) ** 2)
def unit(v): return v / np.linalg.norm(v)
def noise(shape, sx, sy, amp):
    n = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), sigmaX=max(sx, .3), sigmaY=max(sy, .3)); return n / (n.std() + 1e-6) * amp
def sample(L, px, py):
    px, py = np.broadcast_arrays(np.asarray(px, np.float32), np.asarray(py, np.float32))
    return cv2.remap(L, px.copy(), py.copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def fill_on(src, valid, soft=1.5):
    _, lab = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.nonzero(valid); lut = np.zeros((lab.max() + 1, 3), np.float32); lut[lab[yy, xx]] = src[yy, xx]
    return np.where(valid[..., None], src, cv2.GaussianBlur(lut[lab], (0, 0), soft * 3)).astype(np.float32)
ker = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
def poly(pts, grow=0, shape=None):
    m = np.zeros(shape or (H, W), np.uint8); cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    if grow > 0: m = cv2.dilate(m, ker(2 * grow + 1))
    if grow < 0: m = cv2.erode(m, ker(-2 * grow + 1))
    return m > 0
# the front render's pixels (lee.png, 1080 x 1920) -> frame pixels: the scale prep_lee.py used (chin y 350 -> 275, soles y 1822 -> 1868, centre x 504 -> 540)
_s2 = (1868 - 275) / (1822 - 350)
def cu2f(x, y): return (540 + (x - 504) * _s2, 275 + (y - 350) * _s2)


# ------------------------------------------------------------------ grids
class Grid:
    def __init__(s, part, P, rect, paint, inward=False, uw=None, group=0, mat=0, ref=None):
        s.part, s.P, s.rect, s.paint, s.inward = part, np.asarray(P, float), rect, paint, inward
        s.group, s.mat, s.ref = group, mat, ref
        d = np.linalg.norm(np.diff(s.P, axis=1), axis=2).mean(0)
        if uw is not None: d = d * uw
        s.U = np.r_[0, np.cumsum(d)] / max(d.sum(), 1e-9)
        d = np.linalg.norm(np.diff(s.P, axis=0), axis=2).mean(1)
        s.V = np.r_[0, np.cumsum(d)] / max(d.sum(), 1e-9)
    def faces(s):
        r, c = s.P.shape[:2]; i = np.arange(r * c).reshape(r, c)
        a, b, d, e = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        T = np.concatenate([np.c_[a, b, d], np.c_[a, d, e]]); V = s.P.reshape(-1, 3)
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        ok = np.linalg.norm(n, axis=1) > 1e-5; T, n = T[ok], n[ok]
        cen = s.P.mean(1)[T[:, 0] // c] if s.ref is None else A(s.ref)
        o = (n * (V[T].mean(1) - cen)).sum()
        if (o < 0) != s.inward: T = T[:, ::-1]
        return T
    def uv(s, pad=2.5):
        x0, y0, x1, y1 = s.rect
        u = x0 + pad + s.U * (x1 - x0 - 2 * pad); v = y0 + pad + s.V * (y1 - y0 - 2 * pad)
        r, c = s.P.shape[:2]
        return np.stack([np.tile(u, (r, 1)), np.tile(v[:, None], (1, c))], 2) / 1024
    def dense(s, res, pad=2.5):
        k = res / 1024; x0, y0, x1, y1 = [int(round(q * k)) for q in s.rect]; p = pad * k
        tu = np.clip((np.arange(x1 - x0) + .5 - p) / (x1 - x0 - 2 * p), 0, 1)
        tv = np.clip((np.arange(y1 - y0) + .5 - p) / (y1 - y0 - 2 * p), 0, 1)
        ci = np.clip(np.searchsorted(s.U, tu, 'right') - 1, 0, len(s.U) - 2)
        ri = np.clip(np.searchsorted(s.V, tv, 'right') - 1, 0, len(s.V) - 2)
        fu = ((tu - s.U[ci]) / np.maximum(s.U[ci + 1] - s.U[ci], 1e-9))[None, :, None]
        fv = ((tv - s.V[ri]) / np.maximum(s.V[ri + 1] - s.V[ri], 1e-9))[:, None, None]
        g = lambda a, b: s.P[a][:, b]
        Q = (g(ri, ci) * (1 - fu) + g(ri, ci + 1) * fu) * (1 - fv) + (g(ri + 1, ci) * (1 - fu) + g(ri + 1, ci + 1) * fu) * fv
        uu, vv = np.meshgrid(tu, tv)
        return (x0, y0, x1, y1), dict(P=Q, x=Q[..., 0], f=Q[..., 1], z=Q[..., 2], py=PY(Q[..., 2]), u=uu, v=vv, grid=s)
grids = []
def add(*a, **k): grids.append(Grid(*a, **k)); return grids[-1]
def ring(hw, ff, fb, psi, p=2.4, cx=0.0, z=0.0):
    c, s = np.cos(psi), np.sin(psi); e = 2 / p; fm = (ff + fb) / 2
    x = cx + hw * np.sign(s) * np.abs(s) ** e
    f = fm + (ff - fm) * np.sign(c) * np.abs(c) ** e
    return np.stack([x, f, np.broadcast_to(z, x.shape)], -1).astype(float)
MIRROR = A([-1, 1, 1])
def tube(pts, rad, n, upv):
    rows = []
    for i, p in enumerate(pts):
        T = unit(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]); e2 = unit(upv - T * (upv @ T)); e1 = np.cross(T, e2)
        a = np.linspace(0, 2 * np.pi, n + 1)
        rows.append(p + (np.cos(a) * rad[i])[:, None] * e2 + (np.sin(a) * rad[i])[:, None] * e1)
    rows.append(np.tile(pts[-1] + unit(pts[-1] - pts[-2]) * rad[-1] * .45, (n + 1, 1)))
    return A(rows)
def normals(P):
    c = P.mean(1, keepdims=True); du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0); n = np.cross(du, dv)
    n = n * np.sign((n * (P - c)).sum(-1, keepdims=True) + 1e-9); return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)

# the photos as paint. The front view's head is replaced by the close-up where the close-up has the face.
FR_ = lambda x, py: sample(img, CX + x / PX, py)
BK_ = lambda x, py: sample(bk, BCX - x / PX, py)
def proj(lo=0, hi=H, front=None, back=None, soft=.28, side=1.0, shrink=.72):
    front = front or FR_; back = back or BK_
    def fn(d):
        P = d['P']; n = normals(P); wf = ss(-soft, soft, n[..., 1])[..., None]; py = np.clip(d['py'], lo, hi)
        c0 = P[..., 0].mean(1, keepdims=True); x = c0 + (d['x'] - c0) * (1 - (1 - shrink) * ss(.2, .85, np.abs(n[..., 0])))
        c = front(x, py) * wf + back(x, py) * (1 - wf)
        return c * (1 - (1 - side) * (1 - np.abs(n[..., 1]))[..., None] * ss(.5, 1, np.abs(n[..., 0]))[..., None])
    return fn


# ================================================================== HEAD (generic head, warped onto the close-up's landmarks)
HZ = float(Z(CHIN)); HF = -1.0
W_ = [(22, 2.2), (20.5, 4.4), (18.5, 5.8), (16.5, 6.4), (14, 6.85), (12, 6.95), (10, 6.9), (8.2, 6.8), (6.5, 6.45),
      (5.2, 6.0), (4, 5.5), (3, 4.95), (1.9, 4.3), (1.0, 3.6), (0.1, 2.9)]   # the render's jaw: tapering to a narrowish chin
PROF = [(22, 1.5), (20.5, 4.6), (18.5, 6.9), (16.5, 8.2), (14, 8.9), (12, 9.05), (11, 8.9), (10, 8.6), (8.5, 8.65),
        (6.5, 8.85), (5.4, 9.0), (4, 9.0), (3, 8.8), (2.2, 8.5), (1.1, 8.6), (0.1, 8.0)]
BACK = [(22, -4.0), (20.5, -6.8), (18.5, -8.6), (16, -9.5), (12, -9.6), (9, -9.0), (6, -7.8), (3, -6.8), (0, -6.3)]
def face_f(x, z):
    w = tab(z, W_); ax = np.abs(x); t = np.clip(ax / w, 0, 1)
    f = tab(z, PROF) * (1 - t ** 2.5) ** .5
    nose = tab(z, [(11.2, 0), (10.2, .2), (9.2, .6), (8, 1.05), (7, 1.45), (6.4, 1.7), (5.9, 1.5), (5.35, .3), (4.9, 0)])     # a straight, high-bridged nose
    f = f + nose * np.exp(-(ax / tab(z, [(10, .75), (8, .85), (6.4, 1.2), (5.4, 1.45)])) ** 2)
    f = f - .70 * G(ax, 2.9, 1.4) * G(z, 10.1, 1.0) + .35 * G(ax, 2.6, 2.4) * G(z, 11.9, .7)
    f = f + .45 * G(ax, 4.3, 1.5) * G(z, 7.6, 1.4) - .25 * G(ax, 4.0, 1.6) * G(z, 5.6, 1.2)       # cheekbones, lean cheeks
    f = f + (.42 * G(z, 4.45, .40) + .50 * G(z, 3.3, .45)) * np.exp(-(ax / 2.0) ** 2)
    f = f - .12 * G(z, 3.95, .25) * np.exp(-(ax / 2) ** 2) + .55 * G(z, 1.1, .8) * np.exp(-(ax / 1.8) ** 2)
    return f
SX = A([0, .12, .24, .40, .58, .76, .91, 1.0]); rowsP = []
for zf in [21.5, 20.5, 19.6, 18.6, 17.6, 16.5, 15.2, 14, 12.2, 11.1, 10.1, 9.1, 8.0, 7.1, 6.45, 5.9, 5.35, 4.5, 3.95, 3.3, 2.3, 1.2, .2]:
    w, fb = float(tab(zf, W_)), float(tab(zf, BACK)); x = SX * w; f = face_f(x, zf)
    low = 1 - ss(0, 6.5, zf)
    z = zf + low * tab(np.abs(x), [(1.0, 0), (2.5, .8), (3.8, 1.9), (5.0, 3.2), (5.6, 4.4), (7, 4.6)])   # the jaw line, as on the render: chin to the angles under the ears
    q = np.radians([40, 90])
    jw = max(w, float(tab(zf, [(0, 4.4), (1.5, 5.0), (3, 5.4), (5, 5.9), (6.5, 6.45)])))     # seen from below the jaw widens back to its angles under the ears
    x = np.r_[x, jw * np.cos(q) * .97]; f = np.r_[f, fb * np.sin(q)]; z = np.r_[z, max(z[-1], zf + 4.4 * low), max(z[-1], zf + 4.6 * low)]
    x[-1] = 0; rowsP.append(np.stack([x, f, z], -1))
cap = rowsP[0].copy(); cap[:, 0] = 0; cap[:, 1] = -1.4; cap[:, 2] = 22.2; rowsP.insert(0, cap)
def neckrow(zf, hw, ff, fb, dz=0):
    r = ring(hw, ff, fb, np.radians(A([0, 8, 17, 28, 42, 58, 75, 92, 135, 180.])), 2.1, 0, zf); r[-1, 0] = 0
    r[:, 2] += dz * (1 - (r[:, 1] - fb) / (ff - fb)); return r
rowsP += [neckrow(-.15, 4.3, 5.4, -6.3, 2.6), neckrow(-.9, 4.5, 3.6, -6.4, 1.5), neckrow(-3.2, 4.7, 3.2, -6.6, .5),
          neckrow(-5.0, 5.0, 3.1, -7.0), neckrow(-5.9, 5.3, 3.1, -7.2)]
def tps(src, dst, q, lam=.05):
    k = lambda r2: r2 * np.log(r2 + 1e-9); n = len(src)
    K = k(((src[:, None] - src[None]) ** 2).sum(-1)) + np.eye(n) * lam; Pm = np.c_[np.ones(n), src]
    M = np.block([[K, Pm], [Pm.T, np.zeros((3, 3))]]); c = np.linalg.solve(M, np.r_[dst, np.zeros((3, dst.shape[1]))])
    qf = q.reshape(-1, 2)
    return (k(((qf[:, None] - src[None]) ** 2).sum(-1)) @ c[:n] + np.c_[np.ones(len(qf)), qf] @ c[n:]).reshape(q.shape)
# generic head landmark (x, z) -> pixel on the front render (lee.png), taken into the frame
CL = [(-1.6, 9.9, 486, 245), (1.6, 9.9, 521, 246), (-3.05, 10.15, 471, 241), (3.05, 10.15, 537, 244), (-4.5, 10.3, 455, 238), (4.5, 10.3, 548, 245),
      (0, 6.4, 501, 284), (-1.55, 6.0, 490, 286), (1.55, 6.0, 512, 287), (0, 5.35, 502, 290), (-1.4, 11.5, 492, 229), (1.4, 11.5, 516, 230),
      (-3.9, 12.1, 455, 222), (3.9, 12.1, 552, 226), (-2.5, 4.0, 477, 307), (2.5, 4.0, 521, 309), (0, 3.95, 499, 308), (0, 2.9, 499, 318), (0, 4.6, 500, 301),
      (0, .1, 502, 351), (-1.3, .6, 489, 347), (1.3, .6, 516, 348), (-3.9, 2.3, 463, 328), (3.9, 2.3, 543, 326), (-6.1, 5.6, 449, 295), (6.1, 5.4, 557, 293),
      (-6.6, 8.6, 442, 253), (6.6, 8.6, 569, 253), (0, 9.2, 502, 240), (0, 14, 500, 199), (0, 17.4, 499, 180), (-4.3, 14.6, 455, 203), (4.6, 14.6, 553, 205)]
LM = A([(a, b, *cu2f(cx, cy)) for a, b, cx, cy in CL], float)
# the close-up is turned a little (nose and chin right of the eye midpoint): the mesh is built on mirrored-averaged landmarks (a straight face),
# the paint is sampled where each point really is in the photo (LM)
LS = LM.copy()
for i, (x0, z0, px0, py0) in enumerate(LM):
    if abs(x0) < 1e-6: LS[i, 2] = CX; continue
    j = int(np.argmin(np.abs(LM[:, 0] + x0) + np.abs(LM[:, 1] - z0)))
    if abs(LM[j, 0] + x0) > .3 or abs(LM[j, 1] - z0) > .6: continue               # no mirror partner: keep it
    d_ = (abs(px0 - CX) + abs(LM[j, 2] - CX)) / 2; LS[i, 2] = CX + np.sign(x0) * d_; LS[i, 3] = (py0 + LM[j, 3]) / 2
FS = .97; XS = ENV('XS', float(np.mean([abs(LS[i, 2] - CX) * PX / 6.6 for i in range(len(LS)) if abs(abs(LS[i, 0]) - 6.6) < .01])))
print('head side scale XS %.3f' % XS)
ZT = [(-12, -11.6), (0, 0), (10, 9.3), (14, 13.6), (17.4, 17.2), (22.2, 20.6)]
zt = lambda z: tab(z, ZT)
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LS[:, :2], LS[:, 2:], np.stack([x, zc], -1)); qp = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f) * ss(19, 16.5, z); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - CX) * PX + (1 - w) * (x * XS)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, s_ in ((-5, 1.08), (-4, 1.08), (-3, 1.08), (-2, 1.06), (-1, 1.04)): full[i, :, 0] = x[i] * s_   # the render's neck is ~10 cm across
full[..., 1] = f * FS; full = full + A([0, HF, HZ])
DOME = [(37, 0, 0, 0), (40, 2.2, 2.4, -3.0), (44, 3.4, 3.6, -4.6), (51, 4.8, 5.3, -6.7), (61, 5.6, 6.6, -8.2), (79, 6.2, 7.9, -9.5), (101, 6.5, 8.6, -10.0),
        (123, 6.6, 8.9, -10.1), (143, 6.55, 9.0, -9.9)]
FC = -.6
for i in range(len(full) - 5):
    r = full[i]; py = float(PY(r[:, 2].mean())); k = float(ss(133, 115, py))
    if k <= 0: continue
    hw, fd, bd = [float(tab(py, [(t[0], t[j]) for t in DOME])) for j in (1, 2, 3)]
    lf = r[:, 1] - HF - FC; xn = r[:, 0] * hw / max(np.abs(r[:, 0]).max(), 1e-6)
    fn_ = np.where(lf > 0, lf * fd / max(lf.max(), 1e-6), lf * bd / min(lf.min(), -1e-6))
    a_, b_ = xn / max(hw, 1e-6), np.where(fn_ > 0, fn_ / max(fd, 1e-6), fn_ / max(-bd, 1e-6)); q_ = (np.abs(a_) ** 2.3 + np.abs(b_) ** 2.3) ** (1 / 2.3) + 1e-9
    xn, fn_ = a_ / q_ * hw, np.where(b_ > 0, b_ / q_ * fd, b_ / q_ * -bd)
    r[:, 0] = r[:, 0] * (1 - k) + xn * k; r[:, 1] = r[:, 1] * (1 - k) + (HF + FC + fn_) * k; r[:, 2] = r[:, 2] * (1 - k) + r[:, 2].mean() * k
full[0, :, :2] = A([0, HF + FC]); full[0, :, 2] = Z(37)
# where each head vertex takes its paint from: the photo position (qp) on the face, straight projection elsewhere
QP = np.stack([CX + full[..., 0] / PX, PY(full[..., 2])], -1); wq = w[..., None]
QP = wq * qp + (1 - wq) * QP; QP = np.concatenate([QP, np.zeros(QP.shape[:2] + (1,))], -1)

# face paint: the close-up inside the face oval + the neck, the row's skin tone outside it
oval = poly([cu2f(*p) for p in [(455, 182), (500, 176), (550, 184), (566, 212), (573, 250), (567, 290), (553, 323), (530, 346), (503, 355), (477, 348),
                                (457, 328), (444, 296), (437, 255), (441, 215)]])
neck = poly([cu2f(*p) for p in [(462, 325), (545, 325), (548, 372), (535, 392), (474, 392), (458, 372)]])
skin = (FC_[..., 0] > FC_[..., 2] + 8) & (FC_.mean(2) > 70) & (FC_.mean(2) < 235)
inner = poly([cu2f(*p) for p in [(448, 212), (556, 214), (560, 260), (548, 332), (502, 346), (456, 332), (444, 260)]])   # brows, eyes, nose, mouth: keep every pixel
valid = (oval | neck) & fmask & (skin | inner | (FC_.mean(2) > 40))          # keep the photo's shading and the locks over the cheeks
valid = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, ker(5))
valid = ((cv2.erode(valid, ker(3)) > 0) | inner) & (oval | neck)
FACEF = fill_on(FC_, valid, 2.0)
cx_, cy_ = [int(round(v)) for v in cu2f(462, 290)]; skin_c = np.median(FC_[cy_ - 6:cy_ + 6, cx_ - 6:cx_ + 6].reshape(-1, 3), 0); print('skin', skin_c.round(1))
rows_ok = np.zeros(H, bool); rowsk = np.zeros((H, 3), np.float32)
for y in range(110, 330):
    m_ = valid[y] & skin[y]
    if 150 < y < 240: m_ &= np.abs(np.arange(W) - CX) > 24
    if m_.sum() > 8: rowsk[y] = np.median(FC_[y, m_], 0); rows_ok[y] = True
rowsk = np.stack([np.interp(np.arange(H), np.flatnonzero(rows_ok), rowsk[rows_ok, j]) for j in range(3)], -1)
rowsk = cv2.GaussianBlur(rowsk.reshape(-1, 1, 3), (1, 0), sigmaX=1, sigmaY=10).reshape(-1, 3)
skin_at = lambda py: np.stack([np.interp(py, np.arange(H), rowsk[:, j]) for j in range(3)], -1)
inside = cv2.GaussianBlur(cv2.erode(valid.astype(np.uint8), ker(9)).astype(np.float32), (0, 0), 4)[..., None]
FACE2 = FACEF * inside + rowsk[:, None, :] * .96 * (1 - inside)
if os.environ.get('DEBUGLM'):
    for _, _, px_, py_ in LM: cv2.circle(FACE2, (int(px_), int(py_)), 2, (255, 0, 0), -1)
def paint_head(d):
    x, py = d['x'], d['py']
    n = normals(d['P']); pyc = np.clip(py, 100, 330); sk_ = skin_at(pyc) * (.95 + noise(x.shape, 2, 2, .02))[..., None]
    qg = Grid('q', QP, d['grid'].rect, None); qg.U, qg.V = d['grid'].U, d['grid'].V; _, qd = qg.dense(RES)
    fr = sample(FACE2, qd['P'][..., 0], np.clip(qd['P'][..., 1], 100, 330))
    wf = ss(-.15, .30, n[..., 1])[..., None]
    return fr * wf + sk_ * .90 * (1 - wf)
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)
def paint_ear(d):
    u, v = d['u'], d['v']; a = u * 2 * np.pi; c = skin_c * .72 + noise(u.shape, 2, 2, 2)[..., None]
    s = 1 + .06 * G(v, .08, .1) - .18 * G(v, .34, .08) * ss(-.5, .3, np.cos(a) + .5 * np.sin(a)) - .40 * ss(.62, .9, v) * ss(.9, -.4, np.sin(a))
    return c * s[..., None] + A([10, 0, 0]) * G(v, .1, .2)[..., None]
a = np.linspace(0, 2 * np.pi, 11)
for i, sg in enumerate((-1, 1)):
    dv, nr = unit(A([sg * .66, -.75, 0])), unit(A([sg * .75, .66, 0])); o = A([sg * 6.3, HF - .4, HZ + 8.6]); R = []
    for rd_, h in ((1, 0), (.98, .26), (.74, .14), (.4, -.1), (0, -.15)):
        lobe = 1 - .30 * ss(.1, -1, np.sin(a)); R.append(o + (np.cos(a) * 1.15 * rd_ * lobe)[:, None] * dv + (np.sin(a) * 2.2 * rd_)[:, None] * A([0, -.15, 1]) + nr * h * .8)
    add('Head', A(R), (448, 752, 512, 800), paint_ear, group=3 + i)
# the silver stud in his right ear (image left)
def paint_silver(d):
    u, v = d['u'], d['v']; sh_ = .55 + .45 * np.clip(np.cos((v - .25) * 4), 0, 1) * (.6 + .4 * np.cos(u * 2 * np.pi - 1))
    return A([196, 198, 204.]) * sh_[..., None] + noise(u.shape, 1, 1, 6)[..., None]
def paint_brass(d):
    u, v = d['u'], d['v']; sh_ = .5 + .5 * np.clip(np.cos((v - .25) * 4), 0, 1) * (.55 + .45 * np.cos(u * 2 * np.pi - 1))
    return A([206, 188, 140.]) * sh_[..., None] + noise(u.shape, 1, 1, 6)[..., None]
def dome(c, nrm, r, h, n=10):
    e1 = unit(np.cross(nrm, A([0, 0, 1.])) if abs(nrm[2]) < .9 else np.cross(nrm, A([1., 0, 0]))); e2 = np.cross(nrm, e1); a = np.linspace(0, 2 * np.pi, n + 1); R = []
    for t in (1.0, .92, .7, .4, 0.):
        R.append(c + nrm * (h * (1 - t ** 2) ** .5 if t < 1 else -.05) + (np.cos(a) * r * t)[:, None] * e1 + (np.sin(a) * r * t)[:, None] * e2)
    return A(R)
add('Head', dome(A([-7.4, HF - 1.4, HZ + 7.1]), unit(A([-.8, .5, 0])), .30, .22), (384, 752, 448, 784), paint_silver, group=6)


# ================================================================== HAIR: a big shell over the skull + spike cards that make the jagged outline
def resample(Gr, nr, nc):
    r = np.linspace(0, Gr.shape[0] - 1, nr); c = np.linspace(0, Gr.shape[1] - 1, nc)
    r0 = np.clip(np.floor(r).astype(int), 0, Gr.shape[0] - 2); c0 = np.clip(np.floor(c).astype(int), 0, Gr.shape[1] - 2); a = (r - r0)[:, None, None]; b = (c - c0)[None, :, None]
    g = lambda i, j: Gr[i][:, j]
    return (g(r0, c0) * (1 - b) + g(r0, c0 + 1) * b) * (1 - a) + (g(r0 + 1, c0) * (1 - b) + g(r0 + 1, c0 + 1) * b) * a
HG = resample(full[:-5], 50, 57)
fm_ = cv2.imread(REF.replace('Lee_fb.png', 'mask.png'), 0) > 0
hd = fmask & (FC_.mean(2) < 80) & (ys < 290) & (np.abs(xs - CX) < 150) & ~(cv2.erode(oval.astype(np.uint8), ker(9)) > 0)
hd = cv2.morphologyEx(hd.astype(np.uint8), cv2.MORPH_OPEN, ker(3)) > 0
def outline(y):
    c = np.flatnonzero(hd[int(y)]); return ((CX - c.min()) + (c.max() - CX)) / 2 * PX if len(c) > 4 else 0
HOUT = np.array([outline(y) for y in range(H)], np.float32); HOUT = cv2.GaussianBlur(HOUT.reshape(-1, 1), (1, 0), sigmaX=1, sigmaY=6).ravel()
print('hair outline cm py 40/80/120/160/220:', [round(float(HOUT[y]), 1) for y in (40, 80, 120, 160, 220)])
OPEN = [(88, -40), (94, 0), (100, 38), (110, 52), (125, 60), (145, 66), (170, 69), (195, 67), (225, 62), (255, 56)]   # the face opening, px either side of the centre
n_ = normals(HG); xl = HG[..., 0]; fl = HG[..., 1] - HF; pyh = PY(HG[..., 2])
opn = tab(pyh, OPEN) * PX
face_ = ss(opn + .35, opn - .35, np.abs(xl)) * ss(-2.5, 0, fl) * (pyh > 98)
bottom = 252 + 8 * ss(1.0, -1.5, fl) + 26 * ss(-1.5, -7, fl)                           # side locks to 252 beside the cheeks, 286 at the nape
hair = (1 - face_) * ss(bottom + 5, bottom - 5, pyh)
rowhw = np.abs(xl).max(1, keepdims=True)
TSIDE = np.clip(np.interp(pyh, np.arange(H), HOUT) * .80 - rowhw, 1.1, 3.6)           # the spikes (cards) make the last ~20% of the outline
TFB = tab(pyh, [(0, 3.0), (120, 3.0), (200, 2.4), (250, 1.8), (285, 1.0)])
TFR = tab(pyh, [(0, 3.2), (80, 2.8), (104, 1.6)])
nx, nf = np.abs(n_[..., 0]), n_[..., 1]
T = nx ** 1.5 * TSIDE + (1 - nx ** 1.5) * (ss(0, .5, nf) * TFR + (1 - ss(0, .5, nf)) * TFB)
lump = cv2.GaussianBlur(rng.normal(0, 1, HG.shape[:2]).astype(np.float32), (0, 0), 1.0); lump = lump / lump.std() * .22 * ss(20, 60, pyh)
t = hair * T * (1 + lump) - (1 - hair) * .5
C0 = A([0, HF - 1, HZ + 9.0]); rad = HG - C0; rad /= np.linalg.norm(rad, axis=-1, keepdims=True)
dirn = n_ * .55 + rad * .45; dirn /= np.linalg.norm(dirn, axis=-1, keepdims=True)
HAIR = HG + dirn * t[..., None]
HAIR[:, 0] = HAIR[:, -1] = (HAIR[:, 0] + HAIR[:, -1]) / 2
# hair paint: the close-up's hair where the shell faces forward, the back view's hair behind
HMF = (fm_ | fmask) & (np.maximum(img.mean(2), 0) < 90) & (FC_.mean(2) < 75) & (ys < 290) & ~valid
HMF &= ~(cv2.dilate(valid.astype(np.uint8), ker(3)) > 0)
FRH = fill_on(np.where(fmask[..., None], FC_, img), HMF, 2.5)
HMB = (cv2.imread(REF.replace('Lee_fb.png', 'mask_bk.png'), 0) > 0) & (ys < 300) & (bk.mean(2) < 90)
BKH = fill_on(bk, cv2.erode(HMB.astype(np.uint8), ker(3)) > 0, 2.5)
HAIRC = A([22., 19, 17]); print('hair colour', HAIRC.round(1))
def paint_hair(d):
    P = d['P']; n = normals(P); py = d['py']; x = d['x']
    c0 = P[..., 0].mean(1, keepdims=True); xs_ = c0 + (x - c0) * (1 - .3 * ss(.3, .9, np.abs(n[..., 0])))
    fr = sample(FRH, CX + xs_ / PX, np.clip(py, 0, 290)); bk_ = sample(BKH, BCX - xs_ / PX, np.clip(py, 0, 300))
    wf = ss(-.25, .3, n[..., 1])[..., None]; c = fr * wf + bk_ * (1 - wf)
    c = np.minimum(cv2.GaussianBlur(c, (0, 0), .8 * RES / 1024), 110) * .75 + HAIRC * .25        # the render's strands and their grey sheen                           # no smeared stripes from the photo
    k = RES / 1024; st = noise(x.shape, .7 * k, 6 * k, 1) + .5 * noise(x.shape, 2 * k, 14 * k, 1)   # strands
    c = c * np.clip(1 + .32 * st, .5, 1.6)[..., None]
    c = c.mean(-1, keepdims=True) * A([1.0, .96, .92]); c = np.minimum(c, 110)                    # black hair: no warm cast from the skin nearby
    return np.concatenate([c, np.full(c.shape[:2] + (1,), 255, np.float32)], -1)
add('Hair', HAIR, (384, 0, 768, 352), paint_hair, mat=1)

def paint_spike(d):
    """one tapered clump of hair: pointed tip, ragged sides, a lighter streak down it"""
    u, v = d['u'], d['v']; sh_ = u.shape; k = RES / 1024
    hw = .5 * (1 - v) ** .6 * (.8 + .2 * np.clip(v / .12, 0, 1))
    al = np.abs(u - .5) < hw * (1 + .3 * noise(sh_, .8 * k, 2.5 * k, 1))
    al &= ~((v > .5) & (np.abs(np.sin((u - .5) * 3 * np.pi)) < (v - .5) * 1.3))                 # the tip splits into ragged strands
    st = noise((1, sh_[1]), max(.4 * k, .35), .1, 1) + noise(sh_, max(.5 * k, .35), 10 * k, .6)
    c = HAIRC * .9 * np.clip(.85 + .5 * st, .45, 1.8)[..., None] + ((38 * G(u, .4, .07) + 30 * G(u, .66, .05)) * ss(.05, .5, v) * (1.1 - v))[..., None] * np.clip(1 + st, .3, 2)[..., None]
    return np.concatenate([np.clip(c, 4, 140), np.where(al, 255, 0).astype(np.float32)[..., None]], -1)
def on_shell(i, j):
    i0, j0 = int(i), int(j); a_, b_ = i - i0, j - j0; i0 = min(i0, HAIR.shape[0] - 2); j0 = min(j0, HAIR.shape[1] - 2)
    p = lambda r, c: HAIR[r, c]
    P = (p(i0, j0) * (1 - b_) + p(i0, j0 + 1) * b_) * (1 - a_) + (p(i0 + 1, j0) * (1 - b_) + p(i0 + 1, j0 + 1) * b_) * a_
    return P, n_[i0, j0], hair[i0, j0], pyh[i0, j0]
def card(base, ax_, out, L, wd, bend):
    sd = unit(np.cross(ax_, out)); rows = []
    for v in (0, .3, .6, 1):
        c_ = base + ax_ * L * v + out * (L * bend * v * v); rows.append([c_ - sd * wd / 2, c_, c_ + sd * wd / 2])
    return A(rows)
cr = np.random.default_rng(9); ncard = 0
for kc in range(700):                                                                     # spiky clumps: up on top, up and out on the sides, hanging only low down
    i = cr.uniform(0, HAIR.shape[0] - 1.01); j = cr.uniform(0, HAIR.shape[1] - 1.01); P0, nrm, hv, py0 = on_shell(i, j)
    if hv < .7 or py0 > 275: continue
    up = A([0, 0, 1.]); top = float(ss(150, 50, py0)); low = float(ss(185, 245, py0)); back_ = float(ss(.2, -1, nrm[1]))
    side = unit(A([nrm[0], nrm[1], 0]) + 1e-6); mid = float(ss(100, 140, py0)) * (1 - low)           # the sides lie down and back over the temples
    d_ = up * (1.4 * top + .35 * (1 - top)) * (1 - low) * (1 - mid) + side * (.25 + .45 * top) * (1 - .6 * mid) * (1 - .5 * low) + A([0, -1, 0]) * (.5 * back_ + .3 + .5 * mid) + A([0, 0, -1.6]) * max(low, mid)
    d_ = unit(d_ + cr.normal(0, .22, 3)); out = unit(nrm - d_ * (nrm @ d_) + 1e-6)
    L = cr.uniform(2.4, 4.8) * (1.0 + .4 * top) * (1 - .35 * mid); wd = cr.uniform(2.0, 3.4)
    add('Hair', card(P0 - nrm * .3, d_, out, L, wd, cr.uniform(.05, .4)), (768, 0, 1024, 140), paint_spike, mat=1, group=100 + kc); ncard += 1
# strands falling over the forehead (as on the close-up): strips that follow the forehead's curve, a little in front of it
FV = full[:-5].reshape(-1, 3); FV = FV[FV[:, 1] > 0]
def front_f(x_, z_):
    d2 = (FV[:, 0] - x_) ** 2 + (FV[:, 2] - z_) ** 2; i = np.argsort(d2)[:4]; wt = 1 / (np.sqrt(d2[i]) + .05); return float((FV[i, 1] * wt).sum() / wt.sum())
for kc, (xpx, ytop, L, tilt, wd) in enumerate([(-50, 94, 5.6, .05, 1.7), (-62, 102, 5.8, .0, 1.7), (-38, 92, 2.6, .15, 1.2), (52, 96, 2.8, -.12, 1.4), (63, 104, 4.8, -.03, 1.6)]):
    x0, z0 = xpx * PX, float(Z(ytop)); rows = []
    for t_ in (0, .33, .66, 1.0):
        x_ = x0 + tilt * L * t_; z_ = z0 - L * t_; f_ = front_f(x_, z_) + .55 + .25 * t_
        c_ = A([x_, f_, z_]); sd = A([1., 0, 0]) * wd * (1 - .3 * t_) / 2; rows.append([c_ - sd, c_, c_ + sd])
    add('Hair', A(rows), (768, 140, 1024, 280), paint_spike, mat=1, group=600 + kc); ncard += 1
print('hair cards', ncard)


# ================================================================== SHIRT: dark pinstripe, open at the neck, untucked to the belt (hem y 853)
SC = [(318, 8.6, 4.4, -7.0), (335, 12.6, 5.4, -8.2), (355, 15.0, 6.6, -9.0), (380, 16.2, 7.6, -9.4), (420, 16.4, 8.3, -9.8), (480, 16.0, 8.6, -9.8),
      (560, 15.4, 8.4, -9.4), (650, 15.0, 8.0, -9.0), (740, 15.2, 8.0, -9.0), (811, 15.6, 8.3, -9.3), (853, 15.8, 8.4, -9.5)]
TA = np.linspace(-np.pi, np.pi, 41)
sh = [ring(hw, ff, fb, TA, 2.4, 0, Z(py)) for py, hw, ff, fb in SC]
e = sh[-1]; m = e.mean(0); sh.append(m + (e - m) * .9 + A([0, 0, .8]))
def paint_shirt(d):
    c = proj(300, 856)(d); py, u = d['py'], d['u']
    c = np.minimum(c, np.where((py > 420)[..., None], 85., 255.))                         # below the open neck it is all dark cloth
    return c * (1 - .25 * G(py, 851, 3))[..., None]
add('Shirt', A(sh), (0, 672, 384, 784), paint_shirt, group=1)

# ================================================================== JACKET: black gakuran, stand collar, worn open, cut at the hip (hem y 811)
JC = [(318, 9.4, 5.2, -7.6), (335, 12.8, 6.3, -9.0), (355, 15.4, 7.5, -10.0), (380, 16.9, 8.6, -10.6), (420, 17.5, 9.3, -11.0), (480, 17.1, 9.7, -11.0),
      (560, 16.5, 9.5, -10.6), (650, 16.1, 9.1, -10.2), (740, 16.3, 9.1, -10.2), (811, 16.8, 9.4, -10.5)]
jtab = lambda py, j: float(tab(py, [(r[0], r[j]) for r in JC]))
# the open front: px from the centre line to each front edge (image left = his right, the button side; image right = his left)
EDGE_L = [(318, -20), (340, -24), (360, -35), (420, -44), (500, -53), (600, -58), (700, -62), (811, -64)]
EDGE_R = [(318, 20), (340, 22), (360, 24), (420, 32), (500, 44), (600, 55), (700, 66), (811, 76)]
def psi_of(xpx, hw, p=2.4): return float(np.arcsin(np.clip(abs(xpx) * PX / hw, 0, .999) ** (p / 2)))
jk = []
for py, hw, ff, fb in JC:
    a0 = psi_of(tab(py, EDGE_R), hw); a1 = psi_of(tab(py, EDGE_L), hw)
    jk.append(ring(hw, ff, fb, np.linspace(a0, 2 * np.pi - a1, 45), 2.4, 0, Z(py)))
e = jk[-1]; m = e.mean(0); jk.append(m + (e - m) * .94 + A([0, 0, .6]))
JK0 = np.median(img[(ys > 420) & (ys < 780) & (np.abs(xs - 650) < 40)].reshape(-1, 3), 0); print('jacket cloth', JK0.round(1))
def paint_jacket(d):
    c = proj(300, 815, side=.7)(d); py = d['py']; u = d['u']
    c = np.minimum(c, 70); k = ss(.45, .9, np.abs(normals(d['P'])[..., 0]))[..., None] * .7; c = c * (1 - k) + np.minimum(c, JK0 * 1.1) * k                                                                  # black cloth (no shirt or skin from the opening)
    c = c * (1 - .4 * G(py, 809, 2.5))[..., None] * (1 - .35 * (G(u, 0, .012) + G(u, 1, .012)))[..., None]     # hem and front edges
    return c
add('Jacket', A(jk), (0, 352, 640, 672), paint_jacket, group=1)
# stand collar: a short tube round the neck, open at the front, its top lower at the front corners
COLR = [(340, 6.6, 5.8, -8.1), (322, 6.3, 5.4, -8.0), (306, 6.0, 5.0, -7.8), (292, 5.8, 4.8, -7.6)]   # the render's collar: its top ~2 cm under the chin
def collar(gr=0.):
    R = []
    for i, (py, hw, ff, fb) in enumerate(COLR):
        psi = np.linspace(np.radians(24), 2 * np.pi - np.radians(24), 41); r = ring(hw + gr, ff + gr, fb - gr, psi, 2.2, 0, Z(py))
        if i == len(COLR) - 1: r[:, 2] -= 2.0 * G(np.cos(psi), 1, .55)                       # the front corners are cut lower
        R.append(r)
    return A(R)
def paint_collar(d):
    c = proj(290, 345, side=.75)(d); c = np.minimum(c, 34) * .6 + JK0 * .4
    return c * (1 - .35 * ss(.85, 1, d['v']))[..., None] * (1 - .3 * ss(.15, 0, d['v']))[..., None]
add('Jacket', collar(), (384, 704, 768, 752), paint_collar, group=2)
# six silver buttons down his right front (image left)
def jsurf(py, xpx):
    hw, ff = jtab(py, 1), jtab(py, 2); x = xpx * PX; a = min(abs(x) / hw, .995); s = (1 - a ** 2.4) ** (1 / 2.4)
    nx_ = np.sign(x) * a ** 1.4 / hw; nf_ = s ** 1.4 / ff
    return A([x, ff * s, float(Z(py))]), unit(A([nx_, nf_, 0]))
for kb, (bx, by) in enumerate([(482, 360), (480, 428), (473, 492), (463, 565), (453, 640), (443, 712)]):
    p_, nr_ = jsurf(by, bx - CX); add('Jacket', dome(p_ + nr_ * .05, nr_, 1.15, .5, 12), (448, 800, 512, 832), paint_brass, group=30 + kb)

# ================================================================== SLEEVES (long, roomy, arms hanging a little away from the body) + bare hands
ARM = [(400, 16.8, -1.0), (450, 18.6, -1.0), (560, 20.6, -1.0), (680, 22.2, -.9), (790, 23.8, -.7), (883, 25.0, -.5)]
SR = [(0, 5.6), (.1, 5.6), (.3, 5.5), (.55, 5.2), (.8, 4.9), (.95, 4.7), (1.0, 4.6)]
def sleeve(sg):
    C = A([[sg * xo, f_, float(Z(py))] for py, xo, f_ in ARM]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    ts = np.r_[0, .04, .08, .14, .2, .27, .34, .42, .5, .58, .66, .74, .82, .9, .95, 1.0]
    cen = np.stack([np.interp(ts * L[-1], L, C[:, j]) for j in range(3)], -1); a = np.linspace(0, 2 * np.pi, 17) + np.pi; rows = []
    for i, t_ in enumerate(ts):
        T_ = unit(cen[min(i + 1, len(ts) - 1)] - cen[max(i - 1, 0)]); e2 = unit(A([0, 1, 0]) - T_ * T_[1]); e1 = np.cross(T_, e2)
        if e1[0] * sg < 0: e1 = -e1
        r = float(tab(t_, SR)); w = 1 + .03 * np.sin(a * 3 + t_ * 9); w[-1] = w[0]
        rows.append(cen[i] + (np.cos(a) * r * w)[:, None] * e1 + (np.sin(a) * r * w)[:, None] * e2)
    r0 = rows[0]; m0 = r0.mean(0)                                                             # a rounded shoulder: the top of the tube domes over toward the neck
    for k_, (sc, up, inn) in enumerate([(.88, .8, 1.2), (.62, 1.4, 2.4), (.3, 1.7, 3.2)]):
        rows.insert(0, m0 + (r0 - m0) * A([sc, sc * 1.15, sc]) + A([-sg * inn, 0, up]))
    rows.insert(0, np.tile(m0 + A([-sg * 3.6, 0, 1.8]), (len(r0), 1)))                     # round shoulder cap
    e = rows[-1]; m = e.mean(0); rows.append(m + (e - m) * .55 + T_ * .2)
    return A(rows), (cen[-1], T_)
def paint_sleeve(d):
    c = proj(360, 885, side=.7)(d); py = d['py']; c = np.minimum(c, 70)
    k = (1 - np.abs(normals(d['P'])[..., 1]))[..., None] * .75; c = c * (1 - k) + np.minimum(c, JK0 * 1.15) * k
    return c * (1 - .35 * G(py, 881, 2.5))[..., None]
def paint_hand(kind):
    def fn(d):
        u, v = d['u'], d['v']; k = RES / 1024; sk_ = skin_c * .90 + noise(u.shape, 3 * k, 3 * k, 2.5)[..., None]
        if kind == 'finger':
            s = -16 * (G(v, .52, .025) + G(v, .76, .02)) * (1 - .4 * G(u, .5, .22)) - 9 * (G(u, .25, .05) + G(u, .75, .05))
            sk_ = sk_ + s[..., None] * A([.8, 1, 1]); nail = (np.abs(u - .5) < .095) & (v > .82) & (v < .955); sk_[nail] = skin_c * 1.04 + A([6, 2, 4])
            return sk_
        kn = -10 * sum(G(v, .9, .03) * G(u, q, .04) for q in (.37, .46, .55, .64)) + 6 * G(u, .5, .25) - 8 * G(v, .05, .08)
        return sk_ + kn[..., None]
    return fn
def hand(sg, C, T, idx):
    o = C + T * .2; med = A([-sg * 1., 0, 0]); u = unit(T * .85 + A([0, 0, -1.]) * .15)
    w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n
    HS = 1.06
    ph = lambda a, b, c: o + (u * a + w * b + n * c) * HS
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a_, hw, th, cn in [(-2.2, 1.9, 1.5, 0), (.3, 2.3, 1.6, 0), (2.6, 2.9, 1.5, .1), (5.2, 3.3, 1.4, .12), (7.6, 3.45, 1.1, .05), (8.5, 3.1, .72, 0)]:
        P.append([ph(a_ - .7 * (a_ > 7) * max(0, -np.sin(q)), hw * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, cn + th * np.cos(q)) for q in t])
    P.append([ph(8.6, 0, 0)] * 9); add('Hands', P, (768, 280, 864, 352), paint_hand('palm'), group=idx)
    for j, (b, a0, L, r, curl, spr) in enumerate([(2.55, 7.7, 6.8, .78, (24, 34, 22), 5), (.85, 8.0, 7.5, .80, (28, 38, 24), 1), (-.8, 7.8, 7.0, .77, (32, 40, 26), -3), (-2.35, 7.0, 5.6, .68, (36, 42, 28), -8)]):   # open: the rig finds the finger joints on it and curls the fists itself
        p = ph(a0 - .6, b, .05); pts = [p]; th = 0; d0 = u * np.cos(np.radians(spr)) + w * np.sin(np.radians(spr))
        for seg, cu_ in zip((.46, .30, .24), curl): th += np.radians(cu_); p = p + (d0 * np.cos(th) + n * np.sin(th)) * L * HS * seg; pts.append(p)
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r * HS, 5, n), (864, 280, 960, 352), paint_hand('finger'), group=idx + 1 + j)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.4 * HS; p2 = p1 + d2 * 2.6 * HS; p3 = p2 + d3 * 1.9 * HS
    add('Hands', tube([b0, p1, p2, p3], A([1.3, 1.0, .86, .65]) * HS, 5, unit(n - w * .35)), (864, 280, 960, 352), paint_hand('finger'), group=idx + 6)
for i, sg in enumerate((-1, 1)):
    S_, (end, T_) = sleeve(sg); add('Jacket', S_, (640 + 192 * i, 352, 832 + 192 * i, 672), paint_sleeve, group=10 + i)
    hand(sg, end, T_, 20 + 10 * i)

# ================================================================== BELT (black leather, silver buckle) + PANTS: very wide, pooling over the shoes
BT = [(851, 15.9, 8.5, -9.6), (875, 16.1, 8.6, -9.8)]
belt = A([ring(tab(py, [(b[0], b[1]) for b in BT]) + g, tab(py, [(b[0], b[2]) for b in BT]) + g, tab(py, [(b[0], b[3]) for b in BT]) - g, np.linspace(-np.pi, np.pi, 41), 2.4, 0, Z(py))
          for py, g in ((851, .1), (854, .35), (863, .4), (872, .35), (875, .1))])
def paint_belt(d):
    c = proj(850, 878)(d); u, py, x = d['u'], d['py'], d['x']
    buckle = (np.abs(x) < 2.4) & (d['f'] > 0) & (np.abs(py - 863) < 9)
    c = np.where(buckle[..., None], np.clip(c * 1.2, 60, 200), np.minimum(c, 45))
    return c * (1 - .4 * (G(py, 852, 1.5) + G(py, 874, 1.5)))[..., None]
add('Belt', belt, (384, 672, 768, 704), paint_belt, group=1)
PT = [(848, 15.6, 8.2, -9.4), (880, 16.4, 8.5, -9.9), (930, 17.4, 8.8, -10.5), (980, 18.0, 9.0, -10.8), (1010, 18.2, 8.8, -10.7)]
pel = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 37), 2.3, 0, Z(py)) for py, hw, ff, fb in PT])
add('Pants', pel, (0, 784, 384, 848), proj(840, 1015), group=1)
e = pel[-1]; m = e.mean(0)
add('Pants', A([e, m + (e - m) * .7 + A([0, 0, 2.5]), np.tile(m + A([0, 0, 5.0]), (len(e), 1))]), (512, 752, 576, 784), lambda d: np.broadcast_to(A([14, 14, 15.]), d['P'].shape), inward=True, group=2)
# leg (py, centre x cm, half width cm): from the mask, the legs spread wide and the cloth is ~21 cm across all the way down
LG = [(965, 8.4, 8.8), (1010, 9.4, 9.6), (1080, 10.4, 10.0), (1150, 11.2, 10.1), (1250, 12.9, 10.4), (1350, 14.2, 10.6), (1450, 15.4, 11.0), (1550, 16.6, 11.2),
      (1650, 18.0, 11.3), (1740, 19.3, 11.3), (1800, 20.2, 11.0), (1838, 20.7, 10.6)]
LA = np.linspace(-np.pi, np.pi, 23)
def leg(sg):
    R = []
    for py, cx, hw in LG:
        fc = float(tab(py, [(965, 0), (1300, .4), (1600, -.2), (1838, -.6)])); r = ring(hw, fc + hw * .88, fc - hw * .92, LA, 2.2, sg * cx, Z(py))
        if py >= 1740: r[:, 2] += -2.2 * G(np.cos(LA), -1, .8) * (py == 1838)                 # the hem drops behind, where it breaks over the heel
        if py >= 1650: r[:, 0] += sg * .25 * np.sin(LA * 5 + py) * (py - 1650) / 190          # bunched cloth
        r[-1] = r[0]; R.append(r)
    R = A(R); R[..., 0] = sg * np.maximum(sg * R[..., 0], .3)                               # never across the centre line: the rig skins a one-sided leg to thigh + shin
    e = R[-1]; m = e.mean(0); return A(list(R) + [m + (e - m) * .88 + A([0, 0, 1.5])])
for i, sg in enumerate((-1, 1)):
    add('Pants', leg(sg), (768 + 128 * i, 672, 896 + 128 * i, 1024), proj(950, 1845, soft=.35, side=.75), group=3 + i)

# ================================================================== SHOES: chunky black leather lace-ups, thick sole, toes out
FT = [(-10.6, 3.6, 0, 9.5), (-10.1, 4.6, 0, 11.0), (-8.4, 5.1, 0, 11.4), (-5.0, 5.3, 0, 11.4), (-1.6, 5.3, 0, 11.0), (1.6, 5.2, 0, 10.4), (4.0, 5.4, 0, 9.6),
      (6.4, 5.7, 0, 8.9), (9.2, 5.9, 0, 8.3), (12.0, 5.9, 0, 7.7), (14.6, 5.7, .2, 7.1), (16.6, 5.0, .5, 6.5), (18.0, 3.9, 1.0, 5.8), (18.8, 2.2, 1.6, 5.0)]
SO = 3.4
R_ = []
for f_, w_, b, t in FT:
    h = [(0, b), (w_ * .97, b), (w_ * 1.05, b + .4 * SO), (w_ * 1.05, b + SO), (w_ * .95, b + SO + (t - b - SO) * .5), (w_ * .62, b + (t - b) * .95), (0, t)]
    R_.append([(x_, f_, z_) for x_, z_ in h] + [(-x_, f_, z_) for x_, z_ in h[-2::-1]])
R_ = A(R_, float); e0 = R_[0].copy(); e0[:, 0] = 0; e0[:, 2] = 6.0; e1 = R_[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 3.0; FOOT = np.concatenate([e0[None], R_, e1[None]])
def paint_shoe(sg, xc, a):
    pr = proj(1790, 1866, soft=.4)
    def fn(d):
        c = np.minimum(pr(d), 70); x, f, z = d['x'], d['f'], d['z']; lf = (x - sg * xc) * np.sin(a) * sg + f * np.cos(a)
        sole = z < SO; c = np.where(sole[..., None], A([20, 20, 21.]) + noise(z.shape, 2, 1, 2)[..., None], c * .8 + 6)
        c = c + (20 * G(z, SO - .4, .3) * (np.abs(np.sin(lf * 2.6)) > .85))[..., None]                       # welt stitching
        c = c * (1 - .35 * G(z, SO, .15))[..., None] + (30 * G(lf, 14, 3) * ss(5, 7.5, z))[..., None]       # toe shine
        lace = (np.abs(x - sg * xc) < 1.3) & (lf > 3) & (lf < 11) & (z > 7) & (np.mod(lf, 1.6) < .5)
        return np.where(lace[..., None], c * .5, c)
    return fn
for i, sg in enumerate((-1, 1)):
    xc = 20.8; a = np.radians(11 * sg); x_, f_ = FOOT[..., 0], FOOT[..., 1]
    P = np.stack([x_ * np.cos(a) + f_ * np.sin(a) + sg * xc, -x_ * np.sin(a) + f_ * np.cos(a) - .2, FOOT[..., 2]], -1)
    add('Shoes', P, (384 + 192 * i, 848, 576 + 192 * i, 1024), paint_shoe(sg, xc, a), group=4 + i)

# ------------------------------------------------------------------ bake
atlas = np.zeros((RES, RES, 4), np.float32); atlas[..., :3] = 20; atlas[..., 3] = 255; done = set()
for g in grids:
    if g.rect in done: continue
    done.add(g.rect); (x0, y0, x1, y1), d = g.dense(RES)
    c = np.asarray(g.paint(d), np.float32); atlas[y0:y1, x0:x1, :c.shape[-1]] = c
    if c.shape[-1] == 3: atlas[y0:y1, x0:x1, 3] = 255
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
for name in ['Head', 'Hair', 'Jacket', 'Shirt', 'Hands', 'Belt', 'Pants', 'Shoes']:
    Ps, UVs, Ts, Ks, n0 = [], [], [], [], 0
    for g in [g for g in grids if g.part == name]:
        P = g.P.reshape(-1, 3); Ps.append(P); UVs.append(g.uv().reshape(-1, 2)); Ts.append(g.faces() + n0); Ks.append(np.full(len(P), g.group)); n0 += len(P); mat = g.mat
    P, UV, T, K = np.concatenate(Ps), np.concatenate(UVs), np.concatenate(Ts), np.concatenate(Ks)
    inv = np.unique(np.c_[np.round(P, 2), K], axis=0, return_inverse=True)[1].ravel()
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N = np.zeros((inv.max() + 1, 3))
    for j in range(3): np.add.at(N, inv[T[:, j]], fn)
    N = N[inv]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    _, first, back = np.unique(np.c_[np.round(P, 3), np.round(UV, 5), K], axis=0, return_index=True, return_inverse=True); T = back.ravel()[T]
    used = np.unique(T); rm = np.full(len(first), -1); rm[used] = np.arange(len(used)); T = rm[T]; sel = first[used]
    P, N, UV = P[sel], N[sel], UV[sel]; N[np.linalg.norm(N, axis=1) < .5] = [0, 0, 1]
    T = T[:, ::-1]; gl = lambda a: np.ascontiguousarray(a[:, [0, 2, 1]].astype('<f4')); total += len(T)
    at = dict(POSITION=push(gl(P / 100), 34962, 'VEC3', 5126, True), NORMAL=push(gl(N), 34962, 'VEC3', 5126), TEXCOORD_0=push(UV.astype('<f4'), 34962, 'VEC2', 5126))
    meshes.append(dict(name='Lee_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Lee_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Lee_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_lee'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Lee_Body'), mt('Lee_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
