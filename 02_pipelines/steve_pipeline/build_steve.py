"""Steve V1 (third male fighter): tall, slim young man. Short messy dark-brown hair, level stare; black distressed-leather jacket
(stand-up flared collar, open V at the throat, three buttons, hip length, long sleeves), matching straight leather trousers with a slight
break over chunky black lace-up boots.
Same grid pipeline as Lucius / Mikell, the cast's 1.70 m frame and rig proportions, so rig_pipeline/rig.py rules apply:
  Head (face, neck), Hair, Jacket (body + collar + two long sleeves), Hands, Pants, Boots.
Only a front photo exists (prep_steve.py: Steve_fb.png, head enlarged to the cast's proportion). It is projected where the surface faces
forward; the back is painted from a tile of the photo's own leather (jacket panel / trouser leg) so the back reads as the same hide.
usage: build_steve.py Steve_fb.png out.glb [atlas_res]
Work space: x = image right (= the figure's left), f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, os, json, struct
import numpy as np, cv2
REF, OUT = sys.argv[1:3]
RES = int(sys.argv[3]) if len(sys.argv) > 3 else 512
BOT, CHIN = 1868, 275
PX = 169.85 / (BOT - 44)   # same height as the rest of the cast (the rig skeleton is shared)
Z = lambda py: (BOT - np.asarray(py, float)) * PX
PY = lambda z: BOT - np.asarray(z, float) / PX
A = np.array
rng = np.random.default_rng(27)
rd = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32)
img = rd(REF)
H, W = img.shape[:2]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
lum = img.mean(2)
ENV = lambda k, d: float(os.environ.get(k, d))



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
    """keep valid pixels, extend the nearest valid colour everywhere else"""
    _, lab = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.nonzero(valid); lut = np.zeros((lab.max() + 1, 3), np.float32); lut[lab[yy, xx]] = src[yy, xx]
    return np.where(valid[..., None], src, cv2.GaussianBlur(lut[lab], (0, 0), soft * 3)).astype(np.float32)
ker = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
def poly(pts, grow=0, shape=None):
    m = np.zeros(shape or (H, W), np.uint8); cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    if grow > 0: m = cv2.dilate(m, ker(2 * grow + 1))
    if grow < 0: m = cv2.erode(m, ker(-2 * grow + 1))
    return m > 0



# ------------------------------------------------------------------ grids
class Grid:
    """rows x cols of points + an atlas rectangle (in 1024 units) + a paint function"""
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
        """3D position of every texel of the rectangle"""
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
    """superellipse ring; psi=0 front, +90deg = +x"""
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




# ------------------------------------------------------------------ centre line + the photo as paint
CX = 535.0                                                                      # body centre (shoulders 313/754, between the legs); the face sits at ~540
MASK = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(REF)), 'mask.png'), 0) > 0
IN = cv2.erode(MASK.astype(np.uint8), ker(9)) > 0
CLEAN = fill_on(img, IN, 2.0)                                                     # the figure's colours carried out past its outline: no white backdrop at the edges
FR_ = lambda x, py: sample(CLEAN, CX + x / PX, py)
def leather_tile(x0, y0, x1, y1, gain=.88):
    T = img[y0:y1, x0:x1]; T = np.concatenate([T, T[:, ::-1]], 1); T = np.concatenate([T, T[::-1]], 0)
    return np.tile(T, (H // T.shape[0] + 1, W // T.shape[1] + 1, 1))[:H, :W].astype(np.float32) * gain
JT = leather_tile(398, 470, 498, 690)                                             # left chest panel of the jacket (no buttons, no pocket)
PTT = leather_tile(372, 1060, 462, 1440)                                          # left trouser leg
JK_C = np.median(img[470:690, 398:498].reshape(-1, 3), 0); PT_C = np.median(img[1060:1440, 372:462].reshape(-1, 3), 0)
print('jacket', JK_C.round(1), 'trousers', PT_C.round(1))
def leather(base, seed, sx=7, sy=5, vein=62, gain=.86):
    """the photo's hide, synthesised for the sides we never saw: a mottled dark base with thin pale creases (the zero lines of a smooth noise)"""
    g = np.random.default_rng(seed); nz_ = lambda a, b: (lambda n: n / n.std())(cv2.GaussianBlur(g.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=a, sigmaY=b))
    n1, n2, n3, n4 = nz_(sx, sy), nz_(sx * 2.2, sy * 2.2), nz_(30, 30), nz_(sx * .6, sy * .6)
    v = np.exp(-(n1 / .42) ** 2) * ss(-.8, .9, n3) + .45 * np.exp(-(n4 / .30) ** 2) * ss(.3, 1.3, n3)
    v = cv2.GaussianBlur(v.astype(np.float32), (0, 0), 2.0)
    L = base * gain * (1 + .16 * n2)[..., None] + (vein * v)[..., None] * A([1, .98, .96])
    return np.clip(L, 0, 255).astype(np.float32)
LJ, LP = leather(JK_C, 5, 22, 13, 46), leather(PT_C, 7, 13, 26, 46)
def back_tile(T, ox=0):
    return lambda x, py: sample(T, CX - x / PX + ox, py)
BK_ = back_tile(LJ)
def normals(P):
    c = P.mean(1, keepdims=True); du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0); n = np.cross(du, dv)
    n = n * np.sign((n * (P - c)).sum(-1, keepdims=True) + 1e-9); return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
def proj(lo=0, hi=H, front=None, back=None, soft=.28, side=1.0, shrink=.72):
    """front photo where the surface faces forward, back photo where it faces away, a soft cross-fade over the sides.
    Where the surface turns sideways the sample is pulled in towards the part's centre line (shrink): the photo's outline is backdrop, not cloth."""
    front = front or FR_; back = back or BK_
    def fn(d):
        P = d['P']; n = normals(P); wf = ss(-soft, soft, n[..., 1])[..., None]; py = np.clip(d['py'], lo, hi)
        c0 = P[..., 0].mean(1, keepdims=True); x = c0 + (d['x'] - c0) * (1 - (1 - shrink) * ss(.2, .85, np.abs(n[..., 0])))
        c = front(x, py) * wf + back(x, py) * (1 - wf)
        return c * (1 - (1 - side) * (1 - np.abs(n[..., 1]))[..., None] * ss(.5, 1, np.abs(n[..., 0]))[..., None])
    return fn



# ================================================================== HEAD (generic head in local cm: z from chin, f from ear axis), as in Mikell's builder
HZ = float(Z(CHIN)); HF = -1.0
W_ = [(22, 2.2), (20.5, 4.4), (18.5, 5.8), (16.5, 6.4), (14, 6.8), (12, 6.85), (10, 6.75), (8.2, 6.6), (6.5, 6.25),
      (5.2, 5.85), (4, 5.4), (3, 4.95), (1.9, 4.5), (1.0, 4.1), (0.1, 3.8)]                     # lean face, narrow pointed chin
PROF = [(22, 1.5), (20.5, 4.6), (18.5, 6.9), (16.5, 8.2), (14, 8.9), (12, 9.05), (11, 8.9), (10, 8.6), (8.5, 8.65),
        (6.5, 8.85), (5.4, 9.0), (4, 9.0), (3, 8.8), (2.2, 8.5), (1.1, 8.7), (0.1, 8.1)]
BACK = [(22, -4.0), (20.5, -6.8), (18.5, -8.6), (16, -9.5), (12, -9.6), (9, -9.0), (6, -7.8), (3, -6.8), (0, -6.3)]
def face_f(x, z):
    w = tab(z, W_); ax = np.abs(x); t = np.clip(ax / w, 0, 1)
    f = tab(z, PROF) * (1 - t ** 2.5) ** .5
    nose = tab(z, [(11.2, 0), (10.2, .2), (9.2, .6), (8, 1.05), (7, 1.5), (6.4, 1.75), (5.9, 1.55), (5.35, .3), (4.9, 0)])   # a straight, narrow nose
    f = f + nose * np.exp(-(ax / tab(z, [(10, .7), (8, .8), (6.4, 1.1), (5.4, 1.3)])) ** 2)
    f = f - .65 * G(ax, 2.9, 1.4) * G(z, 10.1, 1.0) + .40 * G(ax, 2.6, 2.4) * G(z, 11.9, .7)     # brow ridge
    f = f + .45 * G(ax, 4.4, 1.4) * G(z, 7.8, 1.2) - .25 * G(ax, 4.0, 1.5) * G(z, 5.8, 1.2)       # high cheekbones, hollow below
    f = f + (.30 * G(z, 4.45, .38) + .38 * G(z, 3.35, .42)) * np.exp(-(ax / 2.1) ** 2)             # thin lips
    f = f - .12 * G(z, 3.95, .25) * np.exp(-(ax / 2) ** 2) + .55 * G(z, 1.1, .8) * np.exp(-(ax / 1.8) ** 2)
    return f
NAPE = lambda zf: tab(zf, [(.2, 3.6), (1.2, 4.1), (2.3, 4.6), (3.3, 5.05), (3.95, 5.35), (4.5, 5.6), (5.35, 5.95), (5.9, 6.2), (6.45, 6.45)])
SX = A([0, .12, .24, .40, .58, .76, .91, 1.0]); rowsP = []
for zf in [21.5, 20.5, 19.6, 18.6, 17.6, 16.5, 15.2, 14, 12.2, 11.1, 10.1, 9.1, 8.0, 7.1, 6.45, 5.9, 5.35, 4.5, 3.95, 3.3, 2.3, 1.2, .2]:
    w, fb = float(tab(zf, W_)), float(tab(zf, BACK)); x = SX * w; f = face_f(x, zf)
    low = 1 - ss(0, 6.5, zf)
    z = np.minimum(zf + .56 * low * (f.max() - f), np.maximum(zf, NAPE(zf)))           # the back of the lower rows climbs to the nape, each row a little lower than the last: no crease
    q = np.radians([40, 90])
    x = np.r_[x, w * np.cos(q) * .97]; f = np.r_[f, fb * np.sin(q)]; z = np.r_[z, z[-1], z[-1]]
    x[-1] = 0; rowsP.append(np.stack([x, f, z], -1))
cap = rowsP[0].copy(); cap[:, 0] = 0; cap[:, 1] = -1.4; cap[:, 2] = 22.2; rowsP.insert(0, cap)
def neckrow(zf, hw, ff, fb, dz=0):
    r = ring(hw, ff, fb, np.radians(A([0, 8, 17, 28, 42, 58, 75, 92, 135, 180.])), 2.1, 0, zf); r[-1, 0] = 0
    r[:, 2] += dz * (1 - (r[:, 1] - fb) / (ff - fb)); return r
rowsP += [neckrow(-.15, 4.1, 5.4, -6.2, 2.6), neckrow(-.9, 4.3, 3.6, -6.3, 1.5), neckrow(-3.2, 4.5, 3.2, -6.5, .5),
          neckrow(-5.0, 4.8, 3.0, -6.9), neckrow(-6.4, 5.2, 3.0, -7.2)]
def tps(src, dst, q, lam=.05):
    k = lambda r2: r2 * np.log(r2 + 1e-9); n = len(src)
    K = k(((src[:, None] - src[None]) ** 2).sum(-1)) + np.eye(n) * lam; Pm = np.c_[np.ones(n), src]
    M = np.block([[K, Pm], [Pm.T, np.zeros((3, 3))]]); c = np.linalg.solve(M, np.r_[dst, np.zeros((3, dst.shape[1]))])
    qf = q.reshape(-1, 2)
    return (k(((qf[:, None] - src[None]) ** 2).sum(-1)) @ c[:n] + np.c_[np.ones(len(qf)), qf] @ c[n:]).reshape(q.shape)


# generic head landmark (x, z) -> where it is in the frame (measured on Steve_fb.png)
CL = [(-1.6, 9.9, 521, 179), (1.6, 9.9, 560, 177), (-3.05, 10.15, 506, 179), (3.05, 10.15, 576, 176), (-4.5, 10.3, 489, 178), (4.5, 10.3, 593, 175),
      (0, 6.4, 540, 220), (-1.55, 6.0, 527, 222), (1.55, 6.0, 553, 221), (0, 5.35, 540, 227), (-1.4, 11.5, 522, 163), (1.4, 11.5, 560, 161),
      (-3.9, 12.1, 495, 158), (3.9, 12.1, 585, 156), (-2.5, 4.0, 515, 245), (2.5, 4.0, 568, 243), (0, 3.95, 541, 244), (0, 2.9, 541, 252), (0, 4.6, 541, 238),
      (0, .1, 541, 277), (-1.9, .6, 519, 273), (2.0, .6, 562, 272), (-4.2, 2.1, 494, 262), (4.4, 2.1, 588, 260), (-6.1, 5.6, 478, 228), (6.1, 5.4, 604, 226),
      (-6.6, 8.6, 472, 192), (6.6, 8.6, 610, 190), (0, 9.2, 540, 188), (0, 14, 540, 140), (0, 17.4, 540, 108), (-4.3, 14.6, 497, 135), (4.6, 14.6, 584, 133)]
LM = A(CL, float)
FS = .97; XS = ENV('XS', .92)
ZT = [(-12, -11.6), (0, 0), (10, 9.3), (14, 13.6), (17.4, 17.2), (22.2, 20.6)]
zt = lambda z: tab(z, ZT)
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f) * ss(19, 16.5, z); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - CX) * PX + (1 - w) * (x * XS + (540 - CX) * PX)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, s_ in ((-5, .90), (-4, .90), (-3, .92), (-2, .95), (-1, 1.0)): full[i, :, 0] = x[i] * s_ + (540 - CX) * PX * (1 - (i + 5) / 4)
full[..., 1] = f * FS; full = full + A([0, HF, HZ])
DOME = [(54, 0, 0, 0), (57, 2.2, 2.4, -3.0), (61, 3.4, 3.6, -4.6), (68, 4.8, 5.3, -6.7), (78, 5.6, 6.6, -8.2), (96, 6.1, 7.9, -9.5), (118, 6.35, 8.6, -10.0),
        (140, 6.4, 8.9, -10.1), (160, 6.3, 9.0, -9.9)]
FC = -.6; HCX = (540 - CX) * PX                                                   # the skull sits over the face, half a centimetre right of the body line
for i in range(len(full) - 5):
    r = full[i]; py = float(PY(r[:, 2].mean())); k = float(ss(150, 132, py))
    if k <= 0: continue
    hw, fd, bd = [float(tab(py, [(t[0], t[j]) for t in DOME])) for j in (1, 2, 3)]
    lf = r[:, 1] - HF - FC; xr = r[:, 0] - HCX; xn = xr * hw / max(np.abs(xr).max(), 1e-6)
    fn_ = np.where(lf > 0, lf * fd / max(lf.max(), 1e-6), lf * bd / min(lf.min(), -1e-6))
    a_, b_ = xn / max(hw, 1e-6), np.where(fn_ > 0, fn_ / max(fd, 1e-6), fn_ / max(-bd, 1e-6)); q_ = (np.abs(a_) ** 2.3 + np.abs(b_) ** 2.3) ** (1 / 2.3) + 1e-9
    xn, fn_ = a_ / q_ * hw, np.where(b_ > 0, b_ / q_ * fd, b_ / q_ * -bd)
    r[:, 0] = r[:, 0] * (1 - k) + (xn + HCX) * k; r[:, 1] = r[:, 1] * (1 - k) + (HF + FC + fn_) * k; r[:, 2] = r[:, 2] * (1 - k) + r[:, 2].mean() * k
full[0, :, :2] = A([HCX, HF + FC]); full[0, :, 2] = Z(54)

# face paint: the photo inside the face oval + the neck, the row's skin tone outside it
oval = poly([(505, 124), (575, 124), (600, 140), (610, 165), (612, 195), (606, 225), (593, 252), (572, 270), (541, 281), (510, 270), (489, 252),
             (475, 225), (469, 195), (470, 165), (480, 140)]) | poly([(498, 262), (584, 262), (592, 300), (590, 352), (540, 362), (490, 352), (488, 300)])
skin = (img[..., 0] > img[..., 1] + 12) & (img[..., 1] >= img[..., 2] - 4) & (lum > 60) & (lum < 245)
valid = oval & ~((ys > 268) & (lum < 120))                                       # no jacket collar in the neck
valid = cv2.erode(valid.astype(np.uint8), ker(3)) > 0
FACEF = fill_on(img, valid, 2.0)
skin_c = np.median(img[222:236, 492:508].reshape(-1, 3), 0); print('skin', skin_c.round(1))
rows_ok = np.zeros(H, bool); rowsk = np.zeros((H, 3), np.float32)
for y in range(120, 360):
    m_ = valid[y] & skin[y]
    if 165 < y < 255: m_ &= np.abs(np.arange(W) - 540) > 26                     # cheeks, not the nose and mouth
    if m_.sum() > 8: rowsk[y] = np.median(img[y, m_], 0); rows_ok[y] = True
rowsk = np.stack([np.interp(np.arange(H), np.flatnonzero(rows_ok), rowsk[rows_ok, j]) for j in range(3)], -1)
rowsk = cv2.GaussianBlur(rowsk.reshape(-1, 1, 3), (1, 0), sigmaX=1, sigmaY=10).reshape(-1, 3)
skin_at = lambda py: np.stack([np.interp(py, np.arange(H), rowsk[:, j]) for j in range(3)], -1)
inside = cv2.GaussianBlur(cv2.erode(valid.astype(np.uint8), ker(9)).astype(np.float32), (0, 0), 4)[..., None]
FACE2 = FACEF * inside + rowsk[:, None, :] * .97 * (1 - inside)
def paint_head(d):
    x, py = d['x'], d['py']
    n = normals(d['P']); pyc = np.clip(py, 110, 360); sk_ = skin_at(pyc) * (.95 + noise(x.shape, 2, 2, .02))[..., None]
    fr = sample(FACE2, CX + x / PX, pyc)
    wf = ss(-.15, .30, n[..., 1])[..., None]
    return fr * wf + sk_ * .92 * (1 - wf)
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)

# ears: his short hair leaves them out (y 150-215 in the frame); a cupped flap on each side of the head, rim standing off at the back
def ear(sg):
    rows = []; zt0, zt1 = float(Z(150)), float(Z(214))
    for t_ in np.linspace(0, 1, 9):
        z_ = zt0 + (zt1 - zt0) * t_; hr = full[np.argmin(np.abs(full[:, :, 2].mean(1) - z_))]
        side = hr[(hr[:, 0] - HCX) * sg > 0]; xb = HCX + sg * (np.abs(side[:, 0] - HCX).max() * .96)
        wdt = 3.1 * np.sin(np.pi * (t_ * .88 + .06)) ** .6 + .3; f0 = HF + .4 - .5 * t_
        row = []
        for s_ in np.linspace(0, 1, 7):
            out = (.25 + 1.5 * s_ ** 1.4) * (.45 + .55 * np.sin(np.pi * t_))
            row.append([xb + sg * out, f0 - s_ * wdt, z_ + .5 * s_ * (1 - t_) - .3 * s_ * t_])
        rows.append(row)
    return A(rows)
def paint_ear(d):
    u, v, py = d['u'], d['v'], d['py']; c = skin_at(np.clip(py, 150, 215)) * .93
    bowl = G(u, .42, .2) * G(v, .55, .22); rim = G(u, .92, .07)
    return c * (1 - .38 * bowl - .12 * G(v, .5, .4) * G(u, .15, .1))[..., None] + (14 * rim)[..., None]
for i, sg in enumerate((-1, 1)): add('Head', ear(sg), (960 - 32 * i, 96, 992 - 32 * i, 140), paint_ear, group=3 + i, ref=[HCX, HF - 1, HZ + 8])

# ================================================================== HAIR: short, messy, swept up and to his left; ears show below it
def resample(Gr, nr, nc):
    r = np.linspace(0, Gr.shape[0] - 1, nr); c = np.linspace(0, Gr.shape[1] - 1, nc)
    r0 = np.clip(np.floor(r).astype(int), 0, Gr.shape[0] - 2); c0 = np.clip(np.floor(c).astype(int), 0, Gr.shape[1] - 2); a = (r - r0)[:, None, None]; b = (c - c0)[None, :, None]
    g = lambda i, j: Gr[i][:, j]
    return (g(r0, c0) * (1 - b) + g(r0, c0 + 1) * b) * (1 - a) + (g(r0 + 1, c0) * (1 - b) + g(r0 + 1, c0 + 1) * b) * a
HG = resample(full[:-5], 50, 57)
hd = (lum < 110) & (ys < 262) & (np.abs(xs - 540) < 120) & ~(cv2.erode(oval.astype(np.uint8), ker(15)) > 0)
hd = cv2.morphologyEx(hd.astype(np.uint8), cv2.MORPH_OPEN, ker(3)) > 0
hd = cv2.morphologyEx(hd.astype(np.uint8), cv2.MORPH_CLOSE, ker(7)) > 0
def outline(y):
    c = np.flatnonzero(hd[int(y)]); return ((540 - c.min()) + (c.max() - 540)) / 2 * PX if len(c) > 4 else 0
HOUT = np.array([outline(y) for y in range(H)], np.float32); HOUT = cv2.GaussianBlur(HOUT.reshape(-1, 1), (1, 0), sigmaX=1, sigmaY=4).ravel()
print('hair outline cm py 60/120/160/200:', [round(float(HOUT[y]), 1) for y in (60, 120, 160, 200)], 'top of hair', int(np.flatnonzero(hd[:, 532:548].any(1)).min()))
OPEN = [(116, -40), (124, 0), (130, 30), (138, 48), (147, 60), (158, 68), (175, 74), (200, 74), (230, 70)]   # the face opening, px either side of the face centre
n_ = normals(HG); xl = HG[..., 0] - HCX; fl = HG[..., 1] - HF; pyh = PY(HG[..., 2])
opn = tab(pyh, OPEN) * PX
face_ = ss(opn + .35, opn - .35, np.abs(xl)) * ss(-2.5, 0, fl) * (pyh > 118)
bottom = 160 + 8 * ss(1.0, -1.5, fl) + 84 * ss(-2.5, -7, fl)                    # lowest hair: 160 at the temples, over the ears, 252 at the nape
hair = (1 - face_) * ss(bottom + 5, bottom - 5, pyh); taper = .25 + .75 * ss(bottom + 4, bottom - 30, pyh)
rowhw = np.abs(xl).max(1, keepdims=True)
TSIDE = np.clip(np.interp(pyh, np.arange(H), HOUT) - rowhw, .6, 2.6)
TFB = tab(pyh, [(0, 2.8), (120, 2.4), (200, 1.6), (240, 1.0), (262, .6)])
TFR = tab(pyh, [(0, 3.0), (100, 2.4), (124, 1.0)])
nx, nf = np.abs(n_[..., 0]), n_[..., 1]
T = nx ** 1.5 * TSIDE + (1 - nx ** 1.5) * (ss(0, .5, nf) * TFR + (1 - ss(0, .5, nf)) * TFB)
lump = cv2.GaussianBlur(rng.normal(0, 1, HG.shape[:2]).astype(np.float32), (0, 0), 1.0); lump = lump / lump.std() * .12 * ss(30, 70, pyh)
t = hair * T * taper * (1 + lump)
C0 = A([HCX, HF - 1, HZ + 9.0]); rad = HG - C0; rad /= np.linalg.norm(rad, axis=-1, keepdims=True)
dirn = n_ * .55 + rad * .45; dirn /= np.linalg.norm(dirn, axis=-1, keepdims=True)
HAIR = HG + dirn * t[..., None] - n_ * ((1 - hair) * .25)[..., None]
KEEP = int(np.flatnonzero(hair.max(1) > .02).max()) + 2; HAIR = HAIR[:KEEP]
HAIR[:, 0] = HAIR[:, -1] = (HAIR[:, 0] + HAIR[:, -1]) / 2                                # close the seam down the back of the head
HM = (cv2.erode(hd.astype(np.uint8), ker(5)) > 0) & (lum < 100)
FRH = fill_on(img, HM, 2.5)
HT = img[58:110, 488:592]; HT2 = np.concatenate([HT, HT[:, ::-1]], 1); HT2 = np.concatenate([HT2, HT2[::-1]], 0)
TILE = np.tile(HT2, (H // HT2.shape[0] + 1, W // HT2.shape[1] + 1, 1))[:H, :W].astype(np.float32)
TILE = np.minimum(TILE, cv2.GaussianBlur(TILE, (0, 0), 3) * 1.25)
TILE = TILE * (np.median(FRH[50:100, 480:600].reshape(-1, 3), 0) / np.median(TILE.reshape(-1, 3), 0)) * .88
def paint_hair(d):
    P = d['P']; n = normals(P); py = d['py']; x = d['x']
    c0 = P[..., 0].mean(1, keepdims=True); xs_ = c0 + (x - c0) * (1 - .35 * ss(.3, .9, np.abs(n[..., 0])))
    fr = sample(FRH, CX + xs_ / PX, np.clip(py, 20, 255)); bk_ = sample(TILE, CX - x / PX + 400, np.clip(py, 0, 1900) + 300)
    wf = ss(-.1, .4, n[..., 1])[..., None]; c = fr * wf + bk_ * (1 - wf)
    k = RES / 1024; strand = noise(x.shape, .7 * k, 6 * k, 1) + .5 * noise(x.shape, 4 * k, 4 * k, 1)
    c = cv2.GaussianBlur(c.astype(np.float32), (0, 0), 1.2 * k) * np.clip(1 + .22 * strand, .6, 1.45)[..., None]
    return np.minimum(c, 140)
add('Hair', HAIR, (384, 0, 768, 352), paint_hair)

# ================================================================== JACKET BODY: black leather, padded shoulders, nipped waist, hem at y 858
CT = [(330, 7.6, 5.0, -7.4), (342, 11.0, 5.6, -8.0), (356, 14.6, 6.3, -8.6), (372, 16.6, 7.0, -9.0), (392, 17.2, 7.6, -9.2), (420, 16.8, 8.0, -9.3),
      (470, 16.0, 8.3, -9.2), (540, 15.0, 8.2, -8.9), (610, 13.9, 7.8, -8.5), (680, 13.1, 7.3, -8.1), (720, 13.2, 7.3, -8.1), (780, 14.4, 7.7, -8.6),
      (830, 15.5, 8.2, -9.2), (858, 15.9, 8.5, -9.6)]
TP = 2.4
TA = np.linspace(-np.pi, np.pi, 41)
sh = [ring(hw, ff, fb, TA, TP, 0, Z(py)) for py, hw, ff, fb in CT]
e = sh[-1]; m = e.mean(0); sh.append(m + (e - m) * .92 + A([0, 0, .8]))                       # hem turns in
def top_hide(c, d):
    n = normals(d['P']); t = ss(.35, .75, n[..., 2])[..., None]; return c * (1 - t) + BK_(d['x'], d['py']) * t
def paint_jacket(d):
    c = top_hide(proj(325, 860, shrink=.80)(d), d); py = d['py']
    return c * (1 - .30 * G(py, 857, 3))[..., None]
add('Jacket', A(sh), (0, 352, 640, 672), paint_jacket, group=1)

# collar: a tall stand round the neck that flares outward at the top, open in a V at the front
COL = [(350, 8.8, 6.0, -8.4, 30), (336, 8.0, 5.4, -7.8, 31), (318, 7.6, 5.2, -7.6, 34), (302, 8.6, 5.9, -8.3, 38), (292, 9.6, 6.4, -8.9, 41)]
def collar():
    R = []
    for py, hw, ff, fb, op in COL:
        psi = np.linspace(np.radians(op), 2 * np.pi - np.radians(op), 41); R.append(ring(hw, ff, fb, psi, 2.2, 0, Z(py)))
    return A(R)
def paint_collar(d):
    c = FR_(d['x'], np.clip(d['py'], 288, 370)); n = normals(d['P']); wf = ss(.1, .5, n[..., 1])[..., None]
    base = BK_(d['x'], d['py'] + 200) * .9
    c = np.clip(c, 0, 255) * wf + base * (1 - wf)
    return c * (1 - .25 * ss(.85, 1, d['v']))[..., None] * (1 + .25 * G(d['v'], .02, .05))[..., None]   # lit fold at the top edge, dark where it meets the shoulders
add('Jacket', collar(), (768, 0, 1024, 96), paint_collar, group=2)

def tube_path(C, ts, radf, nseg=15, flat=1.0, sg=1):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    cen = np.stack([np.interp(ts * L[-1], L, C[:, j]) for j in range(3)], -1); a = np.linspace(0, 2 * np.pi, nseg) + np.pi; rows = []
    for i, t_ in enumerate(ts):
        T_ = unit(cen[min(i + 1, len(ts) - 1)] - cen[max(i - 1, 0)]); e2 = unit(A([0, 1, 0]) - T_ * T_[1]); e1 = np.cross(T_, e2)
        if e1[0] * sg < 0: e1 = -e1
        r = float(radf(t_)); rows.append(cen[i] + (np.cos(a) * r)[:, None] * e1 + (np.sin(a) * r * flat)[:, None] * e2)
    return rows, cen, T_
def paint_hand(kind):
    def fn(d):
        u, v = d['u'], d['v']; k = RES / 1024; sk_ = skin_c * .92 + noise(u.shape, 3 * k, 3 * k, 2.5)[..., None]
        if kind == 'finger':
            s = -16 * (G(v, .52, .025) + G(v, .76, .02)) * (1 - .4 * G(u, .5, .22)) - 9 * (G(u, .25, .05) + G(u, .75, .05))
            sk_ = sk_ + s[..., None] * A([.8, 1, 1]); nail = (np.abs(u - .5) < .095) & (v > .82) & (v < .955); sk_[nail] = skin_c * 1.05 + A([8, 4, 6])
            return sk_
        kn = -10 * sum(G(v, .9, .03) * G(u, q, .04) for q in (.37, .46, .55, .64)) + 6 * G(u, .5, .25) - 8 * G(v, .05, .08)
        return sk_ + kn[..., None]
    return fn
def hand(sg, C, T, idx):
    """palm + 4 fingers + thumb (same build as the cast so rig.py finds wrist, knuckles and thumb), hanging along the arm, relaxed curl"""
    o = C + T * .2; med = A([-sg * 1., 0, 0]); u = unit(T * .85 + A([0, 0, -1.]) * .15)
    w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n
    HS = 1.03
    ph = lambda a, b, c: o + (u * a + w * b + n * c) * HS
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a_, hw, th, cn in [(-2.2, 1.9, 1.5, 0), (.3, 2.3, 1.6, 0), (2.6, 2.9, 1.5, .1), (5.2, 3.3, 1.4, .12), (7.6, 3.45, 1.1, .05), (8.5, 3.1, .72, 0)]:
        P.append([ph(a_ - .7 * (a_ > 7) * max(0, -np.sin(q)), hw * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, cn + th * np.cos(q)) for q in t])
    P.append([ph(8.6, 0, 0)] * 9); add('Hands', P, (768, 280, 864, 352), paint_hand('palm'), group=idx)
    for j, (b, a0, L, r, curl, spr) in enumerate([(2.55, 7.7, 6.8, .78, (14, 22, 16), 5), (.85, 8.0, 7.5, .80, (18, 26, 18), 1), (-.8, 7.8, 7.0, .77, (22, 30, 20), -3), (-2.35, 7.0, 5.6, .68, (26, 32, 22), -8)]):
        p = ph(a0 - .6, b, .05); pts = [p]; th = 0; d0 = u * np.cos(np.radians(spr)) + w * np.sin(np.radians(spr))
        for seg, cu_ in zip((.46, .30, .24), curl): th += np.radians(cu_); p = p + (d0 * np.cos(th) + n * np.sin(th)) * L * HS * seg; pts.append(p)
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r * HS, 5, n), (864, 280, 960, 352), paint_hand('finger'), group=idx + 1 + j)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.4 * HS; p2 = p1 + d2 * 2.6 * HS; p3 = p2 + d3 * 1.9 * HS
    add('Hands', tube([b0, p1, p2, p3], A([1.3, 1.0, .86, .65]) * HS, 5, unit(n - w * .35)), (864, 280, 960, 352), paint_hand('finger'), group=idx + 6)

# ================================================================== LONG SLEEVES (to the wrist) + hands
SL = [(372, 16.0, -1.0), (420, 17.0, -1.0), (480, 17.8, -1.0), (600, 18.9, -1.1), (700, 20.5, -1.2), (800, 21.8, -1.3), (906, 23.2, -1.3)]
SR = [(0, 3.8), (.05, 5.0), (.15, 5.2), (.3, 4.8), (.5, 4.45), (.75, 4.0), (.95, 3.65), (1.0, 3.6)]
def sleeve(sg):
    C = A([[sg * xo, f_, float(Z(py))] for py, xo, f_ in SL])
    ts = np.r_[0, .02, .05, .09, .14, .2, .27, .34, .42, .5, .58, .66, .74, .82, .89, .95, 1.0]
    rows, cen, T_ = tube_path(C, ts, lambda t_: tab(t_, SR), 17, 1.0, sg)
    top = cen[0] + A([0, 0, 1.5]); rows.insert(0, np.tile(top, (len(rows[0]), 1)))                                 # round shoulder cap
    e = rows[-1]; m = e.mean(0); rows.append(m + (e - m) * .82 + T_ * -.8)                                         # cuff turned in
    return A(rows), (cen[-1], T_)
def paint_sleeve(d):
    c = top_hide(proj(360, 905, shrink=.78)(d), d); py = d['py']
    return c * (1 - .30 * G(py, 905, 3))[..., None]
for i, sg in enumerate((-1, 1)):
    S_, (end, T_) = sleeve(sg)
    add('Jacket', S_, (640 + 192 * i, 352, 832 + 192 * i, 672), paint_sleeve, group=10 + i)
    hand(sg, end - T_ * 1.6, T_, 20 + 10 * i)                                                       # the wrist starts just inside the cuff

# ================================================================== TROUSERS: black leather, straight legs, a slight flare and break over the boots
PB = back_tile(LP)
PT = [(845, 14.8, 7.6, -9.0), (880, 15.2, 7.9, -9.5), (920, 15.6, 8.0, -9.9), (960, 15.9, 8.0, -10.2), (990, 15.9, 7.5, -9.8), (1008, 15.3, 6.5, -8.8)]
PSIJ = np.linspace(-np.pi, np.pi, 33)
pel = A([ring(hw, ff, fb, PSIJ, 2.3, 0, Z(py)) for py, hw, ff, fb in PT])
FRP = lambda x, py: FR_(x, np.where((py > 975) & (np.abs(x) < 6), 975 - (py - 975) * .6, py))          # below the fly: leather mirrored from above, not the gap between the legs
add('Pants', pel, (0, 672, 384, 800), proj(870, 1000, front=FRP, back=PB), group=1)
e = pel[-1]; m = e.mean(0)
add('Pants', A([e, m + (e - m) * .7 + A([0, 0, 2.5]), np.tile(m + A([0, 0, 5.0]), (len(e), 1))]), (960, 316, 1024, 352), lambda d: np.broadcast_to(PT_C * .7, d['P'].shape), inward=True, group=2)
# each leg tube must stay on its own side of the centre line (x > 0), or rig.py weights it as the pelvis and it never bends
LG = [(955, 8.5, 7.7), (1000, 8.9, 8.0), (1040, 9.3, 7.8), (1120, 10.45, 7.25), (1200, 11.6, 6.65), (1280, 12.6, 6.2), (1360, 13.6, 6.6), (1440, 14.3, 6.95),
      (1520, 14.8, 6.9), (1600, 15.5, 6.8), (1680, 16.2, 7.0), (1730, 16.8, 7.2), (1765, 17.4, 7.4), (1790, 17.8, 7.6)]
LA = np.linspace(-np.pi, np.pi, 21)
def leg(sg):
    R = []
    for py, cx, hw in LG:
        fc = float(tab(py, [(955, 0), (1300, .4), (1600, -.3), (1790, -.6)])); r = ring(hw, fc + hw * .9, fc - hw * 1.0, LA, 2.2, sg * cx, Z(py))
        if py == 1790: r[:, 2] += 1.6 * G(np.cos(LA), 1, .5)                                   # the hem breaks over the boot at the front
        r[-1] = r[0]; R.append(r)
    R = A(R); e = R[-1]; m = e.mean(0); return A(list(R) + [m + (e - m) * .9 + A([0, 0, 1.2])])
def paint_leg(d):
    c = proj(950, 1772, soft=.35, back=PB, shrink=.78)(d); return c * (1 - .30 * G(d['py'], 1788, 3))[..., None]
for i, sg in enumerate((-1, 1)):
    add('Pants', leg(sg), (768 + 128 * i, 672, 896 + 128 * i, 1024), paint_leg, group=3 + i)

# ================================================================== BOOTS: chunky black leather lace-ups, thick lugged sole and heel, toes out
FT = [(-10.0, 3.9, 0, 12.0), (-9.4, 4.7, 0, 13.6), (-7.8, 5.0, 0, 14.0), (-5.0, 5.1, 0, 14.0), (-2.0, 5.1, 0, 13.6), (1.0, 5.1, 0, 12.4), (3.8, 5.2, 0, 10.2),
      (6.4, 5.4, 0, 8.6), (9.0, 5.5, 0, 7.8), (11.6, 5.5, 0, 7.2), (14.0, 5.3, 0, 6.6), (16.0, 4.9, .1, 6.0), (17.8, 4.0, .3, 5.0), (19.0, 2.6, .7, 3.8)]
SO = 3.0
R_ = []
for f_, w_, b, t in FT:
    h = [(0, b), (w_ * .98, b), (w_ * 1.04, b + .5 * SO), (w_ * 1.04, b + SO), (w_ * .97, b + SO + (t - b - SO) * .5), (w_ * .66, b + (t - b) * .95), (0, t)]
    R_.append([(x_, f_, z_) for x_, z_ in h] + [(-x_, f_, z_) for x_, z_ in h[-2::-1]])
R_ = A(R_, float); e0 = R_[0].copy(); e0[:, 0] = 0; e0[:, 2] = 6.0; e1 = R_[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 2.2; FOOT = np.concatenate([e0[None], R_, e1[None]])
BOOTM = IN & (ys > 1775)
BOOTF = fill_on(img, BOOTM, 2.0)
def paint_boot(sg, xc, a):
    def fn(d):
        x, f, z, py = d['x'], d['f'], d['z'], d['py']; k = RES / 1024; lf = (x - sg * xc) * np.sin(a) + (f - .4) * np.cos(a); lx = (x - sg * xc) * np.cos(a) - (f - .4) * np.sin(a)
        n = normals(d['P'])
        lea = A([44, 41, 40.]) * (1 + noise(z.shape, 1.5 * k, 1.5 * k, .10))[..., None]
        lea = lea + (38 * G(z, 6.5, 2.2) * ss(12, 17, lf) * (1 - ss(.5, 1, np.abs(lx) / 5.5)))[..., None]     # polished shine on the toe
        ph = sample(BOOTF, CX + x / PX, np.clip(py, 1778, 1866)); wf = ss(.2, .6, n[..., 1])[..., None] * (z < 9)[..., None]
        c = ph * wf * .9 + lea * (1 - wf * .9)
        sole = z < SO
        c = np.where(sole[..., None], A([24, 23, 23.]) * (1 + noise(z.shape, 2 * k, 2 * k, .08))[..., None], c)
        c = c * (1 - .5 * G(z, SO * .5, .22) * (lf > -9))[..., None] + (22 * G(z, SO + .15, .12))[..., None]   # tread line + the welt stitched round the top of the sole
        lace = (lf > 2.0) & (lf < 12.0) & (np.abs(lx) < 1.7) & (z > 7.0) & (np.abs(np.mod(lf - 2, 1.7) - .85 - lx * .4) < .25)
        c = np.where(lace[..., None], A([30, 28, 27.]), c)
        eye = (lf > 2.0) & (lf < 12.0) & (np.abs(np.abs(lx) - 2.0) < .25) & (np.abs(np.mod(lf - 2, 1.7) - .85) < .25)
        return np.where(eye[..., None], A([120, 118, 112.]), c)
    return fn
for i, sg in enumerate((-1, 1)):
    xc = 20.2; a = np.radians(15 * sg); x_, f_ = FOOT[..., 0], FOOT[..., 1]
    P = np.stack([x_ * np.cos(a) + f_ * np.sin(a) + sg * xc, -x_ * np.sin(a) + f_ * np.cos(a) + .4, FOOT[..., 2]], -1)
    add('Boots', P, (192 * i, 848, 192 + 192 * i, 1024), paint_boot(sg, xc, a), group=4 + i)

# ------------------------------------------------------------------ bake
atlas = np.zeros((RES, RES, 4), np.float32); atlas[..., :3] = 20; atlas[..., 3] = 255; done = set()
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
for name in [n for n in ['Head', 'Hair', 'Jacket', 'Hands', 'Pants', 'Boots']]:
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
    meshes.append(dict(name='Steve_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Steve_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Steve_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_steve'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Steve_Body')], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
