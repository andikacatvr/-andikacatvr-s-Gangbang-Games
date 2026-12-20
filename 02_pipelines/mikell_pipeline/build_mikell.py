"""Mikell V1 (second male fighter): Indonesian high-school boy. Thick curly black hair, scowl; white short-sleeved school shirt (open collar,
breast pocket with the school badge, untucked), bare forearms, grey-blue straight trousers, black canvas low-top sneakers with white rubber
soles and toe caps. (The photo's black sling bag is built only with env BAG=1.)
Same grid pipeline as Lucius and the girls, the cast's 1.70 m frame and rig proportions, so rig_pipeline/rig.py rules apply:
  Head (face, neck), Hair (curly shell), Shirt (body + collar + two short sleeves), Arms (bare forearms), Hands, Bag (strap + bag), Pants, Sneakers.
Only a front photo exists (prep_mikell.py: Mikell_fb.png). It is projected where the surface faces forward; the back is painted from the
part's own colour (shirt white, the trouser cloth, a tile of his curls for the back of the head). The strap and bag are cut out of the photo
(inpainted) before it is used as paint, because they are geometry of their own.
usage: build_mikell.py Mikell_fb.png out.glb [atlas_res]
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
rng = np.random.default_rng(25)
BAG = os.environ.get('BAG') == '1'   # the sling bag is off (it stays cut out of the photo so the shirt is clean); BAG=1 brings it back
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
CX = 535.5                                                                      # between the pupils (505 / 564) and between the legs
# the strap and the bag are geometry: cut them out of the photo, so the shirt and trousers behind them are painted clean
bagm = (lum < 80) & (xs > 612) & (xs < 772) & (ys > 288) & (ys < 948)
bagm = cv2.dilate(bagm.astype(np.uint8), ker(9))
CLEAN = cv2.inpaint(np.clip(img, 0, 255).astype(np.uint8), bagm, 9, cv2.INPAINT_TELEA).astype(np.float32)
FR_ = lambda x, py: sample(CLEAN, CX + x / PX, py)
SH_C = np.median(img[(lum > 200) & (ys > 600) & (ys < 850) & (np.abs(xs - CX) < 120)].reshape(-1, 3), 0)          # the shirt's white
PT_C = np.median(img[(ys > 1100) & (ys < 1500) & (np.abs(xs - 400) < 40)].reshape(-1, 3), 0)                       # the trouser cloth
print('shirt', SH_C.round(1), 'trousers', PT_C.round(1))
def back_cloth(base, amp=.06, sx=6, sy=14, seed=0):
    """back of a garment we never saw: its colour, darker than the lit front, with soft vertical folds"""
    n = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=sx, sigmaY=sy); n = n / n.std()
    n2 = cv2.GaussianBlur(np.random.default_rng(seed + 1).normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=1.5, sigmaY=sy * 2.5); n = n + .6 * n2 / n2.std()   # long thin creases
    L = np.clip(base * .90 * (1 + amp * n)[..., None], 0, 255).astype(np.float32)
    return lambda x, py: sample(L, CX - x / PX, py)
BK_ = back_cloth(SH_C, .035, 9, 45)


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


# ================================================================== HEAD (generic head in local cm: z from chin, f from ear axis), as in Lucius' builder
HZ = float(Z(CHIN)); HF = -1.0
W_ = [(22, 2.2), (20.5, 4.4), (18.5, 5.8), (16.5, 6.4), (14, 6.8), (12, 6.85), (10, 6.75), (8.2, 6.65), (6.5, 6.35),
      (5.2, 6.0), (4, 5.6), (3, 5.2), (1.9, 4.8), (1.0, 4.4), (0.1, 4.1)]                     # a young, narrower jaw than Lucius
PROF = [(22, 1.5), (20.5, 4.6), (18.5, 6.9), (16.5, 8.2), (14, 8.9), (12, 9.05), (11, 8.9), (10, 8.6), (8.5, 8.65),
        (6.5, 8.85), (5.4, 9.0), (4, 9.0), (3, 8.8), (2.2, 8.5), (1.1, 8.6), (0.1, 8.0)]
BACK = [(22, -4.0), (20.5, -6.8), (18.5, -8.6), (16, -9.5), (12, -9.6), (9, -9.0), (6, -7.8), (3, -6.8), (0, -6.3)]
def face_f(x, z):
    w = tab(z, W_); ax = np.abs(x); t = np.clip(ax / w, 0, 1)
    f = tab(z, PROF) * (1 - t ** 2.5) ** .5
    nose = tab(z, [(11.2, 0), (10.2, .15), (9.2, .5), (8, .95), (7, 1.4), (6.4, 1.65), (5.9, 1.5), (5.35, .3), (4.9, 0)])
    f = f + nose * np.exp(-(ax / tab(z, [(10, .85), (8, 1.0), (6.4, 1.35), (5.4, 1.6)])) ** 2)      # a broader nose
    f = f - .80 * G(ax, 2.9, 1.4) * G(z, 10.1, 1.0) + .45 * G(ax, 2.6, 2.4) * G(z, 11.9, .7)     # heavy brow over the scowl
    f = f + .40 * G(ax, 4.3, 1.5) * G(z, 7.6, 1.4) - .15 * G(ax, 4.0, 1.6) * G(z, 5.6, 1.2)
    f = f + (.45 * G(z, 4.45, .40) + .52 * G(z, 3.3, .45)) * np.exp(-(ax / 2.1) ** 2)             # full lips
    f = f - .12 * G(z, 3.95, .25) * np.exp(-(ax / 2) ** 2) + .55 * G(z, 1.1, .8) * np.exp(-(ax / 2.0) ** 2)
    return f
SX = A([0, .12, .24, .40, .58, .76, .91, 1.0]); rowsP = []
for zf in [21.5, 20.5, 19.6, 18.6, 17.6, 16.5, 15.2, 14, 12.2, 11.1, 10.1, 9.1, 8.0, 7.1, 6.45, 5.9, 5.35, 4.5, 3.95, 3.3, 2.3, 1.2, .2]:
    w, fb = float(tab(zf, W_)), float(tab(zf, BACK)); x = SX * w; f = face_f(x, zf)
    low = 1 - ss(0, 6.5, zf)
    z = np.minimum(zf + .56 * low * (f.max() - f), zf + 5.0 * low)
    q = np.radians([40, 90])
    x = np.r_[x, w * np.cos(q) * .97]; f = np.r_[f, fb * np.sin(q)]; z = np.r_[z, z[-1], z[-1]]
    x[-1] = 0; rowsP.append(np.stack([x, f, z], -1))
cap = rowsP[0].copy(); cap[:, 0] = 0; cap[:, 1] = -1.4; cap[:, 2] = 22.2; rowsP.insert(0, cap)
def neckrow(zf, hw, ff, fb, dz=0):
    r = ring(hw, ff, fb, np.radians(A([0, 8, 17, 28, 42, 58, 75, 92, 135, 180.])), 2.1, 0, zf); r[-1, 0] = 0
    r[:, 2] += dz * (1 - (r[:, 1] - fb) / (ff - fb)); return r
rowsP += [neckrow(-.15, 4.2, 5.4, -6.2, 2.6), neckrow(-.9, 4.4, 3.6, -6.3, 1.5), neckrow(-3.2, 4.6, 3.2, -6.5, .5),
          neckrow(-5.0, 4.8, 3.0, -6.9), neckrow(-5.9, 5.0, 3.0, -7.1)]

def tps(src, dst, q, lam=.05):
    k = lambda r2: r2 * np.log(r2 + 1e-9); n = len(src)
    K = k(((src[:, None] - src[None]) ** 2).sum(-1)) + np.eye(n) * lam; Pm = np.c_[np.ones(n), src]
    M = np.block([[K, Pm], [Pm.T, np.zeros((3, 3))]]); c = np.linalg.solve(M, np.r_[dst, np.zeros((3, dst.shape[1]))])
    qf = q.reshape(-1, 2)
    return (k(((qf[:, None] - src[None]) ** 2).sum(-1)) @ c[:n] + np.c_[np.ones(len(qf)), qf] @ c[n:]).reshape(q.shape)

# generic head landmark (x, z) -> where it is in the frame (measured on the 5x grid of the face)
CL = [(-1.6, 9.9, 520, 176), (1.6, 9.9, 549, 176), (-3.05, 10.15, 505, 174), (3.05, 10.15, 564, 174), (-4.5, 10.3, 490, 175), (4.5, 10.3, 580, 174),
      (0, 6.4, 536, 214), (-1.55, 6.0, 521, 215), (1.55, 6.0, 552, 215), (0, 5.35, 536, 222), (-1.4, 11.5, 522, 166), (1.4, 11.5, 548, 165),
      (-3.9, 12.1, 487, 162), (3.9, 12.1, 584, 160), (-2.5, 4.0, 513, 241), (2.5, 4.0, 559, 241), (0, 3.95, 536, 241), (0, 2.9, 536, 249), (0, 4.6, 536, 235),
      (0, .1, 536, 276), (-1.9, .6, 515, 272), (2.0, .6, 557, 272), (-4.2, 2.1, 493, 262), (4.4, 2.1, 580, 262), (-6.1, 5.6, 480, 230), (6.1, 5.4, 593, 230),
      (-6.6, 8.6, 474, 195), (6.6, 8.6, 599, 195), (0, 9.2, 535, 184), (0, 14, 535, 135), (0, 17.4, 535, 100), (-4.3, 14.6, 495, 128), (4.6, 14.6, 577, 128)]
LM = A(CL, float)
FS = .97; XS = ENV('XS', .92)
ZT = [(-12, -11.6), (0, 0), (10, 9.3), (14, 13.6), (17.4, 17.2), (22.2, 20.6)]
zt = lambda z: tab(z, ZT)
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f) * ss(19, 16.5, z); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - CX) * PX + (1 - w) * (x * XS)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, s_ in ((-5, .90), (-4, .90), (-3, .92), (-2, .95), (-1, 1.0)): full[i, :, 0] = x[i] * s_
full[..., 1] = f * FS; full = full + A([0, HF, HZ])
DOME = [(54, 0, 0, 0), (57, 2.2, 2.4, -3.0), (61, 3.4, 3.6, -4.6), (68, 4.8, 5.3, -6.7), (78, 5.6, 6.6, -8.2), (96, 6.1, 7.9, -9.5), (118, 6.35, 8.6, -10.0),
        (140, 6.4, 8.9, -10.1), (160, 6.3, 9.0, -9.9)]
FC = -.6
for i in range(len(full) - 5):
    r = full[i]; py = float(PY(r[:, 2].mean())); k = float(ss(150, 132, py))
    if k <= 0: continue
    hw, fd, bd = [float(tab(py, [(t[0], t[j]) for t in DOME])) for j in (1, 2, 3)]
    lf = r[:, 1] - HF - FC; xn = r[:, 0] * hw / max(np.abs(r[:, 0]).max(), 1e-6)
    fn_ = np.where(lf > 0, lf * fd / max(lf.max(), 1e-6), lf * bd / min(lf.min(), -1e-6))
    a_, b_ = xn / max(hw, 1e-6), np.where(fn_ > 0, fn_ / max(fd, 1e-6), fn_ / max(-bd, 1e-6)); q_ = (np.abs(a_) ** 2.3 + np.abs(b_) ** 2.3) ** (1 / 2.3) + 1e-9
    xn, fn_ = a_ / q_ * hw, np.where(b_ > 0, b_ / q_ * fd, b_ / q_ * -bd)
    r[:, 0] = r[:, 0] * (1 - k) + xn * k; r[:, 1] = r[:, 1] * (1 - k) + (HF + FC + fn_) * k; r[:, 2] = r[:, 2] * (1 - k) + r[:, 2].mean() * k
full[0, :, :2] = A([0, HF + FC]); full[0, :, 2] = Z(54)

# face paint: the photo inside the face oval (forehead curls included), the row's skin tone outside it
oval = poly([(497, 108), (575, 108), (597, 140), (604, 175), (601, 205), (594, 232), (577, 258), (556, 275), (536, 281), (515, 275), (494, 258), (480, 232),
             (473, 205), (471, 175), (476, 140)]) | poly([(500, 270), (580, 270), (584, 300), (566, 318), (536, 334), (506, 318), (496, 300)])
skin = (img[..., 0] > img[..., 1] + 12) & (img[..., 1] >= img[..., 2] - 4) & (lum > 60) & (lum < 225)
valid = oval & ~((lum > 200) & (img.max(2) - img.min(2) < 40))                  # no shirt collar in it
valid = cv2.erode(valid.astype(np.uint8), ker(3)) > 0
FACEF = fill_on(img, valid, 2.0)
skin_c = np.median(img[225:236, 494:510].reshape(-1, 3), 0); print('skin', skin_c.round(1))
rows_ok = np.zeros(H, bool); rowsk = np.zeros((H, 3), np.float32)
for y in range(100, 330):
    m_ = valid[y] & skin[y]
    if 165 < y < 250: m_ &= np.abs(np.arange(W) - CX) > 26                      # cheeks, not the nose and mouth
    if m_.sum() > 8: rowsk[y] = np.median(img[y, m_], 0); rows_ok[y] = True
rowsk = np.stack([np.interp(np.arange(H), np.flatnonzero(rows_ok), rowsk[rows_ok, j]) for j in range(3)], -1)
rowsk = cv2.GaussianBlur(rowsk.reshape(-1, 1, 3), (1, 0), sigmaX=1, sigmaY=10).reshape(-1, 3)
skin_at = lambda py: np.stack([np.interp(py, np.arange(H), rowsk[:, j]) for j in range(3)], -1)
inside = cv2.GaussianBlur(cv2.erode(valid.astype(np.uint8), ker(9)).astype(np.float32), (0, 0), 4)[..., None]
FACE2 = FACEF * inside + rowsk[:, None, :] * .97 * (1 - inside)
def paint_head(d):
    x, py = d['x'], d['py']
    n = normals(d['P']); pyc = np.clip(py, 90, 340); sk_ = skin_at(pyc) * (.95 + noise(x.shape, 2, 2, .02))[..., None]
    fr = sample(FACE2, CX + x / PX, pyc)
    wf = ss(-.15, .30, n[..., 1])[..., None]
    return fr * wf + sk_ * .92 * (1 - wf)
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)

# ================================================================== HAIR: a thick shell of curls over the skull, open over the face
def resample(Gr, nr, nc):
    r = np.linspace(0, Gr.shape[0] - 1, nr); c = np.linspace(0, Gr.shape[1] - 1, nc)
    r0 = np.clip(np.floor(r).astype(int), 0, Gr.shape[0] - 2); c0 = np.clip(np.floor(c).astype(int), 0, Gr.shape[1] - 2); a = (r - r0)[:, None, None]; b = (c - c0)[None, :, None]
    g = lambda i, j: Gr[i][:, j]
    return (g(r0, c0) * (1 - b) + g(r0, c0 + 1) * b) * (1 - a) + (g(r0 + 1, c0) * (1 - b) + g(r0 + 1, c0 + 1) * b) * a
HG = resample(full[:-5], 50, 57)
hd = (lum < 95) & (ys < 268) & (np.abs(xs - CX) < 135) & ~(cv2.erode(oval.astype(np.uint8), ker(15)) > 0)
hd = cv2.morphologyEx(hd.astype(np.uint8), cv2.MORPH_OPEN, ker(3)) > 0
def outline(y):
    c = np.flatnonzero(hd[int(y)]); return ((CX - c.min()) + (c.max() - CX)) / 2 * PX if len(c) > 4 else 0
HOUT = np.array([outline(y) for y in range(H)], np.float32); HOUT = cv2.GaussianBlur(HOUT.reshape(-1, 1), (1, 0), sigmaX=1, sigmaY=4).ravel()
print('hair outline cm py 60/120/160/200:', [round(float(HOUT[y]), 1) for y in (60, 120, 160, 200)], 'top of hair', int(np.flatnonzero(hd[:, int(CX) - 8:int(CX) + 8].any(1)).min()))
# the opening over the face (half width in px from the centre line, per row): hair hangs beside the cheeks down to y 222
OPEN = [(100, -40), (108, 0), (114, 22), (122, 38), (132, 46), (145, 54), (160, 61), (180, 64), (200, 61), (215, 57), (226, 54)]
n_ = normals(HG); xl = HG[..., 0]; fl = HG[..., 1] - HF; pyh = PY(HG[..., 2])
opn = tab(pyh, OPEN) * PX
face_ = ss(opn + .35, opn - .35, np.abs(xl)) * ss(-2.5, 0, fl) * (pyh > 104)            # the opening over the face
bottom = 226 + 10 * ss(1.0, -1.5, fl) + 22 * ss(-1.5, -7, fl)                           # lowest hair: 226 beside the cheeks, 236 over the ears, 258 at the nape
hair = (1 - face_) * ss(bottom + 5, bottom - 5, pyh)
rowhw = np.abs(xl).max(1, keepdims=True)
TSIDE = np.clip(np.interp(pyh, np.arange(H), HOUT) - rowhw, .8, 5.0)
TFB = tab(pyh, [(0, 3.6), (120, 3.4), (200, 2.8), (240, 2.0), (262, 1.0)])
TFR = tab(pyh, [(0, 3.0), (90, 2.8), (115, 1.6)])
nx, nf = np.abs(n_[..., 0]), n_[..., 1]
T = nx ** 1.5 * TSIDE + (1 - nx ** 1.5) * (ss(0, .5, nf) * TFR + (1 - ss(0, .5, nf)) * TFB)
lump = cv2.GaussianBlur(rng.normal(0, 1, HG.shape[:2]).astype(np.float32), (0, 0), 1.1); lump = lump / lump.std() * .18 * ss(30, 70, pyh)
t = hair * T * (1 + lump) - (1 - hair) * .5
C0 = A([0, HF - 1, HZ + 9.0]); rad = HG - C0; rad /= np.linalg.norm(rad, axis=-1, keepdims=True)
dirn = n_ * .55 + rad * .45; dirn /= np.linalg.norm(dirn, axis=-1, keepdims=True)
HAIR = HG + dirn * t[..., None]
HAIR[:, 0] = HAIR[:, -1] = (HAIR[:, 0] + HAIR[:, -1]) / 2                                # close the seam down the back of the head
# hair paint: the photo's curls where the shell faces forward, a tile of the same curls behind
HM = (cv2.erode(hd.astype(np.uint8), ker(5)) > 0) & (lum < 70)
FRH = fill_on(img, HM, 2.5)
HT = img[46:104, 462:612]; HT2 = np.concatenate([HT, HT[:, ::-1]], 1); HT2 = np.concatenate([HT2, HT2[::-1]], 0)
TILE = np.tile(HT2, (H // HT2.shape[0] + 1, W // HT2.shape[1] + 1, 1))[:H, :W].astype(np.float32)
TILE = np.minimum(TILE, cv2.GaussianBlur(TILE, (0, 0), 3) * 1.25)                     # no backdrop specks between the curls
TILE = TILE * (np.median(FRH[60:100, 480:600].reshape(-1, 3), 0) / np.median(TILE.reshape(-1, 3), 0)) * .9
def paint_hair(d):
    P = d['P']; n = normals(P); py = d['py']; x = d['x']
    c0 = P[..., 0].mean(1, keepdims=True); xs_ = c0 + (x - c0) * (1 - .35 * ss(.3, .9, np.abs(n[..., 0])))
    fr = sample(FRH, CX + xs_ / PX, np.clip(py, 8, 262)); bk_ = sample(TILE, CX - x / PX + 400, np.clip(py, 0, 1900) + 300)
    wf = ss(-.1, .4, n[..., 1])[..., None]; c = fr * wf + bk_ * (1 - wf)
    k = RES / 1024; curl = noise(x.shape, 2.2 * k, 2.2 * k, 1)
    c = c * np.clip(1 + .35 * curl, .55, 1.5)[..., None]
    return np.minimum(c, 120)
add('Hair', HAIR, (384, 0, 768, 352), paint_hair)

# ================================================================== SHIRT BODY: white school shirt, loose, untucked (hem at y 872)
CT = [(312, 6.0, 4.4, -6.9), (325, 9.0, 5.0, -7.6), (338, 12.4, 5.6, -8.2), (355, 15.4, 6.4, -8.8), (380, 16.6, 7.4, -9.2), (410, 16.3, 8.1, -9.4),
      (450, 15.7, 8.4, -9.3), (520, 15.0, 8.4, -9.0), (600, 14.6, 8.0, -8.6), (680, 14.6, 7.8, -8.4), (760, 15.4, 8.0, -8.8), (830, 16.3, 8.5, -9.4),
      (872, 16.8, 8.9, -9.9)]
TP = 2.4
ctab = lambda py, j: float(tab(py, [(r[0], r[j]) for r in CT]))
TA = np.linspace(-np.pi, np.pi, 41)
sh = [ring(hw, ff, fb, TA, TP, 0, Z(py)) for py, hw, ff, fb in CT]
e = sh[-1]; m = e.mean(0); sh.append(m + (e - m) * .9 + A([0, 0, .8]))                       # hem turns in
def paint_shirt(d):
    c = proj(300, 880)(d); py = d['py']
    return c * (1 - .25 * G(py, 870, 3))[..., None]
add('Shirt', A(sh), (0, 352, 640, 672), paint_shirt, group=1)
def surf(py, x, back=False):
    """point on the shirt's outer surface at height py, sideways x, front or back + its outward normal"""
    hw, ff, fb = ctab(py, 1), ctab(py, 2), ctab(py, 3); x = np.clip(x, -hw * .995, hw * .995); a = abs(x) / hw
    s = (1 - a ** TP) ** (1 / TP); f = (fb if back else ff) * s
    nx_ = np.sign(x) * a ** (TP - 1) / hw; nf_ = np.sign(f) * (abs(f) / abs(fb if back else ff)) ** (TP - 1) / abs(fb if back else ff)
    return A([x, f, float(Z(py))]), unit(A([nx_, nf_, 0]))

# collar: a stand round the neck, folding over into two points that lie on the chest
COL = [(300, 5.3, 3.9, -6.9, 42, 0), (284, 5.6, 4.0, -7.1, 40, 0), (296, 7.4, 5.3, -8.2, 32, .3), (316, 9.8, 6.3, -9.0, 20, .9), (336, 12.3, 6.9, -9.3, 10, 1.6)]
def collar():
    R = []
    for py, hw, ff, fb, op, drop in COL:
        psi = np.linspace(np.radians(op), 2 * np.pi - np.radians(op), 41); r = ring(hw, ff, fb, psi, 2.2, 0, Z(py))
        r[:, 2] -= drop * G(np.cos(psi), 1, .45); R.append(r)
    return A(R)
def paint_collar(d):
    c = FR_(d['x'], np.clip(d['py'], 280, 360)); n = normals(d['P']); wf = ss(.1, .5, n[..., 1])[..., None]
    base = SH_C * .9 * (1 + noise(d['x'].shape, 2, 2, .03))[..., None]
    c = np.clip(c, 0, 255) * wf + base * (1 - wf)
    return c * (1 - .18 * ss(.85, 1, d['v']))[..., None]
add('Shirt', collar(), (768, 0, 1024, 96), paint_collar, group=2)

# ================================================================== SHORT SLEEVES + bare forearms + hands
SL = [(372, 15.8, -1.0), (400, 16.8, -1.0), (470, 18.4, -1.0), (575, 20.0, -1.0)]
SR = [(0, 3.4), (.1, 4.6), (.2, 5.1), (.35, 5.3), (1.0, 5.2)]
def tube_path(C, ts, radf, nseg=15, flat=1.0, sg=1):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    cen = np.stack([np.interp(ts * L[-1], L, C[:, j]) for j in range(3)], -1); a = np.linspace(0, 2 * np.pi, nseg) + np.pi; rows = []
    for i, t_ in enumerate(ts):
        T_ = unit(cen[min(i + 1, len(ts) - 1)] - cen[max(i - 1, 0)]); e2 = unit(A([0, 1, 0]) - T_ * T_[1]); e1 = np.cross(T_, e2)
        if e1[0] * sg < 0: e1 = -e1
        r = float(radf(t_)); rows.append(cen[i] + (np.cos(a) * r)[:, None] * e1 + (np.sin(a) * r * flat)[:, None] * e2)
    return rows, cen, T_
def sleeve(sg):
    C = A([[sg * xo, f_, float(Z(py))] for py, xo, f_ in SL])
    ts = np.r_[0, .03, .07, .12, .18, .25, .33, .42, .52, .62, .72, .82, .9, .96, 1.0]
    rows, cen, T_ = tube_path(C, ts, lambda t_: tab(t_, SR), 17, 1.0, sg)
    top = cen[0] - T_ * 0 + A([0, 0, 1.5]); rows.insert(0, np.tile(top, (len(rows[0]), 1)))                     # round shoulder cap
    e = rows[-1]; m = e.mean(0); rows.append(m + (e - m) * .9 + A([0, 0, .6]))                                       # hem turned in
    return A(rows)
def paint_sleeve(d):
    c = proj(340, 600)(d); py = d['py']
    return c * (1 - .22 * G(py, 575, 3))[..., None]
# forearm centre per side in the photo (skin segments), used to paint the arms from their own photo pixels
ARMC = {-1: [(560, 332), (600, 333.5), (700, 318), (800, 302.5), (900, 300), (930, 299)], 1: [(560, 744), (600, 746.5), (700, 764), (800, 783.5), (900, 786), (930, 786)]}
AP = [(545, 19.2, -1.0), (600, 19.4, -1.0), (660, 20.1, -1.0), (720, 21.0, -1.1), (800, 22.3, -1.2), (870, 22.9, -1.3), (928, 23.1, -1.3)]
AR = [(545, 3.6), (620, 3.5), (680, 3.55), (740, 3.2), (800, 2.85), (860, 2.5), (928, 2.25)]
def forearm(sg):
    C = A([[sg * xo, f_, float(Z(py))] for py, xo, f_ in AP]); ts = np.linspace(0, 1, 16)
    pys = np.interp(ts, [0, 1], [AP[0][0], AP[-1][0]])
    rows, cen, T_ = tube_path(C, ts, lambda t_: tab(np.interp(t_, [0, 1], [AP[0][0], AP[-1][0]]), AR), 15, .92, sg)
    e = rows[-1]; m = e.mean(0); rows.append(m + (e - m) * .5 + T_ * .3)
    return A(rows), (cen[-1], T_)
def paint_arm(sg):
    def fn(d):
        x, py = d['x'], d['py']; n = normals(d['P']); c_m = sg * tab(py, [(p, xo) for p, xo, _ in AP]); c_p = tab(py, ARMC[sg])
        px = c_p + (x - c_m) / PX * (1 - .35 * ss(.3, .9, np.abs(n[..., 0])))
        fr = sample(img, px, np.clip(py, 585, 930)); wf = ss(-.2, .35, n[..., 1])[..., None]
        bk_ = skin_c * .80 * (1 + noise(x.shape, 3, 3, .03))[..., None]
        return fr * wf + bk_ * (1 - wf)
    return fn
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
for i, sg in enumerate((-1, 1)):
    add('Shirt', sleeve(sg), (640 + 192 * i, 352, 832 + 192 * i, 512), paint_sleeve, group=10 + i)
    F, (end, T_) = forearm(sg); add('Arms', F, (640 + 192 * i, 512, 832 + 192 * i, 672), paint_arm(sg), group=12 + i)
    hand(sg, end, T_, 20 + 10 * i)

# ================================================================== SLING BAG on his left side + its strap over the left shoulder
BXC, BFC, BHX, BHF = 18.3, -4.5, 2.6, 8.4                                       # centre x / f, half thickness, half depth
def bag():
    R = []; psi = np.linspace(-np.pi, np.pi, 29)
    for py, s in ((690, 0), (692, .55), (697, .85), (705, 1), (760, 1.06), (840, 1.08), (905, 1.02), (926, .9), (933, .6), (936, 0)):
        bulge = 1 + .25 * (s > .99) * G(py, 820, 90)
        r = ring(BHX * max(s, .02) * bulge, BFC + BHF * max(s, .02), BFC - BHF * max(s, .02), psi, 4.0, BXC, Z(py)); R.append(r)
    return A(R)
NY = A([24, 24, 27.])
def paint_bag(d):
    x, f, py, u = d['x'], d['f'], d['py'], d['u']; k = RES / 1024
    c = NY * (1 + noise(x.shape, 2 * k, 2 * k, .10))[..., None]
    c = c + (14 * G(py, 712, 2.5) * ss(0, 1, f - BFC + 6))[..., None]                         # zip across the top
    c = c * (1 - .35 * (G(f, BFC + BHF * .97, .35) + G(f, BFC - BHF * .97, .35)))[..., None]    # piping on the edges
    c = c + (10 * G(x, BXC + BHX * 1.06, .5) * G(py, 820, 70))[..., None]                     # sheen on the full outer panel
    return c
if BAG: add('Bag', bag(), (768, 140, 1024, 280), paint_bag, group=1)
def strap_path():
    """front: on the chest from the bag's front top up to the shoulder; over the shoulder; back: down to the bag's back top"""
    xs_ = 12.2; pts = [A([BXC - .6, BFC + BHF - 1.2, float(Z(692))])]
    for py, x_ in ((640, 15.2), (590, 14.6), (530, 14.0), (470, 13.6), (410, 13.0), (365, 12.5)):
        p, n = surf(py, x_); pts.append(p + n * .55)
    top = []
    for f_ in np.linspace(4.0, -6.5, 9):                                       # the highest point of the shoulder under the strap at each f
        hi = 0
        for py in np.arange(300, 420, .5):
            hw, ff, fb = ctab(py, 1), ctab(py, 2), ctab(py, 3)
            if xs_ < hw:
                s = (1 - (xs_ / hw) ** TP) ** (1 / TP)
                if fb * s <= f_ <= ff * s: hi = py; break
        top.append(A([xs_, f_, float(Z(hi)) + .6]))
    back = []
    for py, x_ in ((365, 12.5), (420, 13.0), (500, 13.6), (580, 14.2), (640, 15.0)):
        p, n = surf(py, x_, back=True); back.append(p + n * .55)
    pts = pts + top + back + [A([BXC - .6, BFC - BHF + 1.2, float(Z(692))])]
    P = A(pts); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = np.linspace(0, L[-1], 70)
    P = np.stack([np.interp(s, L, P[:, j]) for j in range(3)], -1); P = cv2.GaussianBlur(P.reshape(-1, 1, 3).astype(np.float32), (1, 0), sigmaX=1, sigmaY=1.2).reshape(-1, 3)
    return P
def strap():
    P = strap_path(); R = []; hw, th = 2.4, .22
    for i, p in enumerate(P):
        T_ = unit(P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]); out = A([p[0], p[1] - (HF - 1), 0.]); out = unit(out - T_ * (out @ T_))
        if p[2] > Z(372): out = unit(A([0, 0, 1.]) - T_ * T_[2])                    # over the shoulder the strap lies flat on top
        sd = unit(np.cross(T_, out))
        R.append([p - sd * hw - out * th, p - sd * hw + out * th, p + sd * hw + out * th, p + sd * hw - out * th, p - sd * hw - out * th])
    return A(R)
def paint_strap(d):
    u, v, py = d['u'], d['v'], d['py']; k = RES / 1024
    c = A([20, 20, 22.]) * (1 + .18 * np.sin(v * 900) * .5 + noise(u.shape, 1, 1, .05))[..., None]
    c = c + (16 * (G(u, .28, .03) + G(u, .72, .03)))[..., None]                                # stitched edges of the webbing
    buckle = G(v, .16, .012) * 1.0                                                            # ladder lock on the chest (y ~520 in the photo)
    return c + (58 * buckle)[..., None]
if BAG: add('Bag', strap(), (768, 96, 1024, 140), paint_strap, group=2)

# ================================================================== TROUSERS: grey-blue school trousers, straight legs, wide stance
PB = back_cloth(PT_C, .06, 6, 60, 3)
PT = [(845, 15.0, 7.9, -9.2), (880, 15.4, 8.2, -9.8), (920, 15.8, 8.3, -10.2), (960, 16.1, 8.2, -10.4), (990, 16.2, 7.6, -10.0), (1008, 15.6, 6.6, -9.0)]
PSIJ = np.linspace(-np.pi, np.pi, 33)
pel = A([ring(hw, ff, fb, PSIJ, 2.3, 0, Z(py)) for py, hw, ff, fb in PT])
FRP = lambda x, py: FR_(x, np.where((py > 925) & (np.abs(x) < 7), 925 - (py - 925) * .6, py))          # below the fly: cloth mirrored from above, not the dark gap between the legs
add('Pants', pel, (0, 672, 384, 800), proj(860, 1000, front=FRP, back=PB), group=1)
e = pel[-1]; m = e.mean(0)
add('Pants', A([e, m + (e - m) * .7 + A([0, 0, 2.5]), np.tile(m + A([0, 0, 5.0]), (len(e), 1))]), (960, 316, 1024, 352), lambda d: np.broadcast_to(PT_C * .75, d['P'].shape), inward=True, group=2)
# each leg tube must stay on its own side of the centre line (x > 0), or rig.py weights it as the pelvis and it never bends
LG = [(955, 8.0, 7.5), (1000, 8.7, 7.9), (1100, 9.6, 7.3), (1200, 10.75, 6.9), (1300, 11.9, 6.7), (1400, 12.95, 6.6), (1500, 13.9, 6.65),
      (1600, 14.8, 6.7), (1700, 15.9, 6.65), (1760, 16.9, 6.6), (1795, 17.4, 6.9), (1815, 17.6, 7.0)]
LA = np.linspace(-np.pi, np.pi, 21)
def leg(sg):
    R = []
    for py, cx, hw in LG:
        fc = float(tab(py, [(955, 0), (1300, .4), (1600, -.3), (1815, -1.0)])); r = ring(hw, fc + hw * .9, fc - hw * 1.0, LA, 2.2, sg * cx, Z(py))
        if py == 1815: r[:, 2] += 1.2 * G(np.cos(LA), 1, .5)                                   # the hem breaks over the shoe at the front
        r[-1] = r[0]; R.append(r)
    R = A(R); e = R[-1]; m = e.mean(0); return A(list(R) + [m + (e - m) * .9 + A([0, 0, 1.2])])
def paint_leg(d):
    c = proj(950, 1770, soft=.35, back=PB)(d); return c * (1 - .25 * G(d['py'], 1812, 3))[..., None]
for i, sg in enumerate((-1, 1)):
    add('Pants', leg(sg), (768 + 128 * i, 672, 896 + 128 * i, 1024), paint_leg, group=3 + i)

# ================================================================== SNEAKERS: black canvas low-tops, white rubber sole + toe cap, white laces, toes out
FT = [(-9.6, 3.2, 0, 6.2), (-9.2, 4.0, 0, 7.4), (-7.8, 4.4, 0, 7.8), (-5.0, 4.6, 0, 8.0), (-2.0, 4.6, 0, 8.6), (1.0, 4.6, 0, 9.0), (3.8, 4.7, 0, 8.4),
      (6.4, 4.9, 0, 7.4), (9.0, 5.0, 0, 6.6), (11.6, 5.0, 0, 5.9), (14.0, 4.8, 0, 5.2), (16.0, 4.3, .1, 4.6), (17.6, 3.4, .3, 3.8), (18.6, 2.0, .7, 2.9)]
SO = 2.6
R_ = []
for f_, w_, b, t in FT:
    h = [(0, b), (w_ * .98, b), (w_ * 1.03, b + .5 * SO), (w_ * 1.03, b + SO), (w_ * .97, b + SO + (t - b - SO) * .5), (w_ * .62, b + (t - b) * .95), (0, t)]
    R_.append([(x_, f_, z_) for x_, z_ in h] + [(-x_, f_, z_) for x_, z_ in h[-2::-1]])
R_ = A(R_, float); e0 = R_[0].copy(); e0[:, 0] = 0; e0[:, 2] = 4.0; e1 = R_[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 1.8; FOOT = np.concatenate([e0[None], R_, e1[None]])
def paint_shoe(sg, xc, a):
    def fn(d):
        x, f, z = d['x'], d['f'], d['z']; k = RES / 1024; lf = (x - sg * xc) * np.sin(a) + (f - .4) * np.cos(a); lx = (x - sg * xc) * np.cos(a) - (f - .4) * np.sin(a)      # shoe's own axes
        c = A([26, 26, 30.]) * (1 + noise(z.shape, 1.5 * k, 1.5 * k, .12))[..., None]               # black canvas
        rub = A([222, 214, 196.]) * (1 + noise(z.shape, 2 * k, 2 * k, .05))[..., None] - (30 * ss(.3, 1, noise(z.shape, 4 * k, 4 * k, 1)))[..., None]   # scuffed off-white rubber
        sole = (z < SO) | ((lf > 13.2) & (z < 4.6))                                            # sole all round + the toe cap
        c = np.where(sole[..., None], rub, c)
        c = c * (1 - .45 * G(z, SO * .55, .18))[..., None]                                     # the black line round the sole
        lace = (lf > 1.0) & (lf < 11.5) & (np.abs(lx) < 1.9) & (z > 5.0) & (np.abs(np.mod(lf - 1, 1.6) - .8 - lx * .4) < .25)
        c = np.where(lace[..., None], A([215, 210, 200.]), c)
        eye = (lf > 1.0) & (lf < 11.5) & (np.abs(np.abs(lx) - 2.1) < .25) & (np.abs(np.mod(lf - 1, 1.6) - .8) < .25)
        return np.where(eye[..., None], A([160, 160, 165.]), c)
    return fn
for i, sg in enumerate((-1, 1)):
    xc = 19.0; a = np.radians(18 * sg); x_, f_ = FOOT[..., 0], FOOT[..., 1]
    P = np.stack([x_ * np.cos(a) + f_ * np.sin(a) + sg * xc, -x_ * np.sin(a) + f_ * np.cos(a) + .4, FOOT[..., 2]], -1)
    add('Sneakers', P, (192 * i, 848, 192 + 192 * i, 1024), paint_shoe(sg, xc, a), group=4 + i)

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
for name in [n for n in ['Head', 'Hair', 'Shirt', 'Arms', 'Hands', 'Bag', 'Pants', 'Sneakers'] if BAG or n != 'Bag']:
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
    meshes.append(dict(name='Mikell_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Mikell_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Mikell_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_mikell'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Mikell_Body')], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
