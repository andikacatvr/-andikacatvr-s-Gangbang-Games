"""Lucius V1 (first male fighter): bald, pale, red-rimmed eyes; black leather biker jacket with a shaggy black feather/fur collar, front zip and
stitched seams, black crew-neck tee under it; fingerless black gloves; distressed patchwork flared trousers; chunky black platform boots.
Same grid pipeline as the girls (Louisa/NPC) and the cast's 1.70 m frame + rig proportions, so rig_pipeline/rig.py rules apply:
  Head (bald head, neck, ears), Fur (collar), Jacket (body + two sleeves), Hands, Belt, Pants (hip piece + one tube per leg), Boots.
prep_lucius.py makes the frames: Lucius_fb.png (front), Lucius_bk.png (back, figure's left on the image left), Lucius_face.png (face close-up).
The outline in the photo is unreliable (black clothes on a dark backdrop): every shape is a measured table, the photos are only projected as paint
(front photo where the surface faces forward, back photo where it faces away).
usage: build_lucius.py Lucius_fb.png out.glb [atlas_res]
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
rng = np.random.default_rng(24)
rd = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32)
img = rd(REF); bk = rd(REF.replace('_fb.png', '_bk.png')); cu = rd(REF.replace('_fb.png', '_face.png'))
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


# ------------------------------------------------------------------ centre line + the two photos as paint
sk = (lum > 95) & (ys > 70) & (ys < 140)                                       # bald scalp: the brightest thing in the frame
CX = float(np.median([(np.flatnonzero(r).min() + np.flatnonzero(r).max()) / 2 for r in sk[70:140] if r.sum() > 40]))
skb = bk.mean(2) > 95; BCX = float(np.median([(np.flatnonzero(r).min() + np.flatnonzero(r).max()) / 2 for r in skb[70:140] if r.sum() > 40]))
print('centre front %.1f back %.1f' % (CX, BCX))
FR_ = lambda x, py: sample(img, CX + x / PX, py)
BK_ = lambda x, py: sample(bk, BCX - x / PX, py)                               # the back photo shows the figure's left on the image left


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


# ================================================================== HEAD (generic head in local cm: z from chin, f from ear axis), as in the girls' builders
HZ = float(Z(CHIN)); HF = -1.0
W_ = [(22, 2.2), (20.5, 4.4), (18.5, 5.8), (16.5, 6.4), (14, 6.8), (12, 6.85), (10, 6.75), (8.2, 6.65), (6.5, 6.4),
      (5.2, 6.1), (4, 5.8), (3, 5.5), (1.9, 5.2), (1.0, 4.9), (0.1, 4.6)]                     # a squarer male jaw
PROF = [(22, 1.5), (20.5, 4.6), (18.5, 6.9), (16.5, 8.2), (14, 8.9), (12, 9.05), (11, 8.9), (10, 8.6), (8.5, 8.65),
        (6.5, 8.85), (5.4, 9.0), (4, 9.0), (3, 8.8), (2.2, 8.5), (1.1, 8.7), (0.1, 8.1)]
BACK = [(22, -4.0), (20.5, -6.8), (18.5, -8.6), (16, -9.5), (12, -9.6), (9, -9.0), (6, -7.8), (3, -6.8), (0, -6.3)]   # a full skull: nothing hides it
def face_f(x, z):
    w = tab(z, W_); ax = np.abs(x); t = np.clip(ax / w, 0, 1)
    f = tab(z, PROF) * (1 - t ** 2.5) ** .5
    nose = tab(z, [(11.2, 0), (10.2, .15), (9.2, .5), (8, .95), (7, 1.4), (6.4, 1.65), (5.9, 1.5), (5.35, .3), (4.9, 0)])
    f = f + nose * np.exp(-(ax / tab(z, [(10, .8), (8, .95), (6.4, 1.25), (5.4, 1.45)])) ** 2)
    f = f - .95 * G(ax, 2.9, 1.4) * G(z, 10.1, 1.0) + .40 * G(ax, 2.6, 2.4) * G(z, 11.9, .7)     # deep sockets, heavier brow
    f = f + .55 * G(ax, 4.3, 1.5) * G(z, 7.6, 1.4) - .30 * G(ax, 4.0, 1.6) * G(z, 5.6, 1.2)       # high cheekbones, hollow cheeks
    f = f + (.45 * G(z, 4.45, .40) + .48 * G(z, 3.3, .45)) * np.exp(-(ax / 2.0) ** 2)             # lips
    f = f - .12 * G(z, 3.95, .25) * np.exp(-(ax / 2) ** 2) + .65 * G(z, 1.1, .8) * np.exp(-(ax / 2.0) ** 2)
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
rowsP += [neckrow(-.15, 4.4, 5.6, -6.4, 2.6), neckrow(-.9, 4.45, 3.6, -6.4, 1.5), neckrow(-3.2, 4.5, 3.1, -6.6, .5),
          neckrow(-5.0, 4.8, 3.0, -7.0), neckrow(-5.9, 5.2, 3.0, -7.2)]                   # long thin neck with an Adam's apple bump (row 2)

def tps(src, dst, q, lam=.05):
    k = lambda r2: r2 * np.log(r2 + 1e-9); n = len(src)
    K = k(((src[:, None] - src[None]) ** 2).sum(-1)) + np.eye(n) * lam; Pm = np.c_[np.ones(n), src]
    M = np.block([[K, Pm], [Pm.T, np.zeros((3, 3))]]); c = np.linalg.solve(M, np.r_[dst, np.zeros((3, dst.shape[1]))])
    qf = q.reshape(-1, 2)
    return (k(((qf[:, None] - src[None]) ** 2).sum(-1)) @ c[:n] + np.c_[np.ones(len(qf)), qf] @ c[n:]).reshape(q.shape)

# the face close-up, warped into the body frame (eyes 505,177 / 563,176 in the frame; 170,189 / 252,189 in the close-up).
# The two cameras differ: the skull above the eyes is taller in the full-body view, so the vertical map is piecewise.
EXF, CUX, CUS = 534.0, 211.0, .69
CUY = [(38, 54), (188, 176.5), (336, 275), (460, 358)]
c2f = lambda cx, cy: (EXF + (cx - CUX) * CUS, tab(cy, CUY))
cl = cu.mean(2); chs = cu.shape[:2]
cskin = (cl > 52) & poly([(96, 30), (330, 30), (335, 300), (300, 420), (285, 446), (140, 446), (125, 420), (92, 300)], shape=chs)
cskin = cv2.morphologyEx(cskin.astype(np.uint8), cv2.MORPH_CLOSE, ker(9)) > 0
fl_ = np.zeros((chs[0] + 2, chs[1] + 2), np.uint8); t_ = cskin.astype(np.uint8); cv2.floodFill(t_, fl_, (0, 0), 2); cskin = t_ != 2
cskin &= cv2.erode(cskin.astype(np.uint8), ker(3)) > 0
CUF = fill_on(cu, cskin, 2.0)
mx = (xs - EXF) / CUS + CUX
my = np.interp(ys, [b for a, b in CUY], [a for a, b in CUY])
FACE = cv2.remap(CUF, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
skin_c = np.median(cu[250:266, 230:250].reshape(-1, 3), 0)                       # lit right cheek, under the makeup
skin_c = skin_c.mean() * .45 + skin_c * .55                                              # his skin is cold and grey, not pink
print('skin', skin_c.round(1))
# back of the head from the back photo, its backdrop replaced by skin
bkh = (bk.mean(2) > 70) & (ys < 380) & (np.abs(xs - BCX) < 90)
bkh = cv2.morphologyEx(bkh.astype(np.uint8), cv2.MORPH_CLOSE, ker(7)) > 0
BKHEAD = fill_on(bk, cv2.erode(bkh.astype(np.uint8), ker(5)) > 0, 2.0)
ref_ = lambda L, cx_: np.median(L[75:140, int(cx_) - 30:int(cx_) + 30].reshape(-1, 3), 0)
BKHEAD = BKHEAD * (ref_(FACE, CX) / ref_(BKHEAD, BCX))          # the back photo is lit from the other side: match the scalp tone to the front
rowsk = A([np.median(FACE[y, int(CX) - 45:int(CX) + 46], 0) for y in range(H)], np.float32)     # skin tone per row (centre of the face)
okr = (np.arange(H) > 60) & (np.arange(H) < 340) & ~((np.arange(H) > 150) & (np.arange(H) < 262))      # not the eyes/nose/mouth rows
rowsk = np.stack([np.interp(np.arange(H), np.flatnonzero(okr), rowsk[okr, j]) for j in range(3)], -1)
rowsk = cv2.GaussianBlur(rowsk.reshape(-1, 1, 3), (1, 0), sigmaX=1, sigmaY=12).reshape(-1, 3)
skin_at = lambda py: np.stack([np.interp(py, np.arange(H), rowsk[:, j]) for j in range(3)], -1)
# the face photo fades into the row's skin tone well inside its outline: the photo's shaded rim never reaches the side of the head
inside = cv2.remap(cskin.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)
inside = cv2.GaussianBlur(cv2.erode((inside > .5).astype(np.uint8), ker(13)).astype(np.float32), (0, 0), 5)[..., None]
FACE2 = FACE * inside + rowsk[:, None, :] * .96 * (1 - inside)
BKD = np.clip(BKHEAD / (cv2.GaussianBlur(BKHEAD, (0, 0), 10) + 1), .88, 1.12)        # back of the head: only the detail of the photo (ears, neck tendons), not its lighting
print('back head gain', (ref_(FACE, CX) / ref_(bk, BCX)).round(2))

CL = [(-1.6, 9.9, 190, 190), (1.6, 9.9, 232, 190), (-3.05, 10.15, 170, 189), (3.05, 10.15, 252, 189), (-4.5, 10.3, 150, 191), (4.5, 10.3, 273, 189),
      (0, 6.4, 212, 243), (-1.55, 6.0, 197, 250), (1.55, 6.0, 228, 250), (0, 5.35, 212, 256), (-1.4, 11.5, 195, 173), (1.4, 11.5, 228, 173),
      (-3.9, 12.1, 158, 171), (3.9, 12.1, 265, 171), (-2.5, 4.0, 180, 283), (2.5, 4.0, 246, 283), (0, 3.95, 212, 284), (0, 2.9, 212, 298), (0, 4.6, 212, 274),
      (0, .1, 212, 336), (-1.9, .6, 186, 332), (2.0, .6, 238, 332), (-4.2, 2.1, 160, 312), (4.4, 2.1, 264, 312), (-6.1, 5.6, 126, 262), (6.1, 5.4, 298, 262),
      (-6.6, 8.6, 118, 205), (6.6, 8.6, 306, 205), (0, 9.2, 212, 192), (0, 14, 212, 130), (0, 17.4, 212, 80), (-4.3, 14.6, 150, 118), (4.6, 14.6, 274, 118)]
LM = A([(a, b, *c2f(cx, cy)) for a, b, cx, cy in CL], float)
FS = .97; XS = ENV('XS', .92)
ZT = [(-12, -11.6), (0, 0), (10, 9.3), (14, 13.6), (17.4, 17.2), (22.2, 20.6)]      # no hair on top: the skull is all there (crown on y 54)
zt = lambda z: tab(z, ZT)
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f) * ss(19, 16.5, z); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - CX) * PX + (1 - w) * (x * XS)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, s_ in ((-5, .90), (-4, .90), (-3, .92), (-2, .95), (-1, 1.0)): full[i, :, 0] = x[i] * s_
full[..., 1] = f * FS; full = full + A([0, HF, HZ])
# the dome above the brows: half width measured on the front photo, depth of a long skull; rows blended in from y 150 up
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
    xn, fn_ = a_ / q_ * hw, np.where(b_ > 0, b_ / q_ * fd, b_ / q_ * -bd)                   # round dome rows (superellipse), not the flat-fronted face rows
    r[:, 0] = r[:, 0] * (1 - k) + xn * k; r[:, 1] = r[:, 1] * (1 - k) + (HF + FC + fn_) * k; r[:, 2] = r[:, 2] * (1 - k) + r[:, 2].mean() * k
full[0, :, :2] = A([0, HF + FC]); full[0, :, 2] = Z(54)
def paint_head(d):
    x, f, py, g = d['x'], d['f'] - HF, d['py'], d['grid']
    n = normals(d['P']); pyc = np.clip(py, 50, 360); sk_ = skin_at(pyc) * (.96 + noise(x.shape, 2, 2, .02))[..., None]
    fr = sample(FACE2, CX + x / PX, pyc); bh = sk_ * sample(BKD, BCX - x / PX, np.clip(py, 50, 370))
    wf = ss(-.15, .30, n[..., 1])[..., None]; wb = ss(-.25, -.65, n[..., 1])[..., None] * (1 - wf)
    return fr * wf + bh * wb + sk_ * (1 - wf - wb)                                     # front photo (fading to skin) / plain skin / back photo detail
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)
def paint_ear(d):
    u, v = d['u'], d['v']; a = u * 2 * np.pi; c = skin_c * .80 + noise(u.shape, 2, 2, 2)[..., None]
    s = 1 + .06 * G(v, .08, .1) - .18 * G(v, .34, .08) * ss(-.5, .3, np.cos(a) + .5 * np.sin(a)) - .40 * ss(.62, .9, v) * ss(.9, -.4, np.sin(a))
    return c * s[..., None] + A([12, 0, 0]) * G(v, .1, .2)[..., None]                       # thin ears go a little red at the rim
a = np.linspace(0, 2 * np.pi, 11)
for i, sg in enumerate((-1, 1)):
    dv, nr = unit(A([sg * .66, -.75, 0])), unit(A([sg * .75, .66, 0])); o = A([sg * 6.55, HF - .5, HZ + (CHIN - 180) * PX]); R = []; ES = 1.15     # ears that stick out a little
    for rd_, h in ((1, 0), (.98, .26), (.74, .14), (.4, -.1), (0, -.15)):
        lobe = 1 - .30 * ss(.1, -1, np.sin(a)); R.append(o + (np.cos(a) * 1.45 * ES * rd_ * lobe)[:, None] * dv + (np.sin(a) * 2.5 * ES * rd_)[:, None] * A([0, -.15, 1]) + nr * h)
    add('Head', A(R), (384, 768, 448, 816), paint_ear, group=3 + i)

# ================================================================== JACKET BODY: black tee at the neck, leather jacket (zip, stitched seams), hem at the belt
CT = [(345, 6.6, 3.6, -7.6), (360, 10.4, 4.6, -8.2), (380, 13.8, 5.6, -8.8), (400, 15.8, 6.6, -9.2), (425, 16.2, 7.4, -9.4), (460, 15.6, 8.2, -9.4),
      (520, 14.8, 8.4, -9.0), (580, 14.2, 7.9, -8.4), (640, 13.8, 7.4, -8.0), (700, 13.8, 7.2, -8.0), (750, 14.2, 7.4, -8.4), (790, 14.8, 7.8, -8.8)]
S_HW, S_FF, S_FB = [(r[0], r[1]) for r in CT], [(r[0], r[2]) for r in CT], [(r[0], r[3]) for r in CT]
nl = full[-1]; CTS = [(float(PY(nl[0, 2])), float(nl[:, 0].max()), float(nl[:, 1].max()), float(nl[:, 1].min()))] + CT
TA = np.linspace(-np.pi, np.pi, 33)
jk = [ring(hw + (.25 if py > 700 else 0), ff, fb, TA, 2.0 if py < 372 else 2.4, 0, Z(py)) for py, hw, ff, fb in CTS]
e = jk[-1]; m = e.mean(0); jk.append(m + (e - m) * .86 + A([0, 0, .5]))                      # hem turns in
def paint_jacket(d):
    c = proj(330, 800)(d); x, f, py = d['x'], d['f'], d['py']
    zipb = G(x, 0, .22) * ss(-3, -6, f) * ss(375, 395, py)                                    # the back zip, as on the back photo
    return c * (1 - .25 * zipb[..., None]) + A([150, 150, 146.]) * zipb[..., None] * .5
add('Jacket', A(jk), (0, 352, 640, 672), paint_jacket, group=1)
DARK, DK2 = (960, 280, 1024, 316), (960, 316, 1024, 352)
def paint_lining(d): return A([18, 17, 19.]) + noise(d['x'].shape, 2, 2, 1.5)[..., None]

# ================================================================== SLEEVES (long, loose leather, arms a little away from the body) + fingerless gloves
ARM = [(405, 14.6, -1.0), (470, 16.8, -1.0), (600, 18.6, -1.1), (720, 19.8, -1.2), (820, 20.8, -1.2), (900, 21.5, -1.3), (945, 21.9, -1.3)]
SR = [(0, 5.6), (.08, 5.4), (.25, 5.1), (.45, 4.8), (.62, 4.4), (.76, 4.1), (.84, 3.9), (.86, 3.35), (.93, 3.1), (1.0, 3.0)]   # the glove's cuff from t .86
def sleeve(sg):
    C = A([[sg * xo, f_, float(Z(py))] for py, xo, f_ in ARM]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    ts = np.r_[0, .04, .08, .14, .2, .25, .32, .39, .45, .52, .58, .62, .68, .72, .76, .8, .84, .855, .865, .9, .93, .965, 1.0]
    cen = np.stack([np.interp(ts * L[-1], L, C[:, j]) for j in range(3)], -1); a = np.linspace(0, 2 * np.pi, 15) + np.pi; rows = []
    for i, t in enumerate(ts):
        T = unit(cen[min(i + 1, len(ts) - 1)] - cen[max(i - 1, 0)]); e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2)
        if e1[0] * sg < 0: e1 = -e1
        r = float(tab(t, SR)); w = 1 + .035 * np.sin(a * 3 + t * 11) * (t < .84); w[-1] = w[0]              # creased leather
        rows.append(cen[i] + (np.cos(a) * r * w)[:, None] * e1 + (np.sin(a) * r * 1.05 * w)[:, None] * e2)
    e = rows[-1]; m = e.mean(0); rows.append(m + (e - m) * .55 + T * .2)
    return A(rows), (cen[-1], T)
GLOVE = A([24, 23, 25.])
def paint_sleeve(d):
    c = proj(380, 960)(d); py = d['py']
    gl = ss(895, 902, py)[..., None]                                                         # the glove cuff: matte black, a seam where it starts
    c = c * (1 - gl) + (np.minimum(c, 46) * .8 + GLOVE * .2) * gl
    return c * (1 - .35 * G(py, 898, 2.5))[..., None]
def paint_hand(kind):
    def fn(d):
        u, v = d['u'], d['v']; k = RES / 1024; sk_ = skin_c * .92 + noise(u.shape, 3 * k, 3 * k, 2.5)[..., None]; gc = GLOVE + noise(u.shape, 3 * k, 3 * k, 1.6)[..., None]
        if kind == 'finger':
            s = -14 * (G(v, .52, .025) + G(v, .76, .02)) * (1 - .4 * G(u, .5, .22)) - 8 * (G(u, .25, .05) + G(u, .75, .05))
            sk_ = sk_ + s[..., None] * A([.8, 1, 1]); nail = (np.abs(u - .5) < .095) & (v > .82) & (v < .955); sk_[nail] = skin_c * .98 + A([6, 2, 6])
            g = ss(.30, .27, v)[..., None]; c = sk_ * (1 - g) + gc * g                         # fingerless: the glove stops at the first knuckle
            return c * (1 - .45 * G(v, .29, .02))[..., None]
        kn = 7 * sum(G(v, .9, .04) * G(u, q, .04) for q in (.37, .46, .55, .64)) + 4 * G(u, .5, .25)
        return gc + kn[..., None]
    return fn
def hand(sg, C, T, idx):
    """palm + 4 fingers + thumb (same build as the cast so rig.py finds wrist, knuckles and thumb), hanging along the arm, relaxed curl"""
    o = C + T * .2; med = A([-sg * 1., 0, 0]); u = unit(T * .85 + A([0, 0, -1.]) * .15)
    w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n
    HS = 1.08                                                                                  # big male hands
    ph = lambda a, b, c: o + (u * a + w * b + n * c) * HS
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a_, hw, th, cn in [(-2.2, 2.0, 1.6, 0), (.3, 2.35, 1.7, 0), (2.6, 2.95, 1.6, .1), (5.2, 3.4, 1.45, .12), (7.6, 3.55, 1.15, .05), (8.5, 3.2, .75, 0)]:
        P.append([ph(a_ - .7 * (a_ > 7) * max(0, -np.sin(q)), hw * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, cn + th * np.cos(q)) for q in t])
    P.append([ph(8.6, 0, 0)] * 9); add('Hands', P, (768, 280, 864, 352), paint_hand('palm'), group=idx)
    for j, (b, a0, L, r, curl, spr) in enumerate([(2.55, 7.7, 6.8, .82, (14, 20, 14), 5), (.85, 8.0, 7.5, .85, (16, 24, 16), 1), (-.8, 7.8, 7.0, .81, (20, 28, 18), -3), (-2.35, 7.0, 5.6, .72, (24, 30, 20), -8)]):
        p = ph(a0 - .6, b, .05); pts = [p]; th = 0; d0 = u * np.cos(np.radians(spr)) + w * np.sin(np.radians(spr))
        for seg, cu_ in zip((.46, .30, .24), curl): th += np.radians(cu_); p = p + (d0 * np.cos(th) + n * np.sin(th)) * L * HS * seg; pts.append(p)
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r * HS, 5, n), (864, 280, 960, 352), paint_hand('finger'), group=idx + 1 + j)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.4 * HS; p2 = p1 + d2 * 2.6 * HS; p3 = p2 + d3 * 1.9 * HS
    add('Hands', tube([b0, p1, p2, p3], A([1.35, 1.05, .9, .68]) * HS, 5, unit(n - w * .35)), (864, 280, 960, 352), paint_hand('finger'), group=idx + 6)
for i, sg in enumerate((-1, 1)):
    S, (end, T) = sleeve(sg); add('Jacket', S, (640 + 192 * i, 352, 832 + 192 * i, 672), paint_sleeve, group=10 + i)
    hand(sg, end, T, 20 + 10 * i)

# ================================================================== FUR COLLAR: shaggy black feathers round the neck and over the shoulders, open at the front
# rows from the standing top edge behind the neck (v=0) down to the ragged edge on the shoulders (v=1); per row the front opening (half angle)
FUR = [(240, 6.2, 4.0, -9.0, 80), (262, 7.8, 5.0, -10.4, 70), (290, 10.8, 6.2, -11.6, 56), (322, 14.6, 7.4, -12.4, 40), (356, 18.0, 8.6, -12.8, 30),
       (388, 19.8, 9.6, -12.9, 24), (414, 20.4, 10.0, -12.8, 22), (432, 20.6, 10.2, -12.6, 22)]
def fur_shell(grow, drop):
    rows = []
    for py, hw, ff, fb, op in FUR:
        sc = 1 + grow * ss(250, 330, py); psi = np.linspace(np.radians(op), 2 * np.pi - np.radians(op), 41)
        r = ring(min(hw * sc, 21.3), ff * sc, fb * sc - grow * 3, psi, 2.2, 0, Z(py + drop * ss(240, 300, py)))
        r[:, 2] -= .9 * G(np.cos(psi), 1, .6) * ss(300, 420, py)                               # the lapels hang lower at the front
        rows.append(r)
    return A(rows)
FURC = A([22, 21, 23.])
def paint_fur(tip, top, seed):
    def fn(d):
        r = np.random.default_rng(seed); sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024
        base = proj(225, 440, soft=.35)(d)
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.0, .16) + one(3, .14) + noise(sh, max(1.0 * k, .4), 26 * k, .14)            # feather strands run down the collar
        c = np.minimum(base, 70) * .55 + FURC * .45
        c = c * np.clip(1 + .9 * st, .45, 1.6)[..., None] + (26 * ss(.45, 1, v) * np.clip(st * 3, 0, 1))[..., None]   # grey sheen on the feather tips
        N = 70; e = np.cumsum(r.uniform(.5, 1.5, N)); e /= e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, N - 1)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = r.uniform(0, 1, N)[i]
        al = (v <= (1 - tip * (.25 + .75 * ln) * (.15 + .85 * t ** 1.2))[None]) & (v >= (top * r.uniform(.2, 1, N)[i] * (.2 + .8 * t ** 1.3))[None])
        return np.concatenate([np.clip(c, 4, 255), np.where(al, 255, 0).astype(np.float32)[..., None]], -1)
    return fn
add('Fur', fur_shell(0, 0), (384, 0, 768, 176), paint_fur(.30, .10, 1), mat=1, group=1)
add('Fur', fur_shell(.045, 9), (384, 176, 768, 352), paint_fur(.45, .30, 2), mat=1, group=2)
add('Fur', fur_shell(-.06, -4), (768, 0, 1024, 140), paint_fur(.15, .5, 3), mat=1, group=3)      # an inner layer that fills the collar from below

def paint_feather(d):
    """one long black feather: pointed tip, ragged barbs, a faint grey shaft, sheen towards the tip"""
    u, v = d['u'], d['v']; sh = u.shape; k = RES / 1024
    hw = .5 * np.clip(v / .15, 0, 1) ** .5 * (1 - v ** 2.4); bar = 1 + .25 * np.sin(v * 70 + (u > .5) * 2.1) * ss(.3, .8, v)
    al = (np.abs(u - .5) < hw * bar) & (noise(sh, 1.2 * k, 3 * k, 1) > -1.3)
    st = noise((1, sh[1]), max(.4 * k, .35), .1, 1) + noise(sh, max(.5 * k, .35), 8 * k, .5)
    c = FURC * np.clip(.9 + .35 * st, .5, 1.5)[..., None] + (24 * G(u, .5, .035) * (1 - v))[..., None] + (20 * ss(.4, 1, v) * np.clip(st, 0, 1))[..., None]
    return np.concatenate([np.clip(c, 4, 255), np.where(al, 255, 0).astype(np.float32)[..., None]], -1)
FB_ = fur_shell(0, 0)
def on_fur(t, s):
    ri = t * (len(FB_) - 1); i0 = min(int(ri), len(FB_) - 2); a_ = ri - i0; ci = s * (FB_.shape[1] - 1); j0 = min(int(ci), FB_.shape[1] - 2); b_ = ci - j0
    p = lambda i, j: FB_[i, j]
    P = (p(i0, j0) * (1 - b_) + p(i0, j0 + 1) * b_) * (1 - a_) + (p(i0 + 1, j0) * (1 - b_) + p(i0 + 1, j0 + 1) * b_) * a_
    return P, unit(p(i0 + 1, j0) - p(i0, j0)), unit(p(i0, j0 + 1) - p(i0, j0))
cr = np.random.default_rng(5); ncard = 0
for kc in range(260):                                                                  # loose feathers all over the collar: volume and a ragged outline
    up = kc % 5 == 0; t = cr.uniform(0, .12) if up else cr.uniform(.08, 1.0) ** .8; s_ = cr.uniform(.01, .99)
    P0, dn, ac = on_fur(t, s_); out = unit(np.cross(ac, dn)); rad = P0 - A([0, -1.5, P0[2]]); rad[2] = 0
    if out @ rad < 0: out = -out
    if up: dn = unit(A([0, 0, 1.]) * .8 - dn * .2)                                       # the top edge behind the neck: feathers stand up
    L = cr.uniform(3.2, 6.5) * (.75 + .45 * t) * (.8 if up else 1); wd = cr.uniform(1.0, 1.8)
    tl = np.radians(cr.uniform(10, 40)); ax_ = unit(dn * np.cos(tl) + out * np.sin(tl) + ac * cr.uniform(-.35, .35)); sd = unit(np.cross(ax_, out))
    base = P0 + out * .25; rows = []
    for v in (0, .35, .7, 1):
        c_ = base + ax_ * L * v + out * (L * .14 * v * v); rows.append([c_ - sd * wd / 2, c_, c_ + sd * wd / 2])
    P = A(rows)
    if np.abs(P[..., 0]).max() > 21.4: continue
    add('Fur', P, (768, 140, 1024, 280), paint_feather, mat=1, group=200 + kc); ncard += 1
print('feather cards', ncard)

# ================================================================== BELT (studded, mostly under the jacket hem) + PANTS: distressed patchwork, flared, frayed over the boots
BT = [(772, 14.6, 7.8, -8.8), (800, 15.0, 8.0, -9.2)]
belt = A([ring(tab(py, [(b[0], b[1]) for b in BT]) + g, tab(py, [(b[0], b[2]) for b in BT]) + g, tab(py, [(b[0], b[3]) for b in BT]) - g, np.linspace(-np.pi, np.pi, 41), 2.3, 0, Z(py))
          for py, g in ((770, .15), (773, .45), (786, .5), (799, .45), (802, .15))])
def paint_belt(d):
    c = proj(770, 805)(d); u, py = d['u'], d['py']; s = np.mod(u * 60, 1); stud = (np.abs(s - .5) < .16) & (np.abs(py - 786) < 4)
    c = np.where(stud[..., None], A([105, 104, 100.]) + noise(u.shape, 1, 1, 8)[..., None], np.minimum(c, 55))
    return c * (1 - .45 * (G(py, 772, 1.5) + G(py, 800, 1.5)))[..., None]
add('Belt', belt, (448, 672, 768, 720), paint_belt, group=1)
PT = [(768, 14.4, 7.4, -8.6), (800, 15.0, 7.9, -9.2), (850, 15.6, 8.2, -9.9), (900, 16.0, 8.2, -10.3), (950, 16.0, 7.8, -10.0), (990, 15.4, 7.0, -9.2), (1008, 14.4, 6.2, -8.4)]
PSIJ = np.linspace(-np.pi, np.pi, 33)
pel = A([ring(hw, ff, fb, PSIJ, 2.3, 0, Z(py)) for py, hw, ff, fb in PT])
add('Pants', pel, (0, 672, 384, 800), proj(760, 1010), group=1)
e = pel[-1]; m = e.mean(0)
add('Pants', A([e, m + (e - m) * .7 + A([0, 0, 2.5]), np.tile(m + A([0, 0, 5.0]), (len(e), 1))]), DK2, lambda d: np.broadcast_to(A([16, 16, 17.]), d['P'].shape), inward=True, group=2)
LG = [(955, 7.6, 7.4), (1000, 9.4, 7.0), (1050, 11.0, 6.6), (1150, 12.2, 6.7), (1250, 13.2, 6.9), (1350, 14.1, 7.1), (1450, 14.9, 7.4), (1550, 15.6, 7.7),
      (1650, 16.2, 8.0), (1720, 16.6, 8.3), (1775, 16.9, 8.6), (1800, 17.0, 8.8)]
LA = np.linspace(-np.pi, np.pi, 21)
def leg(sg):
    R = []
    for py, cx, hw in LG:
        fc = float(tab(py, [(955, 0), (1300, .5), (1600, -.4), (1800, -1.2)])); r = ring(hw, fc + hw * .92, fc - hw * 1.0, LA, 2.2, sg * cx, Z(py))
        if py >= 1720: r[:, 2] += (noise((1, len(LA)), 1.2, .1, 1.0)[0] * .9 if py == 1800 else 0)  # frayed, uneven hem
        r[-1] = r[0]; R.append(r)
    R = A(R); e = R[-1]; m = e.mean(0); return A(list(R) + [m + (e - m) * .9 + A([0, 0, 1.2])])
for i, sg in enumerate((-1, 1)):
    add('Pants', leg(sg), (768 + 128 * i, 672, 896 + 128 * i, 1024), proj(950, 1810, soft=.35), group=3 + i)

# ================================================================== BOOTS: chunky platform boots (rounded toe cap, thick lug sole), shaft hidden in the flares
FT = [(-10.4, 3.6, 0, 15.0), (-9.9, 4.5, 0, 18.0), (-8.2, 5.1, 0, 18.6), (-5.0, 5.4, 0, 18.6), (-1.6, 5.3, 0, 18.0), (1.6, 5.2, 0, 15.0), (4.0, 5.4, 0, 12.5),
      (6.4, 5.7, 0, 11.4), (9.2, 5.9, 0, 10.8), (12.0, 6.0, 0, 10.2), (14.6, 5.8, .2, 9.6), (16.6, 5.1, .6, 8.8), (18.0, 3.9, 1.2, 7.8), (18.8, 2.1, 1.9, 6.8)]
SO = 4.6
R_ = []
for f_, w_, b, t in FT:
    h = [(0, b), (w_ * .97, b), (w_ * 1.06, b + .4 * SO), (w_ * 1.06, b + SO), (w_ * .95, b + SO + (t - b - SO) * .5), (w_ * .62, b + (t - b) * .95), (0, t)]
    R_.append([(x_, f_, z_) for x_, z_ in h] + [(-x_, f_, z_) for x_, z_ in h[-2::-1]])
R_ = A(R_, float); e0 = R_[0].copy(); e0[:, 0] = 0; e0[:, 2] = 8.0; e1 = R_[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 3.6; FOOT = np.concatenate([e0[None], R_, e1[None]])
def paint_boot(sg, xc, a):
    pr = proj(1740, 1866, soft=.4)
    def fn(d):
        c = np.minimum(pr(d), 90); x, f, z = d['x'], d['f'], d['z']; lf = (x - sg * xc) * np.sin(a) * sg + f * np.cos(a)
        sole = z < SO; c = np.where(sole[..., None], A([22, 22, 23.]) + noise(z.shape, 2, 1, 2)[..., None], c)
        c = np.where((sole & (np.mod(lf + 40, 2.4) < .8) & (z < 1.4))[..., None], c * .55, c)              # lugs
        c = c + (22 * G(z, SO - .5, .35) * (np.abs(np.sin(lf * 2.6)) > .85))[..., None]                       # welt stitching
        c = c * (1 - .35 * G(z, SO, .15))[..., None] + (22 * G(lf, 14, 3) * ss(6, 8.5, z))[..., None]       # toe cap shine
        return c
    return fn
for i, sg in enumerate((-1, 1)):
    xc = 17.2; a = np.radians(8 * sg); x_, f_ = FOOT[..., 0], FOOT[..., 1]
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
for name in ['Head', 'Fur', 'Jacket', 'Hands', 'Belt', 'Pants', 'Boots']:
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
    meshes.append(dict(name='Lucius_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Lucius_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Lucius_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_lucius'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Lucius_Body'), mt('Lucius_Fur', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
