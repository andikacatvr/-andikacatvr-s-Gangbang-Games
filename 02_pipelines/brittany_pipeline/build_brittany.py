"""Brittany V1: every body part is a real cross-section loft (own side profile); textures are
baked per part from the reference image.
usage: build_brittany.py ref.png mask.png out.glb [atlas_res]
Work space: x = image right, f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, json, struct
import numpy as np, cv2
REF, MASK, OUT = sys.argv[1:4]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
BOT, CHIN = 1848, 305
PX = 169.85 / (BOT - 73); CX = 539.0   # same height as Kristin V9 / Sherlyn V1
Z = lambda py: (BOT - np.asarray(py, float)) * PX
PY = lambda z: BOT - np.asarray(z, float) / PX
A = np.array
rng = np.random.default_rng(8)
img = cv2.cvtColor(cv2.imread(REF), cv2.COLOR_BGR2RGB).astype(np.float32)
mask = cv2.imread(MASK, 0) > 0
H, W = mask.shape
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
lum = img.mean(2); R_, G_, B_ = img[..., 0], img[..., 1], img[..., 2]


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


def wrapmap(d, w=0.35):
    """position across the silhouette (-1..1), continuous around the side; q>0 front, q<0 back"""
    x, f = d['x'], d['f']
    lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True); flo, fhi = f.min(1, keepdims=True), f.max(1, keepdims=True)
    t = np.clip((x - (lo + hi) / 2) / np.maximum((hi - lo) / 2, 1e-3), -1, 1)
    q = (f - (flo + fhi) / 2) / np.maximum((fhi - flo) / 2, 1e-3)
    psi = np.arctan2(t, q)
    a = np.where(np.abs(psi) <= np.pi / 2, psi, np.sign(psi) * (np.pi - np.abs(psi))) / (np.pi / 2)
    return t * (1 - w) + a * w, q


# ------------------------------------------------------------------ image layers
def sample(L, px, py):
    px, py = np.broadcast_arrays(np.asarray(px, np.float32), np.asarray(py, np.float32))
    return cv2.remap(L, px.copy(), py.copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def fill(valid, soft=2.0, src=None):
    """keep valid pixels, extend the nearest valid colour everywhere else"""
    s = img if src is None else src
    _, lab = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.nonzero(valid); lut = np.zeros((lab.max() + 1, 3), np.float32); lut[lab[yy, xx]] = s[yy, xx]
    b = cv2.GaussianBlur(lut[lab], (0, 0), soft * 3)
    return np.where(valid[..., None], s, b).astype(np.float32)
ker = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
def erode(m, n): return cv2.erode(m.astype(np.uint8), ker(n)) > 0
def inpaint(src, m, r=5):
    return cv2.inpaint(np.clip(src, 0, 255).astype(np.uint8), m.astype(np.uint8) * 255, r, cv2.INPAINT_TELEA).astype(np.float32)
def reflect(px, a, b):
    t = np.mod(px - a, 2 * (b - a)); return a + np.where(t > b - a, 2 * (b - a) - t, t)
def noise(shape, sx, sy, amp):
    n = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), sigmaX=sx, sigmaY=sy)
    return n / (n.std() + 1e-6) * amp

def splat(boxes, size, seed, src=None):
    """non-repeating material made of feathered random patches of the reference (no mirror pattern)"""
    r = np.random.default_rng(seed); s = img if src is None else src; out = np.zeros((H, W, 3), np.float32); h = size // 2
    t = np.minimum(np.arange(size) + .5, size - np.arange(size) - .5) / h; a = ss(0, .55, np.minimum(t[:, None], t[None]))[..., None]
    out[:] = np.mean([s[y0:y1, x0:x1].mean((0, 1)) for x0, y0, x1, y1 in boxes], 0)
    for cy in range(320, 1000, size // 2):
        for cx in range(300, 780, size // 2):
            x0, y0, x1, y1 = boxes[r.integers(len(boxes))]; sx, sy = r.integers(x0, max(x1 - size, x0 + 1)), r.integers(y0, max(y1 - size, y0 + 1))
            p = s[sy:sy + size, sx:sx + size]; p = p[:, ::-1] if r.random() < .5 else p
            yy, xx = cy + r.integers(-8, 9) - h, cx + r.integers(-8, 9) - h
            out[yy:yy + size, xx:xx + size] = out[yy:yy + size, xx:xx + size] * (1 - a) + p * a
    return out * .68 + cv2.GaussianBlur(out, (0, 0), 30) * .36

me = erode(mask, 5)
def poly(pts, grow=0):
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    if grow > 0: m = cv2.dilate(m, ker(2 * grow + 1))
    if grow < 0: m = cv2.erode(m, ker(-2 * grow + 1))
    return m > 0
# ---- regions measured on the reference
JAW = [(462, 150), (463, 210), (466, 243), (472, 260), (479, 276), (489, 287), (500, 294), (514, 300), (534, 306), (554, 300), (568, 292), (580, 281), (589, 262), (595, 243), (598, 210), (600, 150)]
VOPEN = [(494, 300), (577, 300), (580, 335), (591, 360), (590, 384), (583, 410), (576, 440), (563, 482), (537, 532), (512, 482), (501, 440), (493, 410), (487, 384), (486, 360), (493, 335)]
BROW = [(535, 112), (515, 117), (503, 127), (495, 140), (487, 160), (478, 180), (468, 196), (463, 212), (600, 212), (597, 196), (591, 180), (584, 160), (575, 140), (566, 127), (550, 117)]
EARS = [[(452, 208), (470, 208), (476, 262), (452, 262)], [(596, 208), (618, 208), (614, 262), (592, 262)]]
COL_L = [(481, 333), (486, 383), (478, 377), (460, 386), (415, 402), (440, 366)]; COL_R = [(596, 335), (591, 383), (599, 377), (618, 388), (661, 401), (636, 366)]
LAP_L = [(486, 385), (440, 419), (511, 483), (501, 440), (493, 410)]; LAP_R = [(591, 384), (636, 417), (563, 483), (576, 440), (583, 410)]
skinlike = (lum > 70) & (R_ - B_ > 26)
cuff = np.where(xs < 540, 840 + (xs - 114) * .555, 840 + (1081 - xs - 114) * .555)
arm = (np.abs(xs - 540) > 170) | ((ys > 520) & (np.abs(xs - 540) > 138))
JACKET = fill(me & (ys > 376) & ~poly(VOPEN, 2) & ~poly(COL_L, 4) & ~poly(COL_R, 4) & ~poly(LAP_L, 1) & ~poly(LAP_R, 1) & ~cv2.dilate((skinlike & arm).astype(np.uint8), ker(7)).astype(bool) & np.where(arm, ys < cuff - 5, ys < 750))
DENIM = fill(me & (ys > np.where(np.abs(xs - 538) < 85, 763, 768)) & (ys < np.where(np.abs(np.abs(xs - 540) - 141) < 48, 1755, 1759)))
BOOT = fill(me & (ys > 1774) & (ys < 1843))
LEATHER = splat([(548, 585, 612, 732), (466, 590, 524, 732), (425, 440, 500, 515), (580, 445, 650, 515)], 58, 3)
hid = cv2.GaussianBlur((poly(COL_L, 4) | poly(COL_R, 4) | (ys < 377)).astype(np.float32), (0, 0), 3)[..., None]; JACKET = JACKET * (1 - hid) + LEATHER * hid      # leather under the raised collar
DENIMB = splat([(400, 950, 500, 1200), (580, 950, 680, 1200), (400, 850, 500, 905), (590, 850, 680, 905)], 66, 4)
hm = me & (ys < 372) & ~poly(BROW, 2) & ~poly(JAW, 3) & ~poly(VOPEN, 3) & ~poly(EARS[0], 1) & ~poly(EARS[1], 1) & ~poly(COL_L, 3) & ~poly(COL_R, 3) & ~skinlike | (me & (ys < 112))
HAIR = fill(hm, 1.0)
prof = A([np.median(img[y, hm[y]], 0) if hm[y].sum() > 8 else [0, 0, 0] for y in range(76, 372)], np.float32)
prof = np.maximum(cv2.blur(prof.reshape(-1, 1, 3), (1, 25)).reshape(-1, 3), A([14, 11.5, 10.5]))
hair_at = lambda py: np.stack([np.interp(py, np.arange(76, 372), prof[:, j]) for j in range(3)], -1)
NECK = fill(poly(VOPEN, -3) & (ys > 309)); skin_c = np.median(img[(ys > 205) & (ys < 240) & (((xs > 480) & (xs < 505)) | ((xs > 560) & (xs < 585)))], 0)
hand_c = np.median(img[me & (ys > 870) & (ys < 930) & ((xs < 145) | (xs > 936)) & (lum > 95)], 0)
print('colours skin', skin_c, 'hand', hand_c, 'hair', prof[10], prof[-1])
def wrapq(x, f, hw, ff, fb, w=.35):
    """like wrapmap but with known half width / depth; planar in the middle, unrolled at the sides"""
    t = np.clip(x / hw, -1, 1); q = (f - (ff + fb) / 2) / ((ff - fb) / 2); psi = np.arctan2(t, q)
    a = np.where(np.abs(psi) <= np.pi / 2, psi, np.sign(psi) * (np.pi - np.abs(psi))) / (np.pi / 2)
    w = w * ss(.35, .95, np.abs(t)); return t * (1 - w) + a * w, q


# ------------------------------------------------------------------ rings
def ring(hw, ff, fb, psi, p=2.4, cx=0.0, z=0.0):
    """superellipse ring; psi=0 front, +90deg = +x"""
    c, s = np.cos(psi), np.sin(psi); e = 2 / p; fm = (ff + fb) / 2
    x = cx + hw * np.sign(s) * np.abs(s) ** e
    f = fm + (ff - fm) * np.sign(c) * np.abs(c) ** e
    return np.stack([x, f, np.broadcast_to(z, x.shape)], -1).astype(float)
MIRROR = A([-1, 1, 1])

# ================================================================== HEAD (generic head in local cm: z from chin, f from ear axis)
HZ = float(Z(CHIN)); HF = -1.0
W_ = [(22, 2.2), (20.5, 4.4), (18.5, 5.8), (16.5, 6.4), (14, 6.8), (12, 6.85), (10, 6.75), (8.2, 6.65), (6.5, 6.4),
      (5.2, 6.1), (4, 5.7), (3, 5.4), (1.9, 5.1), (1.0, 4.8), (0.1, 4.5)]
PROF = [(22, 1.5), (20.5, 4.6), (18.5, 6.9), (16.5, 8.2), (14, 8.9), (12, 9.05), (11, 8.8), (10, 8.6), (8.5, 8.65),
        (6.5, 8.85), (5.4, 9.0), (4, 9.0), (3, 8.8), (2.2, 8.5), (1.1, 8.6), (0.1, 7.9)]
BACK = [(22, -4.0), (20.5, -6.6), (18.5, -8.3), (16, -9.1), (12, -9.3), (9, -8.9), (6, -7.8), (3, -6.8), (0, -6.3)]
def face_f(x, z):
    w = tab(z, W_); ax = np.abs(x); t = np.clip(ax / w, 0, 1)
    f = tab(z, PROF) * (1 - t ** 2.5) ** .5
    nose = tab(z, [(11.2, 0), (10.2, .1), (9.2, .4), (8, .8), (7, 1.25), (6.4, 1.5), (5.9, 1.4), (5.35, .28), (4.9, 0)])
    f = f + nose * np.exp(-(ax / tab(z, [(10, .8), (8, .95), (6.4, 1.2), (5.4, 1.4)])) ** 2)
    f = f - .75 * G(ax, 2.9, 1.4) * G(z, 10.1, 1.0) + .25 * G(ax, 2.6, 2.4) * G(z, 11.9, .7)     # sockets, brow
    f = f + .45 * G(ax, 4.2, 1.6) * G(z, 7.7, 1.5)                                                # cheekbones
    f = f + (.62 * G(z, 4.45, .42) + .55 * G(z, 3.3, .45)) * np.exp(-(ax / 1.9) ** 2)             # lips
    f = f - .12 * G(z, 3.95, .25) * np.exp(-(ax / 2) ** 2) + .55 * G(z, 1.1, .8) * np.exp(-(ax / 1.7) ** 2)
    return f
SX = A([0, .12, .24, .40, .58, .76, .91, 1.0]); rowsP = []
for zf in [20.5, 18.6, 16.5, 14, 12.2, 11.1, 10.1, 9.1, 8.0, 7.1, 6.45, 5.9, 5.35, 4.5, 3.95, 3.3, 2.3, 1.2, .2]:
    w, fb = float(tab(zf, W_)), float(tab(zf, BACK)); x = SX * w; f = face_f(x, zf)
    low = 1 - ss(0, 6.5, zf)                                   # the jaw line climbs from the chin to the ear
    z = np.minimum(zf + .56 * low * (f.max() - f), zf + 5.0 * low)
    q = np.radians([40, 90])
    x = np.r_[x, w * np.cos(q) * .97]; f = np.r_[f, fb * np.sin(q)]; z = np.r_[z, z[-1], z[-1]]
    x[-1] = 0; rowsP.append(np.stack([x, f, z], -1))
cap = rowsP[0].copy(); cap[:, 0] = 0; cap[:, 1] = -1.2; cap[:, 2] = 22.2; rowsP.insert(0, cap)
def neckrow(zf, hw, ff, fb, dz=0):
    r = ring(hw, ff, fb, np.radians(A([0, 8, 17, 28, 42, 58, 75, 92, 135, 180.])), 2.1, 0, zf); r[-1, 0] = 0
    r[:, 2] += dz * (1 - (r[:, 1] - fb) / (ff - fb)); return r
rowsP += [neckrow(-.15, 4.3, 5.6, -6.4, 2.6), neckrow(-.9, 4.35, 3.3, -6.4, 1.5), neckrow(-3.2, 4.4, 2.7, -6.6, .5),
          neckrow(-5.0, 4.6, 2.6, -6.9), neckrow(-5.6, 4.8, 2.6, -7.0)]   # last ring = first torso ring

def tps(src, dst, q, lam=.05):
    k = lambda r2: r2 * np.log(r2 + 1e-9); n = len(src)
    K = k(((src[:, None] - src[None]) ** 2).sum(-1)) + np.eye(n) * lam; Pm = np.c_[np.ones(n), src]
    M = np.block([[K, Pm], [Pm.T, np.zeros((3, 3))]]); c = np.linalg.solve(M, np.r_[dst, np.zeros((3, dst.shape[1]))])
    qf = q.reshape(-1, 2)
    return (k(((qf[:, None] - src[None]) ** 2).sum(-1)) @ c[:n] + np.c_[np.ones(len(qf)), qf] @ c[n:]).reshape(q.shape)
# landmark warp: generic head (x, z) -> pixel on Brittany's reference; the mesh is bent to the photo
LM = A([(-1.6, 9.9, 514, 195), (1.6, 9.9, 545, 194), (-3.05, 10.15, 499, 191), (3.05, 10.15, 561, 190), (-4.5, 10.3, 483, 192), (4.5, 10.3, 578, 190),
        (0, 6.4, 531, 217), (-1.55, 6.0, 515, 228), (1.55, 6.0, 547, 228), (0, 5.35, 531, 232), (-1.4, 11.5, 515, 169), (1.4, 11.5, 545, 170),
        (-3.9, 12.1, 484, 167), (3.9, 12.1, 580, 167), (-2.5, 4.0, 507, 259), (2.5, 4.0, 552, 258), (0, 3.95, 531, 257), (0, 2.9, 531, 272), (0, 4.6, 531, 246),
        (0, .1, 534, 306), (-1.9, .6, 514, 300), (2.0, .6, 556, 299), (-4.2, 2.1, 485, 283), (4.4, 2.1, 579, 282), (-6.1, 5.6, 466, 243), (6.1, 5.4, 596, 243),
        (-6.6, 8.6, 464, 210), (6.6, 8.6, 599, 210), (0, 9.2, 530, 203), (0, 14, 534, 148), (0, 17.4, 535, 115), (-4.3, 14.6, 488, 143), (4.6, 14.6, 581, 143)], float)
HCP = 533; HCX = (HCP - CX) * PX; FS = .97; XS = .95
ZT = [(-12, -11.6), (0, 0), (10, 10.9), (17.4, 18.2), (22.2, 21.2)]
zt = lambda z: tab(z, ZT); izt = lambda z: tab(z, [(b, a) for a, b in ZT])
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - CX) * PX + (1 - w) * (x * XS + HCX)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, k, s_ in ((-5, .9, .93), (-4, .7, .93), (-3, .5, .93), (-2, .1, .97), (-1, 0, 1.04)): full[i, :, 0] = x[i] * s_ + (535 - CX) * PX * k
full[..., 1] = f * FS; full = full + A([0, HF, HZ])
FACE = fill((poly(JAW, -2) & (ys > 200) & ~((np.abs(xs - 531) > 50) & (lum < 95))) | ((ys <= 200) & (ys > 97) & me), 1.0)
def paint_head(d):
    x, z, f, g, py = d['x'], d['z'] - HZ, d['f'] - HF, d['grid'], d['py']
    c = sample(FACE, CX + x / PX, np.maximum(py, 100))                        # straight front projection
    side = ss(3.4, .4, f)[..., None]; c = c * (1 - side) + (skin_c * .80 + noise(x.shape, 3, 3, 2)[..., None]) * side
    nk = sample(NECK, CX + x / PX, np.maximum(py, 312)) * (1 - .45 * ss(0, -4.5, f) - .10 * ss(330, 308, py))[..., None]
    k = ss(g.V[-6] + .002, g.V[-5], d['v'])[..., None]; c = c * (1 - k) + nk * k
    scalp = np.clip(ss(18.5, 19.2, z) + ss(-1.8, -3.4, f) * ss(1.0, 4.0, z), 0, 1)[..., None]
    return c * (1 - scalp) + hair_at(py) * .8 * scalp
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)
# ears + hoop earrings
METAL = (384, 736, 416, 768)
def paint_metal(d):
    u, v = d['u'], d['v']; return A([222, 215, 205.]) * (.62 + .38 * np.cos(u * 4 * np.pi))[..., None] + (noise(u.shape, 2, 2, 8) + 22 * np.sin(v * 40))[..., None]
def paint_ear(d):
    u, v = d['u'], d['v']; a = u * 2 * np.pi; c = skin_c * .62 + noise(u.shape, 2, 2, 2)[..., None]
    s = 1 + .06 * G(v, .08, .1) - .16 * G(v, .34, .08) * ss(-.5, .3, np.cos(a) + .5 * np.sin(a)) - .38 * ss(.62, .9, v) * ss(.9, -.4, np.sin(a))
    return c * s[..., None] * np.where((s < .95)[..., None], A([1, .95, .93]), 1)
a = np.linspace(0, 2 * np.pi, 11)
for i, sg in enumerate((-1, 1)):
    dv, nr = unit(A([sg * .56, -.83, 0])), unit(A([sg * .83, .56, 0])); o = A([HCX + sg * 6.85, HF - .15, HZ + (CHIN - 227) * PX]); R = []
    for rd, h in ((1, 0), (.98, .22), (.74, .12), (.4, -.1), (0, -.15)):
        lobe = 1 - .38 * ss(.1, -1, np.sin(a)); R.append(o + (np.cos(a) * 1.3 * rd * lobe)[:, None] * dv + (np.sin(a) * 1.75 * rd)[:, None] * A([0, -.12, 1]) + nr * h)
    add('Head', A(R), (384, 768, 448, 816), paint_ear, group=3 + i)
    o = A([HCX + sg * 6.95, HF - .1, HZ + (CHIN - 250) * PX]); e1 = unit(A([sg * .85, .5, 0])); b = np.linspace(0, 2 * np.pi, 5); R = []
    for t in np.linspace(0, 2 * np.pi, 13):
        r = e1 * np.sin(t) + A([0, 0, 1]) * np.cos(t); R.append(o + r * .76 + (np.cos(b) * .1)[:, None] * r + (np.sin(b) * .1)[:, None] * np.cross(e1, A([0, 0, 1])))
    add('Head', A(R), METAL, paint_metal, group=5 + i)

# ================================================================== HAIR (long, centre part, tucked behind the ears, falls down the back)
def hair_rows(T):
    """(py, left outer, left edge, right edge, right outer [px], back f, f of the widest point, front edge f (None = hairline on the face), [front f of a closed row])"""
    out = []
    for py, lo_, le, re_, ro, fb, fs, fe, *ff in T:
        z = (CHIN - py) * PX; sides = []
        for outer, edge, sg in ((ro, re_, 1), (lo_, le, -1)):
            wh, xo_ = (outer - HCP) * sg * PX, (edge - HCP) * sg * PX
            fe_ = ff[0] if ff else fe if fe is not None else max(float(face_f(A(xo_ / XS), A(izt(z)))) * FS + .7, 4.2)
            q = np.radians([0, 28, 58, 90]); q2 = np.radians([22, 45, 67, 90])
            x = np.r_[xo_ + (wh - xo_) * np.sin(q), wh * np.cos(q2) ** .88]
            f = np.r_[fs + (fe_ - fs) * np.maximum(np.cos(q), 0) ** .85, fs + (fb - fs) * np.sin(q2) ** .92]; x[-1] = 0
            body = np.stack([x * sg, f, np.full(8, z)], -1)
            lip = body[:1] if ff else body[:1] + (A([[.6 * sg, -1.6, 0]]) if py < 345 else A([[.1 * sg, -.5, 0]]))
            sides.append(np.concatenate([lip, body]))
        out.append(np.concatenate([sides[0], sides[1][-2::-1]]))
    return A(out) + A([HCX, 0, 0])
N_ = None
up = hair_rows([(76, 508, 536, 536, 560, -4.2, -.6, 0, 2.4), (84, 491, 536, 536, 577, -6.9, -.6, 0, 4.9), (96, 477, 536, 536, 591, -8.8, -.6, 0, 7.2), (108, 467, 536, 536, 600, -9.8, -.6, 0, 8.7),
                (118, 461, 519, 549, 607, -10.2, -.6, N_), (128, 456, 504, 565, 612, -10.4, -.6, N_), (142, 450, 495, 575, 617, -10.6, -.6, N_), (160, 444, 487, 584, 622, -10.6, -.6, N_),
                (180, 438, 478, 591, 627, -10.5, -.8, N_), (197, 433, 468, 597, 631, -10.3, -1.2, N_), (214, 428, 469, 600, 635, -10.1, -2.4, -1.5), (242, 426, 471, 597, 639, -9.9, -3, -2),
                (268, 431, 476, 590, 638, -9.8, -3, -2), (290, 434, 487, 583, 640, -9.8, -3, -1.8), (315, 433, 491, 578, 645, -10.2, -3.2, -1.6), (335, 427, 484, 588, 653, -10.7, -4, -2.6),
                (352, 422, 466, 612, 658, -10.9, -5.3, -4.6), (372, 420, 440, 640, 660, -10.9, -6.8, -6.3), (400, 428, 440, 636, 651, -10.8, -8.5, -8.1), (440, 437, 448, 626, 641, -10.7, -8.9, -8.6), (484, 447, 458, 616, 630, -10.2, -8.5, -8.2)])
top = up[0].copy(); top[:, 0] = (536 - CX) * PX; top[:, 1] = -.8; top[:, 2] = (CHIN - 73) * PX; up = np.concatenate([top[None], up])
lo = hair_rows([(345, 432, 470, 610, 648, -10.5, -6, -5.5), (372, 430, 446, 630, 648, -10.5, -7, -6.6), (405, 436, 448, 626, 642, -10.4, -8.3, -8), (450, 446, 456, 616, 630, -10.3, -8.5, -8.2), (512, 462, 472, 600, 614, -9.5, -8, -7.8)])
def clumps(h, rows):                                                             # strands in front of / behind each other
    s0 = np.where(np.arange(h.shape[1]) % 2 == 0, 1, -1.0)
    for i, a in rows:
        r = h[i, :, :2]; n = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), .1)
        h[i, :, :2] += n * s0[:, None] * a; h[i, :, 2] += s0 * a * .9
clumps(up, [(20, .1), (21, .22)]); clumps(lo, [(3, .08), (4, .15)])
def paint_hair(tipamp, shade):
    def fn(d):
        sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.2, .11) + one(4, .12) + one(12, .10) + noise(sh, max(1.2 * k, .4), 40 * k, .10) + noise(sh, 5 * k, 26 * k, .07)
        px, py = CX + d['x'] / PX, d['py']; base = hair_at(np.minimum(py, 371)); base = base * (1 - .42 * ss(40, 130, base.mean(-1)))[..., None]; bl = ss(250, 180, py)[..., None]
        base = base * bl + A([18, 14, 12.5]) * (1 - bl); base = base + (6 * G(py, 300, 45) + 5 * G(py, 430, 30))[..., None] * A([1, .85, .78])      # soft sheen on the long part
        c = base * np.clip(1 + st, .4, 1.8)[..., None] + st[..., None] * 5
        wf = ss(.8, 3.8, d['f'] - HF)[..., None]; c = c * (1 - shade * ss(.6, 1, v))[..., None]     # front = the photo itself
        c = c * (1 - wf) + sample(HAIR, px, py) * wf
        e = np.cumsum(rng.uniform(.6, 1.5, 30)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, 29)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = rng.uniform(.0, .6, 30)[i]
        al = np.where(v <= (1 - tipamp * (ln + (1 - ln) * t ** 1.3))[None], 255, 0).astype(np.float32)
        return np.concatenate([np.clip(c, 4, 255), np.broadcast_to(al, sh)[..., None]], -1)
    return fn
off = A([0, HF, HZ])
add('Hair', up + off, (384, 0, 768, 256), paint_hair(.11, .15), mat=1, group=1)
add('Hair', lo + off, (384, 256, 768, 352), paint_hair(.30, .25), mat=1, group=2)

# ================================================================== CHEST (skin + black top inside the open jacket) and the sliver of waist
nl = full[-1]; CT = [(float(PY(nl[0, 2])), 5.0, 2.6 * FS + HF, -7.0 * FS + HF), (369, 5.4, 2.2, -7.9), (377, 6.8, 3.2, -8.1), (385, 9.2, 4.5, -8.3), (396, 11.0, 5.7, -8.5), (420, 12.2, 7.4, -9), (455, 12.3, 9.1, -9), (500, 11.7, 9.8, -8.6), (548, 10.9, 8.9, -7.9)]
chest = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 17), 2.1 if py < 372 else 2.3, 0, Z(py)) for py, hw, ff, fb in CT])
def paint_chest(d): return sample(NECK, CX + d['x'] / PX, np.maximum(d['py'], 312))
add('Torso', chest, (768, 0, 1024, 144), paint_chest).cull = lambda c: (c[:, 1] < 1) & (c[:, 2] < Z(384))   # hidden by the jacket
waist = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 17), 2.4, 0, Z(py)) for py, hw, ff, fb in [(725, 10.9, 8.1, -8.0), (775, 11.5, 8.0, -8.3)]])
add('Torso', waist, (416, 736, 448, 768), lambda d: np.broadcast_to(skin_c * .62, d['P'].shape), group=1)

# ================================================================== JACKET
S_HW = [(334, 5.4), (340, 6.5), (352, 8.6), (362, 10.3), (372, 12.1), (384, 14.4), (405, 14.8), (440, 14.2), (480, 13.3), (520, 12.64), (560, 11.8), (600, 10.95), (640, 9.98), (660, 9.9), (680, 10.2), (700, 10.9), (720, 11.7), (740, 12.4), (758, 12.6)]
S_FF = [(334, 1.2), (340, 1.9), (352, 3.4), (362, 4.6), (372, 5.8), (384, 7.0), (420, 9.1), (465, 10.6), (500, 10.7), (540, 9.9), (600, 8.7), (650, 8.4), (700, 8.9), (758, 9.7)]
S_FB = [(334, -8.1), (340, -8.4), (352, -9.0), (362, -9.5), (372, -9.9), (384, -10.2), (430, -10.6), (500, -9.8), (560, -8.6), (620, -7.7), (660, -7.8), (700, -8.9), (758, -10.5)]
bust = lambda x, py: .55 * (G(np.abs(x), 5.6, 2.8) - .5 * G(x, 0, 2.0)) * G(py, 487, 45)
def jf(x, py):
    """front surface of the jacket"""
    hw, ff, fb = tab(py, S_HW), tab(py, S_FF), tab(py, S_FB); fm = (ff + fb) / 2
    return fm + (ff - fm) * (1 - np.clip(np.abs(x) / hw, 0, 1) ** 2.4) ** (1 / 2.4) + bust(x, py)
PSI = [0, 9, 20, 34, 52, 72, 90, 112, 135, 158, 180]
TOP = [533, 478, 378, 354, 343, 338, 336, 335, 335, 335, 335]; HEMJ = [752, 753, 753, 754, 754, 754, 755, 756, 757, 758, 758]
SV = np.r_[0, .06, .14, .24, .35, .46, .56, .66, .76, .86, .94, 1.0]
def jacket_half(sg):
    R = []
    for v in SV:
        py = A(TOP) + (A(HEMJ) - A(TOP)) * v; r = ring(tab(py, S_HW), tab(py, S_FF), tab(py, S_FB), np.radians(PSI), 2.4, 0, Z(py)); r[-1, 0] = 0
        r[:, 1] += (r[:, 1] > 0) * bust(r[:, 0], py); r[:, 0] *= sg; r[0, 0] = (537.5 - CX) * PX; R.append(r)
    return A(R)
jr, jl = jacket_half(1), jacket_half(-1); jacket = np.concatenate([jr, jl[:, -2::-1]], 1)
def edge_blend(uq, q, a, b): return (1 - ss(a, b, np.abs(uq))) * (q < 0)         # 1 = pure back texture
def seam(c, d, w, l=.10):                                                      # dark seam with a worn highlight beside it; d, w in cm
    return c * (1 - .62 * G(d, 0, w) + l * 3 * (G(d, w * 2.6, w) + G(d, -w * 2.6, w)))[..., None]
def paint_jacket(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, S_HW); uq, q = wrapq(x, f, hw, tab(py, S_FF), tab(py, S_FB)); px = CX + uq * hw / PX * .985
    fr = sample(JACKET, px, np.clip(py, 379, 748)); s = uq * hw
    bk = sample(LEATHER, CX + s / PX, py) * (.84 + .18 * G(np.abs(s), 6.5, 3.5) * G(py, 480, 45) - .25 * G(s, 0, 2.2) * G(py, 600, 90) + .12 * G(py, 400, 20) - .25 * ss(.75, 1, np.abs(uq)))[..., None]
    bk = seam(bk, (py - 436 - 4 * (s / 12) ** 2) * PX, .11); bk = seam(bk, np.where(py > 438, s, 9), .10)
    bk = seam(bk, np.where(py > 440, np.abs(s) - tab(py, [(440, 9.2), (520, 7.2), (640, 5.0), (735, 6.2)]), 9), .10); bk = seam(bk, (py - 736) * PX, .11)
    k = edge_blend(uq, q, .84, .99)[..., None]; c = fr * (1 - k) + bk * k
    return c * (1 - .30 * ss(.988, 1, d['v']))[..., None]
add('Jacket', jacket, (0, 352, 640, 672), paint_jacket, group=1)
DARK, DK2 = (960, 280, 1024, 316), (960, 316, 1024, 352)
def paint_lining(d): return A([17, 16, 16.]) + noise(d['x'].shape, 2, 2, 1.5)[..., None]
e = jacket[-1]; add('Jacket', A([e, e * A([.96, .96, 1]), e * A([.87, .87, 1]) + A([0, 0, 2.6])]), DARK, paint_lining, inward=True, group=2)
# collar: stand + fall, continuous around the neck
row3 = lambda x, f, p: np.stack([A(x, float), A(f, float), Z(p)], -1)
c_in = row3([4.9, 5.2, 5.2, 4.9, 3.5, 0], [6.5, 3.9, 1.0, -3.6, -7.0, -8.2], [387, 363, 346, 334, 331, 330])
c_top = row3([5.2, 5.6, 5.75, 5.6, 4.0, 0], [7.2, 4.9, 1.9, -3.8, -7.6, -9.0], [383, 355, 334, 322, 318, 317])
c_out = row3([11.95, 11.1, 9.8, 9.0, 5.7, 0], [6.0, 5.6, 1.8, -5.6, -10.0, -10.9], [402, 385, 361, 352, 352, 353])
c_mid = (c_top + c_out) / 2; c_mid[:, 2] += .5; c_mid[:, 1] += [.5, .5, .1, -.3, -.4, -.4]
col = A([c_in, c_top, c_mid, c_out]); col = np.concatenate([col, col[:, -2::-1] * MIRROR], 1)
CV = fill((poly(COL_L, -1) | poly(COL_R, -1)) & me, .5); LV = fill((poly(LAP_L, -1) | poly(LAP_R, -1)), .5)
def paint_collar(d):
    v, u, py, px = d['v'], d['u'], d['py'], CX + d['x'] / PX; vt = d['grid'].V[1]
    k = ss(2.2, 4.8, d['f'])[..., None]; bk = seam(sample(LEATHER, CX + (u - .5) * 420, 470 + v * 60), (1 - v) * 7 - .7, .1)
    c = sample(CV, px, np.maximum(py, 335)) * k + bk * (1 - k)
    return c * np.where(v < vt, .55, 1)[..., None]
add('Jacket', col, (768, 200, 1024, 280), paint_collar, group=6, ref=A([0, -3, float(Z(400))]))
# lapels: separate raised flaps
for i, (sg, pi_, po_) in enumerate([(-1, [(486, 384), (492, 409), (501, 442), (512, 483)], [(485, 385), (440, 419), (474, 450), (511, 484)]), (1, [(591, 384), (584, 409), (576, 442), (563, 483)], [(592, 385), (636, 417), (602, 450), (564, 484)])]):
    G_ = []
    for (ax, ay), (bx, by) in zip(pi_, po_):
        r = []
        for t, h in ((-.02, -.35), (0, .35), (.5, .6), (1, .42), (1.0, -.1)):
            px_, py_ = ax + (bx - ax) * t, ay + (by - ay) * t; X = (px_ - CX) * PX; r.append([X, float(jf(X, py_)) + h, float(Z(py_))])
        G_.append(r)
    add('Jacket', A(G_), (768 + 128 * i, 144, 896 + 128 * i, 200), lambda d: sample(LV, CX + d['x'] / PX, d['py']), group=7 + i, ref=A([0, 0, float(Z(440))]), uw=A([.4, 1, 1, .4]))
# zip pull
r = []
for py, s in ((532, 0), (532, 1), (566, 1), (566, 0)):
    f0 = float(jf(0, 545)) + .05; r.append([[(537 - CX) * PX + a_ * s, f0 + .2 + b_ * s, float(Z(py)) ] for a_, b_ in ((-.5, -.3), (-.5, .2), (.5, .2), (.5, -.3), (-.5, -.3))])
PULL = fill(poly([(533, 535), (541, 535), (541, 564), (533, 564)]), .3)
add('Jacket', A(r), (384, 816, 416, 848), lambda d: sample(PULL, CX + d['x'] / PX, d['py']), group=9)

# ---- sleeves + hands
SL = [(438, 424, 43, -1.6), (402, 430, 46, -1.7), (388, 448, 44, -1.8), (372, 482, 42, -2.0), (353, 520, 41, -2.2), (330, 561, 41, -2.4), (307, 600, 41, -2.4),
      (290, 630, 41.5, -2.2), (271, 660, 41.5, -1.7), (246, 700, 41.5, -.9), (214, 750, 39, 0), (181, 800, 37.5, .5), (163, 829, 36.8, .8), (146, 857, 36.2, 1.0)]       # px, py, radius px, f
def sleeve(sg):
    C = A([[sg * (540.5 - x) * PX, f, float(Z(y))] for x, y, r, f in SL]); n = len(C); rows, frames = [], []
    a = np.linspace(0, 2 * np.pi, 11) + np.pi                                     # seam on the inner arm
    for i in range(n):
        T = unit(A([sg * 1., 0, -.05])) if i == 0 else unit(C[min(i + 1, n - 1)] - C[i - 1])
        e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2)
        if e1[0] * sg < 0: e1 = -e1                                                # outward / up
        r = SL[i][2] * PX; w = 1 + (.035 if 5 <= i <= 9 else 0) * np.sin(a * 3 + i * 2); w[-1] = w[0]
        rows.append(C[i] + (np.cos(a) * r * w)[:, None] * e1 + (np.sin(a) * r * 1.06 * w)[:, None] * e2); frames.append((C[i], T))
    return A(rows), frames
def paint_sleeve(sg):
    Cp = A([[x, y] for x, y, _, _ in SL], float); rp = A([r for _, _, r, _ in SL], float); Cp[-1] -= A([-4, 7])        # stay above the curved cuff edge
    if sg > 0: Cp[:, 0] = 1081 - Cp[:, 0]                                          # measured mirror axis
    def fn(d):
        g, v, u = d['grid'], d['v'], d['u']; I = lambda q: np.interp(v, g.V, q)
        cx, cy, r, tx, ty = I(Cp[:, 0]), I(Cp[:, 1]), I(rp), I(np.gradient(Cp[:, 0])), I(np.gradient(Cp[:, 1]))
        l = np.hypot(tx, ty); s = np.where(ty * sg < 0, -1, 1); ox, oy = ty / l * s, -tx / l * s
        a = u * 2 * np.pi + np.pi; t = np.cos(a); uq = .62 * t + .38 * np.arcsin(np.clip(t, -1, 1)) / (np.pi / 2); back = np.sin(a) < 0
        bx = (1 - np.abs(uq)) * 14 * back * ss(.93, .85, v)                         # shift the back a little: no mirror image of the front
        c = sample(JACKET, cx + ox * uq * r * .9 + tx / l * bx, np.maximum(cy + oy * uq * r * .9 + ty / l * bx, 388))
        return c * (np.where(back, .95, 1) * (1 - .25 * ss(.992, 1, v)))[..., None]
    return fn
HS = 1.0
def paint_skin(kind):
    def fn(d):
        u, v = d['u'], d['v']; k = RES / 1024; c = hand_c + noise(u.shape, 4 * k, 4 * k, 2.5)[..., None]; warm = A([.8, 1, 1])
        if kind == 'finger':                                                       # u=.5 back of the finger, u=0/1 palm side
            s = -14 * (G(v, .36, .025) + G(v, .66, .02)) * (1 - .4 * G(u, .5, .22)) - 10 * ss(.16, .05, v) - 10 * (G(u, .25, .05) + G(u, .75, .05))
            c = c + s[..., None] * warm; nail = (np.abs(u - .5) < .095) & (v > .80) & (v < .955)
            edge = (np.abs(u - .5) < .125) & (v > .775) & ~nail & (v < .97)
            c[nail] = hand_c * 1.05 + A([10, 4, 6]); c[edge] -= A([22, 24, 22])
        else:
            kn = sum(G(v, .93, .035) * G(u, q, .035) for q in (.37, .46, .55, .64))
            td = sum(G(u, q, .012) * ss(.45, .8, v) for q in (.40, .47, .54, .61))
            pal = 1 - ss(.16, .26, np.minimum(u, 1 - u))
            s = 9 * td - 12 * kn - pal * (4 + 16 * G(v, .72 + .08 * np.cos(u * 12), .02) + 12 * G(v, .58, .02))
            c = (c + s[..., None] * warm + pal[..., None] * A([5, -2, 0])) * (1 - .35 * ss(.28, .12, v))[..., None]
        return c
    return fn
def tube(pts, rad, n, upv):
    rows = []
    for i, p in enumerate(pts):
        T = unit(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]); e2 = unit(upv - T * (upv @ T)); e1 = np.cross(T, e2)
        a = np.linspace(0, 2 * np.pi, n + 1)
        rows.append(p + (np.cos(a) * rad[i])[:, None] * e2 + (np.sin(a) * rad[i])[:, None] * e1)
    rows.append(np.tile(pts[-1] + unit(pts[-1] - pts[-2]) * rad[-1] * .45, (n + 1, 1)))
    return A(rows)
def hand(sg, frame, idx):
    C, T = frame; o = C + T * .4 + A([sg * .35, 0, .2]); med = A([-sg * 1., 0, 0])
    u = unit(A([sg * .55, .05, -.83])); w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n                                                         # palm faces the thigh
    ph = lambda a, b, c: o + (u * a + w * b + n * c) * HS
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a, hw, th, cn in [(-5, 2.35, 2.1, 0), (.3, 2.35, 1.75, 0), (2.6, 2.9, 1.6, .1), (5.2, 3.5, 1.45, .12), (7.6, 3.65, 1.15, .05), (8.5, 3.3, .75, 0)]:
        P.append([ph(a - .7 * (a > 7) * max(0, -np.sin(q)), hw * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, cn + th * np.cos(q)) for q in t])
    P.append([ph(8.6, 0, 0)] * 9)
    PR, FR = (768, 280, 864, 352), (864, 280, 960, 352)
    add('Hands', P, PR, paint_skin('palm'), group=idx)
    for j, (b, a0, L, r, curl, spr) in enumerate([(2.65, 7.7, 6.6, .80, (12, 18, 14), 5), (.9, 8.0, 7.3, .83, (16, 24, 16), 1),
                                                  (-.85, 7.8, 6.8, .79, (20, 28, 18), -3), (-2.45, 7.0, 5.4, .70, (25, 32, 20), -8)]):
        p = ph(a0 - .6, b, .05); pts = [p]; th = 0; d0 = u * np.cos(np.radians(spr)) + w * np.sin(np.radians(spr))
        for seg, cu in zip((.46, .30, .24), curl):
            th += np.radians(cu); p = p + (d0 * np.cos(th) + n * np.sin(th)) * L * HS * seg; pts.append(p)
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r * HS, 5, n), FR, paint_skin('finger'), group=idx + 1 + j)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.4 * HS; p2 = p1 + d2 * 2.6 * HS; p3 = p2 + d3 * 1.9 * HS
    add('Hands', tube([b0, p1, p2, p3], A([1.35, 1.02, .88, .66]) * HS, 5, unit(n - w * .35)), FR, paint_skin('finger'), group=idx + 6)
for i, sg in enumerate((-1, 1)):
    S, fr = sleeve(sg); x0 = 640 + 192 * i
    add('Jacket', S, (x0, 352, x0 + 192, 672), paint_sleeve(sg), group=10 + i)
    C, T = fr[-1]; e = S[-1]
    add('Jacket', A([e, C + (e - C) * .88 - T * .1, C + (e - C) * .8 - T * 3.5]), DARK, paint_lining, inward=True, group=12 + i)
    hand(sg, fr[-1], i * 10)

# ================================================================== JEANS: hips, then two flared legs that start on the very same crotch ring
KT = [(756, 12.0, 8.5, -8.9), (768, 12.2, 8.6, -9.2), (790, 12.85, 8.8, -10.0), (815, 13.45, 9.0, -10.9), (840, 14.0, 9.0, -11.7), (865, 14.5, 8.9, -12.2), (890, 14.9, 8.8, -12.3), (918, 15.2, 8.6, -12.0)]
K_ = lambda i: [(r[0], r[i]) for r in KT]
hp = np.linspace(0, np.pi, 11)
def hip_half(py, cl):
    r = ring(tab(py, K_(1)), tab(py, K_(2)), tab(py, K_(3)), hp, 2.45, 0, Z(py)); r[-1, 0] = 0
    r[:, 1] -= cl * (1.5 * G(r[:, 0], 0, 2.2) * (r[:, 1] > 0) - 2.4 * G(r[:, 0], 0, 2.6) * (r[:, 1] < 0)); return r          # crotch / seat crease
HR_ = [hip_half(py, cl) for py, cl in ((756, 0), (768, 0), (790, 0), (815, .05), (840, .12), (865, .3), (890, .6), (918, 1))]
HR_[0][:, 2] = Z(np.interp(hp, [0, 1, np.pi], [760, 757, 752])); HR_[-1][[0, -1], 2] = Z(A([925, 927])); hh = A(HR_)
hips = np.concatenate([hh, hh[:, -2::-1] * MIRROR], 1); hips = np.roll(hips[:, :-1], 10, 1); hips = np.concatenate([hips, hips[:, :1]], 1)      # seam at the back
def paint_hips(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, K_(1)); uq, q = wrapq(x, f, hw, tab(py, K_(2)), tab(py, K_(3))); s = uq * hw; px = CX + s / PX * .975
    fr = sample(DENIM, px, np.maximum(py, 765)); ax = np.abs(s)
    bk = sample(DENIMB, CX + s / PX, py) * (.82 + .30 * G(ax, 6.8, 3.6) * G(py, 880, 34) - .30 * G(s, 0, 1.3) * ss(840, 915, py))[..., None]
    bk = seam(bk, (py - 826 - 12 * ss(8, 0, ax)) * PX, .10); bk = seam(bk, np.where(py > 805, s, 9), .10); bk = seam(bk, (py - 806) * PX, .10)
    pw = 4.0 - .012 * np.maximum(py - 850, 0); e = np.maximum(np.abs(ax - 7.0) - pw, np.maximum(846 - py, py - 908 - 6 * ss(3.5, 0, np.abs(ax - 7.0))) * PX)      # back pockets
    bk = bk * (1 + .10 * (e < 0))[..., None]; bk = seam(bk, e, .10); st = (np.abs(e + .45) < .06); bk[st] = bk[st] * .6 + 34
    k = edge_blend(uq, q, .74, .97)[..., None]; return fr * (1 - k) + bk * k
add('Jeans', hips, (0, 672, 384, 800), paint_hips, group=1)
# py, outer, inner (px from the body centre), front f, back f
LG = [(918, 159, 0, 8.6, -12.0), (948, 159, 6.5, 8.3, -11.0), (990, 156.5, 12, 7.9, -9.9), (1050, 151, 19.5, 7.3, -8.7), (1110, 145, 28.5, 6.9, -7.9), (1170, 138.5, 36.5, 6.5, -7.1), (1220, 137, 41, 6.4, -6.5), (1260, 137, 44, 6.3, -6.3),
      (1300, 142, 45.5, 5.8, -6.6), (1350, 150.5, 46, 5.4, -7.0), (1410, 161, 46.5, 5.2, -7.4), (1480, 172, 50, 5.4, -7.9), (1560, 183.5, 55, 5.8, -8.4), (1650, 195.5, 57.5, 6.6, -9.1), (1742, 209.5, 57.5, 7.5, -9.9), (1762, 210, 57, 7.6, -10.0)]
ang = np.radians(np.r_[np.linspace(-52, 232, 11), 252, 270, 288, 308])
def leg(sg):
    r0 = HR_[-1]; m = np.stack([np.zeros(3), np.linspace(r0[-1, 1], r0[0, 1], 5)[1:-1], Z(A([933, 935, 933]))], -1); R = [np.concatenate([r0, m, r0[:1]])]
    for py, o, n, ff, fb in LG[1:]: r = ring((o - n) / 2 * PX, ff, fb, ang, 2.15, (o + n) / 2 * PX, Z(py)); r[-1] = r[0]; R.append(r)
    return A(R) * A([sg, 1, 1])
edges = np.zeros((2, H, 2))                                                       # real silhouette of both legs, row by row
for y in range(H):
    for j, m in enumerate((mask[y, :540], mask[y, 540:])):
        w_ = np.flatnonzero(m); w_ = w_[np.abs(w_ + 540 * j - 540) < (170 if y < 1000 else 999)]      # without the hands
        if len(w_): edges[j, y] = (w_[0], w_[-1]) if j == 0 else (540 + w_[-1], 540 + w_[0])
def paint_leg(sg):
    j = int(sg > 0); E = edges[j].copy(); E[1755:] = E[1755]; E[:, 0] = cv2.blur(E[:, 0], (1, 9)).ravel(); E[:, 1] = cv2.blur(E[:, 1], (1, 9)).ravel(); EO = edges[1 - j].copy(); EO[1755:] = EO[1755]
    def fn(d):
        x, f, py = d['x'] * sg, d['f'], np.clip(d['py'], 900, 1757); T = lambda i: tab(py, [(r[0], r[i]) for r in LG]); o, n = T(1) * PX, T(2) * PX
        uq, q = wrapq(x - (o + n) / 2, f, (o - n) / 2, T(3), T(4), .40); I = lambda E_, c: np.interp(py, np.arange(H), E_[:, c])
        at = lambda E_: (I(E_, 0) + I(E_, 1)) / 2 + uq * (I(E_, 0) - I(E_, 1)) / 2 * .95
        c = sample(DENIM, at(E), py); b = edge_blend(uq, q, .72, .97)[..., None]
        bk = sample(DENIM, at(EO), py) * .93; t = ss(930, 1030, py)[..., None]; bk = sample(DENIMB, CX + x * sg / PX, np.minimum(py, 985)) * .95 * (1 - t) + bk * t      # back = the other leg, so never a copy of its own front
        c = c * (1 - b) + bk * b; return c * (1 - .35 * G(np.abs(uq), 1, .025))[..., None]
    return fn
def paint_dark(d): return np.broadcast_to(A([13, 13, 14.]), d['P'].shape)
for i, sg in enumerate((-1, 1)):
    L = leg(sg); add('Jeans', L, (448 + 288 * i, 672, 736 + 288 * i, 1024), paint_leg(sg), group=1)
    e = L[-1]; m = e.mean(0); i1 = m + (e - m) * A([.95, .95, 1]); i2 = m + (e - m) * A([.72, .72, 1]) + A([0, 0, 5.]); i3 = np.tile(i2.mean(0), (len(e), 1))
    add('Jeans', A([e, i1, i2, i3]), DK2, paint_dark, inward=True, group=3 + i)

# ================================================================== BELT + BUCKLE
bp = np.linspace(-np.pi, np.pi, 25); bx = np.abs(ring(13.1, 9, -10, bp, 2.45)[:, 0]) / PX; fr_ = np.cos(bp) > 0
b_top = np.where(fr_, tab(bx, [(0, 789), (60, 787), (80, 781), (125, 768), (140, 766)]), 766); b_bot = np.where(fr_, tab(bx, [(0, 834), (60, 830), (80, 823), (125, 810), (140, 807)]), 807)
B = []
for py, o in ((b_top, .05), (b_top, .5), ((b_top + b_bot) / 2, .58), (b_bot, .5), (b_bot, .05)):
    B.append(ring(tab(py, K_(1)) + o, tab(py, K_(2)) + o, tab(py, K_(3)) - o, bp, 2.45, 0, Z(py)))
er = np.hypot((xs - 545) / 30, (ys - 813) / 36); bm = (er > .62) & (er < 1.35) & (xs < 582) & (lum > 45) | (np.abs(ys - 813) < 7) & (xs > 510) & (xs < 547)
BELT = fill(me & (ys > 768) & (ys < 838) & ~cv2.dilate(bm.astype(np.uint8), ker(5)).astype(bool), .6)
def paint_belt(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, K_(1)) + .5; uq, q = wrapq(x, f, hw, 9.4, -10.6); s = uq * hw; v = d['v']
    c = sample(BELT, CX + s / PX * .97, py); bk = sample(LEATHER, CX + s / PX, 560 + (py - 780)) * .72
    bk = seam(bk, np.minimum(np.abs(v - .16), np.abs(v - .84)) * 4.5, .08)
    lp = np.minimum(np.abs(s), np.abs(np.abs(s) - 8.2)); bk = np.where((lp < .62)[..., None], sample(DENIMB, CX + s / PX, py) * 1.1, bk) * (1 - .5 * G(lp, .7, .1))[..., None]
    k = edge_blend(uq, q, .80, .97)[..., None]; return c * (1 - k) + bk * k
add('Belt', A(B), (0, 800, 384, 848), paint_belt, group=1)
t = np.radians(np.linspace(38, 322, 18)); bf = float(tab(812, K_(2))) + .5
pts = np.stack([(546 + 28 * np.cos(t) - CX) * PX, np.full(18, bf + .18) - .02 * np.abs(np.cos(t)), Z(813 - 33 * np.sin(t))], -1)
add('Belt', tube(pts, np.where(np.arange(18) % 2, .34, .46), 5, A([0, 1., 0])), (384, 672, 448, 736), paint_metal, group=2)
add('Belt', tube(A([[(px - CX) * PX, bf + h, float(Z(813))] for px, h in ((514, .62), (528, .6), (543, .3))]), A([.24, .2, .16]), 4, A([0, 1., 0])), METAL, paint_metal, group=3)

# ================================================================== BOOTS (only the foot shows under the flare)
# foot: f, half width, bottom z, top z
FT = [(-7.4, 2.2, 0, 8.5), (-7.0, 3.0, 0, 11.5), (-5, 3.3, 0, 12.6), (-3.2, 3.4, 0, 12.8), (-2.7, 3.4, 2.6, 12.8), (2, 3.55, 1.6, 11.8), (5, 4.0, .4, 9.8), (8, 4.5, 0, 7.6), (11, 4.7, 0, 6.1), (13.8, 4.5, .1, 4.8),
      (15.8, 3.9, .3, 3.8), (17.0, 2.9, .6, 3.0), (17.5, 1.5, .9, 2.3)]
R = []
for f, w, b, t in FT:
    tp = ss(3, 10, f); h = [(0, b), (w * .93, b), (w, b + .9), (w * .97, b + (t - b) * .36), (w * (.84 + .06 * tp), b + (t - b) * .70), (w * (.46 + .12 * tp), b + (t - b) * .95), (0, t)]
    R.append([(x, f, z) for x, z in h] + [(-x, f, z) for x, z in h[-2::-1]])
R = A(R, float); e0 = R[0].copy(); e0[:, 0] = 0; e0[:, 2] = 4; e1 = R[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 1.6; FOOT = np.concatenate([e0[None], R, e1[None]])
def paint_foot(sg):
    def fn(d):
        L = d['grid'].dense(RES, P=FOOT)[1]; x, f, z = L['x'], L['f'], L['z']; k = RES / 1024; sh = x.shape; py = PY(z)
        b = tab(f, [(a, c) for a, _, c, _ in FT]); cx = np.interp(py, [1770, 1800, 1846], [405, 400, 398]); cx = cx if sg < 0 else 1081 - cx
        hwp = np.interp(py, [1770, 1800, 1830, 1846], [37, 43, 47, 40]); lx = np.clip(x * sg / PX, -hwp * .9, hwp * .9)
        c = sample(BOOT, cx + lx, np.clip(py, 1778, 1840)) + (noise(sh, 3 * k, 2 * k, 3) + noise(sh, 9 * k, 9 * k, 4) + 5 + 13 * G(z, 5.5, 1.6) * ss(9, 2, f) + 12 * G(f, 7, 1.2) * G(z, 4.5, 1.8))[..., None] * A([1.04, 1, .96])
        heel = (f < -2.95) & (z < 3.0); c = np.where(heel[..., None], A([20, 19, 18.]) + noise(sh, 6 * k, 1 * k, 2)[..., None], c); c = c * (1 - .35 * G(z, 3.1, .14) * (f < -2.7))[..., None]
        sole = (z < b + .7) & (f > -2.7); c = np.where(sole[..., None], A([17, 16, 16.]), c); return c + (34 * G(z, b + .9, .14) * (f > -2.7) + 14 * heel * G(z, 2.9, .14))[..., None]
    return fn
for i, sg in enumerate((-1, 1)):
    a = np.radians(4 * sg); x, f = FOOT[..., 0] * sg, FOOT[..., 1]
    add('Boots', np.stack([x * np.cos(a) + f * np.sin(a) + sg * 12.9, -x * np.sin(a) + f * np.cos(a) - .8, FOOT[..., 2]], -1), (224 * i, 848, 224 + 224 * i, 1024), paint_foot(sg), group=4 + i, uw=A([.3] + [1] * 10 + [.3]))

# ------------------------------------------------------------------ bake
atlas = np.zeros((RES, RES, 4), np.float32); atlas[..., :3] = skin_c; atlas[..., 3] = 255; done = set()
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
for name in ['Head', 'Hair', 'Torso', 'Jacket', 'Hands', 'Jeans', 'Belt', 'Boots']:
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
    meshes.append(dict(name='Brittany_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Brittany_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Brittany_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_brittany'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Brittany_Body'), mt('Brittany_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
