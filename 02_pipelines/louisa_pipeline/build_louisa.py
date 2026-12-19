"""Louisa V1: black off-shoulder long-sleeve top (winged-skull print, bell sleeves with gold floral print), beige cami strap, cross necklace,
checkered studded belt worn slanted, washed black denim short shorts with a hanging chain, bare legs, knee-high black buckle boots (4 straps), long black hair
(one lock in front of her right shoulder) with a red hibiscus over her left ear.
Built on the Tifa grid pipeline. prep_louisa.py: Louisa_fb.png (body frame) + Louisa_fb_face.png (same frame with the 19 deg head roll taken out, eye midpoint on x 572.5):
head, face and the upper hair are measured and painted on the de-rolled image, everything else on the body frame.
usage: build_louisa.py Louisa_fb.png mask.png out.glb [atlas_res]
Work space: x = image right, f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, os, json, struct
import numpy as np, cv2
REF, MASK, OUT = sys.argv[1:4]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
BOT, CHIN = 1868, 263
PX = 169.85 / (BOT - 44); CX = 572.5   # same height as the rest of the cast
Z = lambda py: (BOT - np.asarray(py, float)) * PX
PY = lambda z: BOT - np.asarray(z, float) / PX
A = np.array
rng = np.random.default_rng(8)
img = cv2.cvtColor(cv2.imread(REF), cv2.COLOR_BGR2RGB).astype(np.float32)
mask = cv2.imread(MASK, 0) > 0
H, W = mask.shape
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
lum = img.mean(2); R_, G_, B_ = img[..., 0], img[..., 1], img[..., 2]
ENV = lambda k, d: float(os.environ.get(k, d))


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
        u = x0 + pad + s.U * (x1 - x0 - 2 * pad); v = y0 + pad + getattr(s, 'Vuv', s.V) * (y1 - y0 - 2 * pad)       # Vuv: tiled along long thin parts (fur)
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
class CU:                                                                        # a layer in the frame of the face close-up (registered: 0.61 x, eye centre 308,237 -> 572,173)
    def __init__(s, L): s.L = L
CU_S, CU_O, CU_T = .61, (308.0, 237.0), (572.0, 173.0)
def sample(L, px, py):
    if isinstance(L, CU): px, py, L = (np.asarray(px, np.float32) - CU_T[0]) / CU_S + CU_O[0], (np.asarray(py, np.float32) - CU_T[1]) / CU_S + CU_O[1], L.L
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
# ================================================================== LOUISA: regions measured on the body frame (img) and the de-rolled head frame (cu)
HCP = 572.5
cu = cv2.cvtColor(cv2.imread(REF.replace('.png', '_face.png')), cv2.COLOR_BGR2RGB).astype(np.float32)
cR, cB = cu[..., 0], cu[..., 2]; cl = cu.mean(2); cskin = (cR - cB > 16) & (cl > 70); cwhite = cu.min(2) > 235
FACEP = [(572, 97), (550, 102), (533, 112), (524, 130), (520, 150), (519, 175), (520, 200), (523, 222), (530, 240), (540, 252), (553, 260), (567, 264),
         (584, 260), (600, 252), (615, 240), (626, 222), (633, 200), (636, 175), (633, 150), (625, 130), (612, 112), (595, 102)]
def fill_on(src, valid, soft=1.5):
    _, lab = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.nonzero(valid); lut = np.zeros((lab.max() + 1, 3), np.float32); lut[lab[yy, xx]] = src[yy, xx]
    return np.where(valid[..., None], src, cv2.GaussianBlur(lut[lab], (0, 0), soft * 3)).astype(np.float32)
feat = poly([(522, 132), (630, 132), (630, 245), (522, 245)])                     # brows, eyes, nose, mouth: keep every pixel
FACE = fill_on(cu, poly(FACEP, -2) & (cskin | feat))
skinlike = (lum > 70) & (R_ - B_ > 18)
SKIN = ENV('SKIN', 1.0)
skin_c = np.median(cu[(ys > 195) & (ys < 215) & (((xs > 530) & (xs < 545)) | ((xs > 605) & (xs < 620))) & cskin], 0) * SKIN
hand_c = np.median(img[me & (ys > 935) & (ys < 1000) & ((xs < 320) | (xs > 790)) & skinlike], 0) * SKIN
leg_c = np.median(img[me & skinlike & (ys > 1000) & (ys < 1250)], 0) * SKIN
# hair: upper part on the de-rolled head, lower part (below the chin) on the body frame
hairc = ~cwhite & (cl < 80) & (ys < 262) & ~poly(FACEP, 2) & ~((cR > 120) & (cR - cu[..., 1] > 50))
hairb = me & (lum < 70) & (ys > 240) & (ys < 480) & ~poly([(528, 318), (540, 314), (578, 362), (632, 306), (646, 312), (596, 370), (596, 404), (562, 404), (562, 372)], 3) \
        & ((xs < 530) | (xs > 650) | (ys < 300)) & ~((ys > 398) & (np.abs(xs - HCP) < 100))
HAIR = np.where((ys < 255)[..., None], fill_on(cu, hairc, 1.0), fill_on(img, hairb, 1.0))
prof = A([np.median(cu[y, hairc[y]], 0) if hairc[y].sum() > 8 else [0, 0, 0] for y in range(44, 262)] + [np.median(img[y, hairb[y]], 0) if hairb[y].sum() > 8 else [0, 0, 0] for y in range(262, 480)], np.float32)
prof = np.maximum(cv2.blur(prof.reshape(-1, 1, 3), (1, 25)).reshape(-1, 3), A([20, 18, 18]))
hair_at = lambda py: np.stack([np.interp(py, np.arange(44, 480), prof[:, j]) for j in range(3)], -1)
print('colours skin', skin_c, 'hand', hand_c, 'leg', leg_c, 'hair', prof[10], prof[-1])

# ================================================================== HEAD: the generic head bent onto her face (landmarks on the de-rolled frame)
LM = A([(-1.6, 9.9, 556, 166), (1.6, 9.9, 588, 165), (-3.05, 10.15, 543, 165), (3.05, 10.15, 604, 163), (-4.5, 10.3, 528, 167), (4.5, 10.3, 621, 161),
        (0, 6.4, 568, 197), (-1.55, 6.0, 556, 203), (1.55, 6.0, 581, 203), (0, 5.35, 568, 208), (-1.4, 11.5, 557, 150), (1.4, 11.5, 588, 143),
        (-3.9, 12.1, 535, 151), (3.9, 12.1, 612, 140), (-2.5, 4.0, 548, 227), (2.5, 4.0, 598, 222), (0, 3.95, 572, 227), (0, 2.9, 572, 238), (0, 4.6, 571, 220),
        (0, .1, 566, 263), (-1.9, .6, 551, 259), (2.0, .6, 584, 259), (-4.2, 2.1, 533, 250), (4.4, 2.1, 607, 250), (-6.1, 5.6, 522, 222), (6.1, 5.4, 629, 226),
        (-6.6, 8.6, 519, 190), (6.6, 8.6, 636, 190), (0, 9.2, 571, 174), (0, 14, 572, 120), (0, 17.4, 572, 97), (-4.3, 14.6, 532, 115), (4.6, 14.6, 614, 112)], float)
HCX = 0.0; FS = .96; XS = ENV('XS', .92)
ZT = [(-12, -11.6), (0, 0), (10, 9.2), (17.4, 15.9), (22.2, 19.3)]
zt = lambda z: tab(z, ZT); izt = lambda z: tab(z, [(b, a) for a, b in ZT])
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - HCP) * PX + (1 - w) * (x * XS)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, s_ in ((-5, .86), (-4, .85), (-3, .86), (-2, .90), (-1, .97)): full[i, :, 0] = x[i] * s_      # slim neck
full[..., 1] = f * FS; full = full + A([0, HF, HZ])
NECKP = [(528, 318), (540, 314), (578, 362), (632, 306), (646, 312), (596, 370), (596, 404), (562, 404), (562, 372)]     # necklace chain + cross (body frame)
CHEST = fill(me & (((lum > 95) & (ys > 268) & (ys < 410) & ~hairb) | (poly(NECKP, 3) & ~hairb)))
def paint_head(d):
    x, z, f, g, py = d['x'], d['z'] - HZ, d['f'] - HF, d['grid'], d['py']
    c = sample(FACE, HCP + x / PX, np.maximum(py, 99))
    side = ss(3.4, .4, f)[..., None]; c = c * (1 - side) + (skin_c * .80 + noise(x.shape, 3, 3, 2)[..., None]) * side
    nk = sample(CHEST, HCP + x / PX * .9, np.clip(py, 290, 340)) * (1 - .45 * ss(0, -4.5, f))[..., None]
    nk = nk * (1 - ss(1, -1.5, f))[..., None] + skin_c * .8 * ss(1, -1.5, f)[..., None]
    k = ss(g.V[-6] + .002, g.V[-5], d['v'])[..., None]; c = c * (1 - k) + nk * k
    scalp = np.clip(ss(15.6, 16.4, z) + ss(-1.8, -3.4, f) * ss(1.0, 4.0, z), 0, 1)[..., None]
    return c * (1 - scalp) + hair_at(np.clip(py, 44, 260)) * .8 * scalp
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)
METAL = (384, 736, 416, 768)
def paint_metal(d):
    u, v = d['u'], d['v']; return A([214, 212, 206.]) * (.70 + .30 * np.cos(u * 4 * np.pi))[..., None] + (noise(u.shape, 2, 2, 8) + 22 * np.sin(v * 40))[..., None]
def paint_ear(d):
    u, v = d['u'], d['v']; a = u * 2 * np.pi; c = skin_c * .66 + noise(u.shape, 2, 2, 2)[..., None]
    s = 1 + .06 * G(v, .08, .1) - .16 * G(v, .34, .08) * ss(-.5, .3, np.cos(a) + .5 * np.sin(a)) - .38 * ss(.62, .9, v) * ss(.9, -.4, np.sin(a))
    return c * s[..., None]
a = np.linspace(0, 2 * np.pi, 11)
for i, sg in enumerate((-1, 1)):
    dv, nr = unit(A([sg * .56, -.83, 0])), unit(A([sg * .83, .56, 0])); o = A([sg * 6.75 * XS, HF - .15, HZ + (CHIN - 192) * PX]); R = []
    for rd, h in ((1, 0), (.98, .22), (.74, .12), (.4, -.1), (0, -.15)):
        lobe = 1 - .38 * ss(.1, -1, np.sin(a)); R.append(o + (np.cos(a) * 1.25 * rd * lobe)[:, None] * dv + (np.sin(a) * 1.7 * rd)[:, None] * A([0, -.12, 1]) + nr * h)
    add('Head', A(R), (384, 768, 448, 816), paint_ear, group=3 + i)

# ================================================================== TRUNK SHAPE (bare shoulders, fitted top, hips under the belt)
CT = [(335, 6.4, 3.4, -7.6), (350, 10.0, 3.8, -8.0), (365, 12.2, 4.6, -8.4), (385, 13.0, 5.8, -8.8), (405, 12.6, 7.0, -9.0), (430, 12.0, 8.2, -9.0), (470, 11.2, 8.9, -8.6),
      (510, 10.8, 8.4, -8.0), (550, 10.2, 7.2, -7.2), (580, 9.6, 6.6, -6.8), (610, 9.2, 6.3, -6.6), (640, 9.1, 6.3, -6.7), (665, 9.5, 6.6, -7.0), (690, 10.6, 7.0, -7.7),
      (720, 12.0, 7.3, -8.3), (750, 12.8, 7.6, -8.8), (775, 13.2, 7.8, -9.3)]
S_HW, S_FF, S_FB = [(r[0], r[1]) for r in CT], [(r[0], r[2]) for r in CT], [(r[0], r[3]) for r in CT]
bust = lambda x, py: .9 * (G(np.abs(x), 5.0, 2.6) - .5 * G(x, 0, 2.0)) * G(py, 470, 38)
def push_out(P, margin, p=2.4):
    """move points that are inside the trunk (plus margin) out to it, radially from its centre line"""
    P = P.copy(); py = PY(P[..., 2]); hw, ff, fb = tab(py, S_HW) + margin, tab(py, S_FF) + margin + bust(P[..., 0], py), tab(py, S_FB) - margin
    fm, hd = (ff + fb) / 2, (ff - fb) / 2; r = (np.abs(P[..., 0]) / hw) ** p + (np.abs(P[..., 1] - fm) / hd) ** p; r = r ** (1 / p)
    k = np.where((r < 1) & (py > 300) & (py < 760), 1 / np.maximum(r, .3), 1.0)
    P[..., 0] *= k; P[..., 1] = fm + (P[..., 1] - fm) * k; return P

# ================================================================== HAIR: long, straight, black; centre part; one lock in front of her right shoulder (image left)
def hair_rows(T):
    out = []
    for py, lo_, le, re_, ro, fb, fs, fe in T:
        z = (CHIN - py) * PX; sides = []
        for outer, edge, sg, j in ((ro, re_, 1, 1), (lo_, le, -1, 0)):
            wh, xo_ = (outer - HCP) * sg * PX, (edge - HCP) * sg * PX
            fq = fe[j] if isinstance(fe, tuple) else fe
            fe_ = fq if fq is not None else max(float(face_f(A(xo_ / XS), A(izt(z)))) * FS + .7, 4.2)
            fsq = fs[j] if isinstance(fs, tuple) else fs
            q = np.radians([0, 28, 58, 90]); q2 = np.radians([22, 45, 67, 90])
            x = np.r_[xo_ + (wh - xo_) * np.sin(q), wh * np.cos(q2) ** .88]
            f = np.r_[fsq + (fe_ - fsq) * np.maximum(np.cos(q), 0) ** .85, fsq + (fb - fsq) * np.sin(q2) ** .92]; x[-1] = 0
            body = np.stack([x * sg, f, np.full(8, z)], -1)
            lip = body[:1] if py < 100 else body[:1] + A([[.35 * sg, -.9, 0]])
            sides.append(np.concatenate([lip, body]))
        out.append(np.concatenate([sides[0], sides[1][-2::-1]]))
    return A(out)
N_ = None
HROWS = [(52, 545, 572, 572, 600, -4.0, -.6, 2.4), (64, 527, 572, 572, 618, -6.6, -.6, 4.9), (76, 516, 572, 572, 630, -8.4, -.6, 7.0), (88, 506, 566, 578, 640, -9.4, -.6, 8.4),
         (100, 499, 552, 594, 648, -9.9, -.6, N_), (115, 493, 536, 609, 654, -10.3, -.6, N_), (135, 487, 526, 621, 662, -10.6, -.7, N_), (160, 476, 520, 630, 670, -10.7, -1.0, N_),
         (185, 466, 518, 634, 676, -10.7, -1.4, N_), (210, 461, 519, 633, 678, -10.6, -1.8, N_), (235, 459, 525, 628, 680, -10.4, -2.2, N_), (258, 459, 535, 614, 682, -10.2, -2.6, N_),
         (280, 452, 540, 606, 684, -10.0, -3.0, (1.4, 1.0)), (304, 442, 532, 614, 688, -10.4, (-3.4, -3.6), (2.2, .2)), (330, 434, 522, 624, 692, -11.0, (-3.6, -4.4), (3.6, -1.4)),
         (362, 431, 507, 640, 694, -11.4, (-3.8, -5.2), (5.2, -2.4)), (396, 433, 492, 648, 694, -11.6, (-4.0, -5.6), (6.6, -3.0)), (432, 438, 484, 652, 690, -11.4, (-4.4, -5.6), (7.4, -3.2)),
         (470, 446, 482, 650, 684, -10.8, (-4.6, -5.4), (7.8, -3.2))]
up = hair_rows(HROWS)
top = up[0].copy(); top[:, 0] = 0; top[:, 1] = -.8; top[:, 2] = (CHIN - 44) * PX; up = np.concatenate([top[None], up])
off = A([0, HF, HZ]); HAIRP = up + off
HAIRP = np.where((PY(HAIRP[..., 2]) > 290)[..., None], push_out(HAIRP, 1.3), HAIRP)       # the long ends lie on the shoulders, the back and (one lock) the chest
def paint_hair(tipamp, shade):
    def fn(d):
        sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.2, .11) + one(4, .12) + one(12, .10) + noise(sh, max(1.2 * k, .4), 40 * k, .10) + noise(sh, 5 * k, 26 * k, .07)
        px, py = HCP + d['x'] / PX, d['py']; base = hair_at(np.clip(py, 44, 478))
        base = base + (14 * G(py, 82, 22) + 8 * G(py, 150, 22))[..., None] * A([1, 1, 1.05])                         # glossy band on the crown
        c = base * np.clip(1 + .55 * st, .65, 1.35)[..., None] + st[..., None] * 2
        wf = ss(.8, 3.8, d['f'] - HF)[..., None]; c = c * (1 - shade * ss(.6, 1, v))[..., None]
        c = c * (1 - wf) + sample(HAIR, px, np.clip(py, 44, 470)) * wf; c = c * (1 - .25 * ss(-3, -8, d['f'] - HF))[..., None]
        e = np.cumsum(rng.uniform(.6, 1.5, 40)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, 39)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = rng.uniform(.0, .5, 40)[i]
        al = np.where(v <= (1 - tipamp * (ln + (1 - ln) * t ** 1.3))[None], 255, 0).astype(np.float32)
        return np.concatenate([np.clip(c, 4, 255), np.broadcast_to(al, sh)[..., None]], -1)
    return fn
add('Hair', HAIRP, (384, 0, 768, 352), paint_hair(.06, .08), mat=1, group=1)
# ---- red hibiscus above her left ear (de-rolled photo: centre 682,129; body photo: centre 630,95, radius ~40 px)
FLC, FLR = A([630., 95.]), 33.0
flo = (R_ > 120) & (R_ - G_ > 55) & (ys < 160) & (xs > 585)
FLOWER = fill(erode(flo, 3), 1.0)
fn_ = unit(A([.88, .40, .25])); fa = unit(np.cross(fn_, A([0, 0, 1.]))); fb2 = np.cross(fn_, fa)
fo = A([9.7, HF + .3, HZ + (CHIN - 129) * PX])
FT_ = A([0, .12, .3, .5, .7, .86, 1.0]); FA_ = np.linspace(0, 2 * np.pi, 41)
fl = []
for t in FT_:
    r = 3.5 * t * (1 + .18 * np.cos(5 * FA_ + .4)) ; h = .9 * t ** 2 - .25 * t + .25 * t * np.cos(10 * FA_) * (t > .5)
    fl.append(fo + (r * np.cos(FA_))[:, None] * fa + (r * np.sin(FA_))[:, None] * fb2 + h[:, None] * fn_)
def paint_flower(d):
    u, v = d['u'], d['v']; t = np.interp(v, np.linspace(0, 1, len(FT_)), FT_); a = u * 2 * np.pi
    c = sample(FLOWER, FLC[0] + np.cos(a) * t * FLR, FLC[1] - np.sin(a) * t * FLR); c = c * A([1.05, .8, .85])
    c = c * (1 - .35 * ss(.25, 0, t))[..., None] + (A([200, 150, 40.]) * ss(.12, 0, t)[..., None])
    vein = G(np.mod(u * 5 + .06, 1), .5, .04) * ss(.2, .6, t); return c * (1 - .25 * vein)[..., None]
add('Hair', A(fl), (768, 200, 832, 264), paint_flower, mat=1, group=7)

# ================================================================== TORSO (skin): neck, bare shoulders, cross necklace, cami straps; goes under the top's edge
NECKLINE = 400
nl = full[-1]; CTS = [(float(PY(nl[0, 2])), float(nl[:, 0].max()), float(nl[:, 1].max()), float(nl[:, 1].min()))] + [r for r in CT if r[0] <= 405] + [(418, 11.6, 7.2, -8.6)]
chest = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 21), 2.1 if py < 372 else 2.3, 0, Z(py)) for py, hw, ff, fb in CTS])
strap_c = np.median(img[(ys > 340) & (ys < 390) & (xs > 673) & (xs < 681)], 0); print('strap', strap_c)
def paint_chest(d):
    x, py, f = d['x'], d['py'], d['f']; fr = sample(CHEST, HCP + x / PX, np.clip(py, 285, 405))
    bk = skin_c * (.86 - .05 * ss(-2, -8, f))[..., None] + noise(x.shape, 3, 3, 2)[..., None]
    st = G(np.abs(x), 9.9, .45) * ss(-1, -4, f) + G(np.abs(x), 9.9 - .02 * (py - 340), .45) * (np.abs(x) < 9.6 + 2) * 0      # cami strap over the back of the shoulder
    k = (ss(10.5, 12.5, np.abs(x)) + ss(1.5, -2.0, f)).clip(0, 1)[..., None]; c = fr * (1 - k) + bk * k
    return c * (1 - st[..., None]) + strap_c * st[..., None]
add('Torso', chest, (768, 0, 1024, 200), paint_chest)

# ================================================================== TOP: fitted black off-shoulder top, straight edge across the chest and round the arms, tucked under the belt
TOPL = fill(me & (ys > 409) & (ys < 772) & (np.abs(xs - HCP) < tab(ys, [(r[0], r[1] / PX - 5) for r in CT])) & ~(hairb & (ys < 480) & (xs < 540)) & ~(skinlike & (lum > 120) & (ys < 418)))
FABRIC = splat([(520, 620, 620, 740), (480, 630, 530, 700), (610, 630, 660, 700)], 36, 3, src=TOPL)
TA = np.linspace(-np.pi, np.pi, 33)
TROWS = [NECKLINE - 1, 410, 430, 455, 480, 510, 550, 590, 630, 665, 700, 735, 768, 778]
def trow(py, grow):
    r = ring(tab(py, S_HW) + grow, tab(py, S_FF) + grow, tab(py, S_FB) - grow, TA, 2.4, 0, Z(py)); r[:, 1] += (r[:, 1] > 0) * bust(r[:, 0], py); return r
topm = A([trow(NECKLINE - 1, .05)] + [trow(py, .35) for py in TROWS])
def paint_top(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, S_HW); uq, q = wrapq(x, f, hw, tab(py, S_FF), tab(py, S_FB)); s = uq * hw
    fr = sample(TOPL, HCP + x / PX * .985, np.clip(py, 408, 770))
    bk = sample(FABRIC, CX + s / PX, np.clip(py, 330, 990)) * (.92 - .10 * ss(.75, 1, np.abs(uq)))[..., None]
    k = ((1 - ss(.82, .98, np.abs(uq))) * (q < 0))[..., None]; c = fr * (1 - k) + bk * k
    return c * (1 - .45 * ss(NECKLINE + 5, NECKLINE, py))[..., None]                                  # the edge folds over, a little darker
add('Jacket', topm, (0, 352, 640, 672), paint_top, group=1)
DARK, DK2 = (960, 280, 1024, 316), (960, 316, 1024, 352)
def paint_lining(d): return A([20, 19, 21.]) + noise(d['x'].shape, 2, 2, 1.5)[..., None]

# ================================================================== SLEEVES: bare shoulder cap, then long black sleeves flaring into bells, gold floral print; hands
SLY = [370, 384, 404, 430, 465, 510, 560, 610, 660, 720, 780, 840, 876, 900, 908]
SLX = [120, 136, 146, 151, 155, 160, 168, 180, 192, 208, 223, 238, 245, 248, 249]
SLR = [27, 36, 40, 41, 40, 39.5, 38.5, 37.5, 38.5, 40, 41, 43, 46, 49, 50]
SLF = [-1.3, -1.4, -1.5, -1.6, -1.7, -1.8, -1.8, -1.6, -1.3, -1.0, -.6, -.2, .1, .3, .3]
SL = list(zip(SLX, SLY, SLR, SLF))
CPL = A([[np.interp(y, [368, 392, 420, 450, 510, 540, 570, 600, 660, 720, 780, 840, 870, 900, 908], [436, 428, 422, 416, 405, 401, 391.5, 382.5, 367.5, 351, 335, 320, 313, 317, 316]), y] for y in SLY])
CPR = A([[np.interp(y, [368, 392, 420, 450, 510, 540, 600, 660, 720, 780, 840, 870, 900, 908], [706, 712, 715, 717, 722, 726, 737, 751.5, 767.5, 781.5, 795.5, 802, 796, 796]), y] for y in SLY])
SLV = fill(me & (ys > 340) & (ys < 912) & ~((ys > 520) & (np.abs(xs - HCP) < tab(ys, [(r[0], r[1] / PX - 4) for r in CT]))) & ~((ys > 900) & skinlike))
def sleeve(sg):
    C = A([[sg * xo * PX, f, float(Z(y))] for xo, y, r, f in SL]); n = len(C); rows, frames = [], []
    a = np.linspace(0, 2 * np.pi, 13) + np.pi
    for i in range(n):
        T = unit(A([sg * .8, 0, -1.])) if i == 0 else unit(C[min(i + 1, n - 1)] - C[i - 1])
        e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2)
        if e1[0] * sg < 0: e1 = -e1
        r = SL[i][2] * PX; w = 1 + (.04 if i >= 11 else 0) * np.sin(a * 4 + i * 2); w[-1] = w[0]
        rows.append(C[i] + (np.cos(a) * r * w)[:, None] * e1 + (np.sin(a) * r * 1.06 * w)[:, None] * e2); frames.append((C[i], T, e1, e2))
    return A(rows), frames
SLT = 392                                                                                 # top edge of the sleeve on the arm (photo: black from ~385 outside to ~400 inside)
def paint_sleeve(sg):
    Cp = (CPR if sg > 0 else CPL).astype(float); rp = A(SLR, float)
    def fn(d):
        g, v, u = d['grid'], d['v'], d['u']; I = lambda q: np.interp(v, g.V, q)
        cx, cy, r, tx, ty = I(Cp[:, 0]), I(Cp[:, 1]), I(rp), I(np.gradient(Cp[:, 0])), I(np.gradient(Cp[:, 1]))
        l = np.hypot(tx, ty); s = np.where(ty * (sg if sg > 0 else -1) < 0, -1, 1); ox, oy = ty / l * s, -tx / l * s
        a = u * 2 * np.pi + np.pi; t = np.cos(a); uq = .62 * t + .38 * np.arcsin(np.clip(t, -1, 1)) / (np.pi / 2); back = np.sin(a) < 0
        c = sample(SLV, cx + ox * uq * r * .85, np.clip(cy + oy * uq * r * .85, 360, 896))
        ed = SLT + 10 * t * sg                                                             # the edge is a little lower on the inner side
        skin = ss(ed + 3, ed - 3, d['py'])[..., None]
        c = c * (1 - skin) + (skin_c * .9 + noise(u.shape, 3, 3, 2)[..., None]) * skin * np.where(back, 1, 0)[..., None] + c * skin * np.where(back, 0, 1)[..., None]
        return c * (np.where(back, .92, 1))[..., None]
    return fn
HS = 1.0
def paint_skin(kind):
    def fn(d):
        u, v = d['u'], d['v']; k = RES / 1024; c = hand_c + noise(u.shape, 4 * k, 4 * k, 2.5)[..., None]; warm = A([.8, 1, 1])
        if kind == 'finger':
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
    u = unit(A([sg * .30, .05, -.95])); w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n
    ph = lambda a, b, c: o + (u * a + w * b + n * c) * HS
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a, hw, th, cn in [(-5, 2.25, 2.0, 0), (.3, 2.25, 1.7, 0), (2.6, 2.8, 1.55, .1), (5.2, 3.35, 1.4, .12), (7.6, 3.5, 1.1, .05), (8.5, 3.15, .72, 0)]:
        P.append([ph(a - .7 * (a > 7) * max(0, -np.sin(q)), hw * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, cn + th * np.cos(q)) for q in t])
    P.append([ph(8.6, 0, 0)] * 9)
    PR, FR = (768, 280, 864, 352), (864, 280, 960, 352)
    add('Hands', P, PR, paint_skin('palm'), group=idx)
    for j, (b, a0, L, r, curl, spr) in enumerate([(2.55, 7.7, 6.4, .76, (12, 18, 14), 5), (.85, 8.0, 7.1, .79, (16, 24, 16), 1),
                                                  (-.8, 7.8, 6.6, .75, (20, 28, 18), -3), (-2.35, 7.0, 5.3, .66, (25, 32, 20), -8)]):
        p = ph(a0 - .6, b, .05); pts = [p]; th = 0; d0 = u * np.cos(np.radians(spr)) + w * np.sin(np.radians(spr))
        for seg, cu_ in zip((.46, .30, .24), curl):
            th += np.radians(cu_); p = p + (d0 * np.cos(th) + n * np.sin(th)) * L * HS * seg; pts.append(p)
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r * HS, 5, n), FR, paint_skin('finger'), group=idx + 1 + j)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.3 * HS; p2 = p1 + d2 * 2.5 * HS; p3 = p2 + d3 * 1.85 * HS
    add('Hands', tube([b0, p1, p2, p3], A([1.3, 1.0, .86, .64]) * HS, 5, unit(n - w * .35)), FR, paint_skin('finger'), group=idx + 6)
for i, sg in enumerate((-1, 1)):
    S, fr = sleeve(sg); x0 = 640 + 192 * i
    add('Jacket', S, (x0, 352, x0 + 192, 672), paint_sleeve(sg), group=10 + i)
    C, T, e1, e2 = fr[-1]
    e = S[-1]; m = e.mean(0)
    add('Jacket', A([e, m + (e - m) * .93 - T * .6, m + (e - m) * .6 - T * 2.5]), DARK, paint_lining, inward=True, group=12 + i)      # inside of the bell
    hand(sg, (C - T * 1.6, T), 20 + i * 10)
# pistil of the hibiscus
pist = A([fo + fn_ * s for s in (.2, 1.0, 1.9, 2.4)])
add('Hair', tube(pist, A([.20, .16, .14, .26]), 5, fa), (832, 200, 864, 232), lambda d: np.broadcast_to(A([226, 170, 60.]), d['P'].shape) + noise(d['x'].shape, 1, 1, 6)[..., None], mat=1, group=8)

# ================================================================== SHORTS: washed black denim, frayed hems; slanted checkered studded belt; hanging chain
def runs(y, lo=0, hi=None):
    hi = W if hi is None else hi; w_ = np.flatnonzero(mask[int(y), lo:hi]) + lo
    if not len(w_): return []
    b = np.flatnonzero(np.diff(w_) > 1); return list(zip(np.r_[w_[0], w_[b + 1]], np.r_[w_[b], w_[-1]]))
BSL = .115                                                                                 # belt slope (photo px per px): higher on image left
byc = lambda xpx: 770 + BSL * (xpx - HCP)                                                  # belt centre line on the photo
CHAINP = [(645, 775), (650, 820), (660, 870), (676, 915), (692, 955), (700, 978), (712, 940), (720, 890), (722, 840), (718, 800)]
chainm = np.zeros((H, W), bool)
cm_ = np.zeros((H, W), np.uint8)
for p, q2 in zip(CHAINP[:-1], CHAINP[1:]): cv2.line(cm_, p, q2, 1, 14)
chainm = cm_ > 0
SHO = inpaint(img, chainm & (lum > 95) & (ys < 935), 6)
SHORTS = fill(me & (ys > 772) & (ys < 932) & (np.abs(xs - HCP) < 170) & ~skinlike, 1.5, src=SHO)
SHB = splat([(450, 820, 540, 900), (600, 820, 650, 900), (470, 880, 690, 925)], 44, 5, src=SHORTS)
KT = [(762, 13.0, 7.6, -9.0), (790, 13.6, 7.9, -9.8), (820, 14.1, 8.2, -10.6), (850, 14.6, 8.4, -11.2), (880, 15.0, 8.3, -11.2), (905, 15.3, 8.0, -10.6)]
KT_ = lambda i: [(r[0], r[i]) for r in KT]
PSIJ = np.linspace(-np.pi, np.pi, 33)
def krow(py, grow=0.): return ring(tab(py, KT_(1)) + grow, tab(py, KT_(2)) + grow, tab(py, KT_(3)) - grow, PSIJ, 2.3, 0, Z(py))
pel = A([krow(768, -.1), krow(780), krow(800), krow(830), krow(860), krow(890), krow(910)])
def paint_shorts_hip(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, KT_(1)); uq, q = wrapq(x, f, hw, tab(py, KT_(2)), tab(py, KT_(3))); s = uq * hw
    fr = sample(SHORTS, HCP + x / PX * .98, np.clip(py, 775, 928)); bk = sample(SHB, CX + s / PX, np.clip(py, 775, 928))
    pocket = (np.abs(np.abs(s) - 6) < 3.4) & (py > 805) & (py < 870) & (q < 0)
    bk = bk * (1 - .35 * pocket * (G(np.abs(np.abs(s) - 6), 3.3, .3) + G(py, 806, 2) + G(py, 869, 2)).clip(0, 1))[..., None]
    k = ((1 - ss(.80, .98, np.abs(uq))) * (q < 0))[..., None]; return fr * (1 - k) + bk * k
add('Shorts', pel, (0, 672, 384, 800), paint_shorts_hip, group=1, uw=np.ones(len(PSIJ) - 1))
e = pel[-1]; m = e.mean(0); add('Shorts', A([e, m + (e - m) * .7 + A([0, 0, 2.0]), np.tile(m + A([0, 0, 4.0]), (len(e), 1))]), DK2,
                                lambda d: np.broadcast_to(A([30, 30, 32.]), d['P'].shape), inward=True, group=2)
LEGC = {-1: 487.0, 1: 659.0}
LA = np.radians(np.r_[np.linspace(-180, 180, 17)])
for i, sg in enumerate((-1, 1)):
    cx = (LEGC[sg] - HCP) * PX; R = []
    for py, hw, ff, fb in ((895, 7.5, 8.0, -9.2), (910, 7.7, 8.1, -9.3), (922, 7.8, 8.0, -9.2), (932, 7.7, 7.8, -8.9), (934, 7.1, 7.2, -8.3)):
        R.append(ring(hw, ff, fb, LA, 2.2, cx, Z(py)))
    R = A(R); R[:, -1] = R[:, 0]
    def paint_cuff(d, sg=sg, cx=cx):
        x, py, f = d['x'], d['py'], d['f']; uq, q = wrapq(x - cx, f, 7.7, 8, -9.2, .4); px = LEGC[sg] + uq * 7.7 / PX * .95
        fr = sample(SHORTS, px, np.clip(py, 880, 930)); bk = sample(SHB, px, np.clip(py, 880, 930))
        k = ((1 - ss(.7, .95, np.abs(uq))) * (q < 0))[..., None]; c = fr * (1 - k) + bk * k
        fray = ss(924, 931, py) * (.5 + .5 * np.clip(noise(py.shape, .6, 3, 1), -1, 1))
        return c * (1 - fray[..., None]) + A([150, 146, 132.]) * fray[..., None]                     # frayed light hem
    add('Shorts', R, (0 + 192 * i, 800, 192 + 192 * i, 848), paint_cuff, group=3 + i)
    e = R[-1]; m = e.mean(0); add('Shorts', A([e, m + (e - m) * .9 + A([0, 0, 1.5])]), DK2, lambda d: np.broadcast_to(A([30, 30, 32.]), d['P'].shape), inward=True, group=5 + i)
# belt: a slanted band round the hips
def bring(dv, grow):
    r = ring(tab(775, KT_(1)) + grow, tab(775, KT_(2)) + grow, tab(775, KT_(3)) - grow, np.linspace(-np.pi, np.pi, 41), 2.3, 0, 0.)
    r[:, 2] = Z(byc(HCP + r[:, 0] / PX) + dv); return r
belt = A([bring(-21, .25), bring(-19, .55), bring(0, .6), bring(19, .55), bring(21, .25)])
def paint_belt(d):
    x, f, u = d['x'], d['f'], d['u']; dv = d['py'] - byc(HCP + x / PX)
    fr = sample(img, HCP + x / PX * .97, byc(HCP + x / PX * .97) + np.clip(dv, -19, 19))
    s = np.mod(u * 40 * 4, 1); row = np.round((dv + 13) / 13); stud = (np.abs(s - .5) < .28) & (np.abs(dv - (row * 13 - 13)) < 4.5) & (np.abs(dv) < 18)
    chk = ((np.floor(u * 40 * 4) + row) % 2 == 0)
    bk = np.where((stud & chk)[..., None], A([196, 194, 186.]), A([28, 27, 28.])) + noise(u.shape, 1, 1, 6)[..., None]
    k = (ss(.55, .8, np.abs(x) / tab(775, KT_(1))) + ss(1, -2.5, f)).clip(0, 1)[..., None]; c = fr * (1 - k) + bk * k
    return c * (1 - .45 * (G(dv, -20, 1.5) + G(dv, 20, 1.5)))[..., None]
add('Belt', belt, (448, 672, 768, 720), paint_belt, group=1)
# chain: two strands from the belt on her left hip down over the thigh, a little cross at the bottom
def front_at(xc, py):
    if py < 920: r = krow(py, .25)
    else: o, n = avg_edges(py); hw = (o - n) / 2 * PX; cx_ = (o + n) / 2 * PX; r = ring(hw, 6.0, -6.0, np.linspace(-np.pi / 2, np.pi / 2, 61), 2.15, cx_, 0)
    r = r[r[:, 1] > 0]; return float(r[np.argmin(np.abs(r[:, 0] - xc)), 1])

# ================================================================== LEGS (bare) + KNEE BOOTS with four buckled straps
LE = np.zeros((2, H, 2))                                                      # each leg's (outer, inner) photo edges
for y in range(900, H):
    r = [q for q in runs(y) if q[1] - q[0] > 60 and abs((q[0] + q[1]) / 2 - CX) < 220]
    l_ = [q for q in r if (q[0] + q[1]) / 2 < CX]; r_ = [q for q in r if (q[0] + q[1]) / 2 > CX]
    if y > 945 and l_ and r_: LE[0, y] = (l_[0][0], min(l_[-1][1], CX - 4)); LE[1, y] = (r_[-1][1], max(r_[0][0], CX + 4))
    elif y > 945: LE[:, y] = LE[:, y - 1]
for y in range(945, 899, -1): LE[:, y] = LE[:, 946]
LE[:, 1795:] = LE[:, 1794:1795]
for j in range(2):
    for c_ in range(2): LE[j, :, c_] = cv2.blur(LE[j, :, c_].reshape(-1, 1), (1, 21)).ravel()
for j, sg in ((0, -1), (1, 1)):                                                # boot buckles stick out of the outline: take the shaft without them
    o = LE[j, 1395:1795, 0].copy(); sm = cv2.blur(o.reshape(-1, 1), (1, 81)).ravel()
    LE[j, 1395:1795, 0] = np.minimum(o, sm) if sg > 0 else np.maximum(o, sm)
def avg_edges(y):
    y = int(y); lo, li = LE[0, y]; ro, ri = LE[1, y]; return ((CX - lo) + (ro - CX)) / 2, ((CX - li) + (ri - CX)) / 2
LGD = [(915, 7.2, -7.4, -.4), (980, 6.6, -6.8, -.4), (1060, 6.0, -6.2, -.3), (1150, 5.2, -5.4, -.1), (1230, 4.6, -4.6, .2), (1275, 4.3, -4.3, .4), (1320, 4.0, -4.8, .3),
       (1370, 3.8, -5.6, .0), (1420, 3.6, -5.4, -.2), (1440, 3.5, -5.0, -.3)]
LY = [915, 950, 980, 1020, 1060, 1110, 1150, 1190, 1230, 1275, 1320, 1360, 1400, 1420]
def legrings(sg, rows, dep, ang, p=2.15, grow=0.0):
    R = []
    for y in rows:
        o, n = avg_edges(max(y, 946)); hw = (o - n) / 2 * PX + grow; cx = (o + n) / 2 * PX
        if y < 946: hw += (946 - y) * PX * .12
        ff, fb, fc = tab(y, [(r_[0], r_[1]) for r_ in dep]), tab(y, [(r_[0], r_[2]) for r_ in dep]), tab(y, [(r_[0], r_[3]) for r_ in dep])
        r = ring(hw, ff + fc + grow, fb + fc - grow, ang, p, cx, Z(y)); r[-1] = r[0]; R.append(r)
    return A(R) * A([sg, 1, 1])
LEGS = fill(me & skinlike & (ys > 940) & (ys < 1385) & ~chainm)
BOOT = fill(me & (ys > 1392) & (ys < 1866) & (lum < 120))
def paint_leg(sg):
    j = int(sg > 0); E = LE[j]
    def fn(d):
        x, f, py = d['x'] * sg, d['f'], np.clip(d['py'], 945, 1385); I = lambda c: np.interp(py, np.arange(H), E[:, c])
        o, n = np.abs(CX - I(0)) * PX, np.abs(CX - I(1)) * PX
        uq, q = wrapq(x - (o + n) / 2, f - .0, (o - n) / 2, 5, -5, .40)
        px = (I(0) + I(1)) / 2 + uq * (I(0) - I(1)) / 2 * .93
        c = sample(LEGS, px, py); bk = leg_c * (.93 + .015 * noise(py.shape, 8, 8, 1))[..., None]
        k = ((1 - ss(.70, .95, np.abs(uq))) * (q < 0))[..., None]; c = c * (1 - k) + bk * k
        return c * (1 - .18 * ss(.85, 1, np.abs(uq)) * (q < .3))[..., None]
    return fn
for i, sg in enumerate((-1, 1)):
    add('Legs', legrings(sg, LY, LGD, LA), (768 + 128 * i, 672, 896 + 128 * i, 1024), paint_leg(sg), group=i)
# chain (needs the leg outline): front surface + a little
cp = []
for px_, py_ in CHAINP: xc = (px_ - HCP) * PX; cp.append([xc, front_at(xc, py_) + .45, float(Z(py_))])
def resample(P, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, d[-1], max(int(d[-1] / step), 2) + 1)
    return np.stack([np.interp(t, d, P[:, j]) for j in range(3)], -1)
cp = A(cp); cp = np.stack([np.convolve(np.r_[cp[:1, j], cp[:1, j], cp[:, j], cp[-1:, j], cp[-1:, j]], np.ones(5) / 5, 'valid') for j in range(3)], -1); cp[0], cp[-1] = A(cp[0]), A(cp[-1])
cp = resample(cp, .45)
def paint_chain(d):
    u, v = d['u'], d['v']; lk = np.mod(v * 120, 1); c = A([176, 172, 164.]) * (.55 + .45 * np.cos(u * 2 * np.pi))[..., None]
    return c * (1 - .55 * G(lk, .5, .12))[..., None] + noise(u.shape, 1, 1, 8)[..., None]
add('Belt', tube(cp, np.full(len(cp), .2), 5, A([0, 1., 0])), (864, 200, 896, 232), paint_chain, group=3)
bot = cp[np.argmin(cp[:, 2])]
for k, (pa, pb) in enumerate(((A([0, 0, .3]), A([0, 0, -2.6])), (A([-.9, 0, -.8]), A([.9, 0, -.8])))):
    add('Belt', tube(A([bot + pa + A([0, .2, 0]), bot + (pa + pb) / 2 + A([0, .2, 0]), bot + pb + A([0, .2, 0])]), A([.3, .3, .3]), 4, A([0, 1., 0])), METAL, paint_metal, group=5 + k)
# boots: shaft from just under the knee, four buckled straps on the outer side, chunky platform sole
BTOP = 1389
BY = [BTOP, BTOP + 8, 1420, 1460, 1500, 1540, 1580, 1620, 1660, 1700, 1740, 1770, 1792]
BD = [(BTOP, 4.6, -6.0, -.2), (1480, 4.3, -5.6, -.3), (1580, 3.9, -4.8, -.5), (1680, 3.7, -4.4, -.7), (1792, 3.9, -4.6, -.8)]
BUCK = [1447, 1567, 1662, 1750]
def paint_shaft(sg):
    j = int(sg > 0); E = LE[j]
    def fn(d):
        x, f, py = d['x'] * sg, d['f'], np.clip(d['py'], 1396, 1795); I = lambda c: np.interp(py, np.arange(H), E[:, c])
        o, n = np.abs(CX - I(0)) * PX, np.abs(CX - I(1)) * PX
        uq, q = wrapq(x - (o + n) / 2, f, (o - n) / 2, 4, -5, .40)
        px = (I(0) + I(1)) / 2 + uq * (I(0) - I(1)) / 2 * .92
        c = np.minimum(sample(BOOT, px, py), 95); bk = sample(BOOT, (I(0) + I(1)) / 2 + uq * (I(0) - I(1)) / 2 * .6, py) * .9
        k = ((1 - ss(.75, .95, np.abs(uq))) * (q < 0))[..., None]; c = c * (1 - k) + np.minimum(bk, 80) * k
        st = sum(ss(b - 13, b - 10, d['py']) * ss(b + 13, b + 10, d['py']) for b in BUCK)               # straps: a raised band with stitched edges
        ed = sum(G(d['py'], b - 11, 1.5) + G(d['py'], b + 11, 1.5) for b in BUCK)
        top = ss(BTOP + 6, BTOP, d['py'])
        return c * (1 + .15 * st - .3 * top)[..., None] + (16 * ed)[..., None] + (8 * st)[..., None]
    return fn
for i, sg in enumerate((-1, 1)):
    B = legrings(sg, BY, BD, LA, 2.2, .5); add('Boots', B, (448 + 160 * i, 720, 608 + 160 * i, 1024), paint_shaft(sg), group=i)
    e = B[0]; m = e.mean(0); add('Boots', A([e, m + (e - m) * .9 - A([0, 0, .4]), m + (e - m) * .82 - A([0, 0, 2.5])]), DARK, paint_lining, inward=True, group=2 + i)
    for kb, yb in enumerate(BUCK):
        o, n = avg_edges(yb); xo = sg * (o * PX + .75); fz = float(Z(yb)); fc = -.4
        for k, (pa, pb) in enumerate((((-1, 1), (1, 1)), ((1, 1), (1, -1)), ((1, -1), (-1, -1)), ((-1, -1), (-1, 1)), ((0, 1), (0, -1)))):
            P0 = A([xo, fc + pa[0] * .85, fz + pa[1] * 1.15]); P1 = A([xo, fc + pb[0] * .85, fz + pb[1] * 1.15])
            add('Boots', tube(A([P0, (P0 + P1) / 2, P1]), A([.17, .17, .17]), 4, A([sg * 1., 0, 0])), METAL, paint_metal, group=10 + 20 * i + 5 * kb + k)
FT = [(-8.6, 3.4, .0, 10.0), (-8.2, 4.3, 0, 11.4), (-6, 4.9, 0, 12.0), (-3.5, 5.0, 0, 11.6), (0, 5.1, 0, 10.8), (3, 5.2, 0, 9.6), (6, 5.6, 0, 8.6), (9, 5.8, 0, 8.0), (12, 5.8, 0, 7.6),
      (14.5, 5.5, .1, 7.2), (16.3, 4.9, .3, 6.8), (17.6, 3.7, .7, 6.0), (18.4, 1.9, 1.2, 5.1)]
SOLE = 3.8
R = []
for f_, w_, b, t in FT:
    h = [(0, b), (w_ * .96, b), (w_ * 1.05, b + 1.3), (w_ * 1.03, b + SOLE), (w_ * .9, b + (t - b) * .66), (w_ * .55, b + (t - b) * .94), (0, t)]
    R.append([(x_, f_, z_) for x_, z_ in h] + [(-x_, f_, z_) for x_, z_ in h[-2::-1]])
R = A(R, float); e0 = R[0].copy(); e0[:, 0] = 0; e0[:, 2] = 5.0; e1 = R[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 2.6; FOOT = np.concatenate([e0[None], R, e1[None]])
def paint_foot(sg):
    def fn(d):
        L = d['grid'].dense(RES, P=FOOT)[1]; x, f, z = L['x'], L['f'], L['z']; k = RES / 1024; sh = x.shape
        c = np.minimum(sample(BOOT, CX + sg * 172 + x * sg / PX, np.clip(BOT - 8 - z / PX * 1.4, 1795, 1855)), 70) + (noise(sh, 3 * k, 2 * k, 3) + noise(sh, 9 * k, 9 * k, 3))[..., None]
        sole = z < SOLE; c = np.where(sole[..., None], A([20, 20, 21.]) + noise(sh, 6 * k, 1 * k, 2)[..., None], c)
        lug = sole & (z < 1.4) & (np.abs(np.mod(f, 2.2) - 1.1) < .45); c = np.where(lug[..., None], A([32, 32, 33.]), c)
        c = c * (1 - .45 * G(z, SOLE, .15) - .25 * G(z, 1.4, .1))[..., None]
        toe = G(f, 13, 3) * ss(4.5, 6.5, z); c = c + (18 * toe)[..., None]
        return c
    return fn
for i, sg in enumerate((-1, 1)):
    yb = 1795; o, n = avg_edges(yb); xc = (o + n) / 2 * PX; a = np.radians(7 * sg); x_, f_ = FOOT[..., 0] * sg, FOOT[..., 1]
    add('Boots', np.stack([x_ * np.cos(a) + f_ * np.sin(a) + sg * xc, -x_ * np.sin(a) + f_ * np.cos(a) - 1.4, FOOT[..., 2]], -1), (192 * i, 848, 192 + 192 * i, 1024), paint_foot(sg),
        group=4 + i, uw=A([.3] + [1] * 10 + [.3]))

# ------------------------------------------------------------------ bake
atlas = np.zeros((RES, RES, 4), np.float32); atlas[..., :3] = skin_c; atlas[..., 3] = 255; done = set()
for g in grids:
    if g.rect in done: continue
    done.add(g.rect); (x0, y0, x1, y1), d = g.dense(RES)
    c = np.asarray(g.paint(d), np.float32); atlas[y0:y1, x0:x1, :c.shape[-1]] = c
TAN = A([ENV('TANR', .84), ENV('TANG', .79), ENV('TANB', .74)])          # V1b: the user found the photo skin too light -> a light tan
for x0, y0, x1, y1 in [(0, 0, 384, 352), (768, 0, 1024, 200), (768, 280, 960, 352), (768, 672, 1024, 1024), (384, 768, 448, 816)] + [(640, 352, 1024, 672)]:
    x0, y0, x1, y1 = [int(round(q * RES / 1024)) for q in (x0, y0, x1, y1)]; t = atlas[y0:y1, x0:x1, :3]
    m = np.clip(((t[..., 0] - t[..., 2]) - 14) / 14, 0, 1) * np.clip((t.mean(-1) - 60) / 30, 0, 1)          # only skin-coloured texels (not hair, cloth, the gold print)
    if x0 >= 640 * RES / 1024 and y0 >= 352 * RES / 1024: m = m * ((t[..., 0] - t[..., 2]) > 40)              # sleeves: the bare shoulder caps only
    atlas[y0:y1, x0:x1, :3] = t * (1 - m[..., None]) + t * TAN * m[..., None]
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
for name in ['Head', 'Hair', 'Torso', 'Jacket', 'Hands', 'Shorts', 'Belt', 'Legs', 'Boots']:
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
    meshes.append(dict(name='Louisa_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Louisa_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Louisa_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_louisa'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Louisa_Body'), mt('Louisa_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
