"""Tifa V1: black fitted jacket with fur trim (collar, front edges, hem, flared cuffs), white top + cross necklace,
black leather pleated mini skirt with a buckled belt, bare legs, knee-high black leather boots with chunky soles.
Built on the Beatrix/Nina grid pipeline (generic head bent onto the photo face, every part a grid of rings painted from the photo),
but in Tifa's own proportions (prep_tifa.py only scales her into the 1080x1920 frame, no vertical remap).
usage: build_tifa.py Tifa_fb.png mask.png out.glb [atlas_res]   (Tifa_fb_face.png must be next to Tifa_fb.png)
Work space: x = image right, f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, os, json, struct
import numpy as np, cv2
REF, MASK, OUT = sys.argv[1:4]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
BOT, CHIN = 1868, 277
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
# ================================================================== TIFA: regions measured on the reference (1080 x 1920, white background)
HCP = 572.5
FACEP = [(573, 99), (556, 103), (540, 114), (530, 130), (523, 150), (518, 175), (515, 200), (519, 225), (524, 245), (532, 260), (545, 272), (560, 279), (574, 281),
         (588, 279), (602, 272), (614, 260), (622, 245), (627, 225), (631, 200), (628, 175), (622, 150), (614, 130), (603, 114), (589, 103)]
NECKP = [(540, 268), (606, 268), (610, 300), (617, 330), (624, 362), (521, 362), (528, 330), (535, 300)]
skinlike = (lum > 70) & (R_ - B_ > 18)
me = erode(mask, 5)
hairm = me & (ys < 362) & ~poly(FACEP, 2) & ~poly(NECKP, 3) & (lum < 95) & ((ys < 290) | (np.abs(xs - HCP) > 36))
light = me & (lum > 105) & (np.abs(xs - HCP) < 60) & (ys > 300) & (ys < 750)          # skin of the chest, necklace, white top in the jacket opening
CHEST = fill((light | (skinlike & poly(NECKP, -2))) & ~poly(FACEP, 0))
topc = np.median(img[light & (ys > 420) & (ys < 470) & (R_ - B_ < 18)], 0); print('white top', topc)
JACKET = fill(erode(mask, 7) & (ys > 296) & (ys < 748) & ~light & ~hairm & ~skinlike & ~poly(NECKP, 3) & ~((lum > 70) & (np.abs(xs - HCP) < 75)))
FABRIC = splat([(480, 520, 535, 640), (610, 520, 665, 640), (470, 655, 530, 700), (615, 655, 670, 700)], 40, 3, src=JACKET)
SKIRT = fill(me & (ys > 756) & (ys < 958) & (np.abs(xs - HCP) < 200) & ~skinlike)
SKB = splat([(450, 830, 560, 940), (585, 830, 700, 940), (470, 900, 680, 950)], 54, 4, src=SKIRT)
LEGS = fill(me & skinlike & (ys > 962) & (ys < 1408))
BOOT = fill(me & (ys > 1414) & (ys < 1866) & (lum < 110))
HAIR = fill(hairm, 1.0)
CU_S, CU_O, CU_T = .61, (308.0, 237.0), (572.0, 173.0)
class CU:
    def __init__(s, L): s.L = L
def sample(L, px, py):
    if isinstance(L, CU): px, py, L = (np.asarray(px, np.float32) - CU_T[0]) / CU_S + CU_O[0], (np.asarray(py, np.float32) - CU_T[1]) / CU_S + CU_O[1], L.L
    px, py = np.broadcast_arrays(np.asarray(px, np.float32), np.asarray(py, np.float32))
    return cv2.remap(L, px.copy(), py.copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
cu = cv2.cvtColor(cv2.imread(REF.replace('.png', '_face.png')), cv2.COLOR_BGR2RGB).astype(np.float32); CHh, CWw = cu.shape[:2]
Mcu = np.float32([[1 / CU_S, 0, CU_O[0] - CU_T[0] / CU_S], [0, 1 / CU_S, CU_O[1] - CU_T[1] / CU_S]])
tocu = lambda m: cv2.warpAffine(m.astype(np.uint8), Mcu, (CWw, CHh), flags=cv2.INTER_NEAREST) > 0
def fill_cu(valid, soft=1.5):
    _, lab = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.nonzero(valid); lut = np.zeros((lab.max() + 1, 3), np.float32); lut[lab[yy, xx]] = cu[yy, xx]
    return CU(np.where(valid[..., None], cu, cv2.GaussianBlur(lut[lab], (0, 0), soft * 3)).astype(np.float32))
cR, cB = cu[..., 0], cu[..., 2]; cl = cu.mean(2); cskin = (cR - cB > 16) & (cl > 70)
cyy, cxx = np.mgrid[0:CHh, 0:CWw]
feat = tocu(poly([(519, 140), (627, 140), (627, 258), (519, 258)]))                  # brows, eyes, nose, mouth: keep every pixel
FACE = fill_cu(tocu(poly(FACEP, -2)) & (cskin | feat))
SKIN = ENV('SKIN', 1.0)
skin_c = np.median(img[(ys > 205) & (ys < 232) & (((xs > 528) & (xs < 542)) | ((xs > 603) & (xs < 617))) & skinlike], 0) * SKIN
hand_c = np.median(img[me & (ys > 885) & (ys < 985) & ((xs < 320) | (xs > 825)) & skinlike], 0) * SKIN
leg_c = np.median(img[me & skinlike & (ys > 1000) & (ys < 1250)], 0) * SKIN
prof = A([np.median(img[y, hairm[y]], 0) if hairm[y].sum() > 8 else [0, 0, 0] for y in range(44, 366)], np.float32)
prof = np.maximum(cv2.blur(prof.reshape(-1, 1, 3), (1, 25)).reshape(-1, 3), A([20, 18, 18]))
hair_at = lambda py: np.stack([np.interp(py, np.arange(44, 366), prof[:, j]) for j in range(3)], -1)
print('colours skin', skin_c, 'hand', hand_c, 'leg', leg_c, 'hair', prof[10], prof[-1])

# ================================================================== HEAD: the generic head bent onto Tifa's face
LM = A([(-1.6, 9.9, 555, 176), (1.6, 9.9, 590, 176), (-3.05, 10.15, 541.7, 175), (3.05, 10.15, 603.3, 175), (-4.5, 10.3, 530, 173.5), (4.5, 10.3, 616.7, 173.5),
        (0, 6.4, 572.5, 211.5), (-1.55, 6.0, 558.5, 213.5), (1.55, 6.0, 586.5, 213.5), (0, 5.35, 572.5, 219), (-1.4, 11.5, 558.5, 155), (1.4, 11.5, 588, 155),
        (-3.9, 12.1, 526, 153), (3.9, 12.1, 620, 153), (-2.5, 4.0, 551.7, 241.7), (2.5, 4.0, 595.5, 241.7), (0, 3.95, 573, 243.3), (0, 2.9, 573, 250.7), (0, 4.6, 573, 236),
        (0, .1, 574, 277.3), (-1.9, .6, 558, 274), (2.0, .6, 590, 274), (-4.2, 2.1, 538, 266.5), (4.4, 2.1, 610, 266.5), (-6.1, 5.6, 521.5, 236), (6.1, 5.4, 626.5, 236),
        (-6.6, 8.6, 512.5, 200), (6.6, 8.6, 636.5, 200), (0, 9.2, 573, 183), (0, 14, 573, 128), (0, 17.4, 573, 99), (-4.3, 14.6, 531, 124), (4.6, 14.6, 615, 124)], float)
HCX = 0.0; FS = .96; XS = ENV('XS', .92)
ZT = [(-12, -11.6), (0, 0), (10, 9.9), (17.4, 16.9), (22.2, 20.4)]
zt = lambda z: tab(z, ZT); izt = lambda z: tab(z, [(b, a) for a, b in ZT])
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - HCP) * PX + (1 - w) * (x * XS)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, s_ in ((-5, .86), (-4, .85), (-3, .86), (-2, .90), (-1, .97)): full[i, :, 0] = x[i] * s_      # slim neck
full[..., 1] = f * FS; full = full + A([0, HF, HZ])
def paint_head(d):
    x, z, f, g, py = d['x'], d['z'] - HZ, d['f'] - HF, d['grid'], d['py']
    c = sample(FACE, HCP + x / PX, np.maximum(py, 99))
    side = ss(3.4, .4, f)[..., None]; c = c * (1 - side) + (skin_c * .80 + noise(x.shape, 3, 3, 2)[..., None]) * side
    nk = sample(CHEST, HCP + x / PX * .9, np.clip(py, 282, 340)) * (1 - .45 * ss(0, -4.5, f))[..., None]
    k = ss(g.V[-6] + .002, g.V[-5], d['v'])[..., None]; c = c * (1 - k) + nk * k
    scalp = np.clip(ss(16.0, 16.8, z) + ss(-1.8, -3.4, f) * ss(1.0, 4.0, z), 0, 1)[..., None]
    return c * (1 - scalp) + hair_at(py) * .8 * scalp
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
    dv, nr = unit(A([sg * .56, -.83, 0])), unit(A([sg * .83, .56, 0])); o = A([sg * 6.75 * XS, HF - .15, HZ + (CHIN - 196) * PX]); R = []
    for rd, h in ((1, 0), (.98, .22), (.74, .12), (.4, -.1), (0, -.15)):
        lobe = 1 - .38 * ss(.1, -1, np.sin(a)); R.append(o + (np.cos(a) * 1.25 * rd * lobe)[:, None] * dv + (np.sin(a) * 1.7 * rd)[:, None] * A([0, -.12, 1]) + nr * h)
    add('Head', A(R), (384, 768, 448, 816), paint_ear, group=3 + i)

# ================================================================== JACKET SHAPE (needed by the hair, which lies on the shoulders)
S_HW = [(312, 5.2), (325, 6.6), (340, 9.2), (352, 11.8), (365, 13.2), (380, 13.7), (410, 13.0), (450, 12.0), (490, 11.3), (520, 10.6), (560, 9.6), (600, 8.9), (630, 9.0),
        (660, 9.7), (690, 10.8), (715, 11.8), (745, 12.4)]
S_FF = [(312, 1.8), (325, 3.0), (340, 4.6), (360, 6.2), (390, 7.6), (430, 8.8), (465, 9.4), (500, 9.1), (540, 7.8), (580, 6.9), (620, 6.8), (660, 7.2), (715, 7.9), (745, 8.1)]
S_FB = [(312, -7.6), (325, -8.4), (340, -9.0), (380, -9.6), (430, -9.8), (480, -9.2), (540, -7.8), (600, -7.0), (660, -7.6), (715, -8.8), (745, -9.0)]
bust = lambda x, py: .9 * (G(np.abs(x), 5.0, 2.6) - .5 * G(x, 0, 2.0)) * G(py, 468, 40)
def push_out(P, margin, p=2.4):
    """move points that are inside the jacket shell (plus margin) out to it, radially from the jacket's centre line"""
    P = P.copy(); py = PY(P[..., 2]); hw, ff, fb = tab(py, S_HW) + margin, tab(py, S_FF) + margin, tab(py, S_FB) - margin
    fm, hd = (ff + fb) / 2, (ff - fb) / 2; r = (np.abs(P[..., 0]) / hw) ** p + (np.abs(P[..., 1] - fm) / hd) ** p; r = r ** (1 / p)
    k = np.where((r < 1) & (py > 300) & (py < 760), 1 / np.maximum(r, .3), 1.0)
    P[..., 0] *= k; P[..., 1] = fm + (P[..., 1] - fm) * k; return P

# ================================================================== HAIR: straight black hair, centre part, down to the shoulders
def hair_rows(T):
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
            lip = body[:1] if ff and py < 100 else body[:1] + A([[.35 * sg, -.9, 0]])
            sides.append(np.concatenate([lip, body]))
        out.append(np.concatenate([sides[0], sides[1][-2::-1]]))
    return A(out)
N_ = None
HROWS = [(52, 530, 572, 572, 615, -4.0, -.6, 0, 2.4), (62, 517, 572, 572, 628, -6.6, -.6, 0, 4.9), (75, 506, 572, 572, 638, -8.4, -.6, 0, 7.0), (88, 498, 572, 572, 646, -9.4, -.6, 0, 8.4),
         (100, 491, 562, 584, 654, -9.9, -.6, N_), (115, 486, 546, 600, 658, -10.3, -.6, N_), (135, 479, 531, 614, 665, -10.6, -.7, N_), (160, 471, 522, 621, 671, -10.7, -1.0, N_),
         (185, 465, 518, 626, 675, -10.7, -1.4, N_), (210, 461, 518, 627, 679, -10.6, -1.8, N_), (235, 462, 521, 624, 681, -10.4, -2.2, N_), (258, 467, 530, 614, 680, -10.2, -2.6, N_),
         (280, 471, 537, 608, 676, -10.0, -3.0, None, 1.4), (304, 466, 535, 610, 681, -10.2, -3.4, None, 1.0)]
up = hair_rows(HROWS)
top = up[0].copy(); top[:, 0] = 0; top[:, 1] = -.8; top[:, 2] = (CHIN - 44) * PX; up = np.concatenate([top[None], up])
off = A([0, HF, HZ]); HAIRP = up + off
HAIRP = np.where((PY(HAIRP[..., 2]) > 290)[..., None], push_out(HAIRP, 2.2), HAIRP)       # the ends lie on the fur collar and the shoulders
def paint_hair(tipamp, shade):
    def fn(d):
        sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.2, .11) + one(4, .12) + one(12, .10) + noise(sh, max(1.2 * k, .4), 40 * k, .10) + noise(sh, 5 * k, 26 * k, .07)
        px, py = HCP + d['x'] / PX, d['py']; base = hair_at(np.clip(py, 44, 365))
        base = base + (14 * G(py, 82, 22) + 8 * G(py, 150, 22))[..., None] * A([1, 1, 1.05])                         # glossy band on the crown
        c = base * np.clip(1 + .55 * st, .65, 1.35)[..., None] + st[..., None] * 2
        wf = ss(.8, 3.8, d['f'] - HF)[..., None]; c = c * (1 - shade * ss(.6, 1, v))[..., None]
        c = c * (1 - wf) + sample(HAIR, px, np.clip(py, 44, 360)) * wf; c = c * (1 - .25 * ss(-3, -8, d['f'] - HF))[..., None]
        e = np.cumsum(rng.uniform(.6, 1.5, 40)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, 39)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = rng.uniform(.0, .5, 40)[i]
        al = np.where(v <= (1 - tipamp * (ln + (1 - ln) * t ** 1.3))[None], 255, 0).astype(np.float32)
        return np.concatenate([np.clip(c, 4, 255), np.broadcast_to(al, sh)[..., None]], -1)
    return fn
add('Hair', HAIRP, (384, 0, 768, 352), paint_hair(.05, .08), mat=1, group=1)

# ================================================================== CHEST (neck skin, cross necklace, white top: seen in the jacket openings)
nl = full[-1]; CT = [(float(PY(nl[0, 2])), float(nl[:, 0].max()), float(nl[:, 1].max()), float(nl[:, 1].min())), (352, 7.4, 3.6, -8.0), (380, 10.4, 5.6, -8.6), (420, 11.3, 7.4, -8.8),
                     (468, 10.6, 8.5, -8.6), (510, 9.9, 8.1, -8.0), (560, 8.6, 6.8, -7.0), (610, 8.0, 6.0, -6.3), (660, 8.6, 6.3, -6.8), (710, 9.8, 6.9, -7.8), (765, 11.4, 6.9, -8.2)]
chest = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 17), 2.1 if py < 372 else 2.3, 0, Z(py)) for py, hw, ff, fb in CT])
NECKLINE = 398
def paint_chest(d):
    x, py, f = d['x'], d['py'], d['f']; fr = sample(CHEST, HCP + x / PX, np.clip(py, 285, 748))
    sd = np.where((py < NECKLINE + 4 * np.cos(x / 3))[..., None], skin_c * .92, topc * (.92 + .06 * G(x, 0, 6))[..., None])
    k = (ss(3.5, 6.5, np.abs(x)) + ss(1.5, -2.0, f)).clip(0, 1)[..., None]; return fr * (1 - k) + sd * k
add('Torso', chest, (768, 0, 1024, 200), paint_chest)

# ================================================================== JACKET: fitted, open V down to the button, cut away again below it, fur everywhere on the edges
PSI = [0, 5, 10, 15, 22, 34, 52, 72, 90, 112, 135, 158, 180]
TOP = [545, 515, 478, 432, 368, 336, 326, 320, 316, 314, 314, 314, 314]
HEMJ = [655, 690, 718, 738, 745, 745, 745, 745, 745, 745, 745, 745, 745]
SV = np.r_[0, .05, .11, .18, .26, .35, .44, .53, .62, .71, .80, .88, .95, 1.0]
def jacket_half(sg):
    R = []
    for v in SV:
        py = A(TOP) + (A(HEMJ) - A(TOP)) * v; r = ring(tab(py, S_HW), tab(py, S_FF), tab(py, S_FB), np.radians(PSI), 2.4, 0, Z(py)); r[-1, 0] = 0
        r[:, 1] += (r[:, 1] > 0) * bust(r[:, 0], py); r[:, 0] *= sg; r[0, 0] = 0; R.append(r)
    return A(R)
jr, jl = jacket_half(1), jacket_half(-1); jacket = np.concatenate([jr, jl[:, -2::-1]], 1)
def seam(c, d, w, l=.10): return c * (1 - .62 * G(d, 0, w) + l * 3 * (G(d, w * 2.6, w) + G(d, -w * 2.6, w)))[..., None]
def paint_jacket(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, S_HW); uq, q = wrapq(x, f, hw, tab(py, S_FF), tab(py, S_FB))
    fr = sample(JACKET, HCP + x / PX * .985, np.clip(py, 300, 744)); s = uq * hw
    bk = sample(FABRIC, CX + s / PX, py) * (.95 + .10 * G(py, 420, 40) - .15 * ss(.75, 1, np.abs(uq)))[..., None]
    bk = seam(bk, (py - 420 - 3 * (s / 12) ** 2) * PX, .10); bk = seam(bk, np.where(py > 450, s, 9), .10, .05)
    k = ((1 - ss(.84, .99, np.abs(uq))) * (q < 0))[..., None]; return fr * (1 - k) + bk * k
add('Jacket', jacket, (0, 352, 640, 672), paint_jacket, group=1)
DARK, DK2 = (960, 280, 1024, 316), (960, 316, 1024, 352)
def paint_lining(d): return A([20, 19, 21.]) + noise(d['x'].shape, 2, 2, 1.5)[..., None]
e = jacket[-1]; add('Jacket', A([e, e * A([.96, .96, 1]), e * A([.87, .87, 1]) + A([0, 0, 2.6])]), DARK, paint_lining, inward=True, group=2)
r = []                                                                          # the button where the fronts meet
for py, s in ((596, 0), (596, 1), (612, 1), (612, 0)):
    f0 = float(tab(604, S_FF)) + .15; r.append([[np.cos(t) * .75 * s, f0 + .25 * s, float(Z(604)) + np.sin(t) * .75 * s] for t in np.linspace(0, 2 * np.pi, 9)])
add('Jacket', A(r), DK2, lambda d: np.broadcast_to(A([34, 32, 33.]), d['P'].shape) + noise(d['x'].shape, 1, 1, 3)[..., None], group=9)

# ---- fur: a lumpy core tube + two alpha shells of tufts (shell texturing), on the jacket edges and the cuffs
FURC, FURS1, FURS2 = (768, 200, 1024, 232), (768, 232, 1024, 256), (768, 256, 1024, 280)
furc = np.median(JACKET[poly([(530, 500), (545, 500), (545, 560), (530, 560)])], 0) * .9
def resample(P, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, d[-1], max(int(d[-1] / step), 2) + 1)
    return np.stack([np.interp(t, d, P[:, j]) for j in range(3)], -1)
def fur_rings(pts, outs, rad, n=8, lump=.18, seed=0):
    r_ = np.random.default_rng(seed); rows = []
    for i, p in enumerate(pts):
        T = unit(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]); e2 = unit(outs[i] - T * (outs[i] @ T)); e1 = np.cross(T, e2)
        a = np.linspace(0, 2 * np.pi, n + 1); w = 1 + lump * r_.uniform(-1, 1, n + 1); w[-1] = w[0]
        rows.append(p + (np.cos(a) * rad[i] * w)[:, None] * e2 + (np.sin(a) * rad[i] * w)[:, None] * e1)
    return A(rows)
def paint_fur_core(d):
    sh = d['u'].shape; k = RES / 1024
    st = noise(sh, .5 * k + .2, 1.6 * k + .2, 1) + noise(sh, 2 * k, 2 * k, .6)
    return furc * (.85 + .28 * np.clip(st, -1.5, 1.5))[..., None] * A([1, 1, 1.03])
def paint_fur_shell(dens):
    def fn(d):
        sh = d['u'].shape; k = RES / 1024
        st = noise(sh, 1.1 * k + .3, 1.1 * k + .3, 1); al = np.where(st > dens, 255., 0.)
        c = furc * (1.05 + .35 * np.clip(noise(sh, .6 * k + .2, .6 * k + .2, 1), -1, 1.5))[..., None]
        return np.concatenate([c, al[..., None]], -1)
    return fn
FURN = [0]
def fur(pts, outs, rad, seed):
    rows = fur_rings(pts, outs, rad, seed=seed); g = 40 + FURN[0]; FURN[0] += 3
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]; tri = 1 - np.abs(np.mod(L / 2.4, 2) - 1)          # texture tiled every 2.4 cm along the path
    add('Fur', rows, FURC, paint_fur_core, mat=1, group=g).Vuv = tri
    for j, (s, rect, dn) in enumerate(((1.25, FURS1, .1), (1.5, FURS2, .85))):
        add('Fur', fur_rings(pts, outs, rad * s, lump=.25, seed=seed + 7 * j + 1), rect, paint_fur_shell(dn), mat=1, group=g + 1 + j).Vuv = tri
# jacket edge per side: collar round the back of the neck, down the lapel and the front edge, then the hem
for i, sg in enumerate((1, -1)):
    J = jr if sg > 0 else jl
    path = np.concatenate([J[0, ::-1], J[1:, 0], J[-1, 1:]]); path = resample(path, 1.1)
    py = PY(path[:, 2]); cen = np.stack([np.zeros(len(path)), (tab(py, S_FF) + tab(py, S_FB)) / 2, path[:, 2]], -1)
    out = path - cen; out[:, 2] = 0; out = out / np.linalg.norm(out, axis=1, keepdims=True)
    hem = np.r_[np.zeros(1), np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; L = hem[-1]
    onhem = (np.abs(py - 745) < 3) | ((py > 650) & (np.abs(path[:, 0]) > .3))
    rad = np.where(onhem, 1.75, tab(py, [(312, 2.7), (340, 2.5), (380, 1.9), (430, 1.4), (520, 1.2)])); rad = np.convolve(np.r_[rad[:3], rad, rad[-3:]], np.ones(7) / 7, 'valid')
    path = path + out * (rad * .45)[:, None] + A([0, 0, 0])
    path[:, 2] -= np.where(onhem, .9, 0)                                         # the hem band hangs below the cloth edge
    fur(path, out, rad, 11 + 20 * i)

# ---- sleeves + flared fur cuffs + hands
SLY = [376, 396, 424, 455, 490, 525, 560, 600, 640, 680, 720, 760, 800, 816]
SLX = [116, 136, 150, 158, 166, 175, 186, 194, 205, 216, 228, 240, 252, 256]
SLR = [24, 38, 43, 42, 40, 39, 38.5, 37.5, 38.5, 40, 41, 42, 43.5, 45]
SLF = [-1.3, -1.4, -1.5, -1.6, -1.7, -1.8, -1.8, -1.6, -1.3, -1.0, -.6, -.2, .2, .3]
SL = list(zip(SLX, SLY, SLR, SLF))
CPL = A([[np.interp(y, [376, 396, 424, 470, 508, 556, 604, 652, 700, 748, 796, 816], [448, 432, 425, 412, 402, 388.5, 377.5, 363.5, 350, 334.5, 319.5, 315]), y] for y in SLY])
CPR = A([[np.interp(y, [376, 396, 424, 470, 508, 556, 604, 652, 700, 748, 796, 816], [697, 713, 720, 733, 742, 754, 766.5, 780, 794.5, 809, 824, 829]), y] for y in SLY])
def sleeve(sg):
    C = A([[sg * xo * PX, f, float(Z(y))] for xo, y, r, f in SL]); n = len(C); rows, frames = [], []
    a = np.linspace(0, 2 * np.pi, 11) + np.pi
    for i in range(n):
        T = unit(A([sg * .8, 0, -1.])) if i == 0 else unit(C[min(i + 1, n - 1)] - C[i - 1])
        e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2)
        if e1[0] * sg < 0: e1 = -e1
        r = SL[i][2] * PX; w = 1 + (.03 if 4 <= i <= 11 else 0) * np.sin(a * 3 + i * 2); w[-1] = w[0]
        rows.append(C[i] + (np.cos(a) * r * w)[:, None] * e1 + (np.sin(a) * r * 1.06 * w)[:, None] * e2); frames.append((C[i], T, e1, e2))
    return A(rows), frames
def paint_sleeve(sg):
    Cp = (CPR if sg > 0 else CPL).astype(float); rp = A(SLR, float)
    def fn(d):
        g, v, u = d['grid'], d['v'], d['u']; I = lambda q: np.interp(v, g.V, q)
        cx, cy, r, tx, ty = I(Cp[:, 0]), I(Cp[:, 1]), I(rp), I(np.gradient(Cp[:, 0])), I(np.gradient(Cp[:, 1]))
        l = np.hypot(tx, ty); s = np.where(ty * (sg if sg > 0 else -1) < 0, -1, 1); ox, oy = ty / l * s, -tx / l * s
        a = u * 2 * np.pi + np.pi; t = np.cos(a); uq = .62 * t + .38 * np.arcsin(np.clip(t, -1, 1)) / (np.pi / 2); back = np.sin(a) < 0
        bx = (1 - np.abs(uq)) * 14 * back
        c = sample(JACKET, cx + ox * uq * r * .85 + tx / l * bx, np.clip(cy + oy * uq * r * .85 + ty / l * bx, 400, 800))
        return c * (np.where(back, .93, 1))[..., None]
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
    # flared fur cuff: rings along the forearm direction from inside the sleeve end
    cp = [C + T * t for t in (-1.2, .6, 2.4, 4.2, 5.6)]; cr = A([3.9, 4.7, 5.2, 5.1, 4.3])
    outs = [e1] * len(cp); fur(A(cp), A(outs), cr, 70 + 10 * i)
    e = S[-1]; m = e.mean(0)
    add('Jacket', A([e, m + (e - m) * .9 + T * .5, m + (e - m) * .5 + T * 1.5]), DARK, paint_lining, inward=True, group=12 + i)
    hand(sg, (C + T * 3.6, T), 20 + i * 10)

# ================================================================== SKIRT: wide buckled belt over a black leather pleated mini skirt
def runs(y, lo=0, hi=None):
    hi = W if hi is None else hi; w_ = np.flatnonzero(mask[int(y), lo:hi]) + lo
    if not len(w_): return []
    b = np.flatnonzero(np.diff(w_) > 1); return list(zip(np.r_[w_[0], w_[b + 1]], np.r_[w_[b], w_[-1]]))
def body_hw(y):
    r = [q for q in runs(y) if q[1] - q[0] > 60 and q[0] < CX < q[1]]; return ((r[0][1] - r[0][0]) / 2 * PX) if r else None
BELT0, BELT1, HEMS = 757, 812, 958
KT = [(BELT0, body_hw(762), 7.4, -8.6), (BELT1, body_hw(808) + .2, 8.0, -9.4), (850, body_hw(850), 9.0, -10.6), (900, body_hw(900), 10.4, -12.0), (HEMS, 17.4, 11.8, -13.4)]
print('skirt hw', [round(k[1], 2) for k in KT])
KT_ = lambda i: [(r[0], r[i]) for r in KT]
NPL = 26                                                                      # pleats around the skirt
ang = np.linspace(-np.pi, np.pi, 2 * NPL + 1)
def skirt_ring(py, depth):
    r = ring(tab(py, KT_(1)), tab(py, KT_(2)), tab(py, KT_(3)), ang, 2.3, 0, Z(py)); fm = (tab(py, KT_(2)) + tab(py, KT_(3))) / 2
    saw = np.where(np.arange(len(ang)) % 2 == 0, 1.0, -1.0) * depth; c = A([0, fm, 0])
    d = r - c; d[:, 2] = 0; r += d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6) * saw[:, None]; return r
SKY = np.linspace(BELT1 - 4, HEMS, 9)
sk = A([skirt_ring(py, .55 * ss(BELT1, HEMS, py) + .05) for py in SKY])
def paint_skirt(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, KT_(1)); uq, q = wrapq(x, f, hw, tab(py, KT_(2)), tab(py, KT_(3))); s = uq * hw
    fr = sample(SKIRT, HCP + x / PX * .97, np.clip(py, 812, 955)); bk = sample(SKB, CX + s / PX, np.clip(py, 812, 955))
    k = ((1 - ss(.80, .98, np.abs(uq))) * (q < 0))[..., None]; c = fr * (1 - k) + bk * k
    pl = np.mod(d['u'] * NPL, 1); c = c * (1 + .18 * G(pl, 0, .08) - .22 * G(pl, .5, .12))[..., None]             # pleat ridges catch light, valleys darker
    hemline = G(py, HEMS - 9, 2.5); return c * (1 + .5 * hemline)[..., None] + (12 * hemline)[..., None]          # light stitching near the hem
add('Skirt', sk, (0, 672, 384, 848), paint_skirt, group=1, uw=np.ones(2 * NPL))
e = sk[-1]; m = e.mean(0); add('Skirt', A([e, m + (e - m) * .8 + A([0, 0, 2.5]), m + (e - m) * .45 + A([0, 0, 6.5]), np.tile(m + A([0, 0, 8.5]), (len(e), 1))]), DK2,
                               lambda d: np.broadcast_to(A([18, 17, 18.]), d['P'].shape), inward=True, group=2)                 # closed dark lining
belt = A([ring(tab(py, KT_(1)) + .35, tab(py, KT_(2)) + .35, tab(py, KT_(3)) - .35, np.linspace(-np.pi, np.pi, 25), 2.3, 0, Z(py)) for py in (BELT0 - 2, 770, 785, 800, BELT1 + 1)])
def paint_belt(d):
    x, py, f = d['x'], d['py'], d['f']; c = sample(SKIRT, HCP + x / PX * .97, np.clip(py, 758, 812))
    bk = sample(SKIRT, 470 + 30 * (1 + np.sin(d['u'] * 20)), np.clip(py, 758, 812)) * .9
    c = np.where((f < 0)[..., None], bk, c); edge = G(py, BELT0 + 2, 2) + G(py, BELT1 - 2, 2); return c * (1 - .4 * edge)[..., None]
add('Skirt', belt, (448, 672, 768, 720), paint_belt, group=3)
bx0, bx1, by0, by1 = (637 - HCP) * PX, (672 - HCP) * PX, 781, 806                     # buckle (photo x 637-672)
fb_ = lambda xx, py: float(ring(tab(py, KT_(1)) + .35, tab(py, KT_(2)) + .35, tab(py, KT_(3)) - .35, np.linspace(0, np.pi / 2, 200), 2.3)[np.argmin(np.abs(ring(tab(py, KT_(1)) + .35, tab(py, KT_(2)) + .35, tab(py, KT_(3)) - .35, np.linspace(0, np.pi / 2, 200), 2.3)[:, 0] - xx)), 1])
for j, (pa, pb) in enumerate((((bx0, by0), (bx1, by0)), ((bx1, by0), (bx1, by1)), ((bx1, by1), (bx0, by1)), ((bx0, by1), (bx0, by0)), (((bx0 + bx1) / 2 - .2, by0), ((bx0 + bx1) / 2 - .2, by1)))):
    P0 = A([pa[0], fb_(pa[0], pa[1]) + .25, float(Z(pa[1]))]); P1 = A([pb[0], fb_(pb[0], pb[1]) + .25, float(Z(pb[1]))])
    add('Skirt', tube(A([P0, (P0 + P1) / 2, P1]), A([.22, .22, .22]), 4, A([0, 1., 0])), METAL, paint_metal, group=6 + j)

# ================================================================== LEGS (bare) + KNEE BOOTS
LE = np.zeros((2, H, 2))                                                      # each leg's (outer, inner) photo edges
for y in range(900, H):
    r = [q for q in runs(y) if q[1] - q[0] > 30 and abs((q[0] + q[1]) / 2 - CX) < 260]
    l_ = [q for q in r if (q[0] + q[1]) / 2 < CX]; r_ = [q for q in r if (q[0] + q[1]) / 2 > CX]
    if y > 968 and l_ and r_: LE[0, y] = (l_[0][0], min(l_[-1][1], CX - 4)); LE[1, y] = (r_[-1][1], max(r_[0][0], CX + 4))
    elif y > 968: LE[:, y] = LE[:, y - 1]
for y in range(968, 899, -1): LE[:, y] = LE[:, 969]
for j in range(2):
    for c_ in range(2): LE[j, :, c_] = cv2.blur(LE[j, :, c_].reshape(-1, 1), (1, 21)).ravel()
LE[0, 1405:1460, 0] = np.maximum(LE[0, 1405:1460, 0], LE[0, 1470, 0] - 2); LE[1, 1405:1460, 0] = np.minimum(LE[1, 1405:1460, 0], LE[1, 1470, 0] + 2)   # no boot buckle in the outline
def avg_edges(y):
    y = int(y); lo, li = LE[0, y]; ro, ri = LE[1, y]; return ((CX - lo) + (ro - CX)) / 2, ((CX - li) + (ri - CX)) / 2
LGD = [(915, 7.2, -7.4, -.4), (980, 6.6, -6.8, -.4), (1060, 6.0, -6.2, -.3), (1150, 5.2, -5.4, -.1), (1230, 4.6, -4.6, .2), (1275, 4.3, -4.3, .4), (1320, 4.0, -4.8, .3),
       (1370, 3.8, -5.6, .0), (1420, 3.6, -5.4, -.2), (1440, 3.5, -5.0, -.3)]
LY = [915, 950, 980, 1020, 1060, 1110, 1150, 1190, 1230, 1275, 1320, 1370, 1420, 1440]
def legrings(sg, rows, dep, ang, p=2.15, grow=0.0):
    R = []
    for y in rows:
        o, n = avg_edges(max(y, 970)); hw = (o - n) / 2 * PX + grow; cx = (o + n) / 2 * PX
        if y < 970: hw += (970 - y) * PX * .12
        ff, fb, fc = tab(y, [(r_[0], r_[1]) for r_ in dep]), tab(y, [(r_[0], r_[2]) for r_ in dep]), tab(y, [(r_[0], r_[3]) for r_ in dep])
        r = ring(hw, ff + fc + grow, fb + fc - grow, ang, p, cx, Z(y)); r[-1] = r[0]; R.append(r)
    return A(R) * A([sg, 1, 1])
LA = np.radians(np.r_[np.linspace(-180, 180, 17)])
def paint_leg(sg):
    j = int(sg > 0); E = LE[j]
    def fn(d):
        x, f, py = d['x'] * sg, d['f'], np.clip(d['py'], 975, 1408); I = lambda c: np.interp(py, np.arange(H), E[:, c])
        o, n = np.abs(CX - I(0)) * PX, np.abs(CX - I(1)) * PX
        uq, q = wrapq(x - (o + n) / 2, f - .0, (o - n) / 2, 5, -5, .40)
        px = (I(0) + I(1)) / 2 + uq * (I(0) - I(1)) / 2 * .93 * (1 if j else 1)
        c = sample(LEGS, px, py); bk = leg_c * (.93 + .015 * noise(py.shape, 8, 8, 1))[..., None]
        k = ((1 - ss(.70, .95, np.abs(uq))) * (q < 0))[..., None]; c = c * (1 - k) + bk * k
        return c * (1 - .18 * ss(.85, 1, np.abs(uq)) * (q < .3))[..., None]
    return fn
for i, sg in enumerate((-1, 1)):
    add('Legs', legrings(sg, LY, LGD, LA), (768 + 128 * i, 672, 896 + 128 * i, 1024), paint_leg(sg), group=i)
# boots: shaft from just under the knee, a strap with a buckle at the top outer side, chunky lug sole
BY = [1404, 1416, 1440, 1480, 1530, 1580, 1630, 1680, 1720, 1760, 1790]
BD = [(1404, 4.4, -6.2, -.2), (1480, 4.2, -5.6, -.3), (1580, 3.8, -4.8, -.5), (1680, 3.6, -4.4, -.7), (1790, 3.8, -4.6, -.8)]
def paint_shaft(sg):
    j = int(sg > 0); E = LE[j]
    def fn(d):
        x, f, py = d['x'] * sg, d['f'], np.clip(d['py'], 1412, 1800); I = lambda c: np.interp(py, np.arange(H), E[:, c])
        o, n = np.abs(CX - I(0)) * PX, np.abs(CX - I(1)) * PX
        uq, q = wrapq(x - (o + n) / 2, f, (o - n) / 2, 4, -5, .40)
        px = (I(0) + I(1)) / 2 + uq * (I(0) - I(1)) / 2 * .92
        c = np.minimum(sample(BOOT, px, py), 90); bk = sample(BOOT, (I(0) + I(1)) / 2 + uq * (I(0) - I(1)) / 2 * .6, py) * .9
        k = ((1 - ss(.75, .95, np.abs(uq))) * (q < 0))[..., None]; c = c * (1 - k) + np.minimum(bk, 80) * k
        strap = ss(1414, 1418, d['py']) * ss(1442, 1436, d['py']); top = ss(1410, 1404, d['py'])
        return c * (1 - .35 * strap * G(d['v'], .08, .05) - .3 * top)[..., None] + (14 * G(d['py'], 1416, 2) + 10 * G(d['py'], 1440, 2))[..., None]
    return fn
for i, sg in enumerate((-1, 1)):
    B = legrings(sg, BY, BD, LA, 2.2, .55); add('Boots', B, (448 + 160 * i, 720, 608 + 160 * i, 1024), paint_shaft(sg), group=i)
    e = B[0]; m = e.mean(0); add('Boots', A([e, m + (e - m) * .9 - A([0, 0, .4]), m + (e - m) * .82 - A([0, 0, 2.5])]), DARK, paint_lining, inward=True, group=2 + i)
    # buckle on the outer side of the strap
    yb = 1428; o, n = avg_edges(yb); xo = sg * (o * PX + .8); fz = float(Z(yb)); fc = -.3
    for k, (pa, pb) in enumerate((((-1, 1), (1, 1)), ((1, 1), (1, -1)), ((1, -1), (-1, -1)), ((-1, -1), (-1, 1)))):
        P0 = A([xo, fc + pa[0] * .9, fz + pa[1] * .9]); P1 = A([xo, fc + pb[0] * .9, fz + pb[1] * .9])
        add('Boots', tube(A([P0, (P0 + P1) / 2, P1]), A([.16, .16, .16]), 4, A([sg * 1., 0, 0])), METAL, paint_metal, group=10 + 4 * i + k)
FT = [(-8.6, 3.2, .0, 10.0), (-8.2, 4.1, 0, 11.4), (-6, 4.7, 0, 12.0), (-3.5, 4.8, 0, 11.6), (0, 4.9, 0, 10.8), (3, 5.0, 0, 9.6), (6, 5.4, 0, 8.6), (9, 5.6, 0, 7.8), (12, 5.6, 0, 7.2),
      (14.5, 5.3, .1, 6.7), (16.3, 4.7, .3, 6.2), (17.6, 3.5, .7, 5.5), (18.4, 1.8, 1.2, 4.7)]
R = []
for f_, w_, b, t in FT:
    h = [(0, b), (w_ * .96, b), (w_ * 1.05, b + 1.3), (w_ * 1.03, b + 3.4), (w_ * .9, b + (t - b) * .66), (w_ * .55, b + (t - b) * .94), (0, t)]
    R.append([(x_, f_, z_) for x_, z_ in h] + [(-x_, f_, z_) for x_, z_ in h[-2::-1]])
R = A(R, float); e0 = R[0].copy(); e0[:, 0] = 0; e0[:, 2] = 5.0; e1 = R[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 2.6; FOOT = np.concatenate([e0[None], R, e1[None]])
def paint_foot(sg):
    def fn(d):
        L = d['grid'].dense(RES, P=FOOT)[1]; x, f, z = L['x'], L['f'], L['z']; k = RES / 1024; sh = x.shape
        c = np.minimum(sample(BOOT, CX + sg * 140 + x * sg / PX, np.clip(BOT - 6 - z / PX * 1.4, 1790, 1860)), 70) + (noise(sh, 3 * k, 2 * k, 3) + noise(sh, 9 * k, 9 * k, 3))[..., None]
        sole = z < 3.4; c = np.where(sole[..., None], A([18, 18, 19.]) + noise(sh, 6 * k, 1 * k, 2)[..., None], c)
        lug = sole & (z < 1.4) & (np.abs(np.mod(f, 2.2) - 1.1) < .45); c = np.where(lug[..., None], A([30, 30, 31.]), c)
        c = c * (1 - .45 * G(z, 3.4, .15) - .25 * G(z, 1.4, .1))[..., None]
        toe = G(f, 13, 3) * ss(4, 6, z); c = c + (16 * toe)[..., None]                                                 # shine on the toe cap
        return c
    return fn
for i, sg in enumerate((-1, 1)):
    yb = 1800; o, n = avg_edges(yb); xc = (o + n) / 2 * PX; a = np.radians(7 * sg); x_, f_ = FOOT[..., 0] * sg, FOOT[..., 1]
    add('Boots', np.stack([x_ * np.cos(a) + f_ * np.sin(a) + sg * xc, -x_ * np.sin(a) + f_ * np.cos(a) - 1.4, FOOT[..., 2]], -1), (192 * i, 848, 192 + 192 * i, 1024), paint_foot(sg),
        group=4 + i, uw=A([.3] + [1] * 10 + [.3]))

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
for name in ['Head', 'Hair', 'Torso', 'Jacket', 'Fur', 'Hands', 'Skirt', 'Legs', 'Boots']:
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
    meshes.append(dict(name='Tifa_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Tifa_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Tifa_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_tifa'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Tifa_Body'), mt('Tifa_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
