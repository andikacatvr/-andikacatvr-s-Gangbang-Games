"""Ruth V3 (black hoodie with the hood up, red boxing shorts): every body part is a real cross-section loft (own side profile); textures are
baked per part from the reference image.
usage: build_ruth_v3.py ref.png mask.png out.glb [atlas_res]
Work space: x = image right, f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, json, struct
import numpy as np, cv2
REF, MASK, OUT = sys.argv[1:4]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
BOT, CHIN = 1443, 217
PX = 169.85 / (BOT - 21); CX = 531.0   # same height as Kristin V9 / Sherlyn V1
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
    n = wrapnoise(shape, sx, sy)
    return n / (n.std() + 1e-6) * amp

def splat(boxes, size, seed, src=None):
    """non-repeating material made of feathered random patches of the reference (no mirror pattern)"""
    r = np.random.default_rng(seed); s = img if src is None else src; out = np.zeros((H, W, 3), np.float32); h = size // 2
    t = np.minimum(np.arange(size) + .5, size - np.arange(size) - .5) / h; a = ss(0, .55, np.minimum(t[:, None], t[None]))[..., None]
    out[:] = np.mean([s[y0:y1, x0:x1].mean((0, 1)) for x0, y0, x1, y1 in boxes], 0)
    for cy in range(200, 1000, size // 2):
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
# ---- regions measured on the reference (the head is turned and tilted: everything is per side)
JAW = [(455, 120), (454, 150), (457, 166), (464, 182), (474, 196), (484, 207), (495, 215), (507, 218), (521, 217), (534, 212), (549, 203), (561, 192), (569, 178), (574, 162), (576, 120)]
BROW = [(500, 69), (485, 75), (470, 80), (463, 90), (460, 102), (457, 118), (455, 135), (454, 165), (576, 165), (565, 151), (556, 138), (546, 122), (531, 111), (522, 101), (516, 86), (511, 73)]
VOPEN = [(497, 212), (571, 205), (574, 238), (572, 255), (566, 268), (558, 282), (536, 303), (510, 284), (500, 265), (492, 242)]
COL_L = [(485, 233), (497, 273), (455, 304), (470, 262)]; COL_R = [(581, 233), (573, 284), (608, 316), (597, 285), (592, 262)]
LOCK = [(205, 456, 480), (225, 439, 488), (245, 430, 480), (262, 412, 474), (280, 402, 464), (300, 408, 462), (318, 418, 465), (332, 423, 464), (343, 429, 459)]      # hair over the shoulder: py, left, right
lockp = [(a, y) for y, a, _ in LOCK] + [(c, y) for y, _, c in LOCK[::-1]]
hemy = 683 - np.abs(xs - 531) * .155
skinp = (R_ - B_ > 10) & (ys > 515) & (np.abs(xs - 531) > 170)
cloth = [(432, 445, 522, 640), (542, 445, 632, 640)]
CLOTH = splat(cloth, 50, 3)
SHIRT = fill(me & (ys > 268) & (ys < hemy - 4) & ~poly(VOPEN, 2) & ~cv2.dilate(skinp.astype(np.uint8), ker(7)).astype(bool) & ~((ys > 642) & (np.abs(xs - 531) < 9)) & ~((np.abs(xs - 531) > 150) & (ys > 515) & (R_ > B_ - 3)))
hid = cv2.GaussianBlur((poly(lockp, 5) & (ys < 322) | poly([(380, 240), (480, 240), (470, 300), (405, 318), (385, 300)]) | poly(COL_L, 2) | poly(COL_R, 2)).astype(np.float32), (0, 0), 2.5)[..., None]
SHIRT = SHIRT * (1 - hid) + CLOTH * 1.04 * hid                                     # cloth under the hair and under the raised collar
DENIM = fill(me & (ys > hemy + 12) & (ys < np.interp(np.abs(xs - 531), [70, 190], [1346, 1334])) & (np.abs(xs - 531) < np.where(ys < 775, 138, 999)))
DENIMB = splat([(405, 770, 500, 950), (565, 770, 655, 950)], 56, 4)
SHOE = fill(me & (ys > 1343) & (ys < 1440) & ((xs < 425) | (xs > 641)) & ~((ys < 1353) & (np.abs(np.abs(xs - 533) - 139) > 24)))
ARM = fill(erode(mask, 7) & skinp & ~poly([(180, 636), (228, 636), (228, 670), (180, 670)]) & ~poly([(822, 612), (880, 612), (880, 666), (822, 666)]) & (lum > 60))
hm = erode(mask, 9) & (ys < 324) & ~poly(BROW, 2) & ~poly(JAW, 2) & ~poly(VOPEN, 3) & ~poly(COL_L, 3) & ~poly(COL_R, 3) & (R_ > B_ + 1) & ((ys < 250) | poly(lockp, 2))
HAIR = fill(hm, 1.0)
prof = A([np.median(img[y, hm[y]], 0) if hm[y].sum() > 8 else [np.nan] * 3 for y in range(26, 346)], np.float32); prof[285:] = np.nan
for j in range(3): g_ = np.isfinite(prof[:, j]); prof[:, j] = np.interp(np.arange(320), np.flatnonzero(g_), prof[g_, j])
prof = cv2.blur(prof.reshape(-1, 1, 3), (1, 25)).reshape(-1, 3)
hair_at = lambda py: np.stack([np.interp(py, np.arange(26, 346), prof[:, j]) for j in range(3)], -1)
NECK = fill(poly(VOPEN, -3) & (ys > 224) & (ys < 276)); skin_c = np.median(img[(ys > 145) & (ys < 190) & (xs > 532) & (xs < 555)], 0)
hand_c = np.median(img[me & (ys > 670) & (ys < 700) & skinp], 0); shirt_c = np.median(img[450:640, 440:520].reshape(-1, 3), 0)
g_ = CLOTH.mean(2); TEE = (A([29, 29, 31.]) * np.clip(1 + 1.1 * (g_ / g_.mean() - 1), .5, 1.6)[..., None]).astype(np.float32)      # weave and wear of the old shirt, recoloured black
print('colours skin', skin_c, 'hand', hand_c, 'hair', prof[20], prof[-1], 'shirt', shirt_c)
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
# landmark warp: generic head (x, z) -> pixel on Ruth's reference; the mesh is bent to the photo (turned head, smile), never the photo to the mesh
LM = A([(-1.6, 9.9, 486, 136), (1.6, 9.9, 510, 130), (-3.05, 10.15, 476, 135), (3.05, 10.15, 523, 126), (-4.5, 10.3, 463, 134), (4.5, 10.3, 537, 124),
        (0, 6.4, 499, 155), (-1.55, 6.0, 485, 162), (1.55, 6.0, 515, 158), (0, 5.35, 500, 166), (-1.4, 11.5, 487, 121), (1.4, 11.5, 504, 117),
        (-3.9, 12.1, 463, 120), (3.9, 12.1, 535, 108), (-2.5, 4.0, 484, 185), (2.5, 4.0, 527, 178), (0, 3.95, 503, 183), (0, 2.9, 504, 193), (0, 4.6, 502, 178),
        (0, .1, 507, 218), (-1.9, .6, 490, 212), (2.0, .6, 529, 214), (-4.2, 2.1, 472, 194), (4.4, 2.1, 553, 200), (-6.1, 5.6, 456, 165), (6.1, 5.4, 573, 165),
        (-6.6, 8.6, 453, 142), (6.6, 8.6, 580, 140), (0, 9.2, 497, 139), (0, 14, 500, 98), (0, 17.4, 503, 68), (-4.3, 14.6, 465, 92), (4.6, 14.6, 549, 90)], float)
HCP = 517; HCX = (HCP - CX) * PX; FS = .99; XS = .99
ZT = [(-12, -11.8), (0, 0), (10, 10.4), (17.4, 17.7), (22.2, 22.2)]
zt = lambda z: tab(z, ZT); izt = lambda z: tab(z, [(b, a) for a, b in ZT])
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - CX) * PX + (1 - w) * (x * XS + HCX)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, c_, s_ in ((-5, 518, 1.0), (-4, 525, 1.02), (-3, 534, 1.03), (-2, 533.5, 1.05), (-1, 531, 1.04)): full[i, :, 0] = x[i] * s_ + (c_ - CX) * PX
full[..., 1] = f * FS; full = full + A([0, HF, HZ])
FACE = fill(me & ((poly(JAW, -2) & (ys > 130)) | ((ys <= 160) & (ys > 45) & (xs > 440) & (xs < 592))), 1.0)
def paint_head(d):
    x, z, f, g, py = d['x'], d['z'] - HZ, d['f'] - HF, d['grid'], d['py']
    c = sample(FACE, CX + x / PX, np.maximum(py, 48))                         # straight front projection
    side = ss(2.6, 0, f)[..., None]; c = c * (1 - side) + (skin_c * .84 + noise(x.shape, 3, 3, 1.5)[..., None]) * side
    nk = sample(NECK, CX + x / PX, np.maximum(py, 227)) * (1 - .45 * ss(0, -4.5, f) - .10 * ss(240, 222, py))[..., None]
    k = ss(g.V[-6] + .002, g.V[-5], d['v'])[..., None]; c = c * (1 - k) + nk * k
    scalp = np.clip(ss(17.6, 18.6, z) + ss(-1.8, -3.4, f) * ss(1.0, 4.0, z), 0, 1)[..., None]
    return c * (1 - scalp) + hair_at(py) * .8 * scalp
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)

# ================================================================== HAIR (long, off-centre part; image-left side falls over the shoulder, right side behind it)
def hair_rows(T):
    """(py, left outer, left edge, right edge, right outer [px], back f, widest f (L, R), front edge f (L, R; None = hairline on the face), [front f of a closed row])"""
    out = []
    for py, lo_, le, re_, ro, fb, fsp, fep, *ff in T:
        z = (CHIN - py) * PX; sides = []
        for outer, edge, sg in ((ro, re_, 1), (lo_, le, -1)):
            j = int(sg > 0); fs = fsp[j]; wh, xo_ = (outer - HCP) * sg * PX, (edge - HCP) * sg * PX
            fe_ = ff[0] if ff else fep[j] if fep[j] is not None else max(float(face_f(A(np.clip(xo_, 0, 6.2) / XS), A(izt(z)))) * FS + .7, 4.2)
            q = np.radians([0, 28, 58, 90]); q2 = np.radians([22, 45, 67, 90])
            x = np.r_[xo_ + (wh - xo_) * np.sin(q), wh * np.cos(q2) ** .88]
            f = np.r_[fs + (fe_ - fs) * np.maximum(np.cos(q), 0) ** .85, fs + (fb - fs) * np.sin(q2) ** .92]; x[-1] = 0
            body = np.stack([x * sg, f, np.full(8, z)], -1)
            lip = body[:1] if ff else body[:1] + (A([[.6 * sg, -1.6, 0]]) if py < 245 else A([[.1 * sg, -.5, 0]]))
            sides.append(np.concatenate([lip, body]))
        out.append(np.concatenate([sides[0], sides[1][-2::-1]]))
    return A(out) + A([HCX, 0, 0])
N_ = (None, None); S_ = (-.6, -.6); O_ = (0, 0)
up = hair_rows([(25, 474, 505, 505, 548, -4.4, S_, O_, 2.4), (32, 463, 505, 505, 557, -7.0, S_, O_, 4.9), (43, 455, 505, 505, 568, -8.9, S_, O_, 7.2), (56, 450, 505, 505, 575, -9.9, S_, O_, 8.6),
                (68, 444, 496, 508, 581, -10.2, S_, N_), (77, 440, 480, 513, 585, -10.4, S_, N_), (90, 434, 462, 517, 590, -10.5, S_, N_), (106, 431, 459, 526, 595, -10.5, S_, N_), (122, 430, 457, 545, 599, -10.5, S_, N_),
                (140, 429, 454, 557, 603, -10.4, (-.8, -.8), N_), (158, 429, 454, 572, 606, -10.3, (-.8, -1.2), N_), (174, 430, 460, 571, 608, -10.1, (-.9, -2.6), (3.6, -1.2)), (190, 434, 470, 569, 608, -9.9, (-1.2, -3), (3.2, -1.6)),
                (206, 437, 483, 570, 609, -9.9, (-1.6, -3), (3.0, -1.6)), (224, 435, 492, 572, 611, -10.0, (-2, -3.2), (2.8, -1.8)), (240, 432, 478, 586, 615, -10.3, (-3, -4.2), (1.6, -3)), (254, 424, 452, 604, 620, -10.6, (-5, -5.8), (-3.6, -5)),
                (268, 420, 432, 612, 624, -10.7, (-7.2, -7.4), (-6.9, -7.1)), (295, 426, 437, 606, 618, -10.9, (-9.1, -9.1), (-8.8, -8.8)), (335, 432, 442, 600, 612, -10.8, (-9.2, -9.2), (-8.9, -8.9)), (378, 440, 450, 592, 604, -10.4, (-8.8, -8.8), (-8.5, -8.5))])
top = up[0].copy(); top[:, 0] = (505 - CX) * PX; top[:, 1] = -.8; top[:, 2] = (CHIN - 21) * PX; up = np.concatenate([top[None], up])
def clumps(h, rows):                                                             # strands in front of / behind each other
    s0 = np.where(np.arange(h.shape[1]) % 2 == 0, 1, -1.0)
    for i, a in rows:
        r = h[i, :, :2]; n = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), .1)
        h[i, :, :2] += n * s0[:, None] * a; h[i, :, 2] += s0 * a * .9
up = up[:17]; clumps(up, [(16, .15)])
k_ = ss(3, 0, up[..., 1]); up[..., 0] = HCX + (up[..., 0] - HCX) * (1 - .055 * k_); up[..., 1] *= 1 - .06 * k_                # pressed flat by the hood
def paint_hair(tipamp, shade, photo=False):
    def fn(d):
        sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024; m = 30 if not photo else 9
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.2, .10) + one(4, .10) + one(12, .08) + noise(sh, max(1.2 * k, .4), 40 * k, .09) + noise(sh, 5 * k, 26 * k, .06)
        px, py = CX + d['x'] / PX, d['py']; base = hair_at(py) * (1 + .18 * G(py, 60, 22) - .12 * G(py, 250, 60) + .10 * G(py, 330, 30))[..., None]
        c = base * np.clip(1 + st, .4, 1.8)[..., None]; c = c * (1 - shade * ss(.6, 1, v))[..., None]
        wf = (np.ones(sh) if photo else ss(.8, 3.8, d['f'] - HF))[..., None]; c = c * (1 - wf) + sample(HAIR, px, py) * wf      # front = the photo itself
        e = np.cumsum(rng.uniform(.6, 1.5, m)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, m - 1)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = rng.uniform(.0, .6, m)[i]
        al = np.where(v <= (1 - tipamp * (ln + (1 - ln) * t ** 1.3))[None], 255, 0).astype(np.float32)
        return np.concatenate([np.clip(c, 4, 255), np.broadcast_to(al, sh)[..., None]], -1)
    return fn
off = A([0, HF, HZ])
add('Hair', up + off, (384, 0, 768, 176), paint_hair(.08, .25), mat=1, group=1)

# ================================================================== CHEST (skin + dark undershirt in the collar opening)
nl = full[-1]; CT = [(float(PY(nl[0, 2])), 4.8 * 1.04, 2.6 * FS + HF, -7.0 * FS + HF), (270, 5.7, 2.6, -8), (278, 7.5, 4.2, -8.4), (290, 10, 6.0, -8.8), (312, 12.3, 7.7, -9), (340, 12.3, 8.6, -9)]
chest = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 17), 2.1 if py < 272 else 2.3, 0, Z(py)) for py, hw, ff, fb in CT])
def paint_chest(d): return sample(NECK, CX + d['x'] / PX, np.maximum(d['py'], 227))
add('Torso', chest, (768, 0, 1024, 144), paint_chest).cull = lambda c: (c[:, 1] < 1) & (c[:, 2] < Z(276))   # hidden by the shirt

# ================================================================== SHIRT
S_HW = [(241, 5.5), (246, 7.2), (252, 9.2), (258, 11.0), (264, 13.0), (270, 14.8), (280, 15.8), (310, 15.8), (360, 14.9), (400, 14.1), (436, 13.6), (454, 13.1), (472, 12.6), (495, 12.15), (526, 12.85), (544, 13.4), (562, 14.15), (580, 14.9), (616, 15.7), (652, 16.35), (684, 16.6)]
S_FF = [(241, 1.5), (246, 2.5), (252, 3.7), (262, 5.4), (275, 7.2), (300, 9.0), (340, 10.3), (375, 10.8), (410, 10.5), (460, 9.8), (500, 9.5), (560, 10.2), (620, 11.0), (684, 11.4)]
S_FB = [(241, -8.2), (246, -8.7), (252, -9.2), (262, -9.9), (275, -10.4), (310, -10.8), (380, -10.4), (440, -9.4), (490, -8.8), (540, -9.8), (600, -11.4), (684, -12.5)]
S_HW = [(y, h + .8 * float(ss(250, 300, y))) for y, h in S_HW if y < 630] + [(640, 16.8), (662, 17.1), (673, 16.8), (679, 16.7), (696, 16.7)]      # loose, gathered by the rib band
S_FF = [(y, h + .8 * float(ss(255, 300, y))) for y, h in S_FF if y < 630] + [(662, 12.2), (673, 11.9), (679, 11.3), (696, 11.2)]
S_FB = [(y, h - .8 * float(ss(255, 300, y))) for y, h in S_FB if y < 630] + [(662, -13.1), (673, -12.9), (679, -13.1), (696, -13.1)]
bust = lambda x, py: .22 * (G(np.abs(x), 5.8, 2.9) - .5 * G(x, 0, 2.0)) * G(py, 375, 40)
def jf(x, py):
    """front surface of the shirt"""
    hw, ff, fb = tab(py, S_HW), tab(py, S_FF), tab(py, S_FB); fm = (ff + fb) / 2
    return fm + (ff - fm) * (1 - np.clip(np.abs(x) / hw, 0, 1) ** 2.4) ** (1 / 2.4) + bust(x, py)
PSI = [0, 9, 20, 34, 52, 72, 90, 112, 135, 158, 180]
TOP = [279, 275, 264, 253, 248, 245, 244, 243, 243, 243, 243]; HEMJ = [695] * 11
SV = np.r_[0, .06, .14, .24, .35, .46, .56, .66, .76, .86, .925, .962, 1.0]
def shirt_half(sg):
    R = []
    for v in SV:
        py = A(TOP) + (A(HEMJ) - A(TOP)) * v; r = ring(tab(py, S_HW), tab(py, S_FF), tab(py, S_FB), np.radians(PSI), 2.4, 0, Z(py)); r[-1, 0] = 0
        r[:, 1] += (r[:, 1] > 0) * bust(r[:, 0], py) + .22 * np.sin(np.arange(11) * 2.0) * ss(560, 670, py) * (np.arange(11) > 1); r[:, 0] *= sg
        r[0, 0] = 0; R.append(r)
    return A(R)
jr, jl = shirt_half(1), shirt_half(-1); shirt = np.concatenate([jr, jl[:, -2::-1]], 1)
def edge_blend(uq, q, a, b): return (1 - ss(a, b, np.abs(uq))) * (q < 0)         # 1 = pure back texture
def seam(c, d, w, l=.07):                                                      # dark seam with a light edge beside it; d, w in cm
    return c * (1 - .45 * G(d, 0, w) + l * 2 * (G(d, w * 2.6, w) + G(d, -w * 2.6, w)))[..., None]
def wrapnoise(sh, sx, sy):
    n = np.tile(rng.normal(0, 1, sh).astype(np.float32), (1, 3)); return cv2.GaussianBlur(n, (0, 0), sigmaX=sx, sigmaY=sy)[:, sh[1]:2 * sh[1]]
def rib_(u, n): return 1 + .17 * np.sin(u * 2 * np.pi * n)
def paint_shirt(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, S_HW); uq, q = wrapq(x, f, hw, tab(py, S_FF), tab(py, S_FB)); s = uq * hw; a_ = np.abs(s); fr = ss(-.2, .2, q); k = RES / 1024
    c = sample(TEE, CX + s / PX + 40 * (q < 0), np.minimum(py, 690))
    fold = wrapnoise(s.shape, 40 * k, 8 * k); fold = fold / fold.std() * (.5 + G(py, 520, 70) + .8 * G(py, 655, 20))
    pull = np.sin((py - 330 + a_ * 9) * .10) * G(a_, 11, 3) * G(py, 415, 50)                     # creases running from the armpits
    l = 1 + .09 * fold + .15 * pull + fr * (.20 * G(a_, 6, 3.6) * G(py, 362, 28) - .14 * G(py, 425, 22)) + (1 - fr) * (.20 * G(a_, 6.5, 3.5) * G(py, 345, 40) - .18 * G(s, 0, 2.4) * G(py, 490, 80)) - .22 * ss(.82, 1, np.abs(uq)) - .25 * G(py, 672, 5)
    band = ss(676, 678, py); l = l * (1 - band) + band * rib_(d['u'], 92); l = l * (1 - .40 * G(py, 677, 1.1))
    return (c * l[..., None] + 1.5) * (1 - .30 * ss(.988, 1, d['v']))[..., None]
add('Hoodie', shirt, (0, 352, 640, 672), paint_shirt, group=1)
DARK, DK2 = (960, 280, 1024, 316), (960, 316, 1024, 352)
def paint_lining(d): return A([13, 13, 14.]) + noise(d['x'].shape, 2, 2, 1.2)[..., None]
e = shirt[-1]; i1 = e * A([.965, .965, 1]); i2 = e * A([.93, .93, 1]) + A([0, 0, 3.0]); i1[[0, -1], 0] = i2[[0, -1], 0] = e[[0, -1], 0]
add('Hoodie', A([e, i1, i2]), DARK, paint_lining, inward=True, group=2)
# kangaroo pocket
G_ = []
for py, hw_ in ((566, 5.4), (590, 6.6), (618, 8.2), (640, 9.4), (674, 9.4)):
    G_.append([[X, float(jf(X, py)) + h, float(Z(py))] for X, h in [(-hw_, -.15)] + [(hw_ * k_, .42) for k_ in (-1, -.6, -.2, .2, .6, 1)] + [(hw_, -.15)]])
def paint_pocket(d):
    x, py = d['x'], d['py']; w_ = tab(py, [(566, 5.4), (640, 9.4), (674, 9.4)]); e = np.minimum(w_ - np.abs(x), (py - 566) * PX); c = sample(TEE, CX + x / PX, py - 90)
    l = 1.08 + .10 * noise(x.shape, 30 * RES / 1024, 7 * RES / 1024, 1) * .8 - .30 * ss(.25, 0, e) - .35 * G(e, .65, .07) - .35 * G(e, .95, .07) - .12 * ss(650, 674, py); return c * l[..., None] + 1.5
add('Hoodie', A(G_), (768, 144, 896, 280), paint_pocket, group=7, ref=A([0, 0, float(Z(620))]), uw=A([.5, 1, 1, 1, 1, 1, .5]))
# hood, worn up: one shell around the hair, open on the face, closed under the chin
hood = hair_rows([(8, 484, 506, 506, 530, -5.2, S_, O_, 2.6), (13, 466, 506, 506, 549, -8.0, S_, O_, 5.6), (22, 449, 506, 506, 566, -10.3, S_, O_, 8.2), (32, 439, 506, 506, 578, -11.4, S_, O_, 9.9), (42, 432, 506, 506, 586, -11.9, S_, O_, 10.7),
                  (50, 428, 480, 534, 591, -12.1, S_, (10.4, 10.4)), (62, 424, 455, 561, 597, -12.3, S_, (9.4, 9.4)), (80, 420, 441, 579, 603, -12.4, S_, (8.0, 8.0)), (105, 416, 433, 591, 609, -12.4, S_, (6.7, 6.7)), (135, 414, 429, 598, 614, -12.3, S_, (5.9, 5.9)),
                  (165, 414, 429, 601, 616, -12.2, S_, (5.6, 5.6)), (195, 417, 433, 600, 616, -12.0, S_, (5.8, 5.8)), (220, 422, 442, 595, 613, -11.6, S_, (6.2, 6.2)), (240, 427, 458, 587, 613, -11.3, S_, (6.7, 6.7)), (256, 429, 478, 575, 616, -11.3, S_, (7.4, 7.4)),
                  (270, 428, 503, 558, 620, -11.2, S_, (8.2, 8.2)), (284, 430, 526, 536, 620, -11.0, S_, (9.2, 9.2)), (296, 436, 528, 534, 616, -10.4, S_, (9.4, 9.4))])
tp = hood[0].copy(); tp[:, 0] = (507 - CX) * PX; tp[:, 1] = -1.2; tp[:, 2] = (CHIN - 5) * PX; hood = np.concatenate([tp[None], hood])
def paint_hood(d):
    x, f, py, u, v = d['x'], d['f'], d['py'], d['u'], d['v']; k = RES / 1024; sh = x.shape; c = sample(TEE, 420 + np.abs(u - .5) * 420, 330 + v * 290)
    fold = wrapnoise(sh, 16 * k, 12 * k); fold = fold / fold.std(); e = np.minimum(u, 1 - u) * 62            # cm from the front edge, roughly
    l = 1.04 + .10 * fold + .20 * G(py, 40, 26) * ss(-4, 4, f) - .22 * ss(215, 262, py) + .10 * np.sin(py * .16 + np.abs(x) * .7) * G(py, 235, 34) - .06 * G(py, 150, 60) * ss(0, -8, f)
    mid = np.abs(x - HCX); l = l * (1 - .38 * G(mid, 0, .13) * ((f < -3) | (py < 48)) * (py < 272))                                                                       # centre seam of the hood
    l = np.where(py > 46, l * (1 - .34 * G(e, 3.6, .22)) * (1 - .55 * ss(1.7, .6, e)), l); return c * np.clip(l, .2, 2)[..., None] + 1.5
add('Hoodie', hood + off, (384, 176, 768, 352), paint_hood, group=8, ref=A([HCX, 0, float(Z(140))]))
# ---- sleeves with rolled cuff, forearms, hands
SL = [(440, 314, 47, -1.6), (404, 322, 49, -1.7), (396, 335, 46.5, -1.8), (384, 362, 43.5, -2.0), (370, 396, 42, -2.1), (354, 432, 41, -2.2), (337, 466, 39.5, -2.1), (318, 498, 38, -1.9), (297, 529, 36, -1.5), (275, 558, 34, -1.0),
      (254, 586, 32, -.6), (236, 610, 30.5, -.2), (224, 626, 27, 0), (222, 628.7, 21.5, 0), (213, 640.5, 20, .3), (205, 651, 19.5, .4)]       # px, py, radius px, f
AR = [(220, 630, 13.8, .1), (211, 642, 12.8, .3), (203, 653, 12.8, .4), (198, 660, 13.2, .5)]
AX = [q_[:3] for q_ in AR]
def limb(T_, sg, dk, wob=0, first=False):
    C = A([[sg * (CX - x) * PX, f, float(Z(y))] for x, y, r, f in T_]); n = len(C); rows, frames = [], []
    a = np.linspace(0, 2 * np.pi, 11) + np.pi                                     # seam on the inner arm
    for i in range(n):
        T = unit(A([sg * 1., 0, -.05])) if i == 0 and first else unit(C[min(i + 1, n - 1)] - C[i]) if i == 0 else unit(C[i] - C[i - 1])
        e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2)
        if e1[0] * sg < 0: e1 = -e1                                                # outward / up
        r = T_[i][2] * PX; w = 1 + (wob if 4 <= i <= 11 else 0) * np.sin(a * 3 + i * 2); w[-1] = w[0]
        rows.append(C[i] + (np.cos(a) * r * w)[:, None] * e1 + (np.sin(a) * r * dk(i / (n - 1)) * w)[:, None] * e2); frames.append((C[i], T, e1, e2, r))
    return A(rows), frames
def paint_limb(T_, sg, L, ymin, cover, post, X_=None):
    Gp = A([[x, y] for x, y, _, _ in T_], float); X_ = X_ or [q_[:3] for q_ in T_]; Cp = A([q_[:2] for q_ in X_], float); rp = A([q_[2] for q_ in X_], float)
    if sg > 0: Cp[:, 0] = 1062 - Cp[:, 0]; Gp[:, 0] = 1062 - Gp[:, 0]                                          # measured mirror axis
    def fn(d):
        g, v, u = d['grid'], d['v'], d['u']; I = lambda q: np.interp(v, g.V, q)
        D = np.diff(Gp, axis=0); D = D / np.linalg.norm(D, axis=1, keepdims=True); D = np.concatenate([D, D[-1:]])
        cx, cy, r, tx, ty = I(Cp[:, 0]), I(Cp[:, 1]), I(rp), I(D[:, 0]), I(D[:, 1])
        l = np.hypot(tx, ty); s = np.where(ty * sg < 0, -1, 1); ox, oy = ty / l * s, -tx / l * s
        a = u * 2 * np.pi + np.pi; t = np.cos(a); uq = .62 * t + .38 * np.arcsin(np.clip(t, -1, 1)) / (np.pi / 2); back = np.sin(a) < 0
        c = sample(L, cx + ox * uq * r * cover, np.maximum(cy + oy * uq * r * cover, ymin)); return post(c, d, t, back, uq)
    return fn
def paint_sleeve(sg):
    def fn(d):
        u, v = d['u'], d['v']; V = d['grid'].V; a = u * 2 * np.pi + np.pi; k = RES / 1024; c = sample(TEE, 440 + 190 * u + 60 * (sg > 0), 360 + v * 290)
        fold = wrapnoise(v.shape, 22 * k, 5 * k); fold = fold / fold.std() * (.5 + G(v, V[7], .10) + 1.1 * G(v, V[12], .07))
        l = 1 + .10 * fold + .20 * np.cos(a) * ss(0, .2, v) - .25 * G(v, V[13], .012); cf = v > V[13]; l = np.where(cf, rib_(u, 22) * (1 + .12 * np.cos(a)), l)
        return (c * l[..., None] + 1.5) * (1 - .3 * ss(.988, 1, v))[..., None]
    return fn
def post_arm(c, d, t, back, uq): return c * (1 - .05 * back - 0 * d['v'])[..., None] + noise(t.shape, 3, 3, 1.2)[..., None]
HS = .98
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
            c = (c + s[..., None] * warm + pal[..., None] * A([5, -2, 0])) * (1 - .06 * ss(.28, .12, v))[..., None]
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
for sg in (-1, 1):
    pts = A([[sg * X, float(jf(sg * X, py)) + h, float(Z(py))] for X, py, h in ((2.6, 279, .9), (2.9, 292, .75), (3.1, 310, .42), (3.0, 330, .36), (3.2, 350, .34), (3.15, 362, .34))])
    add('Hoodie', tube(pts, [.20, .20, .20, .20, .20, .27], 4, A([0, 1., 0])), (896, 144, 912, 280), lambda d: np.where((d['v'] > .86)[..., None], A([120, 118, 112.]), A([168, 164, 156.]) * (1 + .12 * np.sin(d['v'] * 160 + d['u'] * 6))[..., None]), group=20 + sg)
def hand(sg, frame, idx):
    C, T = frame; o = C - T * .6; med = A([-sg * 1., 0, 0])
    u = unit(A([sg * .57, .05, -.82])); w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n                                                         # palm faces the thigh
    ph = lambda a, b, c: o + (u * a + w * b + n * c) * HS
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a, hw, th, cn in [(-1.2, 1.75, 1.45, 0), (.5, 2.1, 1.6, 0), (2.6, 2.9, 1.6, .1), (5.2, 3.5, 1.45, .12), (7.6, 3.65, 1.15, .05), (8.5, 3.3, .75, 0)]:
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
    S, fr = limb(SL, sg, lambda t: 1.06, .035, True); x0 = 640 + 192 * i
    add('Hoodie', S, (x0, 352, x0 + 192, 640), paint_sleeve(sg), group=10 + i)
    C, T = fr[-1][:2]; e = S[-1]
    add('Hoodie', A([e, C + (e - C) * .88 - T * .1, C + (e - C) * .80 - T * 1.2]), DARK, paint_lining, inward=True, group=12 + i)
    F_, fa = limb(AR, sg, lambda t: 1.0 + .22 * t); add('Arms', F_, (x0, 640, x0 + 192, 672), paint_limb(AR, sg, ARM, 520, .86, post_arm, AX), group=i)
    hand(sg, fa[-1][:2], 20 + i * 10)
    # bracelet (image-left) / metal watch (image-right), both real rings around the wrist
    C, T, e1, e2, r = fa[-3 if sg > 0 else -2]; a = np.linspace(0, 2 * np.pi, 13); hoop = lambda k, o, t: C + T * t + (np.cos(a) * (r + o))[:, None] * e1 + (np.sin(a) * (r * 1.18 + o))[:, None] * e2
    if sg < 0:
        add('Accessories', A([hoop(0, .05, -.28), hoop(0, .34, -.2), hoop(0, .34, .2), hoop(0, .05, .28)]), (256, 752, 320, 800),
            lambda d: (A([88, 70, 60.]) + 26 * np.sign(np.sin(d['u'] * 90 + d['v'] * 5))[..., None] * A([1, .85, .75])) * (1 - .35 * np.abs(d['v'] - .5))[..., None], group=1)
    elif False:      # the watch is covered by the sleeve
        add('Accessories', A([hoop(0, .05, -.95), hoop(0, .35, -.9), hoop(0, .35, .9), hoop(0, .05, .95)]), (256, 800, 320, 848),
            lambda d: A([96, 96, 93.]) * (1 + .22 * np.cos((d['v'] - .5) * 9) - .5 * (np.abs(np.sin(d['u'] * 44)) < .22) - .3 * G(np.abs(d['v'] - .5), .2, .03))[..., None], group=2)
        n_ = unit(e1 * .75 + e2 * .66); p_ = unit(np.cross(n_, T)); o = C + n_ * (r * 1.06 + .25); b_ = np.linspace(0, 2 * np.pi, 11); disc = lambda k, h: o + n_ * h + (np.cos(b_) * 1.5 * k)[:, None] * T + (np.sin(b_) * 1.5 * k)[:, None] * p_
        add('Accessories', A([disc(1, 0), disc(1, .55), disc(.8, .62), disc(.0, .58)]), (320, 752, 352, 784),
            lambda d: np.where((d['v'] > .62)[..., None], A([30, 32, 36.]) + 70 * ((np.abs(np.sin(d['u'] * 6 * np.pi)) < .2) & (d['v'] < .74))[..., None], A([118, 118, 114.])), group=3)

# ================================================================== BOXING SHORTS: hips (under the hoodie), then two wide legs that start on the very same crotch ring
KT = [(636, 14.4, 9.2, -9.9), (660, 15.1, 9.5, -10.9), (682, 15.6, 9.6, -11.8), (704, 15.95, 9.5, -12.3), (722, 16.15, 9.3, -12.4)]
K_ = lambda i: [(r[0], r[i]) for r in KT]
hp = np.linspace(0, np.pi, 11)
def hip_half(py, cl):
    r = ring(tab(py, K_(1)), tab(py, K_(2)), tab(py, K_(3)), hp, 2.45, 0, Z(py)); r[-1, 0] = 0
    r[:, 1] -= cl * (1.5 * G(r[:, 0], 0, 2.2) * (r[:, 1] > 0) - 2.4 * G(r[:, 0], 0, 2.6) * (r[:, 1] < 0)); return r          # crotch / seat crease
HR_ = [hip_half(py, cl) for py, cl in ((636, 0), (660, .05), (682, .25), (704, .55), (722, .9))]
HR_[-1][[0, -1], 2] = Z(A([727, 729])); hh = A(HR_)
hips = np.concatenate([hh, hh[:, -2::-1] * MIRROR], 1); hips = np.roll(hips[:, :-1], 10, 1); hips = np.concatenate([hips, hips[:, :1]], 1)      # seam at the back
RED, WHITE = A([150, 17, 22.]), A([186, 180, 172.])
SATN = cv2.GaussianBlur(np.random.default_rng(3).normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=8, sigmaY=42); SATN = SATN / SATN.std()
def satin(d, side, hem=None):
    """red satin with soft vertical folds; side = distance in cm from the middle of the outer leg"""
    sh = side.shape; k = RES / 1024; n = sample(SATN, CX + d['x'] / PX, d['py']) * ss(0, .6, np.abs(d['f'] + 1.5)) * np.where(d['f'] > -1.5, 1, -1)
    l = 1 + .17 * n + .05 * noise(sh, 5 * k, 3 * k, 1); st = ss(1.55, 1.45, np.abs(side)); c = RED * (1 - st)[..., None] + WHITE * st[..., None]; l = l * (1 - .30 * G(np.abs(side), 1.55, .09))
    if hem is not None: h_ = ss(1.5, 1.4, hem); c = c * (1 - h_)[..., None] + WHITE * h_[..., None]; l = l * (1 - .32 * G(hem, 1.5, .09) - .18 * G(hem, 1.15, .05) - .25 * ss(.2, 0, hem))
    return c * np.clip(l, .35, 1.6)[..., None]
def paint_hips(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, K_(1)); t_ = x / hw
    return satin(d, np.where(np.abs(t_) > .5, f + 1.55, 9)) * (1 - .25 * ss(712, 690, py))[..., None]
add('Shorts', hips, (0, 672, 384, 752), paint_hips, group=1)
# py, outer, inner (px from the body centre), front f, back f
LG = [(722, 135.5, 0, 9.3, -12.4), (744, 139, 4, 9.3, -12.0), (780, 145, 8.5, 9.4, -11.6), (830, 151, 13, 9.5, -11.1), (880, 156, 16, 9.6, -10.8), (918, 159, 17.5, 9.8, -10.7)]
ang = np.radians(np.r_[np.linspace(-52, 232, 11), 252, 270, 288, 308])
def leg(sg):
    r0 = HR_[-1]; m = np.stack([np.zeros(3), np.linspace(r0[-1, 1], r0[0, 1], 5)[1:-1], Z(A([733, 735, 733]))], -1); R = [np.concatenate([r0, m, r0[:1]])]
    for py, o, n, ff, fb in LG[1:]: r = ring((o - n) / 2 * PX, ff, fb, ang, 2.15, (o + n) / 2 * PX, Z(py)); r[-1] = r[0]; R.append(r)
    return A(R) * A([sg, 1, 1])
def paint_short(sg):
    def fn(d):
        x, f, py = d['x'] * sg, d['f'], d['py']; T = lambda i: tab(py, [(r[0], r[i]) for r in LG]); o, n = T(1) * PX, T(2) * PX; t_ = (x - (o + n) / 2) / ((o - n) / 2); q_ = (f - (T(3) + T(4)) / 2) / ((T(3) - T(4)) / 2)
        side = np.where(t_ > .25, f - (T(3) + T(4)) / 2, 9)
        hem = (1 - d['v']) * 23.5; return satin(d, side, hem) * (1 - .35 * ss(.1, -.9, t_) * ss(880, 780, py) * ss(722, 765, py) + .10 * G(q_, .9, .5) * G(py, 800, 50))[..., None]
    return fn
def paint_dark(d): return np.broadcast_to(A([40, 7, 9.]), d['P'].shape)
# bare legs: py, centre, half width (px), front f, back f
BL = [(820, 76, 59, 8.0, -8.9), (880, 80, 56, 7.7, -8.0), (940, 86, 50, 7.1, -6.8), (985, 91, 44.5, 6.6, -5.7), (1012, 94, 42.5, 6.6, -5.2), (1040, 97, 40, 5.7, -5.2), (1075, 100.5, 41.5, 5.1, -6.3), (1120, 106, 42, 4.7, -6.9), (1170, 113, 37.5, 4.3, -6.3), (1225, 121, 30.5, 3.8, -5.0), (1280, 129, 25.5, 3.4, -4.0), (1345, 136, 25.5, 3.6, -4.0), (1368, 138, 25.5, 3.8, -4.0)]
psl = np.linspace(-np.pi, np.pi, 15)
def column(T_, sg, gr=0): R = A([ring(hw * PX + gr, ff + gr, fb - gr, psl, 2.1, c_ * PX, Z(py)) for py, c_, hw, ff, fb in T_]); R[:, -1] = R[:, 0]; return R * A([sg, 1, 1])
leg_c = hand_c * A([.95, .93, .92])
def paint_bare(sg):
    def fn(d):
        x, f, py = d['x'] * sg, d['f'], d['py']; I = lambda i: np.interp(py, [r_[0] for r_ in BL], [r_[i] for r_ in BL]); t_ = np.clip((x / PX - I(1)) / I(2), -1, 1); fr = ss(-.25, .25, (f - (I(3) + I(4)) / 2) / 5); k = RES / 1024; sh = x.shape
        l = 1.03 - .20 * np.abs(t_) ** 2.6 - .10 * ss(0, -1, t_) - .38 * ss(935, 900, py) + fr * (.07 * G(py, 1004, 13) * G(t_, 0, .42) - .13 * G(py, 1027, 7) * G(t_, 0, .55) - .08 * G(np.abs(t_), .55, .13) * G(py, 1006, 16) - .06 * G(py, 980, 8) * G(t_, 0, .6) + .07 * G(t_, .06, .12) * G(py, 1150, 85))
        l = l + (1 - fr) * (-.11 * G(py, 1018, 5) * G(t_, 0, .7) - .07 * G(np.abs(t_), .5, .12) * G(py, 1012, 26) + .06 * G(np.abs(t_), .38, .25) * G(py, 1115, 45) - .05 * G(t_, 0, .12) * G(py, 1130, 45)); warm = (G(py, 1010, 20) * fr * G(t_, 0, .6))[..., None] * A([5, -2, -3.])
        return leg_c * l[..., None] + warm + (noise(sh, 5 * k, 5 * k, 1.8) + noise(sh, 1.2 * k, 1.2 * k, 1.2))[..., None]
    return fn
SK = [(1246, 124, 28.8, 3.65, -4.65), (1280, 129, 25.5, 3.4, -4.0), (1345, 136, 25.5, 3.6, -4.0), (1372, 138.5, 26, 3.9, -4.0)]
def paint_sock(d):
    v, u = d['v'], d['u']; l = 1 + .07 * np.sin(u * 2 * np.pi * 40) * (v < .55) + .05 * noise(v.shape, 10 * RES / 1024, 4 * RES / 1024, 1) - .25 * ss(.70, .95, v) - .20 * ss(.03, 0, v); c = np.where(((np.abs(v - .14) < .03) | (np.abs(v - .25) < .03))[..., None], RED, WHITE * 1.02); return c * l[..., None]
for i, sg in enumerate((-1, 1)):
    L = leg(sg); xo = np.abs(L[-1, :, 0]) / PX; L[-1, :, 2] = Z(918 - 13 * ss(128, 157, xo)); L[-1, -1] = L[-1, 0]                                   # hem rises to a small notch at the side
    add('Shorts', L, (448 + 288 * i, 672, 736 + 288 * i, 848), paint_short(sg), group=1)
    e = L[-1]; m = e.mean(0); add('Shorts', A([e, m + (e - m) * A([.96, .96, 1]), m + (e - m) * A([.86, .86, 1]) + A([0, 0, 5.])]), DK2, paint_dark, inward=True, group=3 + i)
    add('Legs', column(BL[:11], sg), (448 + 288 * i, 848, 736 + 288 * i, 1024), paint_bare(sg), group=1 + i)
    add('Socks', column(SK, sg, .22), (912, 144, 1024, 280), paint_sock, group=1 + i)

# ================================================================== SNEAKERS
# foot: f, half width, bottom z, top z
FT = [(-9.6, 2.6, .4, 6.6), (-9.1, 3.7, 0, 8.6), (-6, 4.1, 0, 9.8), (-2, 4.2, 0, 11.2), (2, 4.35, 0, 12.3), (4.5, 4.6, 0, 11.0), (7.5, 5.0, 0, 8.7), (10, 5.25, 0, 7.0), (12.8, 5.2, .1, 5.8), (15, 4.7, .4, 4.8), (16.4, 3.7, .8, 3.8), (17.1, 1.9, 1.3, 2.8)]
R = []
for f, w, b, t in FT:
    tp = ss(3, 10, f); h = [(0, b), (w * .93, b), (w, b + .8), (w * 1.0, b + (2.7 if t > 4 else (t - b) * .5)), (w * (.82 + .08 * tp), b + (t - b) * .68), (w * (.46 + .12 * tp), b + (t - b) * .95), (0, t)]
    R.append([(x, f, z) for x, z in h] + [(-x, f, z) for x, z in h[-2::-1]])
R = A(R, float); e0 = R[0].copy(); e0[:, 0] = 0; e0[:, 2] = 3.5; e1 = R[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 2; FOOT = np.concatenate([e0[None], R, e1[None]])
shoe_c = np.median(img[1395:1415, 360:405].reshape(-1, 3), 0)
def paint_foot(sg):
    def fn(d):
        L = d['grid'].dense(RES, P=FOOT)[1]; x, f, z = L['x'], L['f'], L['z']; k = RES / 1024; sh = x.shape; py = PY(z)
        cx = np.interp(py, [1345, 1370, 1400, 1435], [394, 389, 382, 381]); cx = cx if sg < 0 else 1066.5 - cx
        hwp = np.interp(py, [1345, 1370, 1400, 1425, 1440], [27, 35, 42, 43, 38]); lw = np.interp(f, *zip(*[(a, w) for a, w, _, _ in FT])); lx = np.clip(x / lw, -1, 1) * hwp * .93
        c = sample(SHOE, cx + lx, np.clip(py, 1346, 1437))
        sd = (ss(.80, .97, np.abs(x / lw)) * ss(9.5, 6.5, f))[..., None]; s_ = shoe_c * .90 + (noise(sh, 3 * k, 2 * k, 3) + noise(sh, 10 * k, 8 * k, 5))[..., None] * A([1.02, 1, .95])      # side panels: inferred
        s_ = s_ * (1 - .55 * ss(.1, -.1, np.abs(f - 1.8) - (z - 3.0) * .42) * ss(7.6, 7.4, z) * (z > 3.0))[..., None]      # dark side panel, as hinted on the reference
        s_ = s_ * (1 - .25 * G(f, -5.2, .12) * (z > 3) - .25 * G(z, 9.0, .12) * (f < -3))[..., None]
        s_ = np.where((z < 2.75)[..., None], shoe_c * .97 + noise(sh, 6 * k, 1 * k, 3)[..., None], s_); bk = ss(-7, -8.6, f)[..., None]; sd = np.maximum(sd, bk); c = c * (1 - sd) + s_ * sd
        c = c * (1 - .38 * G(z, 2.8, .13) * (f < 13))[..., None]; return np.where((z < .6)[..., None], A([52, 47, 43.]), c)
    return fn
CO = [(1337, 135.5, 27.2, 3.9, -4.4), (1335, 135.5, 30, 4.3, -4.8), (1345, 137, 33, 4.8, -5.7), (1360, 138.5, 35, 5.2, -6.8), (1378, 139.5, 35, 5.0, -7.6)]
def paint_co(d): v = d['v']; return (shoe_c * .95 + noise(v.shape, 4, 3, 4)[..., None]) * (1 - .45 * ss(.12, 0, v) - .28 * G(v, .42, .02) - .15 * ss(.7, 1, v))[..., None]
for i, sg in enumerate((-1, 1)): add('Shoes', column(CO, sg), (0, 752, 256, 800), paint_co, group=8 + i)
for i, sg in enumerate((-1, 1)):
    a = np.radians(8 * sg); x, f = FOOT[..., 0] * sg, FOOT[..., 1]
    add('Shoes', np.stack([x * np.cos(a) + f * np.sin(a) + sg * 16.6, -x * np.sin(a) + f * np.cos(a) - .4, FOOT[..., 2]], -1), (224 * i, 848, 224 + 224 * i, 1024), paint_foot(sg), group=4 + i, uw=A([.3] + [1] * 10 + [.3]))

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
for name in ['Head', 'Hair', 'Torso', 'Hoodie', 'Arms', 'Hands', 'Accessories', 'Shorts', 'Legs', 'Socks', 'Shoes']:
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
    meshes.append(dict(name='Ruth_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Ruth_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Ruth_PS2_V3', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_ruth_v3'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Ruth_Body'), mt('Ruth_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
