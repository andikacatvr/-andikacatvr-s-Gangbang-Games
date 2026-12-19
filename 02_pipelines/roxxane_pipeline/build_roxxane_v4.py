"""Roxxane V4 (V3 + face exactly as wide as the photo, fuller lower cheeks; the tee cut into a crop top). V3 = (V2 + face closer to the photo: hair no longer covers the right cheek, the face gets more atlas texels (sharper eyes/brows)). V2 = (closer to the photo: photo hairline over the forehead, chunky sneakers, hand/forearm/shoe tones matched to the photo, fuller hair ends). V1 notes: fitted brown V-neck tee with 3/4 sleeves, bare midriff, low-rise faded jeans (straight/boot cut), white low-top sneakers,
straight black hair past the shoulders with a centre part. Built on the Tifa grid pipeline (generic head bent onto the photo face, every part a grid of rings
painted from the photo), in Roxxane's own proportions (prep_roxxane.py only scales her into the 1080x1920 frame).
usage: build_roxxane.py Roxxane_fb.png mask.png out.glb [atlas_res]   (Roxxane_fb_face.png must be next to Roxxane_fb.png)
Work space: x = image right, f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, os, json, struct
import numpy as np, cv2
REF, MASK, OUT = sys.argv[1:4]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
BOT, CHIN = 1868, 264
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
RJ, RC, LC, FULL = ENV('RJ', 12), ENV('RC', 5), ENV('LC', -3), ENV('FULL', .45)       # V4: face edges fitted to the photo row by row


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
    f = f + FULL * G(ax, 4.4, 1.5) * G(z, 4.6, 1.9)                                               # V4: fuller lower cheeks (not gaunt)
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
# ================================================================== ROXXANE: regions measured on the reference (1080 x 1920, white background)
HCP = 572.5
FACEP = [(573, 95), (555, 98), (538, 108), (525, 125), (518, 145), (514, 170), (513, 195), (517, 220), (524, 240), (535, 253), (550, 262), (573, 266),
         (596, 262), (611, 253), (624, 240), (633, 222), (638, 200), (638, 178), (631, 150), (619, 125), (606, 108), (590, 98)]
NECKP = [(543, 256), (603, 256), (607, 290), (612, 330), (626, 374), (519, 374), (533, 330), (538, 290)]
skinlike = (lum > 70) & (R_ - B_ > 18)
me = erode(mask, 5)
hairm = me & (ys < 392) & ~poly(FACEP, 2) & ~poly(NECKP, 3) & (lum < 95) & ((ys < 300) | (R_ - B_ < 13)) & ((ys < 275) | (np.abs(xs - HCP) > 30))
HAIR = fill(hairm & (lum < 48) & (np.abs(R_ - B_) < 12), 1.0)                       # V2: fill only from true dark hair (the hairline's skin-coloured edge leaked onto the hair's front lip)
HAIR = np.where((hairm & (lum < 58) & (R_ - B_ < 12))[..., None], img, HAIR).astype(np.float32)
HAIRW = cv2.GaussianBlur(((hairm | (me & (ys < 96) & ~poly(FACEP, 0))) & (ys < 150)).astype(np.float32), (0, 0), 1.2)[..., None] * np.ones(3, np.float32)   # V2: where the photo shows hair above the brows
# fitted brown top (S_ = cloth surface per photo row: half width, front, back in cm)
S_HW = [(320, 5.0), (335, 6.2), (348, 9.0), (360, 12.0), (372, 13.3), (390, 13.5), (420, 13.0), (460, 12.6), (500, 12.2), (540, 11.5), (580, 10.9), (620, 10.4), (660, 10.7),
        (700, 11.6), (740, 12.6), (760, 13.0), (790, 13.5), (810, 13.8)]
S_FF = [(320, 1.6), (335, 2.8), (350, 4.4), (370, 6.0), (400, 7.4), (440, 8.6), (470, 9.0), (505, 8.6), (540, 7.2), (580, 6.3), (620, 6.1), (660, 6.5), (710, 7.2), (760, 7.6), (810, 7.8)]
S_FB = [(320, -7.2), (335, -8.0), (350, -8.6), (390, -9.2), (440, -9.4), (490, -8.8), (540, -7.4), (600, -6.6), (660, -7.2), (710, -8.2), (760, -8.6), (810, -9.0)]
bust = lambda x, py: .9 * (G(np.abs(x), 5.0, 2.6) - .5 * G(x, 0, 2.0)) * G(py, 470, 40)
torso_m = me & ~hairm & (np.abs(xs - HCP) < np.interp(ys, [q[0] for q in S_HW], [q[1] for q in S_HW]) / PX + 3) & (ys > 258) & ~poly(FACEP, 0)
waist_top = lambda dx: 762 + 32 * np.clip(1 - (np.asarray(dx, float) / 140) ** 2, 0, 1)        # low-rise jeans: the band dips in front
jeansm = me & (ys > waist_top(xs - HCP) + 2) & (ys < 1766) & (np.abs(xs - HCP) < 260)
FRONT = fill(torso_m & ~jeansm & ~hairm)
VSK = poly([(536, 255), (610, 255), (614, 330), (628, 372), (573, 415), (518, 372), (531, 330)])          # neck + V opening of the top
chest_c = np.median(img[torso_m & skinlike & VSK & (ys > 340) & ~hairm], 0)
hid = torso_m & ~jeansm & (hairm | (VSK & ~skinlike & (ys < 400)) | (~VSK & (ys < 400)))     # under the hair / hair shadows: clean skin in the V, clean shirt outside it
shirtm = torso_m & (lum < 95) & (R_ - B_ > 6) & (ys > 420) & (ys < 745)
shirt_c = np.median(img[shirtm], 0); print('shirt', shirt_c)
SH = fill(torso_m & ~VSK & ~hairm & ~jeansm & (ys > 432) & (ys < 745), 3.0)
SKF = fill(torso_m & VSK & ~hid & skinlike, 3.0)
FRONT = np.where((hid & VSK)[..., None], SKF, np.where(hid[..., None], SH, FRONT)).astype(np.float32)
va = cv2.GaussianBlur(VSK.astype(np.float32), (0, 0), 1.6)[..., None]; up_ = (ss(440, 405, ys) * torso_m)[..., None]       # smooth neckline edge, no hair shadow on the shoulders
FRONT = (up_ * (SKF * va + SH * (1 - va)) + (1 - up_) * FRONT).astype(np.float32)
FABRIC = splat([(470, 440, 530, 560), (615, 440, 675, 560), (480, 600, 540, 720), (605, 600, 665, 720)], 40, 3, src=fill(shirtm))
ARMS = fill(me & ~hairm & (np.abs(xs - HCP) > np.interp(ys, [q[0] for q in S_HW], [q[1] for q in S_HW]) / PX + 4) & (ys > 360) & (ys < 830))
JEANS = fill(jeansm)
def splat2(boxes, size, seed, src, yr, xr):
    """splat() over any rows/cols range (the jeans run the whole leg)"""
    r = np.random.default_rng(seed); out = np.zeros((H, W, 3), np.float32); h = size // 2
    t = np.minimum(np.arange(size) + .5, size - np.arange(size) - .5) / h; a = ss(0, .55, np.minimum(t[:, None], t[None]))[..., None]
    out[:] = np.mean([src[y0:y1, x0:x1].mean((0, 1)) for x0, y0, x1, y1 in boxes], 0)
    for cy in range(yr[0], yr[1], size // 2):
        for cx in range(xr[0], xr[1], size // 2):
            x0, y0, x1, y1 = boxes[r.integers(len(boxes))]; sx, sy = r.integers(x0, max(x1 - size, x0 + 1)), r.integers(y0, max(y1 - size, y0 + 1))
            p = src[sy:sy + size, sx:sx + size]; p = p[:, ::-1] if r.random() < .5 else p
            yy, xx = int(np.clip(cy + r.integers(-8, 9) - h, 0, H - size)), int(np.clip(cx + r.integers(-8, 9) - h, 0, W - size))
            out[yy:yy + size, xx:xx + size] = out[yy:yy + size, xx:xx + size] * (1 - a) + p * a
    return out * .7 + cv2.GaussianBlur(out, (0, 0), 30) * .3
JB = None and splat2([(420, 980, 520, 1300), (650, 980, 750, 1300), (380, 1350, 490, 1700), (680, 1350, 790, 1700), (430, 860, 540, 940), (610, 860, 720, 940)], 60, 5, JEANS, (740, 1800), (330, 830))
CU_S, CU_O, CU_T = .61, (308.0, 237.0), (572.0, 173.0)
cu = cv2.cvtColor(cv2.imread(REF.replace('.png', '_face.png')), cv2.COLOR_BGR2RGB).astype(np.float32); CHh, CWw = cu.shape[:2]
Mcu = np.float32([[1 / CU_S, 0, CU_O[0] - CU_T[0] / CU_S], [0, 1 / CU_S, CU_O[1] - CU_T[1] / CU_S]])
tocu = lambda m: cv2.warpAffine(m.astype(np.uint8), Mcu, (CWw, CHh), flags=cv2.INTER_NEAREST) > 0
def fill_cu(valid, soft=1.5):
    _, lab = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.nonzero(valid); lut = np.zeros((lab.max() + 1, 3), np.float32); lut[lab[yy, xx]] = cu[yy, xx]
    return CU(np.where(valid[..., None], cu, cv2.GaussianBlur(lut[lab], (0, 0), soft * 3)).astype(np.float32))
cR, cB = cu[..., 0], cu[..., 2]; cl = cu.mean(2); cskin = (cR - cB > 16) & (cl > 70)
feat = tocu(poly([(514, 132), (632, 132), (632, 236), (514, 236)]))                  # brows, eyes, nose, mouth: keep every pixel
FACE = fill_cu(tocu(poly(FACEP, -2)) & (cskin | feat))
SKIN = ENV('SKIN', 1.0)
skin_c = np.median(img[(ys > 200) & (ys < 228) & (((xs > 526) & (xs < 542)) | ((xs > 602) & (xs < 618))) & skinlike], 0) * SKIN
hand_c = np.median(img[me & (ys > 830) & (ys < 950) & ((xs < 262) | (xs > 884)) & skinlike], 0) * SKIN * .84                         # V2: photo hands are darker than V1's
arm_c = np.median(img[me & skinlike & (ys > 690) & (ys < 790) & (np.abs(xs - HCP) > 200)], 0) * SKIN
mid_c = np.median(img[me & skinlike & (ys > 772) & (ys < 790) & (np.abs(xs - HCP) < 60)], 0) * SKIN
prof = A([np.median(img[y, hairm[y]], 0) if hairm[y].sum() > 8 else [0, 0, 0] for y in range(44, 392)], np.float32)
prof[prof.sum(1) == 0] = np.median(prof[prof.sum(1) > 0], 0)
prof = np.maximum(cv2.blur(prof.reshape(-1, 1, 3), (1, 25)).reshape(-1, 3), A([16, 15, 15]))
hair_at = lambda py: np.stack([np.interp(py, np.arange(44, 392), prof[:, j]) for j in range(3)], -1)
print('colours skin', skin_c, 'hand', hand_c, 'arm', arm_c, 'mid', mid_c, 'hair', prof[10], prof[-1])

# ================================================================== HEAD: the generic head bent onto Roxxane's face
LM = A([(-1.6, 9.9, 553, 157), (1.6, 9.9, 591, 157), (-3.05, 10.15, 539, 156), (3.05, 10.15, 605, 156), (-4.5, 10.3, 524, 155), (4.5, 10.3, 621, 155),
        (0, 6.4, 571, 192), (-1.55, 6.0, 557, 196), (1.55, 6.0, 585, 196), (0, 5.35, 571, 201), (-1.4, 11.5, 555, 143), (1.4, 11.5, 589, 143),
        (-3.9, 12.1, 521, 140), (3.9, 12.1, 624, 140), (-2.5, 4.0, 552, 219), (2.5, 4.0, 593, 219), (0, 3.95, 572, 220), (0, 2.9, 572, 229), (0, 4.6, 572, 211),
        (0, .1, 573, 264.5), (-1.9, .6, 556, 261), (2.0, .6, 590, 261), (-4.2, 2.1, 536, 252), (4.4, 2.1, 609 + RJ, 252), (-6.1, 5.6, 521, 234), (6.1, 5.4, 624 + RJ, 234),
        (-6.6, 8.6, 513 - LC, 195), (6.6, 8.6, 632 + RC, 195), (0, 9.2, 572, 170), (0, 14, 572, 118), (0, 17.4, 572, 97), (-4.3, 14.6, 530, 115), (4.6, 14.6, 614, 115)], float)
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
    c = sample(FACE, HCP + x / PX, np.maximum(py, 95))
    side = (ss(3.4, .4, f) * ss(3.0, 5.5, np.abs(x)))[..., None];          # side tone only on the sides, not on the top of the forehead
    c = c * (1 - side) + (skin_c * .80 + noise(x.shape, 3, 3, 2)[..., None]) * side
    nk = sample(FRONT, HCP + x / PX * .9, np.clip(py, 270, 330)) * (1 - .45 * ss(0, -4.5, f))[..., None]
    k = ss(g.V[-6] + .002, g.V[-5], d['v'])[..., None]; c = c * (1 - k) + nk * k
    scalp = np.clip(ss(15.0, 15.15, z) + ss(-1.8, -3.4, f) * ss(1.0, 4.0, z), 0, 1)[..., None]
    fr_ = (ss(1.5, 4.0, f) * ss(15.0, 13.0, np.abs(x) * 2.2))[..., None]           # V2: front of the forehead = the photo itself (no straight scalp line)
    scalp = scalp * (1 - fr_)
    c0 = c; c = c * (1 - scalp) + hair_at(py) * .9 * scalp
    hw_ = sample(HAIRW, HCP + x / PX, np.clip(py, 44, 300))[..., :1] * ss(-1.0, 1.5, f)[..., None]       # V2: the photo's own hairline + centre part on the front of the head
    return c * (1 - hw_) + sample(HAIR, HCP + x / PX, np.clip(py, 44, 300)) * .82 * hw_
uw = np.ones(full.shape[1] - 1); uw[4:-4] = float(ENV('UWF', 2.8)); uw[:2] = uw[-2:] = .45
g_ = add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)
dv = np.linalg.norm(np.diff(g_.P, axis=0), axis=2).mean(1); dv[3:19] *= float(ENV('VWF', 1.8)); g_.V = np.r_[0, np.cumsum(dv)] / dv.sum()      # V3: the face rows (z 16.5..0) get more of the head's atlas rows
def paint_ear(d):
    u, v = d['u'], d['v']; a = u * 2 * np.pi; c = skin_c * .66 + noise(u.shape, 2, 2, 2)[..., None]
    s = 1 + .06 * G(v, .08, .1) - .16 * G(v, .34, .08) * ss(-.5, .3, np.cos(a) + .5 * np.sin(a)) - .38 * ss(.62, .9, v) * ss(.9, -.4, np.sin(a))
    return c * s[..., None]
a = np.linspace(0, 2 * np.pi, 11)
for i, sg in enumerate((-1, 1)):
    dv, nr = unit(A([sg * .56, -.83, 0])), unit(A([sg * .83, .56, 0])); o = A([sg * 6.75 * XS, HF - .15, HZ + (CHIN - 188) * PX]); R = []
    for rd, h in ((1, 0), (.98, .22), (.74, .12), (.4, -.1), (0, -.15)):
        lobe = 1 - .38 * ss(.1, -1, np.sin(a)); R.append(o + (np.cos(a) * 1.25 * rd * lobe)[:, None] * dv + (np.sin(a) * 1.7 * rd)[:, None] * A([0, -.12, 1]) + nr * h)
    add('Head', A(R), (384, 768, 448, 816), paint_ear, group=3 + i)

def push_out(P, margin, p=2.4):
    """move points that are inside the top (plus margin) out to it, radially from the body's centre line"""
    P = P.copy(); py = PY(P[..., 2]); hw, ff, fb = tab(py, S_HW) + margin, tab(py, S_FF) + margin, tab(py, S_FB) - margin
    fm, hd = (ff + fb) / 2, (ff - fb) / 2; r = (np.abs(P[..., 0]) / hw) ** p + (np.abs(P[..., 1] - fm) / hd) ** p; r = r ** (1 / p)
    k = np.where((r < 1) & (py > 300) & (py < 760), 1 / np.maximum(r, .3), 1.0)
    P[..., 0] *= k; P[..., 1] = fm + (P[..., 1] - fm) * k; return P

# ================================================================== HAIR: straight black hair, centre part, past the shoulders (front locks lie on the chest)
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
HROWS = [(52, 533, 572, 572, 621, -4.0, -.6, 0, 2.4), (62, 521, 572, 572, 632, -6.6, -.6, 0, 4.9), (75, 510, 572, 572, 641, -8.4, -.6, 0, 7.0), (88, 500, 572, 572, 648, -9.4, -.6, 0, 8.9),
         (100, 494, 547, 602, 655, -9.9, -.6, N_), (115, 488, 535, 613, 661, -10.3, -.6, N_), (135, 481, 525, 619, 667, -10.6, -.7, N_), (160, 475, 513, 636, 676, -10.7, -1.0, N_),
         (185, 470, 511, 638, 682, -10.7, -1.4, N_), (210, 468, 513, 634, 687, -10.6, -1.8, N_), (235, 468, 519, 627, 688, -10.4, -2.2, N_), (258, 472, 535, 610, 687, -10.2, -2.6, N_),
         (280, 478, 540, 606, 685, -10.0, -3.0, None, 1.4), (304, 472, 536, 610, 686, -10.2, -3.4, None, 1.0), (330, 463, 532, 614, 694, -11.0, -2.6, None, 2.2),
         (355, 463, 529, 618, 692, -11.7, -1.6, None, 4.2), (380, 474, 528, 619, 681, -12.2, -.8, None, 5.6)]     # V2: ends fan out at the back
up = hair_rows(HROWS)
top = up[0].copy(); top[:, 0] = 0; top[:, 1] = -.8; top[:, 2] = (CHIN - 44) * PX; up = np.concatenate([top[None], up])
off = A([0, HF, HZ]); HAIRP = up + off
HAIRP = np.where((PY(HAIRP[..., 2]) > 290)[..., None], push_out(HAIRP, 1.4), HAIRP)       # the ends lie on the shoulders and the chest
def paint_hair(tipamp, shade):
    def fn(d):
        sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.2, .11) + one(4, .12) + one(12, .10) + noise(sh, max(1.2 * k, .4), 40 * k, .10) + noise(sh, 5 * k, 26 * k, .07)
        px, py = HCP + d['x'] / PX, d['py']; base = hair_at(np.clip(py, 44, 391))
        base = base + (14 * G(py, 82, 22) + 8 * G(py, 150, 22))[..., None] * A([1, 1, 1.05])                         # glossy band on the crown
        c = base * np.clip(1 + .55 * st, .65, 1.35)[..., None] + st[..., None] * 2
        wf = ss(.8, 3.8, d['f'] - HF)[..., None]; c = c * (1 - shade * ss(.6, 1, v))[..., None]
        c = c * (1 - wf) + sample(HAIR, px, np.clip(py, 44, 388)) * wf; c = c * (1 - .25 * ss(-3, -8, d['f'] - HF))[..., None]
        e = np.cumsum(rng.uniform(.6, 1.5, 40)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, 39)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = rng.uniform(.0, .5, 40)[i]
        al = np.where(v <= (1 - tipamp * (ln + (1 - ln) * t ** 1.3))[None], 255, 0).astype(np.float32)
        return np.concatenate([np.clip(c, 4, 255), np.broadcast_to(al, sh)[..., None]], -1)
    return fn
add('Hair', HAIRP, (384, 0, 768, 352), paint_hair(.07, .08), mat=1, group=1)

# ================================================================== TOP: fitted brown V-neck crop top (V4), hem lip, bare midriff down into the jeans (one 'Torso' mesh)
nl = full[-1]; PSIT = np.linspace(-np.pi, np.pi, 33)
HEM = ENV('HEM', 652)                                                                     # V4: crop top, the hem sits well above the navel
hem_py = lambda x, f: np.where(f > 0, HEM - 6 * np.clip(x / 11.6, -1, 1) ** 2, HEM - 8.0) + 0 * x
def trow(py, grow, hem=None):
    """one ring of the top/body; py may be a scalar or, for hem rows, relative to the hem (hem = offset)"""
    py0 = 700 if hem is not None else py
    r = ring(tab(py0, S_HW) + grow, tab(py0, S_FF) + grow, tab(py0, S_FB) - grow, PSIT, 2.3 if py0 > 372 else 2.1, 0, 0.)
    if hem is not None:
        p = hem_py(r[:, 0], r[:, 1]) + hem; r = ring(tab(p, S_HW) + grow, tab(p, S_FF) + grow, tab(p, S_FB) - grow, PSIT, 2.3, 0, 0.)
        r[:, 2] = Z(hem_py(r[:, 0], r[:, 1]) + hem)
    else: p = np.full(len(r), float(py)); r[:, 2] = Z(py)
    r[:, 1] += (r[:, 1] > 0) * bust(r[:, 0], p); return r
nlr = ring(float(nl[:, 0].max()), float(nl[:, 1].max()), float(nl[:, 1].min()), PSIT, 2.1, 0, float(nl[:, 2].mean()))
TR = [nlr] + [trow(py, .25) for py in (335, 348, 360, 374, 392, 415, 445, 475, 505, 540, 580, 612) if py < HEM - 22] + \
     [trow(None, .30, -14), trow(None, .32, -3), trow(None, .32, 0), trow(None, -.05, .5), trow(None, -.15, 6)] + \
     [trow(None, -.2, o) for o in np.arange(22, 812 - HEM + 1, 26)]                            # bare midriff down into the jeans
torso = A(TR)
BNECK = 340
def paint_top(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, S_HW); uq, q = wrapq(x, f, hw, tab(py, S_FF), tab(py, S_FB))
    fr = sample(FRONT, HCP + x / PX * .985, np.clip(py, 262, 800)); s = uq * hw; hb = hem_py(x, f)
    bk = sample(FABRIC, CX + s / PX, np.clip(py, 330, 999)) * .5 + shirt_c * (.5 + .05 * noise(x.shape, 6, .6, 1))[..., None]
    bk = bk * (.95 + .08 * G(py, 430, 40) - .12 * ss(.75, 1, np.abs(uq)))[..., None]
    bk = np.where((py < BNECK + 3 * (s / 6) ** 2)[..., None], skin_c * .9, bk)
    k = ((1 - ss(.82, .98, np.abs(uq))) * (q < 0))[..., None]; c = fr * (1 - k) + bk * k
    sk = mid_c * .97 * (1 - .13 * ss(.5, 1, np.abs(uq)) - .05 * (q < 0))[..., None] + noise(x.shape, 4, 4, 1.5)[..., None]       # V4: bare midriff, front and back
    nav = np.exp(-(x / .38) ** 2 - ((py - 742) / 6.0) ** 2) * (q > 0); rim = np.exp(-(x / .55) ** 2 - ((py - 735) / 3.0) ** 2) * (q > 0)
    ab = G(x, 0, .5) * ss(hb + 12, hb + 30, py) * ss(735, 715, py) * (q > 0)                     # faint centre line above the navel
    sk = sk * (1 - .45 * nav - .06 * ab + .05 * rim)[..., None]
    sk = sk * (1 - .20 * G(py, hb + 3, 5))[..., None]                                            # soft shadow under the hem
    c = np.where((py > hb + .3)[..., None], sk, c)
    hemband = G(py, hb - 2.5, 1.6) * (py < hb + .3); return c * (1 - .18 * hemband)[..., None]
add('Torso', torso, (0, 352, 640, 672), paint_top, uw=np.ones(len(PSIT) - 1))

# ---- arms: 3/4 sleeve with a hem lip, bare forearm, wrist (one tube per arm, 'Shirt' so the rig takes it as the arm)
SLY = [372, 392, 420, 455, 490, 530, 570, 610, 640, 650, 653, 670, 700, 740, 780, 808]
SLX = [118, 138, 152, 163, 177, 196, 213, 233, 246, 252, 253, 262, 281, 303, 327, 343]
SLR = [24, 38, 42, 41, 40, 39, 38, 37.5, 37.5, 37.5, 33.5, 33, 31.5, 28.5, 24.5, 21.5]
SLF = [-1.3, -1.4, -1.5, -1.6, -1.7, -1.8, -1.8, -1.7, -1.5, -1.5, -1.5, -1.4, -1.2, -.8, -.4, -.2]
SL = list(zip(SLX, SLY, SLR, SLF)); SLEEVE_END = 651.5
def runs(y, lo=0, hi=None):
    hi = W if hi is None else hi; w_ = np.flatnonzero(mask[int(y), lo:hi]) + lo
    if not len(w_): return []
    b = np.flatnonzero(np.diff(w_) > 1); return list(zip(np.r_[w_[0], w_[b + 1]], np.r_[w_[b], w_[-1]]))
def armcentre(y, sg):
    if y < 500: return HCP + sg * SLX[SLY.index(y)]
    r = runs(y); q = r[0] if sg < 0 else r[-1]; return (q[0] + q[1]) / 2
CPL = A([[armcentre(y, -1), y] for y in SLY]); CPR = A([[armcentre(y, 1), y] for y in SLY])
def sleeve(sg):
    C = A([[sg * xo * PX, f, float(Z(y))] for xo, y, r, f in SL]); n = len(C); rows, frames = [], []
    a = np.linspace(0, 2 * np.pi, 11) + np.pi
    for i in range(n):
        T = unit(A([sg * .8, 0, -1.])) if i == 0 else unit(C[min(i + 1, n - 1)] - C[i - 1])
        e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2)
        if e1[0] * sg < 0: e1 = -e1
        r = SL[i][2] * PX; w = 1 + (.025 if 4 <= i <= 8 else 0) * np.sin(a * 3 + i * 2); w[-1] = w[0]
        rows.append(C[i] + (np.cos(a) * r * w)[:, None] * e1 + (np.sin(a) * r * 1.06 * w)[:, None] * e2); frames.append((C[i], T, e1, e2))
    return A(rows), frames
def paint_arm(sg):
    Cp = (CPR if sg > 0 else CPL).astype(float); rp = A(SLR, float); sy = A(SLY, float)
    def fn(d):
        g, v, u = d['grid'], d['v'], d['u']; I = lambda q: np.interp(v, g.V, q)
        cx, cy, r, tx, ty = I(Cp[:, 0]), I(Cp[:, 1]), I(rp), I(np.gradient(Cp[:, 0])), I(np.gradient(Cp[:, 1]))
        l = np.hypot(tx, ty); s = np.where(ty * (sg if sg > 0 else -1) < 0, -1, 1); ox, oy = ty / l * s, -tx / l * s
        a = u * 2 * np.pi + np.pi; t = np.cos(a); uq = .62 * t + .38 * np.arcsin(np.clip(t, -1, 1)) / (np.pi / 2); back = np.sin(a) < 0
        c = sample(ARMS, cx + ox * uq * r * .85, np.clip(cy + oy * uq * r * .85, 360, 815))
        rowy = I(sy); bare = rowy > SLEEVE_END
        c = np.where(bare[..., None], (c * .55 + arm_c * .45) * .91, c)                               # forearm: photo shading over one even skin tone
        c = c * (1 - .22 * G(rowy, SLEEVE_END - 4, 3) * ~bare)[..., None]                    # stitched sleeve hem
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
def hand(sg, frame, idx):
    C, T = frame; o = C + T * .4 + A([sg * .35, 0, .2]); med = A([-sg * 1., 0, 0])
    u = unit(A([sg * .30, .05, -.95])); w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n
    ph = lambda a, b, c: o + (u * a + w * b + n * c) * HS
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a, hw, th, cn in [(-2.2, 1.7, 1.45, 0), (.3, 2.15, 1.6, 0), (2.6, 2.8, 1.55, .1), (5.2, 3.35, 1.4, .12), (7.6, 3.5, 1.1, .05), (8.5, 3.15, .72, 0)]:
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
DARK, DK2 = (960, 280, 1024, 316), (960, 316, 1024, 352)
def paint_lining(d): return A([46, 36, 30.]) + noise(d['x'].shape, 2, 2, 1.5)[..., None]
for i, sg in enumerate((-1, 1)):
    S, fr = sleeve(sg); x0 = 640 + 192 * i
    add('Shirt', S, (x0, 352, x0 + 192, 672), paint_arm(sg), group=10 + i)
    C, T, e1, e2 = fr[-1]
    hand(sg, (C + T * .6, T), 20 + i * 10)

# ================================================================== JEANS: low-rise, faded blue, straight/boot cut, hem over the sneakers
def body_hw(y):
    r = [q for q in runs(y) if q[1] - q[0] > 60 and q[0] < CX < q[1]]; return ((r[0][1] - r[0][0]) / 2 * PX) if r else None
KT = [(762, 13.2, 7.7, -8.7), (790, 13.7, 7.9, -9.2), (830, 14.4, 8.3, -10.0), (870, 15.3, 8.5, -10.6), (910, 15.8, 8.4, -10.6), (955, 15.8, 7.8, -9.8), (972, 15.0, 7.0, -9.0)]
print('hip hw', [round(k[1], 2) for k in KT])
KT_ = lambda i: [(r[0], r[i]) for r in KT]
PSIJ = np.linspace(-np.pi, np.pi, 33)
def jrow(py, grow=0., top=False):
    r = ring(tab(700, KT_(1)), 1, -1, PSIJ, 2.3)
    p = (waist_top(r[:, 0] / PX) * (r[:, 1] > 0) + 768 * (r[:, 1] <= 0)) if top else np.full(len(r), float(py))      # band dips in front, level at the back
    if top: p = p + py
    r = np.stack([ring(tab(pp, KT_(1)) + grow, tab(pp, KT_(2)) + grow, tab(pp, KT_(3)) - grow, PSIJ[k:k + 1], 2.3)[0] for k, pp in enumerate(p)])
    r[:, 2] = Z(p); return r
pel = A([jrow(0, -.25, True), jrow(-.5, .15, True), jrow(4, .2, True), jrow(9, .08, True), jrow(830), jrow(870), jrow(910), jrow(950), jrow(972)])
def paint_jeans_hip(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, KT_(1)); uq, q = wrapq(x, f, hw, tab(py, KT_(2)), tab(py, KT_(3))); s = uq * hw
    fr = sample(JEANS, HCP + x / PX * .97, np.clip(py, 765, 955)); bk = cv2.GaussianBlur(np.ascontiguousarray(sample(JEANS, HCP + x / PX * .97, np.clip(py, 765, 972))), (0, 0), 5) * .9      # blurred front (no fly, no front pockets) = same wash as the leg backs
    yoke = G(py, 800 + 22 * (1 - np.clip(np.abs(s) / 13, 0, 1)), 1.4)
    pk = (np.abs(np.abs(s) - 6.2) < 3.3) & (py > 826) & (py < 905)
    pe = pk & ((np.abs(np.abs(np.abs(s) - 6.2) - 3.05) < .25) | (np.abs(py - 829) < 2.2) | (py > 900))
    bk = bk * (1 - .30 * yoke - .38 * pe - .06 * pk)[..., None] + (10 * pe)[..., None]
    k = ((1 - ss(.80, .98, np.abs(uq))) * (q < 0))[..., None]; c = fr * (1 - k) + bk * k
    band = ss(.5, 0, d['v'] * 8); return c * (1 - .15 * band)[..., None]
add('Jeans', pel, (0, 672, 384, 848), paint_jeans_hip, group=1, uw=np.ones(len(PSIJ) - 1))
e = pel[-1]; m = e.mean(0); add('Jeans', A([e, m + (e - m) * .7 + A([0, 0, 2.5]), np.tile(m + A([0, 0, 5.0]), (len(e), 1))]), DK2,
                               lambda d: np.broadcast_to(A([44, 50, 60.]), d['P'].shape), inward=True, group=2)
LE = np.zeros((2, H, 2))                                                      # each leg's (outer, inner) photo edges
for y in range(900, H):
    r = [q for q in runs(y) if q[1] - q[0] > 30 and abs((q[0] + q[1]) / 2 - CX) < 260]
    l_ = [q for q in r if (q[0] + q[1]) / 2 < CX]; r_ = [q for q in r if (q[0] + q[1]) / 2 > CX]
    if y > 962 and l_ and r_: LE[0, y] = (l_[0][0], min(l_[-1][1], CX - 4)); LE[1, y] = (r_[-1][1], max(r_[0][0], CX + 4))
    elif y > 962: LE[:, y] = LE[:, y - 1]
for y in range(962, 899, -1): LE[:, y] = LE[:, 963]
LE[:, 1758:] = LE[:, 1750:1751]                                                   # below the hem the outline is the shoe
for j in range(2):
    for c_ in range(2): LE[j, :, c_] = cv2.blur(LE[j, :, c_].reshape(-1, 1), (1, 21)).ravel()
def avg_edges(y):
    y = int(y); lo, li = LE[0, y]; ro, ri = LE[1, y]; return ((CX - lo) + (ro - CX)) / 2, ((CX - li) + (ri - CX)) / 2
LGD = [(948, 6.4, -7.2, -.4), (975, 7.6, -8.2, -.4), (1000, 7.6, -8.2, -.4), (1100, 6.8, -7.2, -.3), (1200, 6.0, -6.3, -.1), (1300, 5.5, -5.8, .2), (1400, 5.4, -6.0, .2), (1500, 5.5, -6.4, .2),
       (1600, 5.7, -6.9, .3), (1700, 5.9, -7.5, .4), (1752, 6.3, -8.3, .5)]
LY = [948, 975, 1000, 1050, 1100, 1150, 1200, 1250, 1300, 1350, 1400, 1450, 1500, 1550, 1600, 1650, 1700, 1728, 1752]                       # V2: hem a bit higher, the sneakers show like in the photo
def legrings(sg, rows, dep, ang, p=2.15, grow=0.0):
    R = []
    for y in rows:
        o, n = avg_edges(max(y, 965)); hw = (o - n) / 2 * PX + grow; cx = (o + n) / 2 * PX
        if y < 980: hw += .15 if y > 960 else -.7                        # top ring hidden in the hips, the next one just covers their bottom edge
        ff, fb, fc = tab(y, [(r_[0], r_[1]) for r_ in dep]), tab(y, [(r_[0], r_[2]) for r_ in dep]), tab(y, [(r_[0], r_[3]) for r_ in dep])
        r = ring(hw, ff + fc + grow, fb + fc - grow, ang, p, cx, Z(y)); r[-1] = r[0]; R.append(r)
    return A(R) * A([sg, 1, 1])
LA = np.radians(np.r_[np.linspace(-180, 180, 17)])
def paint_jeans_leg(sg):
    j = int(sg > 0); E = LE[j]
    def fn(d):
        x, f, py = d['x'] * sg, d['f'], np.clip(d['py'], 966, 1738); I = lambda c: np.interp(py, np.arange(H), E[:, c])
        o, n = np.abs(CX - I(0)) * PX, np.abs(CX - I(1)) * PX
        uq, q = wrapq(x - (o + n) / 2, f - .0, (o - n) / 2, 5.5, -6.5, .40)
        mid = (I(0) + I(1)) / 2; hw = (I(0) - I(1)) / 2
        c = sample(JEANS, mid + uq * hw * .93, py); bk = cv2.GaussianBlur(np.ascontiguousarray(sample(JEANS, mid + uq * hw * .9, py + 7)), (0, 0), 1.2) * .9
        k = ((1 - ss(.70, .95, np.abs(uq))) * (q < 0))[..., None]; c = c * (1 - k) + bk * k
        sd = G(np.abs(uq), 1.0, .07) * (q < 0.2)                                              # side seams
        c = c * (1 - .18 * ss(.85, 1, np.abs(uq)) * (q < .3) - .12 * sd)[..., None]
        hem = G(d['py'], 1746, 3); return c * (1 - .25 * hem)[..., None] 
    return fn
for i, sg in enumerate((-1, 1)):
    Lg = legrings(sg, LY, LGD, LA, 2.15, 0.); add('Jeans', Lg, (768 + 128 * i, 672, 896 + 128 * i, 1024), paint_jeans_leg(sg), group=3 + i)
    e = Lg[-1]; m = e.mean(0); add('Jeans', A([e, m + (e - m) * .93 + A([0, 0, .6]), m + (e - m) * .86 + A([0, 0, 3.0])]), DK2,
                                   lambda d: np.broadcast_to(A([44, 50, 60.]), d['P'].shape), inward=True, group=5 + i)

# ================================================================== SNEAKERS: white low-tops, chunky cupsole, laces
shoe_c = np.median(img[me & (ys > 1790) & (ys < 1840) & (lum > 140)], 0) * .84; print('shoe', shoe_c)
FT = [(-8.4, 3.4, 0, 8.0), (-8.0, 4.3, 0, 9.6), (-6, 4.8, 0, 10.0), (-3.5, 4.9, 0, 10.2), (0, 5.0, 0, 10.6), (3, 5.2, 0, 10.0), (6, 5.4, 0, 9.0), (9, 5.5, 0, 7.9), (12, 5.4, 0, 6.9),
      (14.5, 5.1, .1, 6.1), (16.3, 4.6, .3, 5.3), (17.6, 3.8, .6, 4.6), (18.3, 2.4, 1.0, 3.8)]          # V2: chunky court sneaker, tall toe box
R = []
for f_, w_, b, t in FT:
    S_ = min(2.9, (t - b) * .5)
    h = [(0, b), (w_ * .96, b), (w_ * 1.05, b + .4 * S_), (w_ * 1.05, b + S_), (w_ * .93, b + S_ + (t - b - S_) * .5), (w_ * .55, b + (t - b) * .94), (0, t)]
    R.append([(x_, f_, z_) for x_, z_ in h] + [(-x_, f_, z_) for x_, z_ in h[-2::-1]])
R = A(R, float); e0 = R[0].copy(); e0[:, 0] = 0; e0[:, 2] = 4.0; e1 = R[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 2.0; FOOT = np.concatenate([e0[None], R, e1[None]])
SOLE = lambda f: np.interp(f, [q[0] for q in FT], [min(2.9, (q[3] - q[2]) * .5) + q[2] for q in FT])
def paint_sneaker(sg):
    def fn(d):
        L = d['grid'].dense(RES, P=FOOT)[1]; x, f, z = L['x'], L['f'], L['z']; k = RES / 1024; sh = x.shape
        c = np.broadcast_to(shoe_c * 1.04, sh + (3,)) + (noise(sh, 3 * k, 3 * k, 3) + noise(sh, 9 * k, 9 * k, 2.5))[..., None]
        st = SOLE(f); sole = z < st
        c = np.where(sole[..., None], A([206, 204, 198.]) * (1 - .10 * ss(st - .9, st - .1, z))[..., None] + noise(sh, 6 * k, 1 * k, 2)[..., None], c)
        c = c * (1 - .35 * G(z, st, .12) - .30 * G(z, .9, .3))[..., None]                                           # sole seam, ground line
        c = np.where((z < .75)[..., None], A([78, 76, 74.]) + noise(sh, 4 * k, 1 * k, 2)[..., None], c)     # V2: dark outsole edge
        toe = (f > 12.2) & ~sole; c = c * (1 - .16 * G(f, 12.2, .25) * ~sole)[..., None]                              # toe cap stitch
        c = c * (1 - .14 * (G(np.abs(x), 3.3, .2) * (f > -1) * (f < 11) * (z > st + 1)))[..., None]                  # quarter panel stitching
        lace = (np.abs(x) < 1.9) & (f > -.5) & (f < 10.5) & (z > st + 3.4)
        cross = np.abs(np.mod(f - x * .8 * np.sign(np.mod(np.floor(f / 1.5), 2) - .5), 1.5) - .75) < .28
        c = np.where((lace & cross)[..., None], c * .88 + 8, c); c = np.where((lace & ~cross)[..., None], c * .80, c)
        eye = (np.abs(np.abs(x) - 2.2) < .3) & (np.abs(np.mod(f, 1.5) - .75) < .3) & (f > -.5) & (f < 10.5) & (z > st + 3.0)
        c = np.where(eye[..., None], A([120, 118, 115.]), c)
        heel = (f < -7.2) & (z > st) & (np.abs(x) < 1.4); c = np.where(heel[..., None], c * .9, c)
        return c
    return fn
for i, sg in enumerate((-1, 1)):
    yb = 1805; o, n = avg_edges(1750); xc = (o + n) / 2 * PX; a = np.radians(8 * sg); x_, f_ = FOOT[..., 0] * sg, FOOT[..., 1]
    add('Sneakers', np.stack([x_ * np.cos(a) + f_ * np.sin(a) + sg * xc, -x_ * np.sin(a) + f_ * np.cos(a) + .4, FOOT[..., 2]], -1), (192 * i, 848, 192 + 192 * i, 1024), paint_sneaker(sg),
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
for name in ['Head', 'Hair', 'Torso', 'Shirt', 'Hands', 'Jeans', 'Sneakers']:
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
    meshes.append(dict(name='Roxxane_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Roxxane_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Roxxane_PS2_V4', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_roxxane_v4'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Roxxane_Body'), mt('Roxxane_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')

