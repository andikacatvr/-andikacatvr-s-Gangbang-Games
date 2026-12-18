"""Nina V5 (V4 with the jacket open again in a narrow V, but no top under it: skin chest, no white tank, no black inner layer).
Nina V4 (V3 + jacket zipped up to the collar: no white tank, skin 8% lighter, freckles on cheeks and nose).
Nina V2 (V1 + fixed jacket: tight stand collar, narrow V, higher shoulders, slimmer sleeves/cuffs, slimmer body from the side, jaw shadow).
Nina V1: built with the Beatrix V8 pipeline (same outfit: black track jacket, white tank, wide khaki trousers, chunky black sneakers).
The input is Nina_fb.png from prep_nina.py: Nina placed in the pipeline frame and remapped vertically onto its layout (VMAP);
at export every vertex is mapped back with the inverse, so the model has Nina's own proportions (head, jacket length, legs).
usage: build_nina.py Nina_fb.png mask.png out.glb [atlas_res]   (Nina_fb_face.png must be next to Nina_fb.png)
Work space: x = image right, f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, json, struct
import numpy as np, cv2
REF, MASK, OUT = sys.argv[1:4]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
BOT, CHIN = 1868, 286
PX = 169.85 / (BOT - 44); CX = 576.5   # same height as the rest of the cast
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
# ================================================================== BEATRIX: regions measured on the reference (1080 x 1920, white background)
HCP = 573.0                                                                       # face centre (the head is modelled on the body axis)
ZX = 575.0                                                                        # the zip line of the jacket
img0 = img.copy()
# the reference's brand marks are left out: the chest logo is painted over, the sleeve stripes are removed and drawn back as two plain stripes
logo = (xs > 636) & (xs < 712) & (ys > 416) & (ys < 486) & (lum > 70)
strp = (((xs < 470) & (ys > 330) & (ys < 878)) | ((xs > 682) & (ys > 330) & (ys < 885)) & ~((ys > 400) & (ys < 512) & (xs < 630))) & (lum > 105) & mask & ~((ys > 860) & (lum > 120) & (R_ - B_ > 20))
BRAND = cv2.dilate((logo | strp).astype(np.uint8), ker(11)) > 0                 # left out of the jacket layer: fill() extends the black fabric over them
FACEP = [(522, 98), (507, 135), (503, 176), (507, 210), (512, 240), (518, 262), (532, 274), (548, 283), (578, 288), (600, 282), (616, 272), (626, 262), (632, 245), (636, 210), (636, 176), (631, 138), (615, 104), (590, 94), (566, 96), (545, 95)]
NECKP = [(518, 272), (626, 272), (624, 318), (637, 345), (628, 380), (618, 404), (538, 406), (530, 380), (513, 345), (520, 318)]
TANK = [(538, 406), (616, 404), (608, 440), (596, 475), (578, 505), (566, 470), (552, 435)]
skinlike = (lum > 70) & (R_ - B_ > 22)
armL = (xs < 432) & (ys > 590); armR = (xs > 722) & (ys > 590); arm = armL | armR
hairm = me & (ys < 300) & ~poly(FACEP, 2) & ~poly(NECKP, 2) & ~(skinlike & (ys > 240)) | (me & (ys < 92))
JACKET = fill(erode(mask, 9) & ~BRAND & ~cv2.dilate((skinlike & (ys < 520) & (np.abs(xs - ZX) < 110)).astype(np.uint8), ker(9)).astype(bool) & (ys > 296) & ~poly(NECKP, 3) & ~poly(TANK, 3) & ~hairm & (ys < 768) & ~cv2.dilate((skinlike & arm).astype(np.uint8), ker(7)).astype(bool) & np.where(armL, ys < 876, np.where(armR, ys < 884, True)))
FABRIC = splat([(455, 560, 560, 700), (610, 540, 700, 700), (470, 600, 560, 690), (620, 600, 700, 690)], 58, 3, src=JACKET)
PANTS = fill(me & (ys > 772) & (ys < 1786) & ~((ys < 1045) & ((xs < 305) | (xs > 828))))
PANTSB = splat([(400, 850, 520, 1000), (620, 850, 740, 1000), (390, 1150, 500, 1350), (600, 1150, 720, 1350)], 66, 4, src=PANTS)
HAIR = fill(hairm, 1.0)
prof = A([np.median(img[y, hairm[y]], 0) if hairm[y].sum() > 8 else [0, 0, 0] for y in range(44, 300)], np.float32)
prof = np.maximum(cv2.blur(prof.reshape(-1, 1, 3), (1, 25)).reshape(-1, 3), A([30, 26, 24]))
hair_at = lambda py: np.stack([np.interp(py, np.arange(44, 300), prof[:, j]) for j in range(3)], -1)
PALE = cv2.dilate(((xs > 600) & (ys > 230) & (lum > 160) & (R_ - B_ < 60)).astype(np.uint8), ker(5)) > 0          # white background seen between the jaw and a strand
FACE = fill(poly(FACEP, -2) & me & ~((np.abs(xs - HCP) > 40) & (ys > 150) & (R_ - B_ < 40)) & ~PALE, 1.0)          # without the grey strand crossing the right jaw
NECKFB = fill(poly(NECKP, -3) & me & skinlike & ~PALE); NECK = NECKFB; TANKC = fill(poly(TANK, -3)); TM = cv2.GaussianBlur(poly(TANK, 0).astype(np.float32), (0, 0), 2)
# ---- the face close-up (much sharper than the full-body photo): face, neck and front hair are painted from it
CUP = REF.replace('.png', '_face.png')
cu = cv2.cvtColor(cv2.imread(CUP), cv2.COLOR_BGR2RGB).astype(np.float32); CH, CW = cu.shape[:2]
Mcu = np.float32([[1 / CU_S, 0, CU_O[0] - CU_T[0] / CU_S], [0, 1 / CU_S, CU_O[1] - CU_T[1] / CU_S]])
tocu = lambda m: cv2.warpAffine(m.astype(np.uint8), Mcu, (CW, CH), flags=cv2.INTER_NEAREST) > 0
cR, cB = cu[..., 0], cu[..., 2]; cl = cu.mean(2); cskin = (cR - cB > 22) & (cR > 90)
cyy, cxx = np.mgrid[0:CH, 0:CW]
fbs = np.median(img[(ys > 195) & (ys < 235) & (((xs > 515) & (xs < 535)) | ((xs > 615) & (xs < 630)))], 0)            # same cheek patch in both photos
cus = np.median(cu[(cyy > 270) & (cyy < 330) & cskin & (np.abs(cxx - 308) > 55) & (np.abs(cxx - 308) < 90)], 0)
SKIN = float(__import__('os').environ.get('SKIN', 1.08)); fbs = fbs * SKIN           # her skin reads deeper/warmer in the close-ups than in the full-body photo
cu_raw = cu.copy(); cu = np.clip(cu * (fbs / cus), 0, 255)
nk_m = np.median(img[poly(NECKP, -6) & skinlike & (ys > 300)], 0); ng = fbs / nk_m; NECKFB *= (ng * .6 + ng.mean() * .4) * .97; NECK = NECKFB; print('neck gain', fbs / nk_m); print('close-up gain', fbs / cus)
cskin = cv2.morphologyEx(cskin.astype(np.uint8), cv2.MORPH_OPEN, ker(3)) > 0
def fill_cu(valid, soft=1.5, src=None):
    cu_ = cu if src is None else src
    _, lab = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.nonzero(valid); lut = np.zeros((lab.max() + 1, 3), np.float32); lut[lab[yy, xx]] = cu_[yy, xx]
    return CU(np.where(valid[..., None], cu_, cv2.GaussianBlur(lut[lab], (0, 0), soft * 3)).astype(np.float32))
FACE = fill_cu(tocu(poly(FACEP, -1)) & (cskin | (np.abs(cxx - 308) < 68) & (cyy > 180) & (cyy < 385) | (cyy < 215)) & ~((cxx > 365) & (cyy > 325) & ~cskin))          # whole face inside the outline; at the sides only skin (no strands)
hcu = cv2.erode(tocu(hairm).astype(np.uint8), ker(7)) > 0; hcu &= ~cskin & (cl < 120)
cu_h = cu_raw * 1.08; cu_h = np.clip(cu_h * .6 + cu_h.mean(-1, keepdims=True) * A([1.10, .99, .90]) * .4, 0, 255); HAIR = fill_cu(hcu, 1.0, cu_h)        # the close-up's own dark brown
yy_cu = (np.arange(44, 300) - CU_T[1]) / CU_S + CU_O[1]
prof = A([np.median(cu_h[int(v), hcu[int(v)]], 0) if hcu[int(v)].sum() > 8 else [0, 0, 0] for v in yy_cu], np.float32)
prof = np.maximum(cv2.blur(prof.reshape(-1, 1, 3), (1, 25)).reshape(-1, 3), A([24, 19, 17]))
skin_c = fbs
hand_c = float(__import__('os').environ.get('SKIN', 1.08)) * np.median(img[me & (ys > 900) & (ys < 1000) & ((xs < 300) | (xs > 832)) & (lum > 95)], 0)
print('colours skin', skin_c, 'hand', hand_c, 'hair', prof[10], prof[-1])

# ================================================================== HEAD: the generic head bent onto Beatrix's face
LM = A([(-1.6, 9.9, 553, 175), (1.6, 9.9, 592, 173), (-3.05, 10.15, 540, 174), (3.05, 10.15, 604, 172), (-4.5, 10.3, 526, 174), (4.5, 10.3, 618, 171),
        (0, 6.4, 576, 208), (-1.55, 6.0, 564, 214), (1.55, 6.0, 589, 213), (0, 5.35, 576, 217), (-1.4, 11.5, 556, 157), (1.4, 11.5, 594, 156),
        (-3.9, 12.1, 522, 160), (3.9, 12.1, 622, 156), (-2.5, 4.0, 549, 241), (2.5, 4.0, 603, 238), (0, 3.95, 576, 241), (0, 2.9, 576, 251), (0, 4.6, 576, 234),
        (0, .1, 578, 286), (-1.9, .6, 557, 282), (2.0, .6, 599, 281), (-4.2, 2.1, 527, 272), (4.4, 2.1, 625, 266), (-6.1, 5.6, 514, 240), (6.1, 5.4, 634, 236),
        (-6.6, 8.6, 509, 208), (6.6, 8.6, 636, 206), (0, 9.2, 574, 185), (0, 14, 570, 130), (0, 17.4, 567, 97), (-4.3, 14.6, 528, 125), (4.6, 14.6, 614, 122)], float)
HCX = 0.0; FS = .97; XS = 1.0
ZT = [(-12, -11.6), (0, 0), (10, 10.2), (17.4, 17.4), (22.2, 21.0)]
zt = lambda z: tab(z, ZT); izt = lambda z: tab(z, [(b, a) for a, b in ZT])
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - HCP) * PX + (1 - w) * (x * XS)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, s_ in ((-5, .96), (-4, .97), (-3, .98), (-2, 1.0), (-1, 1.05)): full[i, :, 0] = x[i] * s_      # Nina's neck ~9 cm wide
JW = float(__import__('os').environ.get('JW', 0.0))
CHK = float(__import__('os').environ.get('CHK', .0))
full[..., 0] *= 1 + CHK * G(z, 7.2, 2.2) + JW * G(z, 2.6, 2.3) * ss(-1.5, .5, z)          # young: full cheeks, slim tapered jaw and chin
full[..., 1] = f * FS; full = full + A([0, HF, HZ])
FRK_A = float(__import__('os').environ.get('FRECK', .24))
def make_freckles(seed=11):
    r = np.random.default_rng(seed); F = np.zeros((CH, CW), np.float32)
    for (cx, cy, rx, ry, n) in ((240, 288, 58, 34, 55), (376, 286, 58, 34, 55), (310, 262, 22, 34, 26), (308, 214, 44, 16, 10)):
        for _ in range(n):
            a, t = r.uniform(0, 2 * np.pi), np.sqrt(r.uniform(0, 1))
            x, y = cx + np.cos(a) * rx * t, cy + np.sin(a) * ry * t
            cv2.circle(F, (int(x * 4), int(y * 4)), int(r.uniform(2.5, 5.5)), float(r.uniform(.3, 1.0) * (1 - .5 * t)), -1, cv2.LINE_AA, 2)
    return CU(cv2.GaussianBlur(F, (0, 0), .6))
FRECK = make_freckles()
def paint_head(d):
    x, z, f, g, py = d['x'], d['z'] - HZ, d['f'] - HF, d['grid'], d['py']
    c = sample(FACE, HCP + x / PX, np.maximum(py, 92))                        # straight front projection
    c = c * (1 - FRK_A * np.clip(sample(FRECK, HCP + x / PX, py), 0, 1) * ss(1.5, 3.5, f))[..., None]                    # freckles
    side = ss(3.4, .4, f)[..., None]; c = c * (1 - side) + (skin_c * .80 + noise(x.shape, 3, 3, 2)[..., None]) * side
    nk = sample(NECK, HCP + x / PX, np.maximum(py, 290)) * (1 - .45 * ss(0, -4.5, f) - .30 * ss(306, 284, py))[..., None]
    k = ss(g.V[-6] + .002, g.V[-5], d['v'])[..., None]; c = c * (1 - k) + nk * k
    scalp = np.clip(ss(18.0, 18.8, z) + ss(-1.8, -3.4, f) * ss(1.0, 4.0, z), 0, 1)[..., None]
    return c * (1 - scalp) + hair_at(py) * .8 * scalp
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)
METAL = (384, 736, 416, 768)
def paint_metal(d):
    u, v = d['u'], d['v']; return A([232, 226, 214.]) * (.70 + .30 * np.cos(u * 4 * np.pi))[..., None] + (noise(u.shape, 2, 2, 8) + 22 * np.sin(v * 40))[..., None]
def paint_ear(d):
    u, v = d['u'], d['v']; a = u * 2 * np.pi; c = skin_c * .66 + noise(u.shape, 2, 2, 2)[..., None]
    s = 1 + .06 * G(v, .08, .1) - .16 * G(v, .34, .08) * ss(-.5, .3, np.cos(a) + .5 * np.sin(a)) - .38 * ss(.62, .9, v) * ss(.9, -.4, np.sin(a))
    return c * s[..., None] * np.where((s < .95)[..., None], A([1, .95, .93]), 1)
a = np.linspace(0, 2 * np.pi, 11)
for i, sg in enumerate((-1, 1)):
    dv, nr = unit(A([sg * .56, -.83, 0])), unit(A([sg * .83, .56, 0])); o = A([sg * 6.75, HF - .15, HZ + (CHIN - 208) * PX]); R = []
    for rd, h in ((1, 0), (.98, .22), (.74, .12), (.4, -.1), (0, -.15)):
        lobe = 1 - .38 * ss(.1, -1, np.sin(a)); R.append(o + (np.cos(a) * 1.3 * rd * lobe)[:, None] * dv + (np.sin(a) * 1.75 * rd)[:, None] * A([0, -.12, 1]) + nr * h)
    add('Head', A(R), (384, 768, 448, 816), paint_ear, group=3 + i)
    o = A([sg * 6.95, HF - .45, HZ + (CHIN - 222) * PX]); e1 = unit(A([sg * .85, .5, 0])); b = np.linspace(0, 2 * np.pi, 5); R = []       # small stud earrings
    for t in np.linspace(0, 2 * np.pi, 9):
        r = e1 * np.sin(t) + A([0, 0, 1]) * np.cos(t); R.append(o + r * .16 + (np.cos(b) * .12)[:, None] * r + (np.sin(b) * .12)[:, None] * np.cross(e1, A([0, 0, 1])))
    add('Head', A(R), METAL, paint_metal, group=5 + i)

# ================================================================== HAIR: centre part, swept back into a low bun, loose wavy strands framing the face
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
            lip = body[:1] if ff else body[:1] + A([[.4 * sg, -1.0, 0]])
            sides.append(np.concatenate([lip, body]))
        out.append(np.concatenate([sides[0], sides[1][-2::-1]]))
    return A(out)
N_ = None
up = hair_rows([(52, 522, 563, 563, 616, -4.0, -.6, 0, 2.4), (62, 512, 563, 563, 626, -6.6, -.6, 0, 4.9), (75, 502, 563, 563, 635, -8.4, -.6, 0, 7.0), (88, 493, 563, 563, 646, -9.4, -.6, 0, 8.4),
                (100, 485, 541, 594, 652, -9.9, -.6, N_), (115, 480, 516, 622, 656, -10.2, -.6, N_), (135, 476, 509, 632, 660, -10.4, -.7, N_), (160, 472, 504, 637, 664, -10.4, -1.0, N_),
                (185, 474, 502, 638, 660, -10.2, -2.6, -1.8), (205, 484, 504, 637, 656, -9.9, -4.6, -4.0), (225, 494, 508, 634, 650, -9.5, -6.4, -6.0), (245, 500, 512, 630, 640, -8.9, -7.6, -7.3)])   # swept back behind the ears
top = up[0].copy(); top[:, 0] = (563 - HCP) * PX; top[:, 1] = -.8; top[:, 2] = (CHIN - 44) * PX; up = np.concatenate([top[None], up])
def paint_hair(tipamp, shade, swept=False):
    def fn(d):
        sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.2, .11) + one(4, .12) + one(12, .10) + noise(sh, max(1.2 * k, .4), 40 * k, .10) + noise(sh, 5 * k, 26 * k, .07)
        px, py = HCP + d['x'] / PX, d['py']; base = hair_at(np.clip(py, 44, 299)); base = base * (1 - .45 * ss(50, 110, base.mean(-1)))[..., None]
        base = base + (8 * G(py, 80, 25) + 5 * G(py, 140, 20))[..., None] * A([1, .95, .9])                              # soft sheen on the crown
        c = base * np.clip(1 + st, .4, 1.8)[..., None] + st[..., None] * 5
        wf = ss(.8, 3.8, d['f'] - HF)[..., None] if not swept else 0; c = c * (1 - shade * ss(.6, 1, v))[..., None]     # front = the photo itself
        c = c * (1 - wf) + sample(HAIR, px, np.clip(py, 44, 299)) * wf; c = c * (1 - .30 * ss(-3, -8, d['f'] - HF))[..., None]
        e = np.cumsum(rng.uniform(.6, 1.5, 30)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, 29)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = rng.uniform(.0, .6, 30)[i]
        al = np.where(v <= (1 - tipamp * (ln + (1 - ln) * t ** 1.3))[None], 255, 0).astype(np.float32)
        return np.concatenate([np.clip(c, 4, 255), np.broadcast_to(al, sh)[..., None]], -1)
    return fn
off = A([0, HF, HZ])
add('Hair', up + off, (384, 0, 768, 256), paint_hair(.06, .12), mat=1, group=1)
# the low bun at the nape: a twisted knot of hair
bt, bp_ = np.linspace(0, np.pi, 9), np.linspace(0, 2 * np.pi, 15); BC = A([0, HF - 10.4, HZ + 3.6])
bun = A([[BC + A([4.0 * np.sin(t) * np.cos(p) * (1 + .08 * np.sin(3 * p + t * 4)), 3.1 * np.sin(t) * np.sin(p) - .6 * np.sin(t), 3.3 * np.cos(t)]) for p in bp_] for t in bt])
def paint_bun(d):
    u, v = d['u'], d['v']; sh = u.shape; base = hair_at(np.full(sh, 200.)) * .85
    tw = .5 + .5 * np.sin((u * 6 + v * 3) * 2 * np.pi); c = base * (.7 + .5 * tw)[..., None] + noise(sh, 1, 6, 6)[..., None]
    return np.concatenate([np.clip(c, 4, 255), np.full(sh + (1,), 255.)], -1)
add('Hair', bun, (384, 256, 576, 352), paint_bun, mat=1, group=2)
# loose wavy strands in front of the ears (ribbons, alpha-cut, sampled from the photo)
def strand(pts_px, wid, f0, f1):
    P = []
    for j, (px, py) in enumerate(pts_px):
        t = j / (len(pts_px) - 1); X = (px - HCP) * PX; Zc = (CHIN - py) * PX; ff = f0 + (f1 - f0) * t
        P.append([[X - wid / 2 * (1 - .5 * t), ff, Zc], [X, ff + .25, Zc], [X + wid / 2 * (1 - .5 * t), ff, Zc]])
    return A(P) + off
def paint_strand(d):
    sh = d['x'].shape; u, v = d['u'], d['v']; c = hair_at(np.clip(d['py'], 44, 299)) * .85 * (1 + .25 * np.sin(u * 9))[..., None] + noise(sh, .6, 8, 5)[..., None]
    al = np.where(np.abs(u - .5) < .32 * (1 - .8 * v ** 1.5) * (1 + .25 * np.sin(v * 17 + u * 3)), 255, 0.)
    return np.concatenate([np.clip(c, 4, 255), al[..., None]], -1)
def runs(y, lo=0, hi=None):
    hi = W if hi is None else hi; w_ = np.flatnonzero(mask[y, lo:hi]) + lo
    if not len(w_): return []
    b = np.flatnonzero(np.diff(w_) > 1); return list(zip(np.r_[w_[0], w_[b + 1]], np.r_[w_[b], w_[-1]]))
# loose wavy hair beside the face: one alpha card per side, its outline cut by the photo's own hair silhouette, coloured from the close-up
HM = cv2.GaussianBlur(hairm.astype(np.float32), (0, 0), .7)
def side_card(sg):
    R = []
    for py in np.linspace(138, 300, 10):
        ed = runs(int(py)); xo = max(abs(a - HCP) for q in ed for a in q) if ed else 60
        xi = 5.7 if py < 250 else 5.2; xo = max(xo * PX + .4, xi + 1.5); t = (py - 138) / 162
        R.append([[sg * (xi + (xo - xi) * u), 1.6 - 1.2 * t - (3.4 + 1.5 * t) * u ** 1.3, float(Z(py)) - HZ] for u in np.linspace(0, 1, 7)])
    return A(R) + off
def paint_card(d):
    sh = d['x'].shape; px, py = HCP + d['x'] / PX, d['py']
    c = sample(HAIR, px, py) * .9 * (1 + noise(sh, .5, 4, .08))[..., None]; al = np.where((sample(HM, px, py) > .45) & (py < 292), 255., 0.)
    return np.concatenate([np.clip(c, 4, 255), al[..., None]], -1)
# flyaway shell: a second, slightly larger hair layer that is only thin random strands (messy volume on the crown and sides)
hc = A([0, HF - 1.0, HZ + 10.0]); shell = up + off; dv_ = shell - hc; shell = shell + dv_ / np.linalg.norm(dv_, axis=-1, keepdims=True) * np.linspace(.75, .45, len(shell))[:, None, None]
def paint_shell(d):
    rgba = paint_hair(.30, .10)(d); sh = d['u'].shape; k = RES / 1024
    st = noise((1, sh[1]), max(.45 * k, .25), .1, 1) + noise(sh, .25, 30 * k, .45)
    edge = ss(0, .05, d['u']) * ss(1, .95, d['u'])
    al = (st > .8) & (noise(sh, 2 * k, 6 * k, 1) > -.6) & (edge > .5)
    rgba[..., :3] = np.minimum(rgba[..., :3] * .78, 70) * A([1.08, 1, .9]); rgba[..., 3] = np.where(al, rgba[..., 3], 0); return rgba
add('Hair', shell, (768, 144, 1024, 200), paint_shell, mat=1, group=8)
# loose thin wisps at the temples and the nape
WISP = [([(506, 138), (495, 168), (489, 198), (493, 226), (486, 254), (490, 274)], .75, 1.9, .9), ([(513, 150), (503, 184), (508, 214), (500, 244)], .55, 2.3, 1.6),
        ([(632, 138), (645, 168), (651, 198), (647, 226), (653, 254), (649, 272)], .75, 1.9, .9), ([(626, 150), (637, 184), (632, 214), (640, 244)], .55, 2.3, 1.6),
        ([(552, 236), (548, 262), (553, 288)], .6, -9.9, -9.4), ([(592, 236), (598, 264), (593, 290)], .6, -9.9, -9.4), ([(570, 240), (566, 270)], .5, -10.3, -10.0)]
# front strands: from the centre part down past the temples, lying just in front of the face (also slims the face from the front)
FRONT_P = full.reshape(-1, 3); FRONT_P = FRONT_P[FRONT_P[:, 1] > HF - 1]
def surf_f(X, Zz):
    d = (FRONT_P[:, 0] - X) ** 2 + (FRONT_P[:, 2] - Zz) ** 2; i = np.argsort(d)[:4]; return float(FRONT_P[i, 1].max())
def front_strand(pts_px, wid, lift=.45):
    P = []
    for j, (px, py) in enumerate(pts_px):
        t = j / (len(pts_px) - 1); X = (px - HCP) * PX; Zz = (CHIN - py) * PX + HZ; ff = surf_f(X, Zz) + lift + .3 * np.sin(t * 3)
        w = wid / 2 * (1 - .45 * t); P.append([[X - w, ff, Zz], [X, ff + .2, Zz], [X + w, ff, Zz]])
    return A(P)
FRONT = [([(549, 99), (532, 118), (518, 148), (510, 182), (507, 216), (511, 248)], 1.7), ([(538, 106), (524, 138), (515, 172), (514, 206)], 1.1),
         ([(589, 99), (608, 120), (622, 150), (630, 184), (632, 218), (628, 250)], 1.7), ([(600, 106), (616, 138), (625, 174), (625, 208)], 1.1)]
def paint_front(d):
    sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024
    st = noise((1, sh[1]), max(.8 * k, .3), .1, .18) + noise(sh, .4, 20 * k, .10)
    c = hair_at(np.clip(d['py'], 44, 299)) * (.95 + st)[..., None] * (1 - .25 * np.abs(u - .5) * 2)[..., None]
    al = np.where(np.abs(u - .5) < .5 * (1 - .7 * v ** 1.6) * (1 + .3 * noise(sh, .6, 3, 1)), 255, 0.)
    return np.concatenate([np.clip(c, 4, 255), al[..., None]], -1)
for k, (pts, wd) in enumerate(FRONT if __import__('os').environ.get('FRONTS') else []): add('Hair', front_strand(pts, wd), (0, 800, 384, 848), paint_front, mat=1, group=20 + k)
for k, (pts, wd, f0, f1) in enumerate(WISP): add('Hair', strand(pts, wd, f0, f1), (384, 672, 448, 736), paint_strand, mat=1, group=10 + k)
for k, sg in enumerate((-1, 1)): add('Hair', side_card(sg), (576 + 96 * k, 256, 672 + 96 * k, 352), paint_card, mat=1, group=3 + k)

# ================================================================== CHEST (skin + white tank inside the jacket opening)
nl = full[-1]; CT = [(float(PY(nl[0, 2])), 5.4, 2.4 * FS + HF, -7.0 * FS + HF), (330, 5.9, 2.2, -8.0), (360, 7.6, 3.6, -8.3), (395, 10.5, 5.2, -8.6), (430, 12.0, 7.2, -8.8), (470, 12.0, 8.4, -8.6), (520, 11.2, 8.4, -8.0), (560, 10.2, 7.4, -7.2)]   # inside the slimmer jacket
chest = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 17), 2.1 if py < 372 else 2.3, 0, Z(py)) for py, hw, ff, fb in CT])
def paint_chest(d):
    px, py = HCP + d['x'] / PX, d['py']; tm = sample(TM, px, py)[..., None]
    up = sample(NECKFB, px, np.clip(py, 290, 400)); lo = skin_c * (.97 - .05 * ss(400, 520, py))[..., None] + noise(px.shape, 3, 3, 1.5)[..., None]
    c = up * (1 - ss(380, 410, py))[..., None] + lo * ss(380, 410, py)[..., None]                     # no top under the jacket: plain skin
    return c * (1 - .22 * G(d['x'], 0, .9) * ss(440, 480, py) - .12 * ss(470, 520, py))[..., None]   # soft shading down the middle
add('Torso', chest, (768, 0, 1024, 144), paint_chest).cull = lambda c: (c[:, 1] < 1) & (c[:, 2] < Z(400))   # hidden by the jacket

# ================================================================== JACKET: a loose track jacket, zipped from mid-chest, ribbed hem and cuffs
S_HW = [(318, 6.3), (330, 8.6), (345, 11.8), (360, 14.2), (375, 15.0), (395, 15.0), (430, 14.1), (480, 13.2), (530, 12.2), (580, 11.4), (630, 10.9), (680, 10.8), (720, 11.6), (745, 12.3), (768, 12.1)]
S_FF = [(318, 1.6), (330, 2.6), (345, 4.0), (360, 5.3), (380, 6.8), (420, 9.0), (470, 10.3), (510, 10.1), (560, 8.6), (620, 7.2), (680, 7.3), (740, 8.1), (768, 8.1)]
S_FB = [(318, -8.3), (330, -8.8), (345, -9.3), (360, -9.7), (380, -10.0), (430, -10.2), (500, -9.3), (560, -8.1), (620, -7.0), (680, -7.2), (740, -8.2), (768, -8.3)]
EL = [(300, 522), (360, 480), (400, 445), (500, 440), (600, 451), (700, 456), (768, 445)]; ER = [(300, 632), (360, 674), (400, 709), (500, 714), (600, 703), (700, 698), (768, 709)]
bust = lambda x, py: .9 * (G(np.abs(x), 5.6, 2.8) - .5 * G(x, 0, 2.0)) * G(py, 490, 45)
def jf(x, py):
    hw, ff, fb = tab(py, S_HW), tab(py, S_FF), tab(py, S_FB); fm = (ff + fb) / 2
    return fm + (ff - fm) * (1 - np.clip(np.abs(x) / hw, 0, 1) ** 2.4) ** (1 / 2.4) + bust(x, py)
def jx(uq, py):                                                                # photo x of a point across the jacket: the zip is the middle, each half has its own width
    return ZX + uq * np.where(uq < 0, ZX - tab(py, EL), tab(py, ER) - ZX)
PSI = [0, 6, 12, 20, 34, 52, 72, 90, 112, 135, 158, 180]
# the fronts come up to the collar: a narrow V like the photo
# zipped up to the collar
TOP = [498, 462, 418, 372, 340, 327, 322, 320, 320, 320, 320, 320]; HEMJ = [767, 767, 767, 766, 765, 764, 763, 763, 763, 763, 763, 763]
SV = np.r_[0, .06, .14, .24, .35, .46, .56, .66, .76, .86, .94, 1.0]
def jacket_half(sg):
    R = []
    for v in SV:
        py = A(TOP) + (A(HEMJ) - A(TOP)) * v; r = ring(tab(py, S_HW), tab(py, S_FF), tab(py, S_FB), np.radians(PSI), 2.4, 0, Z(py)); r[-1, 0] = 0
        r[:, 1] += (r[:, 1] > 0) * bust(r[:, 0], py); r[:, 0] *= sg; r[0, 0] = 0; R.append(r)
    return A(R)
jr, jl = jacket_half(1), jacket_half(-1); jacket = np.concatenate([jr, jl[:, -2::-1]], 1)
def edge_blend(uq, q, a, b): return (1 - ss(a, b, np.abs(uq))) * (q < 0)
def seam(c, d, w, l=.10): return c * (1 - .62 * G(d, 0, w) + l * 3 * (G(d, w * 2.6, w) + G(d, -w * 2.6, w)))[..., None]
def rib(c, py, a, b):                                                          # ribbed knit band between rows a..b
    k = ss(a - 3, a + 3, py) * ss(b + 2, b - 2, py); return c * (1 - .10 * k)[..., None]
def paint_jacket(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, S_HW); uq, q = wrapq(x, f, hw, tab(py, S_FF), tab(py, S_FB))
    fr = sample(JACKET, jx(uq * .985, py), np.clip(py, 352, 764)); s = uq * hw
    bk = sample(FABRIC, CX + s / PX, py) * (.86 + .10 * G(py, 420, 40) - .22 * ss(.75, 1, np.abs(uq)))[..., None]
    bk = seam(bk, (py - 420 - 3 * (s / 12) ** 2) * PX, .10)
    k = edge_blend(uq, q, .84, .99)[..., None]; c = fr * (1 - k) + bk * k
    vk = ((1 - ss(tab(py, [(352, 6.5), (420, 4.6), (470, 3.0), (505, 1.2), (530, 0)]) + .6, tab(py, [(352, 6.5), (420, 4.6), (470, 3.0), (505, 1.2), (530, 0)]) + 2.2, np.abs(x))) * (q > 0))[..., None]
    c = c * (1 - vk) + bk * .95 * vk; c = rib(c, py, 722, 766)                                 # the old V opening: plain fabric, no lapel edges of the photo
    c = c * (1 - .55 * G(x, 0, .13) * (q > 0) * ss(498, 506, py))[..., None]                    # zip line below the V
    return c * (1 - .30 * ss(.988, 1, d['v']))[..., None]
add('Jacket', jacket, (0, 352, 640, 672), paint_jacket, group=1)
DARK, DK2 = (960, 280, 1024, 316), (960, 316, 1024, 352)
def paint_lining(d): return A([22, 22, 24.]) + noise(d['x'].shape, 2, 2, 1.5)[..., None]
e = jacket[-1]; add('Jacket', A([e, e * A([.96, .96, 1]), e * A([.87, .87, 1]) + A([0, 0, 2.6])]), DARK, paint_lining, inward=True, group=2)
# stand collar, open at the front
row3 = lambda x, f, p: np.stack([A(x, float), A(f, float), Z(p)], -1)
c_in = row3([5.2, 5.4, 5.5, 5.1, 3.4, 0], [4.0, 2.2, -.8, -4.6, -7.4, -8.2], [346, 332, 324, 321, 320, 320])
c_top = row3([5.7, 6.1, 6.2, 5.8, 3.9, 0], [4.9, 2.9, -.6, -5.1, -8.3, -9.1], [312, 300, 294, 292, 291, 291])
c_out = row3([6.0, 7.0, 7.3, 6.8, 4.6, 0], [5.4, 3.4, -.5, -5.6, -9.0, -9.8], [352, 334, 326, 323, 322, 322])
c_mid = (c_top + c_out) / 2; c_mid[:, 0] += .25
col = A([c_in, c_top, c_mid, c_out]); col = np.concatenate([col, col[:, -2::-1] * MIRROR], 1)
def paint_collar(d):
    v, u = d['v'], d['u']; vt = d['grid'].V[1]
    c = sample(FABRIC, CX + (u - .5) * 300, 470 + v * 60) * 1.05
    return c * np.where(v < vt, .55, 1)[..., None] * (1 + .30 * G(v, vt, .03))[..., None]
add('Jacket', col, (768, 200, 1024, 280), paint_collar, group=6, ref=A([0, -3, float(Z(400))]))
r = []                                                                          # zip pull
for py, s in ((506, 0), (506, 1), (530, 1), (530, 0)):
    f0 = float(jf(0, 518)) + .05; r.append([[a_ * s * .9, f0 + .2 + b_ * s, float(Z(py))] for a_, b_ in ((-.5, -.3), (-.5, .2), (.5, .2), (.5, -.3), (-.5, -.3))])
add('Jacket', A(r), (384, 816, 416, 848), lambda d: A([96, 96, 100.]) * (.75 + .25 * np.cos(d['u'] * 4 * np.pi))[..., None], group=9)   # small dark zip pull

# ---- sleeves (averaged left/right; each side painted from its own arm on the photo) + hands
SLY = [420, 450, 490, 530, 570, 610, 650, 690, 730, 770, 805, 835, 858, 880]
SLX = [150, 172, 188, 198, 207, 215, 223, 231, 239, 247, 255, 262, 267, 272]                   # px from the body axis (avg of both arms)
SLR = [47, 48, 49, 50, 50, 50, 49, 48, 47, 45, 41, 36, 34, 33]; SLF = [-1.6, -1.7, -1.9, -2.1, -2.3, -2.4, -2.3, -2.0, -1.5, -.9, -.3, .3, .6, .9]
CPL = A([[np.interp(y, [400, 450, 500, 550, 600, 650, 700, 750, 800, 825, 850, 880], [418, 405, 395, 384, 371, 353, 333, 313, 292, 285, 278, 267]), y] for y in SLY])
CPR = A([[np.interp(y, [400, 450, 500, 550, 600, 650, 700, 750, 800, 825, 850, 880], [735, 748, 758, 769, 782, 800, 820, 840, 861, 868, 875, 886]), y] for y in SLY])
SLX = list((CPR[:, 0] - CPL[:, 0]) / 2); SLX[0] = min(SLX[0], 150); SLY[0] = 418; SL = list(zip(SLX, SLY, SLR, SLF))
CUFF_V = .89
def sleeve(sg):
    C = A([[sg * xo * PX, f, float(Z(y))] for xo, y, r, f in SL]); n = len(C); rows, frames = [], []
    a = np.linspace(0, 2 * np.pi, 11) + np.pi
    for i in range(n):
        T = unit(A([sg * 1., 0, -.05])) if i == 0 else unit(C[min(i + 1, n - 1)] - C[i - 1])
        e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2)
        if e1[0] * sg < 0: e1 = -e1
        r = SL[i][2] * PX * (.95 if i >= 11 else 1); w = 1 + (.035 if 4 <= i <= 9 else 0) * np.sin(a * 3 + i * 2); w[-1] = w[0]
        rows.append(C[i] + (np.cos(a) * r * w)[:, None] * e1 + (np.sin(a) * r * 1.06 * w)[:, None] * e2); frames.append((C[i], T))
    return A(rows), frames
def paint_sleeve(sg):
    Cp = (CPR if sg > 0 else CPL).astype(float); rp = A(SLR, float)
    def fn(d):
        g, v, u = d['grid'], d['v'], d['u']; I = lambda q: np.interp(v, g.V, q)
        cx, cy, r, tx, ty = I(Cp[:, 0]), I(Cp[:, 1]), I(rp), I(np.gradient(Cp[:, 0])), I(np.gradient(Cp[:, 1]))
        l = np.hypot(tx, ty); s = np.where(ty * (sg if sg > 0 else -1) < 0, -1, 1); ox, oy = ty / l * s, -tx / l * s
        a = u * 2 * np.pi + np.pi; t = np.cos(a); uq = .62 * t + .38 * np.arcsin(np.clip(t, -1, 1)) / (np.pi / 2); back = np.sin(a) < 0
        bx = (1 - np.abs(uq)) * 14 * back * ss(.93, .85, v)
        c = sample(JACKET, cx + ox * uq * r * .9 + tx / l * bx, np.clip(cy + oy * uq * r * .9 + ty / l * bx, 400, 878))
        c = rib(c, v * 1000, CUFF_V * 1000, 1000)
        sa = np.angle(np.exp(1j * (a - 2 * np.pi)))                                # 0 = outer side of the arm
        stp = ((np.abs(sa - .17) < .055) | (np.abs(sa - .36) < .055)) & (v < CUFF_V - .01)
        c = np.where(stp[..., None], A([218, 216, 210.]) + noise(sa.shape, 2, 2, 4)[..., None], c)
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
    u = unit(A([sg * .30, .05, -.95])); w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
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

# ================================================================== PANTS: wide drawstring trousers; hips, then two straight wide legs from the same crotch ring
def runs(y, lo=0, hi=W):
    w_ = np.flatnonzero(mask[y, lo:hi]) + lo
    if not len(w_): return []
    b = np.flatnonzero(np.diff(w_) > 1); return list(zip(np.r_[w_[0], w_[b + 1]], np.r_[w_[b], w_[-1]]))
CROT = 1068; HEM = 1785
BE = np.zeros((H, 2))                                                            # body edges of the trousers above the crotch (no arms/hands)
for y in range(760, CROT + 1):
    r = [q for q in runs(y) if q[1] - q[0] > 30 and abs((q[0] + q[1]) / 2 - CX) < 200]; BE[y] = (r[0][0], r[-1][1]) if r else BE[y - 1]
LE = np.zeros((2, H, 2))                                                         # each leg's own (outer, inner) edges
for y in range(CROT - 30, H):
    r = [q for q in runs(y) if q[1] - q[0] > 40]
    if len(r) >= 2 and y < HEM + 4: LE[0, y] = (r[0][0], r[0][1]); LE[1, y] = (r[-1][1], r[-1][0])
    else: LE[:, y] = LE[:, y - 1] if y > CROT else ((BE[y, 0], CX), (BE[y, 1], CX))
for j in range(2):
    for c_ in range(2): LE[j, :, c_] = cv2.blur(LE[j, :, c_].reshape(-1, 1), (1, 15)).ravel()
hw_at = lambda y: (BE[int(y), 1] - BE[int(y), 0]) / 2 * PX
KT = [(756, 11.0, 7.4, -7.8), (775, float(hw_at(775)) * .93, 8.2, -9.0), (800, float(hw_at(800)) * .96, 8.8, -10.1), (850, float(hw_at(850)), 9.2, -10.6), (900, float(hw_at(900)), 9.2, -11.0),
      (950, float(hw_at(950)), 9.1, -11.1), (1000, float(hw_at(1000)), 8.9, -10.7), (1040, float(hw_at(1040)), 8.7, -10.2), (CROT, float(hw_at(CROT)), 8.6, -9.8)]
K_ = lambda i: [(r[0], r[i]) for r in KT]
hp = np.linspace(0, np.pi, 11)
def hip_half(py, cl):
    r = ring(tab(py, K_(1)), tab(py, K_(2)), tab(py, K_(3)), hp, 2.45, 0, Z(py)); r[-1, 0] = 0
    r[:, 1] -= cl * (1.5 * G(r[:, 0], 0, 2.2) * (r[:, 1] > 0) - 2.4 * G(r[:, 0], 0, 2.6) * (r[:, 1] < 0)); return r
HR_ = [hip_half(py, cl) for py, cl in zip([k[0] for k in KT], (0, 0, 0, 0, .05, .15, .35, .65, 1))]
hh = A(HR_)
hips = np.concatenate([hh, hh[:, -2::-1] * MIRROR], 1); hips = np.roll(hips[:, :-1], 10, 1); hips = np.concatenate([hips, hips[:, :1]], 1)
def paint_hips(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, K_(1)); uq, q = wrapq(x, f, hw, tab(py, K_(2)), tab(py, K_(3))); s = uq * hw
    pyc = np.clip(py, 772, CROT).astype(int); l_, r_ = BE[pyc, 0], BE[pyc, 1]
    fr = sample(PANTS, (l_ + r_) / 2 + uq * (r_ - l_) / 2 * .975, np.maximum(py, 772))
    bk = sample(PANTS, (l_ + r_) / 2 - uq * (r_ - l_) / 2 * .9, np.maximum(py, 790)) * (.72 + .20 * G(np.abs(s), 7.5, 4) * G(py, 960, 50) - .22 * G(s, 0, 1.3) * ss(900, 1060, py))[..., None]
    bk = seam(bk, np.where(py > 800, s, 9), .10); bk = seam(bk, (py - 800) * PX, .12)
    bk = rib(bk, py, 768, 798); k = edge_blend(uq, q, .74, .97)[..., None]; return fr * (1 - k) + bk * k
add('Pants', hips, (0, 672, 384, 800), paint_hips, group=1)
LY = [CROT, 1100, 1160, 1240, 1330, 1420, 1510, 1600, 1680, 1740, HEM]
def avg_edges(y):
    y = int(y); lo, li = LE[0, y]; ro, ri = LE[1, y]; return ((CX - lo) + (ro - CX)) / 2, max(((CX - li) + (ri - CX)) / 2, 0)
LG = [(CROT, float(hw_at(CROT)) / PX, 0, 8.6, -9.8)]
for y in LY[1:]:
    o, n = avg_edges(y); t = (y - CROT) / (HEM - CROT); LG.append((y, o, n, 8.4 - .9 * t, -9.8 + 1.3 * t))
LG[-1] = (HEM, LG[-1][1] + 6, LG[-1][2] - 6, LG[-1][3] + .4, LG[-1][4] - .4)        # the hem bunches over the shoe
ang = np.radians(np.r_[np.linspace(-52, 232, 11), 252, 270, 288, 308])
def leg(sg):
    r0 = HR_[-1]; m = np.stack([np.zeros(3), np.linspace(r0[-1, 1], r0[0, 1], 5)[1:-1], Z(A([CROT + 12, CROT + 14, CROT + 12]))], -1); R = [np.concatenate([r0, m, r0[:1]])]
    for py, o, n, ff, fb in LG[1:]:
        r = ring((o - n) / 2 * PX, ff, fb, ang, 2.15, (o + n) / 2 * PX, Z(py)); r[-1] = r[0]
        k = np.sin(np.radians(np.r_[np.linspace(-52, 232, 11), 252, 270, 288, 308]) * 5 + py * .02) * .18 * ss(1300, 1700, py); r[:, :2] += (r[:, :2] - A([(o + n) / 2 * PX, (ff + fb) / 2])) * k[:, None] / 8   # soft folds
        R.append(r)
    return A(R) * A([sg, 1, 1])
def paint_leg(sg):
    j = int(sg > 0); E = LE[j]; EO = LE[1 - j]
    def fn(d):
        x, f, py = d['x'] * sg, d['f'], np.clip(d['py'], CROT - 10, HEM - 3); T = lambda i: tab(py, [(r[0], r[i]) for r in LG]); o, n = T(1) * PX, T(2) * PX
        uq, q = wrapq(x - (o + n) / 2, f, (o - n) / 2, T(3), T(4), .40); I = lambda E_, c: np.interp(py, np.arange(H), E_[:, c])
        at = lambda E_: (I(E_, 0) + I(E_, 1)) / 2 + uq * (I(E_, 0) - I(E_, 1)) / 2 * .95
        c = sample(PANTS, at(E), py); b = edge_blend(uq, q, .72, .97)[..., None]
        bk = sample(PANTS, at(EO), py) * .86
        c = c * (1 - b) + bk * b; c = c * (1 - .30 * G(np.abs(uq), 1, .025))[..., None]
        k = ss(CROT + 110, CROT, d['py'])[..., None]; return c * (1 - k) + paint_hips(d) * k                       # top of the leg = the hips' own paint: no seam at the crotch line
    return fn
def paint_dark(d): return np.broadcast_to(A([40, 36, 30.]), d['P'].shape)
for i, sg in enumerate((-1, 1)):
    L_ = leg(sg); add('Pants', L_, (448 + 288 * i, 672, 736 + 288 * i, 1024), paint_leg(sg), group=1)
    e = L_[-1]; m = e.mean(0); i1 = m + (e - m) * A([.95, .95, 1]); i2 = m + (e - m) * A([.72, .72, 1]) + A([0, 0, 5.]); i3 = np.tile(i2.mean(0), (len(e), 1))
    add('Pants', A([e, i1, i2, i3]), DK2, paint_dark, inward=True, group=3 + i)
# drawstring: two cords hanging from the waist
for k, (x0_, x1_) in enumerate(((-.6, -1.1), (.5, .9)) if __import__('os').environ.get('CORDS') else ()):      # V3: no white cords (CORDS=1 brings them back)
    pts = A([[x0_ * 1., float(tab(775, K_(2))) + .3, float(Z(782))], [(x0_ + x1_) / 2, float(tab(800, K_(2))) + .45, float(Z(810))], [x1_, float(tab(830, K_(2))) + .5, float(Z(845))]]) + A([(588 - CX) * PX, 0, 0])
    add('Pants', tube(pts, A([.16, .15, .14]), 4, A([0, 1., 0])), (416, 736, 448, 768), lambda d: np.broadcast_to(A([196, 184, 162.]), d['P'].shape) + noise(d['x'].shape, 1, 1, 6)[..., None], group=6 + k)

# ================================================================== CHUNKY SNEAKERS (only the foot shows under the wide hem)
SHOE = fill(me & (ys > 1792) & (ys < 1864) & (xs > 560), .8)
FT = [(-8.4, 3.0, .5, 10.0), (-8.0, 3.9, 0, 11.2), (-6, 4.5, 0, 11.6), (-3.5, 4.6, 0, 11.4), (0, 4.7, 0, 10.6), (3, 4.9, 0, 9.8), (6, 5.3, 0, 8.9), (9, 5.6, 0, 8.2), (12, 5.6, 0, 7.5),
      (14.5, 5.3, .2, 6.8), (16.3, 4.6, .5, 6.0), (17.6, 3.3, 1.0, 5.1), (18.3, 1.7, 1.5, 4.3)]
R = []
for f, w, b, t in FT:
    tp = ss(3, 10, f); w = w * 1.06; t = t + .6; h = [(0, b), (w * .95, b), (w * 1.04, b + 1.2), (w * 1.02, b + 3.9), (w * (.86 + .06 * tp), b + (t - b) * .66), (w * (.5 + .12 * tp), b + (t - b) * .94), (0, t)]
    R.append([(x, f, z) for x, z in h] + [(-x, f, z) for x, z in h[-2::-1]])
R = A(R, float); e0 = R[0].copy(); e0[:, 0] = 0; e0[:, 2] = 4.5; e1 = R[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 2.2; FOOT = np.concatenate([e0[None], R, e1[None]])
def paint_foot(sg):
    def fn(d):
        L = d['grid'].dense(RES, P=FOOT)[1]; x, f, z = L['x'], L['f'], L['z']; k = RES / 1024; sh = x.shape
        c = sample(SHOE, 657 + x * sg / PX * 1.1, np.clip(BOT - 4 - z / PX * 1.5, 1796, 1860)) * .85 + (noise(sh, 3 * k, 2 * k, 3) + noise(sh, 9 * k, 9 * k, 3))[..., None]
        c = np.minimum(c, 70)
        sole = z < 4.0; mid = (z > 1.2) & (z < 3.2)
        c = np.where(sole[..., None], A([22, 22, 23.]) + noise(sh, 6 * k, 1 * k, 2)[..., None], c); c = np.where((sole & mid)[..., None], A([34, 33, 33.]), c)
        c = c * (1 - .45 * G(z, 4.0, .12) - .25 * G(z, 1.2, .1))[..., None]                                         # sole seams
        lace = (np.abs(x) < 1.6) & (f > 1) & (f < 9.5) & (z > 6); rungs = lace & (np.abs(np.mod(f, 1.4) - .7) < .22)
        c = np.where(rungs[..., None], A([58, 58, 60.]), c); c = c * (1 - .3 * (lace & ~rungs))[..., None]
        panel = (f > 6) & (z > 3.6) & (z < 5.6); c = c * (1 + .25 * panel)[..., None]
        return c
    return fn
for i, sg in enumerate((-1, 1)):
    a = np.radians(6 * sg); x, f = FOOT[..., 0] * sg, FOOT[..., 1]; xc = (LG[-1][1] + LG[-1][2]) / 2 * PX
    add('Shoes', np.stack([x * np.cos(a) + f * np.sin(a) + sg * xc, -x * np.sin(a) + f * np.cos(a) - 1.0, FOOT[..., 2]], -1), (224 * i, 848, 224 + 224 * i, 1024), paint_foot(sg), group=4 + i, uw=A([.3] + [1] * 10 + [.3]))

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
import importlib.util as _iu, os as _os
_sp = _iu.spec_from_file_location('prep', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'prep_nina.py')); _pm = _iu.module_from_spec(_sp); _sp.loader.exec_module(_pm)
dz = lambda pyb: Z(np.interp(pyb, [b for a, b in _pm.VMAP], [a for a, b in _pm.VMAP])) - Z(pyb)          # build frame -> Nina's own heights
for name in ['Head', 'Hair', 'Torso', 'Jacket', 'Hands', 'Pants', 'Shoes']:
    Ps, UVs, Ts, Ks, n0 = [], [], [], [], 0
    for g in [g for g in grids if g.part == name]:
        P = g.P.reshape(-1, 3); Ps.append(P); UVs.append(g.uv().reshape(-1, 2)); Ts.append(g.faces() + n0); Ks.append(np.full(len(P), g.group)); n0 += len(P); mat = g.mat
    P, UV, T, K = np.concatenate(Ps), np.concatenate(UVs), np.concatenate(Ts), np.concatenate(Ks)
    P = P.copy(); P[:, 2] = P[:, 2] + (dz(np.full(len(P), 878.)) if name == 'Hands' else dz(PY(P[:, 2])))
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
    meshes.append(dict(name='Nina_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Nina_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Nina_PS2_' + __import__('os').environ.get('VER', 'V4'), children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_beatrix'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Nina_Body'), mt('Nina_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
