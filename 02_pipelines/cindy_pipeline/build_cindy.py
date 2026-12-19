"""Cindy V6 (named Cindy by the user; V2 = closer to the sheet: high centre-part hairline, ponytail swinging behind the head, bare nape, flat shoulders, full-res leather texture, no hand bulge on the thighs, chunkier sneakers): dark red leather jacket (open front, notched lapels, strap with a buckle across the chest, bell cuffs), white cami + clover necklace,
washed denim shorts with rolled cuffs, bare legs, chunky off-white sneakers, dark brown hair pulled into a ponytail with face-framing strands.
Built on the Roxxane/Tifa grid pipeline. The reference is a turnaround sheet: front (Cindy_fb.png), back (Cindy_back_fb.png, same frame, painted onto every back)
and a face close-up (Cindy_face_cu.png, registered on the front face).
usage: build_cindy.py Cindy_fb.png mask.png out.glb [atlas_res]
Work space: x = image right, f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, os, json, struct
import numpy as np, cv2
REF, MASK, OUT = sys.argv[1:4]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
BOT, CHIN = 1868, 300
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
# ================================================================== CINDY: regions measured on the front (1080 x 1920, white background) + the back view in the same frame
HCP = 572.5
def tube(pts, rad, n, upv):
    rows = []
    for i, p in enumerate(pts):
        T = unit(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]); e2 = unit(upv - T * (upv @ T)); e1 = np.cross(T, e2)
        a = np.linspace(0, 2 * np.pi, n + 1)
        rows.append(p + (np.cos(a) * rad[i])[:, None] * e2 + (np.sin(a) * rad[i])[:, None] * e1)
    rows.append(np.tile(pts[-1] + unit(pts[-1] - pts[-2]) * rad[-1] * .45, (n + 1, 1)))
    return A(rows)
BACKIMG = REF.replace('Cindy_fb.png', 'Cindy_back_fb.png'); BMASK = MASK.replace('mask.png', 'Cindy_back_mask.png')
bimg = cv2.cvtColor(cv2.imread(BACKIMG), cv2.COLOR_BGR2RGB).astype(np.float32); bmask = cv2.imread(BMASK, 0) > 0
bR, bB, blum = bimg[..., 0], bimg[..., 2], bimg.mean(2)
DB = [(44, 27), (340, 42), (745, 25), (925, 20), (1300, 8), (1868, 0)]            # the back camera sees the body a little lower (same floor)
def bsample(L, px, py):
    """sample a back-view layer at the point seen at (px, py) in the front view (mirrored, shifted down)"""
    py = np.asarray(py, np.float32); return sample(L, 1134 - np.asarray(px, np.float32), py + np.interp(py, [q[0] for q in DB], [q[1] for q in DB]).astype(np.float32))
FACEP = [(573, 148), (552, 152), (533, 162), (522, 178), (517, 200), (516, 225), (520, 250), (528, 270), (540, 285), (556, 296), (573, 300),
         (590, 296), (606, 285), (617, 270), (625, 250), (629, 225), (628, 200), (623, 178), (612, 162), (594, 152)]
NECKP = [(545, 290), (602, 290), (606, 320), (612, 345), (535, 345), (541, 320)]
skinlike = (lum > 70) & (R_ - B_ > 14) & (R_ - G_ < 40)
me = erode(mask, 5); bme = erode(bmask, 5)
def redleather(im, m):                                                                # V2: hue test (dark red, saturated) keeps the leather's light wrinkles; the old RGB test kept ~30 % of the jacket and the rest was blur
    hsv = cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(int); h, s_, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return m & ((h < 11) | (h > 165)) & (s_ > 60) & (v < 118)
jacketm = redleather(img, me) & (ys > 305) & (ys < 915)
bjacketm = redleather(bimg, bme) & (ys > 320) & (ys < 935)
hairm = me & (ys < 335) & ~poly(FACEP, 2) & ~poly(NECKP, 3) & (lum < 85) & ~jacketm & ((ys < 300) | (np.abs(xs - HCP) > 40))
bhairm = bme & (ys < 360) & (blum < 85) & ~bjacketm
HAIR = fill(hairm, 1.0); BHAIR = fill(bhairm, 1.0, src=bimg)
JACKET = fill(jacketm); BJACKET = fill(bjacketm, src=bimg)
chestm = me & (np.abs(xs - HCP) < 75) & (ys > 296) & (ys < 760) & ~jacketm & ~hairm
CHEST = fill(chestm)
cami_c = np.median(img[chestm & (ys > 600) & (ys < 730) & (lum > 150)], 0); print('cami', cami_c)
shortm = me & (ys > 742) & (ys < 932) & ~jacketm & ~skinlike & (np.abs(xs - 565) < 190)
bshortm = bme & (ys > 765) & (ys < 952) & ~bjacketm & ~((blum > 70) & (bR - bB > 14)) & (np.abs(xs - 570) < 190)
SHORTS = fill(shortm); BSHORTS = fill(bshortm, src=bimg)
LEGS = fill(me & skinlike & (ys > 935) & (ys < 1740) & (np.abs(xs - 565) < 180))
BLEGS = fill(bme & (blum > 70) & (bR - bB > 14) & (ys > 955) & (ys < 1740) & (np.abs(xs - 570) < 180), src=bimg)
# ---- face close-up of the sheet, registered on the front face (anisotropic: the close-up camera is a little taller)
CU_SX, CU_SY, CU_O, CU_T = .548, .585, (170.0, 256.0), (573.5, 197.0)
class CU:
    def __init__(s, L): s.L = L
def sample(L, px, py):
    if isinstance(L, CU): px, py, L = (np.asarray(px, np.float32) - CU_T[0]) / CU_SX + CU_O[0], (np.asarray(py, np.float32) - CU_T[1]) / CU_SY + CU_O[1], L.L
    px, py = np.broadcast_arrays(np.asarray(px, np.float32), np.asarray(py, np.float32))
    return cv2.remap(L, px.copy(), py.copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
cu = cv2.cvtColor(cv2.imread(REF.replace('Cindy_fb.png', 'Cindy_face_cu.png')), cv2.COLOR_BGR2RGB).astype(np.float32); CHh, CWw = cu.shape[:2]
Mcu = np.float32([[1 / CU_SX, 0, CU_O[0] - CU_T[0] / CU_SX], [0, 1 / CU_SY, CU_O[1] - CU_T[1] / CU_SY]])
tocu = lambda m: cv2.warpAffine(m.astype(np.uint8), Mcu, (CWw, CHh), flags=cv2.INTER_NEAREST) > 0
def fill_cu(valid, soft=1.5):
    _, lab = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.nonzero(valid); lut = np.zeros((lab.max() + 1, 3), np.float32); lut[lab[yy, xx]] = cu[yy, xx]
    return CU(np.where(valid[..., None], cu, cv2.GaussianBlur(lut[lab], (0, 0), soft * 3)).astype(np.float32))
cR, cB = cu[..., 0], cu[..., 2]; cl = cu.mean(2); cskin = (cR - cB > 14) & (cl > 70)
feat = tocu(poly([(522, 170), (626, 170), (626, 276), (522, 276)]))
FACE = fill_cu(tocu(poly(FACEP, -2)) & (cskin | feat))
SKIN = ENV('SKIN', 1.0)
skin_c = np.median(img[(ys > 222) & (ys < 245) & (((xs > 527) & (xs < 540)) | ((xs > 606) & (xs < 619))) & skinlike], 0) * SKIN
hand_c = np.median(img[me & (ys > 925) & (ys < 1000) & ((xs < 375) | (xs > 765)) & skinlike], 0) * SKIN
leg_c = np.median(img[me & skinlike & (ys > 1000) & (ys < 1250) & (np.abs(xs - 565) < 180)], 0) * SKIN
prof = A([np.median(img[y, hairm[y]], 0) if hairm[y].sum() > 8 else [0, 0, 0] for y in range(44, 392)], np.float32)
prof[prof.sum(1) == 0] = np.median(prof[prof.sum(1) > 0], 0)
prof = np.maximum(cv2.blur(prof.reshape(-1, 1, 3), (1, 25)).reshape(-1, 3), A([18, 15, 13]))
hair_at = lambda py: np.stack([np.interp(py, np.arange(44, 392), prof[:, j]) for j in range(3)], -1)
print('colours skin', skin_c, 'hand', hand_c, 'leg', leg_c, 'hair', prof[10], prof[200])

# ================================================================== HEAD: the generic head bent onto her face (landmarks taken through the close-up registration)
LM = A([(-1.6, 9.9, 557, 197), (1.6, 9.9, 590, 197), (-3.05, 10.15, 545, 197), (3.05, 10.15, 602, 197), (-4.5, 10.3, 532.4, 196), (4.5, 10.3, 616.2, 196),
        (0, 6.4, 573.5, 235), (-1.55, 6.0, 561.4, 242.6), (1.55, 6.0, 586.1, 242.6), (0, 5.35, 573.5, 246.7), (-1.4, 11.5, 562.5, 182), (1.4, 11.5, 584.5, 182),
        (-3.9, 12.1, 531, 178.5), (3.9, 12.1, 617, 178.5), (-2.5, 4.0, 550.5, 260.8), (2.5, 4.0, 597, 260.8), (0, 3.95, 573.5, 261.4), (0, 2.9, 573.5, 269.6), (0, 4.6, 573.5, 254.6),
        (0, .1, 573.5, 298), (-1.9, .6, 557, 295), (2.0, .6, 590, 295), (-4.2, 2.1, 537, 287), (4.4, 2.1, 610, 287), (-6.1, 5.6, 521, 262), (6.1, 5.4, 626, 262),
        (-6.6, 8.6, 516, 228), (6.6, 8.6, 630, 228), (0, 9.2, 573.5, 207), (0, 14, 573.5, 162), (0, 17.4, 573.5, 129), (-4.3, 14.6, 531, 156), (4.6, 14.6, 616, 156)], float)
HCX = 0.0; FS = .96; XS = ENV('XS', .90)
ZT = [(-12, -11.6), (0, 0), (10, 9.6), (17.4, 16.4), (22.2, 20.0)]
zt = lambda z: tab(z, ZT); izt = lambda z: tab(z, [(b, a) for a, b in ZT])
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - HCP) * PX + (1 - w) * (x * XS)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, s_ in ((-5, .84), (-4, .83), (-3, .84), (-2, .88), (-1, .95)): full[i, :, 0] = x[i] * s_      # slim neck
full[..., 1] = f * FS; full = full + A([0, HF, HZ])
def paint_head(d):
    x, z, f, g, py = d['x'], d['z'] - HZ, d['f'] - HF, d['grid'], d['py']
    c = sample(FACE, HCP + x / PX, np.maximum(py, 140))
    dk = ss(.86, .70, c.mean(-1) / skin_c.mean()) * ss(3.0, 4.5, np.abs(x)) * ss(4.6, 3.0, f); side = np.maximum.reduce([ss(4.0, 1.0, f) * ss(2.0, 4.2, np.abs(x)), ss(2.2, -.4, f), dk])[..., None]      # V4: photo hair on the jaw side (seen only from the side) -> skin
    c = c * (1 - side) + (skin_c * .82 + noise(x.shape, 3, 3, 2)[..., None]) * side      # V2: the back of the head is skin (the nape shows now), never the mirrored face
    nk = sample(CHEST, HCP + x / PX * .9, np.clip(py, 300, 340)) * (1 - .12 * ss(0, -4.5, f))[..., None]
    nk = np.where((nk.mean(-1) < skin_c.mean() * .7)[..., None], skin_c * .85, nk); bn = np.maximum(ss(1.5, -1.5, f), ss(2.5, 4.0, np.abs(x)))[..., None]; nk = nk * (1 - bn) + skin_c * .84 * bn      # back of the neck: plain skin (no throat shadow mirrored onto the nape)                       # V4: no photo hair strands on the neck sides
    k = ss(g.V[-6] + .002, g.V[-5], d['v'])[..., None]; c = c * (1 - k) + nk * k
    scalp = np.clip(ss(16.3, 16.6, z) + ss(.5, -1.5, f) * ss(3.6, 4.8, z) + ss(4, -3, py - (124 + 36 * np.minimum(np.abs(x / PX) / 36, 1.25) ** 3)) * ss(1.5, 3.5, f), 0, 1)[..., None]       # curved hairline, sweeping back at the temples
    return c * (1 - scalp) + hair_at(py) * .9 * scalp
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)
def paint_ear(d):
    u, v = d['u'], d['v']; a = u * 2 * np.pi; c = skin_c * .88 + noise(u.shape, 2, 2, 2)[..., None]
    s = 1 + .06 * G(v, .08, .1) - .16 * G(v, .34, .08) * ss(-.5, .3, np.cos(a) + .5 * np.sin(a)) - .38 * ss(.62, .9, v) * ss(.9, -.4, np.sin(a))
    return c * s[..., None]
a = np.linspace(0, 2 * np.pi, 11)
for i, sg in enumerate((-1, 1)):
    dv, nr = unit(A([sg * .56, -.83, 0])), unit(A([sg * .83, .56, 0])); o = A([sg * 6.5 * XS, HF - .15, HZ + (CHIN - 222) * PX]); R = []
    for rd, h in ((1, 0), (.98, .22), (.74, .12), (.4, -.1), (0, -.15)):
        lobe = 1 - .38 * ss(.1, -1, np.sin(a)); R.append(o + (np.cos(a) * 1.2 * rd * lobe)[:, None] * dv + (np.sin(a) * 1.6 * rd)[:, None] * A([0, -.12, 1]) + nr * h)
    pass                                                                         # ears stay hidden under the hair, as in the reference

# ================================================================== JACKET SHAPE (dark red leather, padded shoulders, fitted waist, little peplum)
S_HW = [(318, 5.0), (326, 8.0), (334, 10.4), (345, 12.2), (360, 13.2), (380, 13.6), (400, 13.6), (450, 13.6), (500, 13.6), (560, 13.0), (600, 13.0), (650, 13.4), (700, 14.0), (748, 14.8)]
S_FF = [(318, 1.8), (330, 3.2), (345, 4.8), (370, 6.5), (410, 8.5), (450, 9.8), (480, 10.0), (520, 9.0), (560, 7.4), (600, 6.8), (660, 7.0), (748, 7.8)]
S_FB = [(318, -7.0), (330, -7.8), (345, -8.6), (390, -9.4), (440, -9.6), (500, -8.6), (560, -7.4), (620, -7.0), (680, -8.0), (748, -9.0)]
bust = lambda x, py: 1.0 * (G(np.abs(x), 5.2, 2.6) - .5 * G(x, 0, 2.0)) * G(py, 470, 40)
def push_out(P, margin, p=2.4):
    P = P.copy(); py = PY(P[..., 2]); hw, ff, fb = tab(py, S_HW) + margin, tab(py, S_FF) + margin, tab(py, S_FB) - margin
    fm, hd = (ff + fb) / 2, (ff - fb) / 2; r = (np.abs(P[..., 0]) / hw) ** p + (np.abs(P[..., 1] - fm) / hd) ** p; r = r ** (1 / p)
    k = np.where((r < 1) & (py > 318) & (py < 760), 1 / np.maximum(r, .3), 1.0)
    P[..., 0] *= k; P[..., 1] = fm + (P[..., 1] - fm) * k; return P

# ================================================================== HAIR: dark brown, pulled back into a ponytail, loose volume over the ears, strands framing the face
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
            lip = body[:1] if ff and py < 110 else body[:1] + A([[.35 * sg, -.9, 0]])
            sides.append(np.concatenate([lip, body]))
        out.append(np.concatenate([sides[0], sides[1][-2::-1]]))
    return A(out)
N_ = None
HROWS = [(52, 534, 573, 573, 612, -4.0, -.6, 0, 2.2), (64, 511, 573, 573, 627, -6.4, -.6, 0, 4.6), (78, 498, 573, 573, 637, -8.2, -.6, 0, 6.8), (92, 490, 573, 573, 645, -9.2, -.6, 0, 8.2),
         (108, 485, 573, 573, 652, -9.7, -.6, 0, 8.9), (122, 479, 573, 573, 656, -10.0, -.6, 0, 9.3),                       # V2: hairline high in the middle (centre part at py ~125), as in the reference
         (132, 479, 562, 588, 658, -10.0, -.7, N_), (146, 478, 551, 604, 661, -10.1, -.9, N_), (165, 477, 537, 614, 660, -10.0, -1.2, N_),
         (190, 478, 525, 624, 657, -9.6, -1.6, N_), (215, 482, 521, 625, 651, -9.0, -2.2, N_), (240, 488, 522, 622, 643, -8.3, -3.0, N_), (266, 497, 526, 618, 634, -7.6, -3.6, N_)]      # hair pulled back: ends over the ears / at the nape
up = hair_rows(HROWS)
top = up[0].copy(); top[:, 0] = 0; top[:, 1] = -.8; top[:, 2] = (CHIN - 44) * PX; up = np.concatenate([top[None], up])
HAIRP = up + A([0, HF, HZ])
HAIRP = np.where((PY(HAIRP[..., 2]) > 300)[..., None], push_out(HAIRP, .8), HAIRP)
for ri, rpy, dup in ((-3, 215, 0), (-2, 240, -.8), (-1, 266, -2.4)):      # V4 (side view): only the lock framing the face hangs low (to the chin); behind it the edge climbs to py ~205 -> ear zone + nape open
    fr_ = HAIRP[ri, :, 1] - HF; HAIRP[ri, :, 2] += ss(1.5, -1.0, fr_) * np.maximum(rpy - (212 + 46 * ss(-.5, -3.5, fr_)), 0) * PX + ss(1.0, 3.0, fr_) * dup      # V5: the back of the head stays covered down to py ~250 (no bald nape); only the ear zone opens
for ri in (-3, -2, -1):                                                                          # V5: smooth the bottom edge along the row (no zigzag)
    zz = HAIRP[ri, :, 2].copy(); HAIRP[ri, 1:-1, 2] = zz[:-2] * .25 + zz[1:-1] * .5 + zz[2:] * .25
for ri, a_ in ((-4, .05), (-3, .12), (-2, .20), (-1, .28)):                                     # V4: side hair tucked in toward the head at the bottom (no helmet rim in the side view)
    fr_ = HAIRP[ri, :, 1] - HF; HAIRP[ri, :, 0] *= 1 - a_ * ss(-1.0, -4.0, fr_); HAIRP[ri, :, 1] = np.where(fr_ < -3, HF + fr_ * (1 - a_ * .8), HAIRP[ri, :, 1])
def paint_hair(tipamp, shade, back=None):
    def fn(d):
        sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.2, .11) + one(4, .12) + one(12, .10) + noise(sh, max(1.2 * k, .4), 40 * k, .10) + noise(sh, 5 * k, 26 * k, .07)
        px, py = HCP + d['x'] / PX, d['py']; base = hair_at(np.clip(py, 44, 391))
        base = base + (16 * G(py, 80, 22) + 8 * G(py, 140, 22))[..., None] * A([1, 1, 1.05])
        c = base * np.clip(1 + .55 * st, .65, 1.35)[..., None] + st[..., None] * 2
        wf = ss(.8, 3.8, d['f'] - HF)[..., None]; c = c * (1 - shade * ss(.6, 1, v))[..., None]
        hs = np.minimum(sample(HAIR, px, np.clip(py, 44, 212)), base * 1.45); c = c * (1 - wf) + hs * wf        # no pale wisps / background from the photo on the hair shell
        wb = ss(-5, -8, d['f'] - HF)[..., None]; c = c * (1 - wb * .6) + np.minimum(bsample(BHAIR, px, np.clip(py, 60, 300)), base * 1.45) * wb * .6        # the back view's combed-back strands
        e = np.cumsum(rng.uniform(.6, 1.5, 40)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, 39)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = rng.uniform(.0, .5, 40)[i]
        al = np.where(v <= (1 - tipamp * (ln + (1 - ln) * t ** 1.3))[None], 255, 0).astype(np.float32)
        return np.concatenate([np.clip(c, 4, 255), np.broadcast_to(al, sh)[..., None]], -1)
    return fn
add('Hair', HAIRP, (384, 0, 768, 352), paint_hair(.30, .10), mat=1, group=1)
STR = (928, 200, 1024, 232)
def strand(sg):
    rows = []
    for py, xo, fo, w_ in ((205, 60, 1.6, 2.4), (235, 61, 1.5, 2.6), (262, 59, 1.3, 2.6), (288, 56, 1.4, 2.0), (305, 56, 1.7, 1.0)):      # V2: wisps from inside the locks down to the collarbone
        x = sg * xo * PX; z = float(Z(py)) + 0 * xo; f = fo + HF
        rows.append([(x - sg * w_ * .5, f + .25, z), (x, f + .45, z), (x + sg * w_ * .5, f - .1, z)])
    return A(rows)
def paint_strand(d):
    sh = d['u'].shape; u, v = d['u'], d['v']; k = RES / 1024
    st = noise((1, sh[1]), max(.8 * k, .3), .1, .15) + noise(sh, max(1 * k, .4), 20 * k, .1)
    c = hair_at(np.full(sh, 150.)) * np.clip(1.0 + .5 * st, .6, 1.5)[..., None]
    gap = noise((1, sh[1]), max(.6 * k, .3), .1, 1) > .55
    al = np.where((v < 1 - .45 * np.abs(np.sin(u * 11))) & (np.abs(u - .5) < .5 - .2 * v) & ~gap, 255., 0.)
    return np.concatenate([c, al[..., None]], -1)
pass                                                                             # V4: thin wisps dropped (read as black strings on the cheek from the side)
# ponytail: tied high on the back of the head, hangs to the collar
PT = A([[0, -9.7, Z(120)], [0, -11.3, Z(136)], [0, -12.1, Z(158)], [0, -12.3, Z(182)], [0, -11.9, Z(205)], [0, -11.2, Z(225)]]) + A([0, HF, 0])      # V3: short tail (user: back hair short), ends at the nape
PR_ = A([1.35, 1.75, 1.85, 1.6, 1.15, .45])
def paint_tail(d):
    sh = d['u'].shape; u, v = d['u'], d['v']; k = RES / 1024
    st = noise((1, sh[1]), max(1.0 * k, .35), .1, .12) + noise((1, sh[1]), 4 * k, .1, .12) + noise(sh, max(1.2 * k, .4), 30 * k, .08)
    c = hair_at(np.full(sh, 200.)) * np.clip(1 + .6 * st, .6, 1.4)[..., None] * (1.12 - .2 * v)[..., None] + (10 * G(np.mod(u * 3, 1), .5, .2) * (1 - v))[..., None]
    e = np.cumsum(rng.uniform(.6, 1.5, 24)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, 23); t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2)
    al = np.where(v <= (1 - .18 * (.3 + .7 * t ** 1.3))[None], 255, 0).astype(np.float32)
    return np.concatenate([c, np.broadcast_to(al, sh)[..., None]], -1)
tl = tube(PT, PR_, 8, A([1., 0, 0]))[:-1]; add('Hair', tl, (768, 200, 896, 280), paint_tail, mat=1, group=2)
TIE = (896, 200, 928, 232)
_d = unit(PT[1] - PT[0]); tie = tube(A([PT[0] + _d * .5, PT[0] + _d * 1.6]), A([1.65, 1.7]), 8, A([1., 0, 0]))
add('Hair', tie, TIE, lambda d: np.broadcast_to(A([22, 18, 17.]), d['P'].shape) + noise(d['u'].shape, 1, 1, 2)[..., None], group=3)

# ================================================================== TORSO under the jacket: neck, chest, clover necklace, white cami (V neckline) tucked in the shorts
nl = full[-1]
CT = [(float(PY(nl[0, 2])), float(nl[:, 0].max()), float(nl[:, 1].max()), float(nl[:, 1].min())), (345, 9.0, 3.6, -7.4), (370, 11.6, 5.8, -8.2), (410, 12.2, 7.8, -8.6),
      (460, 12.0, 8.9, -8.2), (500, 11.4, 8.5, -7.6), (540, 10.6, 7.0, -6.9), (600, 10.4, 6.0, -6.4), (660, 11.2, 6.2, -7.0), (720, 12.4, 6.8, -7.8), (770, 13.0, 7.0, -8.4)]
chest = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 17), 2.1 if py < 372 else 2.3, 0, Z(py)) for py, hw, ff, fb in CT])
for r_ in chest: r_[:, 1] += (r_[:, 1] > 0) * bust(r_[:, 0], float(PY(r_[0, 2]))) * .9
def paint_chest(d):
    x, py, f = d['x'], d['py'], d['f']; fr = sample(CHEST, HCP + x / PX, np.clip(py, 300, 755))
    sd = np.where((py < 352)[..., None], skin_c * .92, cami_c * (.9 + .06 * G(x, 0, 6))[..., None])
    k = (ss(4.5, 7.0, np.abs(x)) + ss(1.5, -2.0, f)).clip(0, 1)[..., None]; return fr * (1 - k) + sd * k
add('Torso', chest, (768, 0, 1024, 200), paint_chest)

# ================================================================== JACKET: open front (edges ~5 cm off centre), notched lapels + collar, a strap with a buckle across the chest
JY = [322, 334, 348, 365, 390, 420, 455, 490, 525, 545, 575, 610, 650, 690, 725, 748]
EDGE = [(322, 4.4), (360, 4.9), (430, 5.2), (500, 4.6), (545, 4.0), (600, 5.3), (680, 6.3), (748, 7.4)]           # half opening (cm) per photo row
NC = 13
def jrow(py, sg, grow=0.):
    hw, ff, fb = tab(py, S_HW) + grow, tab(py, S_FF) + grow, tab(py, S_FB) - grow
    xe = min(tab(py, EDGE), hw * .9); pe = np.arcsin(np.clip(xe / hw, 0, 1) ** (1 / (2 / 2.4)))
    psi = pe + (np.pi - pe) * (np.linspace(0, 1, NC) ** 1.15); r = ring(hw, ff, fb, psi, 2.4, 0, Z(py)); r[-1, 0] = 0
    r[:, 1] += (r[:, 1] > 0) * bust(r[:, 0], py); r[:, 0] *= sg; return r
jr, jl = A([jrow(py, 1) for py in JY]), A([jrow(py, -1) for py in JY]); jacket = np.concatenate([jr, jl[:, -2::-1]], 1)
def paint_jacket(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, S_HW); uq, q = wrapq(x, f, hw, tab(py, S_FF), tab(py, S_FB))
    fr = sample(JACKET, HCP + x / PX * .985, np.clip(py, 318, 744)); s = uq * hw
    bk = bsample(BJACKET, HCP + s / PX, np.clip(py, 330, 744))
    k = ((1 - ss(.80, .97, np.abs(uq))) * (q < 0))[..., None]; c = fr * (1 - k) + bk * k
    return c * (1 - .35 * G(py, 745, 2.2))[..., None]                                              # hem edge
add('Jacket', jacket, (0, 352, 640, 672), paint_jacket, group=1)
DARK, DK2 = (960, 280, 1024, 316), (960, 316, 1024, 352)
def paint_lining(d): return A([40, 18, 18.]) + noise(d['x'].shape, 2, 2, 1.5)[..., None]
e = jacket[-1]; add('Jacket', A([e, e * A([.96, .96, 1]), e * A([.88, .88, 1]) + A([0, 0, 2.4])]), DARK, paint_lining, inward=True, group=2)
for i, J in enumerate((jr, jl)):                                                      # the open front edges get a turned-in facing (no paper-thin edge)
    e = J[:, 0]; inn = e * A([.93, 1, 1]) - A([0, .8, 0]); add('Jacket', A([e, inn]).transpose(1, 0, 2), DARK, paint_lining, inward=i == 0, group=3 + i)
# ---- collar (round the back of the neck, folded down) + notched lapel down to the strap, one strip per side
LAP = (896, 232, 1024, 280)
def strip_pts(sg):
    J = jr if sg > 0 else jl; rows = []
    back = J[0, ::-1]                                                                   # neckline from the back centre to the front edge
    edge = J[1:, 0][[i for i, py in enumerate(JY[1:]) if py <= 545]]
    for k_, p in enumerate(back):
        n = unit(A([p[0], p[1] - (tab(322, S_FF) + tab(322, S_FB)) / 2, 0])); up_ = A([0, 0, 1.])
        rows.append([p + up_ * .9 + n * .1, p + up_ * .2 + n * .9, p + n * .8 - up_ * 2.4, p + n * .45 - up_ * 3.8])
    for k_, p in enumerate(edge):
        py = float(PY(p[2])); n = unit(A([p[0], p[1] - (tab(py, S_FF) + tab(py, S_FB)) / 2, 0])); l = unit(A([sg * 1., -abs(p[0]) * .08 * 0 - .25 * (p[1] < 0), 0]))
        l = unit(l - n * (l @ n)); w_ = tab(py, [(334, 4.2), (360, 4.4), (372, 3.0), (380, 4.6), (430, 3.6), (500, 1.6), (545, .2)])          # notch at py ~372
        rows.append([p + n * .2, p + n * .75 + l * w_ * .35, p + n * .85 + l * w_ * .75, p + n * .5 + l * w_])
    return A(rows)
def paint_strip(d):
    P = d['P']; x, f, py = P[..., 0], P[..., 1], PY(P[..., 2])
    fr = sample(JACKET, HCP + x / PX, np.clip(py, 318, 560)); bk = bsample(BJACKET, HCP + x / PX, np.clip(py, 322, 400))
    c = np.where((f > 0)[..., None], fr, bk) * 1.05; return c * (1 - .3 * G(d['u'], 0, .06) - .25 * G(d['u'], 1, .06))[..., None]
for i, sg in enumerate((1, -1)): add('Jacket', strip_pts(sg), LAP, paint_strip, group=5 + i, ref=[0, 0, float(Z(300))])
# ---- strap across the opening + buckle
STRAP = (384, 672, 768, 704); METAL = (384, 704, 416, 736)
psis = np.radians(np.linspace(-62, 62, 17))
strap = A([ring(tab(py, S_HW) + .45, tab(py, S_FF) + .45, tab(py, S_FB) - .45, psis, 2.4, 0, Z(py)) for py in (531, 535, 552, 556)])
for r_ in strap: r_[:, 1] += bust(r_[:, 0], float(PY(r_[0, 2]))) + .15 * G(r_[:, 0], 0, 3)
strap[0] -= A([0, .3, 0]); strap[-1] -= A([0, .3, 0])
def paint_strap(d):
    x, py = d['x'], d['py']; c = sample(JACKET, HCP + x / PX, np.clip(py, 532, 556)) * .8
    c = c * (1 + .25 * (G(py, 534.5, .8) + G(py, 552.5, .8)))[..., None]; return c
add('Jacket', strap, STRAP, paint_strap, group=7)
def paint_metal(d):
    u, v = d['u'], d['v']; return A([200, 196, 188.]) * (.70 + .30 * np.cos(u * 4 * np.pi))[..., None] + (noise(u.shape, 2, 2, 8) + 22 * np.sin(v * 40))[..., None]
fz = lambda py: float(tab(py, S_FF)) + .9 + float(bust(0, py))
for j, (pa, pb) in enumerate((((-1.5, 536), (1.5, 536)), ((1.5, 536), (1.5, 552)), ((1.5, 552), (-1.5, 552)), ((-1.5, 552), (-1.5, 536)), ((0, 536), (0, 552)))):
    P0 = A([pa[0], fz(pa[1]), float(Z(pa[1]))]); P1 = A([pb[0], fz(pb[1]), float(Z(pb[1]))])
    add('Jacket', tube(A([P0, (P0 + P1) / 2, P1]), A([.22, .22, .22]), 4, A([0, 1., 0])), METAL, paint_metal, group=8 + j)

# ---- sleeves to the wrist with turned-back bell cuffs, hands
SLY = [356, 378, 404, 450, 500, 600, 700, 780, 815, 822, 850, 880, 896]
SLX = [114, 146, 162, 168, 172, 182, 193, 202, 207, 208, 213, 220, 224]
SLR = [22, 33, 36.5, 37.5, 37, 36.5, 36, 35.5, 36, 39, 42, 45.5, 47]
SLF = [-1.4, -1.4, -1.5, -1.6, -1.7, -1.6, -1.3, -.9, -.7, -.7, -.5, -.3, -.2]
SL = list(zip(SLX, SLY, SLR, SLF)); CUFF = 818
def runs(y, lo=0, hi=None, m=None):
    m = mask if m is None else m; hi = W if hi is None else hi; w_ = np.flatnonzero(m[int(y), lo:hi]) + lo
    if not len(w_): return []
    b = np.flatnonzero(np.diff(w_) > 1); return list(zip(np.r_[w_[0], w_[b + 1]], np.r_[w_[b], w_[-1]]))
CPL = A([[HCP - xo, y] for xo, y, r, f in SL], float); CPR = A([[HCP + xo, y] for xo, y, r, f in SL], float)
def sleeve(sg):
    C = A([[sg * xo * PX, f, float(Z(y))] for xo, y, r, f in SL]); n = len(C); rows, frames = [], []
    a = np.linspace(0, 2 * np.pi, 11) + np.pi
    for i in range(n):
        T = unit(A([sg * .8, 0, -1.])) if i == 0 else unit(C[min(i + 1, n - 1)] - C[i - 1])
        e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2)
        if e1[0] * sg < 0: e1 = -e1
        r = SL[i][2] * PX; w = 1 + (.03 if 3 <= i <= 8 else 0) * np.sin(a * 3 + i * 2); w[-1] = w[0]
        rows.append(C[i] + (np.cos(a) * r * w)[:, None] * e1 + (np.sin(a) * r * 1.06 * w)[:, None] * e2); frames.append((C[i], T, e1, e2))
    return A(rows), frames
def paint_sleeve(sg):
    Cp = (CPR if sg > 0 else CPL); rp = A(SLR, float); sy = A(SLY, float)
    def fn(d):
        g, v, u = d['grid'], d['v'], d['u']; I = lambda q: np.interp(v, g.V, q)
        cx, cy, r = I(Cp[:, 0]), I(Cp[:, 1]), I(rp)
        a = u * 2 * np.pi + np.pi; t = np.cos(a); uq = .62 * t + .38 * np.arcsin(np.clip(t, -1, 1)) / (np.pi / 2); back = np.sin(a) < 0
        px = cx + sg * uq * r * .85
        fr = sample(JACKET, px, np.clip(cy, 340, 905)); bk = bsample(BJACKET, px, np.clip(cy, 340, 905))
        c = np.where(back[..., None], bk, fr); rowy = I(sy)
        return c * (1 - .35 * G(rowy, CUFF, 2.5) - .25 * G(rowy, 894, 2))[..., None]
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
def hand(sg, frame, idx):
    C, T = frame; o = C + T * .4 + A([sg * .35, 0, .2]); med = A([-sg * 1., 0, 0])
    u = unit(A([sg * .12, .05, -.99])); w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n
    ph = lambda a, b, c: o + (u * a + w * b + n * c) * HS
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a, hw, th, cn in [(-4.5, 1.8, 1.55, 0), (.3, 2.15, 1.6, 0), (2.6, 2.7, 1.5, .1), (5.2, 3.2, 1.35, .12), (7.6, 3.35, 1.05, .05), (8.5, 3.0, .7, 0)]:
        P.append([ph(a - .7 * (a > 7) * max(0, -np.sin(q)), hw * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, cn + th * np.cos(q)) for q in t])
    P.append([ph(8.6, 0, 0)] * 9)
    PR, FR = (768, 280, 864, 352), (864, 280, 960, 352)
    add('Hands', P, PR, paint_skin('palm'), group=idx)
    for j, (b, a0, L, r, curl, spr) in enumerate([(2.45, 7.7, 6.2, .72, (12, 18, 14), 5), (.8, 8.0, 6.9, .75, (16, 22, 16), 1),
                                                  (-.8, 7.8, 6.4, .72, (18, 26, 18), -3), (-2.25, 7.0, 5.1, .63, (22, 30, 20), -8)]):
        p = ph(a0 - .6, b, .05); pts = [p]; th = 0; d0 = u * np.cos(np.radians(spr)) + w * np.sin(np.radians(spr))
        for seg, cu_ in zip((.46, .30, .24), curl):
            th += np.radians(cu_); p = p + (d0 * np.cos(th) + n * np.sin(th)) * L * HS * seg; pts.append(p)
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r * HS, 5, n), FR, paint_skin('finger'), group=idx + 1 + j)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.2 * HS; p2 = p1 + d2 * 2.4 * HS; p3 = p2 + d3 * 1.8 * HS
    add('Hands', tube([b0, p1, p2, p3], A([1.25, .97, .83, .62]) * HS, 5, unit(n - w * .35)), FR, paint_skin('finger'), group=idx + 6)
for i, sg in enumerate((-1, 1)):
    S, fr = sleeve(sg); x0 = 640 + 192 * i
    add('Jacket', S, (x0, 352, x0 + 192, 672), paint_sleeve(sg), group=10 + i)
    C, T, e1, e2 = fr[-1]; e = S[-1]; m = e.mean(0)
    add('Jacket', A([e, m + (e - m) * .92 - T * .3, m + (e - m) * .55 - T * 2.0]), DARK, paint_lining, inward=True, group=12 + i)
    hand(sg, (C - T * 1.6 + A([sg * .2, 0, 0]), T), 20 + i * 10)
    wr = tube(A([C - T * 6, C - T * 1.0]), A([2.2, 2.0]), 8, A([0, 1., 0]))[:-1]                                    # wrist inside the bell cuff
    add('Hands', wr, (768, 280, 864, 352), paint_skin('palm'), group=40 + i)

# ================================================================== SHORTS: light grey-blue washed denim, rolled cuffs, back pockets (from the back view)
KT = [(745, 13.4, 7.6, -8.8), (770, 14.2, 8.0, -9.6), (810, 15.0, 8.4, -10.6), (850, 15.8, 8.6, -11.2), (885, 16.2, 8.4, -11.0), (905, 16.2, 8.0, -10.4)]
KT_ = lambda i: [(r[0], r[i]) for r in KT]
PSIJ = np.linspace(-np.pi, np.pi, 33)
def krow(py, grow=0.): r = ring(tab(py, KT_(1)) + grow, tab(py, KT_(2)) + grow, tab(py, KT_(3)) - grow, PSIJ, 2.3, -.7, Z(py)); return r
pel = A([krow(746, -.3), krow(744, .15), krow(752, .2), krow(765, .1), krow(800), krow(840), krow(875), krow(900), krow(912)])
def paint_shorts_hip(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, KT_(1)); uq, q = wrapq(x + .7, f, hw, tab(py, KT_(2)), tab(py, KT_(3))); s = uq * hw
    fr = sample(SHORTS, HCP + x / PX * .98, np.clip(py, 748, 925)); bk = bsample(BSHORTS, HCP - .7 / PX + s / PX, np.clip(py, 748, 925))
    k = ((1 - ss(.80, .98, np.abs(uq))) * (q < 0))[..., None]; return fr * (1 - k) + bk * k
add('Shorts', pel, (0, 672, 384, 800), paint_shorts_hip, group=1, uw=np.ones(len(PSIJ) - 1))
e = pel[-1]; m = e.mean(0); add('Shorts', A([e, m + (e - m) * .7 + A([0, 0, 2.0]), np.tile(m + A([0, 0, 4.0]), (len(e), 1))]), DK2,
                                lambda d: np.broadcast_to(A([38, 40, 44.]), d['P'].shape), inward=True, group=2)
LEGC = {-1: 476.5, 1: 654.0}                                                          # photo centre of each leg opening
LA = np.radians(np.r_[np.linspace(-180, 180, 17)])
for i, sg in enumerate((-1, 1)):
    cx = (LEGC[sg] - HCP) * PX; R = []
    for py, hw, ff, fb in ((892, 7.7, 8.0, -9.2), (905, 7.9, 8.1, -9.3), (912, 8.15, 8.3, -9.5), (926, 8.2, 8.3, -9.4), (929, 7.5, 7.6, -8.6)):
        R.append(ring(hw, ff, fb, LA, 2.2, cx, Z(py)))
    R = A(R); R[:, -1] = R[:, 0]
    def paint_cuff(d, sg=sg, cx=cx):
        x, py, f = d['x'], d['py'], d['f']; uq, q = wrapq(x - cx, f, 8.0, 8, -9.3, .4); px = LEGC[sg] + uq * 8.0 / PX * .95
        fr = sample(SHORTS, px, np.clip(py, 880, 930)); bk = bsample(BSHORTS, px, np.clip(py, 880, 918))
        k = ((1 - ss(.7, .95, np.abs(uq))) * (q < 0))[..., None]; c = fr * (1 - k) + bk * k
        return c * (1 - .3 * G(py, 912, 1.5))[..., None]                                            # roll line
    add('Shorts', R, (0 + 192 * i, 800, 192 + 192 * i, 848), paint_cuff, group=3 + i)
    e = R[-1]; m = e.mean(0); add('Shorts', A([e, m + (e - m) * .9 + A([0, 0, 1.5])]), DK2, lambda d: np.broadcast_to(A([38, 40, 44.]), d['P'].shape), inward=True, group=5 + i)

# ================================================================== BARE LEGS
LE = np.zeros((2, H, 2))
for y in range(900, H):
    r = [q for q in runs(y) if q[1] - q[0] > 80 and abs((q[0] + q[1]) / 2 - 565) < 200]
    l_ = [q for q in r if (q[0] + q[1]) / 2 < 565]; r_ = [q for q in r if (q[0] + q[1]) / 2 > 565]
    if y > 945 and l_ and r_: LE[0, y] = (l_[0][0], min(l_[-1][1], 561)); LE[1, y] = (r_[-1][1], max(r_[0][0], 569))
    elif y > 945: LE[:, y] = LE[:, y - 1]
for y in range(945, -1, -1): LE[:, y] = LE[:, 946]                                  # V2: also above 900, else the blur below pulls the top rings out through the shorts
LE[:, 1690:] = LE[:, 1690:1691]
for j in range(2):
    for c_ in range(2): LE[j, :, c_] = cv2.blur(LE[j, :, c_].reshape(-1, 1), (1, 21)).ravel()
def edges(j, y): y = int(y); o, n = LE[j, y]; return o, n
LGD = [(905, 7.0, -7.6, -.4), (980, 6.6, -6.9, -.4), (1080, 5.9, -6.1, -.3), (1180, 5.1, -5.2, -.1), (1260, 4.5, -4.5, .2), (1300, 4.3, -4.4, .3), (1360, 4.0, -5.2, .3),
       (1420, 3.9, -5.6, .1), (1500, 3.7, -5.0, 0), (1600, 3.3, -4.2, -.1), (1680, 3.0, -3.6, -.2), (1760, 3.2, -3.6, -.2)]
LY = [905, 940, 980, 1030, 1080, 1130, 1180, 1220, 1260, 1300, 1340, 1380, 1420, 1460, 1500, 1550, 1600, 1650, 1700, 1760]
def legring(j, y, ang):
    o, n = edges(j, max(y, 946)); hw = abs(o - n) / 2 * PX; cx = ((o + n) / 2 - HCP) * PX
    ff, fb, fc = tab(y, [(r_[0], r_[1]) for r_ in LGD]), tab(y, [(r_[0], r_[2]) for r_ in LGD]), tab(y, [(r_[0], r_[3]) for r_ in LGD])
    r = ring(hw, ff + fc, fb + fc, ang, 2.15, cx, Z(y)); r[-1] = r[0]; return r
def paint_leg(j):
    E = LE[j]
    def fn(d):
        x, f, py = d['x'], d['f'], np.clip(d['py'], 990, 1675); I = lambda c: np.interp(py, np.arange(H), E[:, c])
        mid = (I(0) + I(1)) / 2; hwp = np.abs(I(0) - I(1)) / 2; sgn = 1 if j else -1
        uq, q = wrapq((HCP + x / PX - mid) * sgn * PX, f, hwp * PX, 5, -5, .40); px = mid + sgn * uq * hwp * .93
        c = sample(LEGS, px, py); bk = bsample(BLEGS, px, np.maximum(py, 1000))       # below the photo's shadow under the shorts
        k = ((1 - ss(.70, .95, np.abs(uq))) * (q < 0) * ss(975, 1010, d['py']))[..., None]; c = c * (1 - k) + bk * k      # V2: no clamped back strip just under the shorts
        return c * (1 - .15 * ss(.85, 1, np.abs(uq)))[..., None]
    return fn
for j in range(2):
    add('Legs', A([legring(j, y, LA) for y in LY]), (768 + 128 * j, 672, 896 + 128 * j, 1024), paint_leg(j), group=j)

# ================================================================== SNEAKERS: chunky off-white leather low-tops, thick cupsole
shoe_c = np.median(img[me & (ys > 1760) & (ys < 1850) & (lum > 130)], 0); print('shoe', shoe_c)
FT = [(-8.0, 3.6, 0, 10.0), (-7.6, 4.5, 0, 11.4), (-6, 5.0, 0, 11.6), (-3.5, 5.1, 0, 11.0), (0, 5.2, 0, 10.2), (3, 5.3, 0, 9.4), (6, 5.6, 0, 8.6), (9, 5.9, 0, 8.2), (12, 5.9, 0, 7.8),
      (14.5, 5.6, 0, 7.4), (16.2, 5.0, .1, 6.9), (17.5, 3.9, .3, 6.1), (18.3, 2.2, .7, 5.0)]          # V2: taller toe box (chunky sneakers of the sheet)
SOLEH = 4.3
R = []
for f_, w_, b, t in FT:
    S_ = min(SOLEH, (t - b) * .6)
    h = [(0, b), (w_ * .97, b), (w_ * 1.06, b + .4 * S_), (w_ * 1.06, b + S_), (w_ * .95, b + S_ + (t - b - S_) * .5), (w_ * .56, b + (t - b) * .94), (0, t)]
    R.append([(x_, f_, z_) for x_, z_ in h] + [(-x_, f_, z_) for x_, z_ in h[-2::-1]])
R = A(R, float); e0 = R[0].copy(); e0[:, 0] = 0; e0[:, 2] = 4.5; e1 = R[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 2.4; FOOT = np.concatenate([e0[None], R, e1[None]])
SOLE = lambda f: np.interp(f, [q[0] for q in FT], [min(SOLEH, (q[3] - q[2]) * .6) + q[2] for q in FT])
def paint_sneaker(sg):
    def fn(d):
        L = d['grid'].dense(RES, P=FOOT)[1]; x, f, z = L['x'], L['f'], L['z']; k = RES / 1024; sh = x.shape
        c = np.broadcast_to(shoe_c * 1.06, sh + (3,)) + (noise(sh, 3 * k, 3 * k, 3) + noise(sh, 9 * k, 9 * k, 3))[..., None]
        st = SOLE(f); sole = z < st
        c = np.where(sole[..., None], shoe_c * 1.1 * (1 - .10 * ss(st - .9, st - .1, z))[..., None] + noise(sh, 6 * k, 1 * k, 2)[..., None], c)
        c = c * (1 - .35 * G(z, st, .12) - .30 * G(z, .25, .2) - .12 * G(z, st * .5, .1))[..., None]
        c = c * (1 - .18 * G(f, 12.0, .25) * ~sole - .14 * (G(np.abs(x), 3.4, .2) * (f > -2) * (f < 11) * (z > st + 1)))[..., None]
        swoop = (z > st + .6) & (np.abs(np.abs(x) - (4.6 - .08 * f)) < 0) | ((z > st + 1.2) & (z < st + 2.6 + .12 * (6 - np.abs(f - 4))) & (np.abs(x) > 3.8) & (f > -4) & (f < 10))
        c = np.where(swoop[..., None], c * .9, c)                                                                       # side panel
        lace = (np.abs(x) < 2.0) & (f > 1.0) & (f < 11) & (z > 6.0)
        cross = np.abs(np.mod(f - x * .8 * np.sign(np.mod(np.floor(f / 1.5), 2) - .5), 1.5) - .75) < .3
        c = np.where((lace & cross)[..., None], c * .9 + 10, c); c = np.where((lace & ~cross)[..., None], c * .78, c)
        eye = (np.abs(np.abs(x) - 2.3) < .3) & (np.abs(np.mod(f, 1.5) - .75) < .3) & (f > 1.0) & (f < 11) & (z > 5.6)
        c = np.where(eye[..., None], shoe_c * .6, c)
        return c
    return fn
SHOEC = {-1: 434.0, 1: 688.0}
for i, sg in enumerate((-1, 1)):
    xc = (SHOEC[sg] - HCP) * PX; a = np.radians(9 * sg); x_, f_ = FOOT[..., 0] * sg, FOOT[..., 1]
    add('Sneakers', np.stack([x_ * np.cos(a) + f_ * np.sin(a) + xc, -x_ * np.sin(a) + f_ * np.cos(a) + .2, FOOT[..., 2]], -1), (192 * i, 848, 192 + 192 * i, 1024), paint_sneaker(sg),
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
for name in ['Head', 'Hair', 'Torso', 'Jacket', 'Hands', 'Shorts', 'Legs', 'Sneakers']:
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
    meshes.append(dict(name='Cindy_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Cindy_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Cindy_PS2_V6', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_cindy'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Cindy_Body'), mt('Cindy_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')

