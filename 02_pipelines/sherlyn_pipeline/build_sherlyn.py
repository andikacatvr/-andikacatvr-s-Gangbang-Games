"""Sherlyn V1: every body part is a real cross-section loft (own side profile); textures are
baked per part from the reference image.
usage: build_sherlyn.py ref.png mask.png out.glb [atlas_res]
Work space: x = image right, f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, json, struct
import numpy as np, cv2
REF, MASK, OUT = sys.argv[1:4]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
PX = 169.85 / (1886 - 18); CX = 562.0   # same height as Kristin V9
Z = lambda py: (1886 - np.asarray(py, float)) * PX
PY = lambda z: 1886 - np.asarray(z, float) / PX
A = np.array
rng = np.random.default_rng(8)
img = cv2.cvtColor(cv2.imread(REF), cv2.COLOR_BGR2RGB).astype(np.float32)
mask = cv2.imread(MASK, 0) > 0
H, W = mask.shape
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
lum = img.mean(2); sat = img.max(2) - img.min(2)
R_, G_, B_ = img[..., 0], img[..., 1], img[..., 2]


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


me = erode(mask, 5)
def poly(pts, grow=0):
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    if grow > 0: m = cv2.dilate(m, ker(2 * grow + 1))
    if grow < 0: m = cv2.erode(m, ker(-2 * grow + 1))
    return m > 0
VNECK = [(497, 296), (500, 325), (512, 345), (530, 366), (562, 396), (590, 366), (612, 343), (622, 322), (626, 296)]
HEM_L = [(388, 820), (400, 826), (450, 848), (500, 862), (548, 872)]
HEM_R = [(563, 718), (600, 733), (650, 757), (700, 783), (722, 797), (736, 840), (747, 832)]
EDGE = [(660, 571), (690, 570), (720, 567), (872, 548)]               # front edge of the long (image-left) panel: py -> px
right_side = xs > tab(ys, EDGE)
hemline = np.where(right_side, tab(xs, HEM_R), tab(xs, HEM_L))
cuff = np.where(xs < 563, 838 + (xs - 207) * .265, 838 + (1126 - xs - 207) * .265)
arm = (np.abs(xs - 563) > 182) | ((ys > 520) & ((xs < 384) | (xs > 742)))
dark_hair = (lum < 80) & (sat < 30) & (ys < 312)
sv = me & (ys > 300) & ~poly(VNECK, 3) & ~cv2.dilate(dark_hair.astype(np.uint8), ker(5)).astype(bool) & np.where(arm, ys < cuff - 4, ys < hemline - 3)
SHIRT = fill(sv)
kv = me & (ys > hemline + 5) & (ys < 979) & (xs > 386) & (xs < 742) & (ys > 715) & ~((ys < 875) & (np.abs(xs - tab(ys, EDGE)) < 5)); SKIRT = fill(kv)
lv = np.where((ys > 1222) & (ys < 1350), erode(mask, 23), me) & (ys > 990) & (ys < 1424) & (lum > 75); LEGS = fill(lv)
vline = tab(np.abs(np.where(xs < 562, xs - 441, xs - 682)), [(0, 1496), (26, 1455), (60, 1431)])
bv = me & (ys > vline) & (ys < 1880); BOOT = fill(bv)
hm = me & (ys < 300) & (lum < 98) & (sat < 36) & (R_ - B_ < 30) & ~poly([(512, 85), (566, 62), (603, 85), (618, 130), (620, 204), (600, 231), (556, 252), (514, 232), (498, 204), (503, 150)], -4)
hm &= ~poly([(519, 235), (604, 235), (604, 262), (625, 330), (497, 330), (519, 262)], 0)
hm = cv2.morphologyEx(hm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
HAIR = fill(hm, 1.0); hair_c = np.median(img[hm & (ys < 200)], 0)
NECK = fill(poly([(524, 326), (598, 326), (588, 340), (572, 354), (560, 366), (545, 354), (530, 340)]) | poly([(523, 258), (600, 258), (600, 280), (612, 322), (510, 322), (523, 280)], -2) & (lum > 95))
skin_c = np.median(img[me & (ys > 150) & (ys < 200) & (xs > 515) & (xs < 605)], 0)
hand_c = np.median(img[me & (ys > 875) & (ys < 940) & ((xs < 240) | (xs > 884)) & (lum > 95)], 0)
print('colours hair', hair_c, 'skin', skin_c, 'hand', hand_c)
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
HZ = float(Z(252)); HF = -1.0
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
    z = np.minimum(zf + .42 * low * (f.max() - f), zf + 4.2 * low)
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
# landmark warp: generic head (x, z) -> pixel on Sherlyn's reference; the mesh is bent to the photo
LM = A([(-1.6, 9.9, 534, 152), (1.6, 9.9, 567, 151), (-3.05, 10.15, 520, 148), (3.05, 10.15, 583, 147), (-4.5, 10.3, 506, 147), (4.5, 10.3, 602, 145),
        (0, 6.4, 550, 181), (-1.55, 6.0, 535, 186), (1.55, 6.0, 567, 186), (0, 5.35, 551, 191), (-1.4, 11.5, 540, 128), (1.4, 11.5, 561, 128),
        (-3.9, 12.1, 514, 123), (3.9, 12.1, 592, 121), (-2.5, 4.0, 530, 211), (2.5, 4.0, 576, 210), (0, 3.9, 552, 211), (0, 2.9, 553, 221), (0, 4.6, 552, 203),
        (0, .1, 556, 252), (-1.9, .6, 535, 246), (2.0, .6, 578, 247), (-4.2, 2.1, 514, 232), (4.4, 2.1, 601, 231), (-6.1, 5.6, 498, 204), (6.1, 5.4, 618, 205),
        (-6.6, 8.6, 495, 175), (6.6, 8.6, 621, 175), (0, 9.2, 550, 160), (0, 14, 553, 99), (0, 17.4, 558, 64), (-4.3, 14.6, 515, 93), (4.6, 14.6, 602, 93)], float)
HCX = (558 - CX) * PX; FS = .90                                 # head is a little smaller than the generic one
zt = lambda z: tab(z, [(-12, -11.4), (0, 0), (10, 9.4), (17.4, 16.9), (22.2, 20.2)])
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - CX) * PX + (1 - w) * (x * .87 + HCX)
full[..., 2] = w * ((252 - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, k in ((-5, .8), (-4, .4), (-3, .1), (-2, 0), (-1, 0)): full[i, :, 0] = x[i] * .9 + (556 - CX) * PX * k
full[..., 1] = f * FS; full = full + A([0, HF, HZ])
JAW = [(484, 150), (495, 180), (498, 204), (505, 220), (514, 232), (525, 240), (537, 247), (556, 252), (575, 248), (590, 239), (602, 230), (612, 217), (618, 204), (621, 185), (630, 150)]
FACE = fill((poly(JAW, -2) & (ys > 172) & ~((ys > 205) & ((xs < 520) | (xs > 594)) & (lum < 92))) | ((ys <= 180) & (ys > 40) & me), 1.0)
def paint_head(d):
    x, z, f, g, py = d['x'], d['z'] - HZ, d['f'] - HF, d['grid'], d['py']
    c = sample(FACE, CX + x / PX, np.maximum(py, 50))                         # straight front projection
    side = ss(1.8, -.5, f)[..., None]; c = c * (1 - side) + (skin_c * .84 + noise(x.shape, 3, 3, 2)[..., None]) * side
    nk = sample(NECK, CX + x / PX, np.maximum(py, 258)) * (1 - .45 * ss(0, -4.5, f) - .12 * ss(285, 255, py))[..., None]
    k = ss(g.V[-6] + .002, g.V[-5], d['v'])[..., None]; c = c * (1 - k) + nk * k
    scalp = np.clip(ss(17.0, 17.8, z) + ss(-1.5, -3.5, f) * ss(1.0, 4.0, z), 0, 1)[..., None]
    return c * (1 - scalp) + hair_c * .8 * scalp
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)

# ================================================================== HAIR
def hair_rows(T, layer):
    """(py, left outer, left edge, right edge, right outer, back f, front f when closed), all px measured on the reference"""
    out = []
    for py, lo_, le, re_, ro, fb, ff in T:
        z = (252 - py) * PX; sides = []
        for outer, edge, sg in ((ro, re_, 1), (lo_, le, -1)):
            wh, xo_ = (outer - 558) * sg * PX, (edge - 558) * sg * PX; closed = le == re_
            if closed: fe_ = ff
            else:
                fe_ = max(float(face_f(A(xo_ / .86), A(z / .95))) * FS + .7, 4.0) + .6 * ss(90, 120, py) * ss(190, 165, py)
                k_ = ss(165, 200, py); fe_ = fe_ * (1 - k_) + k_ * (float(tab(py, [(195, 2.4), (225, 2.8), (245, 4.0), (268, 5.4), (300, 6.2)])) + layer)
            fs = -.6; q = np.radians([0, 28, 58, 90]); q2 = np.radians([22, 45, 67, 90])
            x = np.r_[xo_ + (wh - xo_) * np.sin(q), wh * np.cos(q2) ** .88]
            f = np.r_[fs + (fe_ - fs) * np.maximum(np.cos(q), 0) ** .85, fs + (fb - fs) * np.sin(q2) ** .92]; x[-1] = 0
            body = np.stack([x * sg, f, np.full(8, z)], -1)
            lip = body[:1] if closed else body[:1] + A([[.6 * sg, -1.6, 0]])
            sides.append(np.concatenate([lip, body]))
        out.append(np.concatenate([sides[0], sides[1][-2::-1]]))
    return A(out) + A([HCX, 0, 0])
up = hair_rows([(23, 520, 574, 574, 598, -4.2, 2.2), (33, 500, 574, 574, 613, -6.4, 4.4), (47, 487, 572, 572, 630, -8.2, 6.6), (60, 478, 567, 567, 639, -9.2, 8.0),
                (71, 472, 546, 581, 645, -9.5, 0), (84, 466, 531, 595, 650, -9.8, 0), (100, 462, 518, 603, 654, -9.9, 0), (120, 458, 510, 611, 657, -9.9, 0),
                (145, 452, 503, 618, 661, -9.6, 0), (170, 448, 498, 619, 665, -9.3, 0), (195, 446, 498, 618, 669, -9.0, 0), (222, 446, 507, 611, 672, -9.0, 0)], .35)
top = up[0].copy(); top[:, 0] = HCX; top[:, 1] = -.8; top[:, 2] = (252 - 18) * PX; up = np.concatenate([top[None], up])
lo = hair_rows([(165, 452, 499, 618, 660, -9.0, 0), (200, 452, 500, 617, 664, -8.4, 0), (225, 455, 511, 607, 665, -8.0, 0), (245, 457, 517, 604, 667, -8.0, 0),
                (270, 456, 515, 605, 670, -8.6, 0), (300, 456, 508, 612, 674, -9.8, 0)], 0)
def clumps(h, rows):                                                             # strands in front of / behind each other
    s0 = np.where(np.arange(h.shape[1]) % 2 == 0, 1, -1.0)
    for i, a in rows:
        r = h[i, :, :2]; n = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), .1)
        h[i, :, :2] += n * s0[:, None] * a; h[i, :, 2] += s0 * a * .9
clumps(up, [(11, .12), (12, .3)]); clumps(lo, [(4, .1), (5, .2)])
hA = cv2.GaussianBlur((hm | (mask & (ys < 300) & (lum < 110) & (sat < 36) & ((xs < 474) | (xs > 654)))).astype(np.float32), (0, 0), .8)
ear = cv2.GaussianBlur((((xs > 484) & (xs < 500) | (xs > 619) & (xs < 631)) & (ys > 170) & (ys < 202)).astype(np.float32), (0, 0), 2)[..., None]
HAIR = HAIR * (1 - ear) + img * ear                              # ear lobes peek out as in the reference
def paint_hair(tipamp, shade, photo_tips=False):
    def fn(d):
        sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.2, 3.2) + one(4, 3.6) + one(12, 3) + noise(sh, max(1.2 * k, .4), 40 * k, 5) + noise(sh, 5 * k, 26 * k, 3)
        c = hair_c[None, None] * 1.12 + st[..., None] * A([1.05, 1.0, .96])
        z = d['z'] - HZ; c = c + (13 * G(z, 18.5, 2.6) + 5 * G(z, 9, 2.5))[..., None]
        px, py = CX + d['x'] / PX, d['py']; w0 = ss(.8, 3.8, d['f'] - HF)          # front = the photo itself
        wf = w0[..., None]; c = c * (1 - shade * ss(.55, 1, v))[..., None]
        c = c * (1 - wf) + sample(HAIR, px, py) * wf
        e = np.cumsum(rng.uniform(.6, 1.5, 34)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, 33)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = rng.uniform(.0, .55, 34)[i]
        al = np.where(v <= (1 - tipamp * (ln + (1 - ln) * t ** 1.3))[None], 255, 0).astype(np.float32)
        if photo_tips: al = np.where((w0 > .5) & (py > 236), np.where(sample(hA, px, py) > .38, 255, 0), al).astype(np.float32)
        return np.concatenate([np.clip(c, 4, 255), al[..., None]], -1)
    return fn
off = A([0, HF, HZ])
add('Hair', up + off, (384, 0, 768, 208), paint_hair(.17, .10), mat=1, group=1)
add('Hair', lo + off, (384, 208, 768, 352), paint_hair(.16, .05, True), mat=1, group=2)

# ================================================================== CHEST (skin inside the open collar)
nl = full[-1]; CT = [(float(PY(nl[0, 2])), 4.32, 2.6 * FS + HF, -7.0 * FS + HF), (317, 4.6, 1.5, -7.4), (325, 5.8, 2.0, -7.6), (333, 9.0, 3.5, -7.9), (342, 11.0, 4.8, -8.2), (365, 12.2, 7.0, -8.6), (400, 12.0, 8.4, -8.8), (440, 11.8, 8.6, -8.8)]
chest = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 17), 2.1 if py < 320 else 2.3, 0, Z(py)) for py, hw, ff, fb in CT])
def paint_chest(d): return sample(NECK, CX + d['x'] / PX, np.maximum(d['py'], 258))
add('Torso', chest, (768, 0, 1024, 200), paint_chest).cull = lambda c: (c[:, 1] < 1) & (c[:, 2] < Z(324))   # hidden by the shirt

# ================================================================== SHIRT
S_HW = [(290, 5.0), (293, 5.5), (301, 9.0), (310, 11.6), (322, 13.1), (345, 13.8), (400, 13.6), (460, 12.8), (515, 12.1), (560, 11.6), (600, 11.4), (640, 11.8), (680, 12.9), (720, 14.5), (760, 15.5), (800, 16.2), (832, 16.6), (872, 16.8)]
S_FF = [(290, 1.2), (293, 1.6), (301, 2.8), (310, 4.2), (322, 5.6), (345, 7.4), (400, 9.6), (445, 10.5), (490, 10.4), (540, 9.7), (600, 9.0), (660, 9.2), (720, 9.8), (800, 10.8), (872, 11.4)]
S_FB = [(290, -7.4), (293, -7.7), (301, -8.5), (310, -9.1), (322, -9.7), (345, -10.3), (400, -10.6), (460, -10.0), (520, -8.8), (580, -8.0), (640, -8.2), (700, -9.7), (760, -11.1), (820, -11.9), (872, -12.1)]
PSI = [0, 9, 20, 34, 52, 72, 90, 112, 135, 158, 180]
TOP = [395, 366, 333, 308, 299, 294, 292, 291, 291, 291, 291]
HR = [717, 731, 746, 763, 781, 800, 834, 837, 850, 863, 868]; HL = [871, 867, 859, 848, 832, 820, 818, 826, 845, 862, 868]
SV = np.r_[0, .06, .14, .24, .35, .46, .56, .66, .76, .86, .94, 1.0]
def shirt_half(hem, sg):
    R = []
    for v in SV:
        py = A(TOP) + (A(hem) - A(TOP)) * v; r = ring(tab(py, S_HW), tab(py, S_FF), tab(py, S_FB), np.radians(PSI), 2.4, 0, Z(py)); r[-1, 0] = 0
        r[:, 1] += (r[:, 1] > 0) * .5 * (G(r[:, 0], 5.4, 2.8) - .5 * G(r[:, 0], 0, 2.0)) * G(py, 450, 45)
        e = py[0]; ex = float(tab(e, [(395, 565), (640, 565), (690, 570), (720, 567), (872, 548)])) if sg < 0 else float(tab(e, [(395, 561), (640, 561), (720, 560)]))
        r[0, 0] = (ex - CX) * PX * sg
        if sg < 0: r[0, 1] += .3; r[1, 1] += .25 * ss(640, 700, py[1])           # the long panel lies on top
        r[:, 1] += .3 * np.sin(np.arange(11) * 2.0) * ss(690, 830, py) * (np.arange(11) > 1)      # loose hem
        r[:, 0] *= sg; R.append(r)
    return A(R)
sr, sl = shirt_half(HR, 1), shirt_half(HL, -1); shirt = np.concatenate([sr, sl[:, -2::-1]], 1)
def edge_blend(uq, q, a, b): return (1 - ss(a, b, np.abs(uq))) * (q < 0)         # 1 = pure back texture
def shirt_back(px, py):
    a = 490.; return sample(SHIRT, reflect(px, a, 545.), reflect(py, 374., 812.))
def paint_shirt(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, S_HW); uq, q = wrapq(x, f, hw, tab(py, S_FF), tab(py, S_FB)); px = CX + uq * hw / PX * .985
    # keep every front texel on its own panel of the shirt
    left = d['u'] > .5; ed = tab(py, EDGE); pf = np.where((py > 640) & (q > 0), np.where(left, np.minimum(px, ed - 1), np.maximum(px, ed + 1.5)), px)
    hl = np.where(left, tab(pf, HEM_L), tab(pf, HEM_R)) - 4; fr = sample(SHIRT, pf, np.where(q > 0, np.minimum(py, hl), py))
    bk = shirt_back(px, py) * (.97 - .22 * G(py, 372 + 5 * (x / 12) ** 2, 1.6) + .06 * G(py, 376 + 5 * (x / 12) ** 2, 1.6) - .16 * (G(x, -.9, .18) + G(x, .9, .18)) * (py > 374) * ss(620, 480, py)
                               - .08 * G(np.abs(x), 5.5 , 1.2) * G(py, 600, 60) - .14 * ss(318, 298, py))[..., None]
    k = edge_blend(uq, q, .84, .99)[..., None]; c = fr * (1 - k) + bk * k
    return c * (1 - .18 * ss(.985, 1, d['v']))[..., None]
add('Shirt', shirt, (0, 352, 640, 672), paint_shirt, group=1)
DARK, DK2 = (960, 280, 1024, 316), (960, 316, 1024, 352); shirt_c = np.median(img[sv & (ys > 420) & (ys < 700)], 0)
def paint_lining(d): return shirt_c * .55 + noise(d['x'].shape, 2, 2, 3)[..., None]
e = shirt[-1]; i1 = e * A([.97, .97, 1]); i2 = e * A([.94, .94, 1]) + A([0, 0, 4.0]); i1[[0, -1], 0] = i2[[0, -1], 0] = e[[0, -1], 0]
add('Shirt', A([e, i1, i2]), DARK, paint_lining, inward=True, group=2)
# collar
row3 = lambda x, f, p: np.stack([A(x, float), A(f, float), Z(p)], -1)
c_in = row3([5.5, 5.4, 5.3, 4.9, 3.4, 0], [4.6, 3.2, .4, -3.6, -6.6, -7.8], [335, 313, 292, 281, 276, 274])
c_top = row3([5.9, 5.8, 5.8, 5.4, 3.8, 0], [5.4, 3.9, .6, -3.9, -7.1, -8.4], [332, 301, 280, 271, 267, 266])
c_out = row3([10.4, 10.8, 10.4, 8.6, 5.2, 0], [6.7, 5.1, -.8, -6.4, -9.6, -10.4], [355, 334, 303, 299, 299, 299])
c_mid = (c_top + c_out) / 2; c_mid[:, 2] += .6; c_mid[:, 1] += [.5, .5, 0, -.3, -.4, -.4]
col = A([c_in, c_top, c_mid, c_out]); col = np.concatenate([col, col[:, -2::-1] * MIRROR], 1)
CV = fill(me & (ys > 300) & (ys < 365) & (np.abs(xs - 562) > 62) & (np.abs(xs - 562) < 128) & ~cv2.dilate(dark_hair.astype(np.uint8), ker(7)).astype(bool))
def paint_collar(d):
    v, u, py, px = d['v'], d['u'], d['py'], CX + d['x'] / PX; vt = d['grid'].V[1]
    k = ss(1.0, 3.5, d['f'])[..., None]; bk = sample(SHIRT, reflect(CX + (u - .5) * 420, 447., 545.), 470 + v * 60)
    c = sample(CV, px, np.maximum(py, 306)) * k + bk * (1 - k)
    e = np.minimum.reduce([(1 - v) * 7, u * 34, (1 - u) * 34]); c = c * (1 - .28 * G(e, .9, .22) * (v > vt) + .10 * G(e, .35, .25))[..., None]
    return c * np.where(v < vt, .62, 1)[..., None]
add('Shirt', col, (768, 200, 1024, 280), paint_collar, group=6, ref=A([0, -3, float(Z(345))]))

# ---- sleeves + hands
SL = [(452, 362, 42, -1.6), (416, 364, 46, -1.6), (406, 400, 46, -1.7), (398, 440, 45, -1.8), (379, 518, 45, -2.1), (357, 580, 44.5, -2.3), (341, 622, 43, -2.3),
      (329, 648, 45, -2.1), (313, 682, 43, -1.6), (290, 728, 40.5, -.8), (268, 780, 37, 0), (252, 820, 35.5, .5), (243, 846, 35, .8)]       # px, py, radius px, f
def sleeve(sg):
    C = A([[sg * (CX - x) * PX, f, float(Z(y))] for x, y, r, f in SL]); n = len(C); rows, frames = [], []
    a = np.linspace(0, 2 * np.pi, 11) + np.pi                                     # seam on the inner arm
    for i in range(n):
        T = unit(A([sg * 1., 0, -.05])) if i == 0 else unit(C[min(i + 1, n - 1)] - C[i - 1])
        e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2)
        if e1[0] * sg < 0: e1 = -e1                                                # outward / up
        r = SL[i][2] * PX; w = 1 + (.035 if 4 <= i <= 8 else 0) * np.sin(a * 3 + i * 2); w[-1] = w[0]
        rows.append(C[i] + (np.cos(a) * r * w)[:, None] * e1 + (np.sin(a) * r * 1.06 * w)[:, None] * e2); frames.append((C[i], T))
    return A(rows), frames
def paint_sleeve(sg):
    Cp = A([[x, y] for x, y, _, _ in SL], float); rp = A([r for _, _, r, _ in SL], float)
    if sg > 0: Cp[:, 0] = 1126 - Cp[:, 0]                                          # measured mirror axis
    def fn(d):
        g, v, u = d['grid'], d['v'], d['u']; I = lambda q: np.interp(v, g.V, q)
        cx, cy, r, tx, ty = I(Cp[:, 0]), I(Cp[:, 1]), I(rp), I(np.gradient(Cp[:, 0])), I(np.gradient(Cp[:, 1]))
        l = np.hypot(tx, ty); s = np.where(ty * sg < 0, -1, 1); ox, oy = ty / l * s, -tx / l * s
        a = u * 2 * np.pi + np.pi; t = np.cos(a); uq = .62 * t + .38 * np.arcsin(np.clip(t, -1, 1)) / (np.pi / 2); back = np.sin(a) < 0
        bx = (1 - np.abs(uq)) * 14 * back                                           # shift the back a little: no mirror image of the front
        c = sample(SHIRT, cx + ox * uq * r * .9 + tx / l * bx, np.maximum(cy + oy * uq * r * .9 + ty / l * bx, 326))
        c = c * np.where(back, .95, 1)[..., None]
        return c * (1 - .25 * G(v, .935, .005) - .25 * ss(.99, 1, v) - .10 * ss(.35, 1, -t))[..., None]
    return fn
HS = .87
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
    C, T = frame; o = C + T * .6; med = A([-sg * 1., 0, 0])
    u = unit(A([sg * .33, .05, -.91])); w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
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
    add('Shirt', S, (x0, 352, x0 + 192, 672), paint_sleeve(sg), group=10 + i)
    C, T = fr[-1]; e = S[-1]
    add('Shirt', A([e, C + (e - C) * .86 - T * .1, C + (e - C) * .8 - T * 3.5]), DARK, paint_lining, inward=True, group=12 + i)
    hand(sg, fr[-1], i * 10)

# ================================================================== SKIRT
KT = [(680, 11.0, 8.2, -7.4), (705, 11.9, 8.6, -8.2), (740, 13.3, 9.0, -9.6), (785, 14.6, 9.3, -10.7), (835, 15.6, 9.6, -11.1), (900, 15.9, 9.9, -11.0), (955, 16.1, 10.1, -10.8), (968, 16.5, 10.4, -11.1), (982, 16.4, 10.3, -11.0)]
K_ = lambda i: [(r[0], r[i]) for r in KT]
sk = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 21), 2.5, 0, Z(py)) for py, hw, ff, fb in KT])
def paint_skirt(d):
    x, py, f = d['x'], np.minimum(d['py'], 977), d['f']; hw = tab(py, K_(1)); uq, q = wrapq(x, f, hw, tab(py, K_(2)), tab(py, K_(3))); px = CX + uq * hw / PX * .97
    fr = sample(SKIRT, px, py); bk = sample(SKIRT, reflect(px, 402., 538.), np.where(py < 886, 1772 - py, py))
    seam = G(x, 0, .2); st = (np.abs(np.abs(x) - .5) < .13) & ((py.astype(int) // 5) % 2 == 0); bk = bk * (1 - .4 * seam)[..., None]; bk[st] = bk[st] * .7 + A([120, 108, 88.]) * .3
    k = edge_blend(uq, q, .70, .97)[..., None]; c = fr * (1 - k) + bk * k
    return c * (1 - .25 * G(np.abs(uq), 1, .03))[..., None]
add('Skirt', sk, (0, 672, 448, 848), paint_skirt)
def paint_dark(d): return np.broadcast_to(A([24, 25, 28.]), d['P'].shape)
e = sk[-1]; i1 = e * A([.96, .96, 1]); i2 = e * A([.94, .94, 1]); i2[:, 2] = Z(945); i3 = i2 * A([0, 0, 1]) + A([0, -.5, 0])
add('Skirt', A([e, i1, i2, i3]), DK2, paint_dark, inward=True, group=1)                # closed dark lining

# ================================================================== LEGS + BOOTS
psi12 = np.linspace(-np.pi / 2, 1.5 * np.pi, 13)                                     # seam on the inner side
# py, outer, inner (px from the body centre), front f, back f
LG = [(925, 168, 5, 7.2, -8.3), (1000, 166.5, 16.5, 7.1, -8.0), (1060, 160.5, 25, 6.9, -7.6), (1120, 154, 34, 6.6, -7.0), (1180, 148, 44, 6.2, -6.2), (1228, 143.5, 51.5, 6.2, -5.4),
      (1262, 149, 56, 6.3, -5.1), (1300, 157.5, 61.5, 5.5, -5.5), (1340, 166.5, 65.5, 4.6, -6.5), (1385, 175, 69, 4.0, -7.3), (1440, 172, 74, 3.7, -7.3), (1515, 166, 77, 3.5, -7.0)]
BT = [(1424, 184, 66, 4.9, -8.6), (1498, 173.5, 69, 4.4, -8.3), (1550, 169.5, 73, 4.2, -7.9), (1600, 166, 80, 3.9, -7.3), (1645, 163, 87, 3.8, -6.8), (1685, 158.5, 84, 4.4, -6.5), (1712, 164, 88.5, 3.9, -7.1),
      (1745, 159, 88, 4.4, -6.5), (1772, 160, 87, 4.2, -6.3)]
IL = A([(925, 394, 548), (1000, 396, 545), (1060, 402, 537), (1120, 408, 528), (1180, 414, 518), (1228, 418, 510), (1262, 412, 506), (1300, 404, 500), (1340, 395, 497), (1385, 386, 493), (1424, 380, 495),
        (1498, 388, 493), (1550, 392, 489), (1600, 395, 482), (1645, 399, 475), (1685, 403, 479), (1712, 398, 472), (1745, 402, 473), (1772, 399, 475)])
IR = A([(925, 731, 575), (1000, 729, 578), (1060, 723, 587), (1120, 716, 596), (1180, 710, 606), (1228, 706, 613), (1262, 711, 617), (1300, 719, 623), (1340, 728, 627), (1385, 736, 630), (1424, 744, 627),
        (1498, 734, 631), (1550, 730, 635), (1600, 727, 642), (1645, 723, 648), (1685, 719, 645), (1712, 726, 650), (1745, 720, 650), (1772, 724, 647)])
def column(T, sg, p=2.1):
    R = []
    for py, o, n, ff, fb in T:
        r = ring((o - n) / 2 * PX, ff, fb, psi12, p, (o + n) / 2 * PX, Z(py)); r[-1] = r[0]; r[:, 0] *= sg; R.append(r)
    return A(R)
def legpx(d, sg, w=.40):
    T = IR if sg > 0 else IL; uq, q = wrapmap(d, w); o, n = np.interp(d['py'], T[:, 0], T[:, 1]), np.interp(d['py'], T[:, 0], T[:, 2])
    return (o + n) / 2 + uq * np.abs(o - n) / 2 * .94, uq, q
def paint_leg(sg):
    def fn(d):
        px, uq, q = legpx(d, sg); py = d['py']; b = ss(.1, -.5, q)
        c = sample(LEGS, px, np.maximum(py, 995))
        m = ss(1225, 1300, py); bk = sample(LEGS, px, np.minimum(np.maximum(py, 995), 1185)) * (1 - m)[..., None] + sample(LEGS, px, np.maximum(py, 1365)) * m[..., None]
        bk = bk * (.95 - .07 * (G(py, 1236, 8) + G(py, 1256, 6)) * ss(.8, .3, np.abs(uq)) + .04 * G(py, 1370, 40))[..., None]
        c = c * (1 - b[..., None]) + bk * b[..., None]; return c * (1 - .35 * ss(1010, 975, py) - .88 * ss(1436, 1446, py))[..., None]      # shadow under the skirt
    return fn
def paint_shaft(sg):
    def fn(d):
        px, uq, q = legpx(d, sg); py = d['py']; sh = px.shape; k = RES / 1024
        c = sample(BOOT, px, np.maximum(py, 1432)) + (noise(sh, 1.2 * k, 5 * k, 3) * ss(.6, .95, np.abs(uq)))[..., None]
        c = c * (1 - .30 * G(np.abs(uq), 1, .035))[..., None]                         # side seams
        return c * np.where(d['v'] < .012, 1.25, 1)[..., None]
    return fn
# foot: f, half width, bottom z, top z
FT = [(-8.0, 2.2, 0, 8.5), (-7.6, 3.0, 0, 11.8), (-5, 3.4, 0, 13.2), (-3.4, 3.5, 0, 13.6), (-2.9, 3.5, 2.0, 13.7), (2, 3.6, 1.4, 13.2), (5, 4.0, .3, 11.2), (8, 4.5, 0, 8.9), (11, 4.75, 0, 7.0), (13.8, 4.7, .1, 5.3),
      (15.8, 4.2, .3, 4.1), (16.9, 3.2, .6, 3.2), (17.3, 1.6, 1.0, 2.4)]
R = []
for f, w, b, t in FT:
    tp = ss(3, 10, f); h = [(0, b), (w * .93, b), (w, b + .9), (w * .97, b + (t - b) * .36), (w * (.84 + .06 * tp), b + (t - b) * .70), (w * (.46 + .12 * tp), b + (t - b) * .95), (0, t)]
    R.append([(x, f, z) for x, z in h] + [(-x, f, z) for x, z in h[-2::-1]])
R = A(R, float); e0 = R[0].copy(); e0[:, 0] = 0; e0[:, 2] = 4; e1 = R[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 1.7; FOOT = np.concatenate([e0[None], R, e1[None]])
def paint_foot(sg):
    def fn(d):
        L = d['grid'].dense(RES, P=FOOT)[1]; x, f, z = L['x'], L['f'], L['z']; k = RES / 1024; sh = x.shape
        b = tab(f, [(a, c) for a, _, c, _ in FT]); cx = np.interp(PY(z), [1745, 1800, 1874], [438, 436, 432]); cx = cx if sg < 0 else 1122 - cx
        hwp = np.interp(PY(z), [1745, 1800, 1850, 1874], [35, 41, 47, 50]); lx = np.clip(x * sg / PX, -hwp * .93, hwp * .93)
        c = sample(BOOT, cx + lx, np.clip(PY(z) , 1752, 1868)) + (noise(sh, 3 * k, 2 * k, 4) + noise(sh, 8 * k, 8 * k, 4))[..., None] * A([1.1, 1, .9])
        c = c * (1 - .18 * ss(4, 8, z))[..., None]
        heel = (f < -3.15) & (z < 3.0); c = np.where(heel[..., None], A([40, 33, 28.]) + noise(sh, 6 * k, 1 * k, 3)[..., None], c); c = c * (1 - .35 * G(z, 3.1, .14) * (f < -2.9))[..., None]
        sole = (z < b + .75) & (f > -2.9); c = np.where(sole[..., None], A([34, 29, 26.]), c); c = c + (16 * G(z, b + .95, .15) * (f > -2.9))[..., None]
        return c
    return fn
for i, sg in enumerate((-1, 1)):
    add('Legs', column(LG, sg), (768 + 128 * i, 672, 896 + 128 * i, 1024), paint_leg(sg), group=i)
    B = column(BT, sg, 2.2); c, s = np.cos(psi12), np.sin(psi12); deg = np.degrees(np.arccos(np.clip(c, -1, 1)))
    B[0, :, 2] = Z(1426 + 66 * np.clip(1 - deg / 30, 0, 1) + 40 * np.clip(1 - (180 - deg) / 30, 0, 1) + 5 * (s < -.5))      # V notch in front and behind
    add('Boots', B, (448 + 160 * i, 672, 608 + 160 * i, 1024), paint_shaft(sg), group=i)
    e = B[0]; m = e.mean(0); i1 = m + (e - m) * A([.93, .93, 1]); i2 = m + (e - m) * A([.83, .83, 1]); i2[:, 2] = np.minimum(e[:, 2] - .4, Z(1476))
    add('Boots', A([e, i1, i2]), DK2, paint_dark, inward=True, group=2 + i)
    a = np.radians(3 * sg); x, f = FOOT[..., 0] * sg, FOOT[..., 1]
    add('Boots', np.stack([x * np.cos(a) + f * np.sin(a) + sg * 11.25, -x * np.sin(a) + f * np.cos(a) - .6, FOOT[..., 2]], -1), (224 * i, 848, 224 + 224 * i, 1024), paint_foot(sg), group=4 + i, uw=A([.3] + [1] * 10 + [.3]))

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
for name in ['Head', 'Hair', 'Torso', 'Shirt', 'Hands', 'Skirt', 'Legs', 'Boots']:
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
    meshes.append(dict(name='Sherlyn_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Sherlyn_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Sherlyn_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_sherlyn'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Sherlyn_Body'), mt('Sherlyn_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
