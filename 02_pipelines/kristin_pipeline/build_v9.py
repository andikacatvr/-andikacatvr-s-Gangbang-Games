"""Kristin V9: every body part is a real cross-section loft (own side profile); textures are
baked per part from the reference image.
usage: build_v9.py ref.png mask.png out.glb [atlas_res]
Work space: x = image right, f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, json, struct
import numpy as np, cv2
REF, MASK, OUT = sys.argv[1:4]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
PX = 170.0 / (1511 - 27); CX = 514.0
Z = lambda py: (1511 - np.asarray(py, float)) * PX
PY = lambda z: 1511 - np.asarray(z, float) / PX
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


skin = (R_ > 95) & (R_ > G_ + 8) & (G_ > B_) & (R_ - B_ > 25)
me = erode(mask, 5)
# denim
hemL = [(285, 1450), (310, 1431), (335, 1427), (370, 1436), (425, 1470)]
hemR = [(620, 1470), (680, 1436), (715, 1427), (742, 1432), (766, 1450)]
WAIST = [(412, 605), (462, 614), (514, 618), (566, 614), (622, 604)]
hem_img = np.where(xs < 520, tab(xs, hemL), tab(xs, hemR))
jm = me & ~((np.abs(xs - 517) < 14) & (ys > 768)) & (ys > tab(xs, WAIST) + 1) & (ys < hem_img - 1) & ~((ys < 830) & ((xs < 350) | (xs > 690)))
JEANS = fill(jm)
hfreq = img - cv2.GaussianBlur(img, (0, 0), 7)
def denim_hf(px, py): return sample(hfreq, reflect(px, 385, 470), reflect(py, 850, 1000))
# jacket: drop the sleeve emblems; they are re-applied on the outer arm
EMB = img[338:390, 573:632].copy()
emb_side = mask & (ys > 350) & (ys < 432) & ((xs < 352) | (xs > 676)) & (lum > 62)
emb_side = cv2.dilate(emb_side.astype(np.uint8), ker(9)) > 0
jac_src = inpaint(img, emb_side & (ys > 345) & (ys < 436), 4)
patch = (xs > 573) & (xs < 632) & (ys > 338) & (ys < 390)
jkm = me & (ys > 292) & (ys < 700) & ~skin & (lum < 110) & (B_ > R_ - 2)
jkm |= patch & me
jkm &= ~((xs > 395) & (xs < 632) & (ys > 563)) & ~((xs > 466) & (xs < 556) & (ys > 318))
jkm &= ~((xs > 410) & (xs < 618) & (ys < 318))              # the collar is its own mesh
jkm = erode(jkm | (emb_side & me), 3)
JACK = fill(jkm & ~cv2.dilate(patch.astype(np.uint8), ker(5)).astype(bool), src=jac_src)
jack_c = np.median(jac_src[jkm & ~patch], 0)
# hair: without earrings / skin
hm = me & (ys < 284) & (lum < 78) & (sat < 26) & ~skin & ~((ys > 262) & (B_ > R_))
hm &= ~(cv2.dilate(((R_ - B_ > 14) & (lum > 45)).astype(np.uint8), ker(5)) > 0)          # earrings, skin rims
hm = cv2.morphologyEx(hm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
HAIR = fill(hm, 1.0); hair_c = np.median(img[hm & (ys < 200)], 0)
hmf = cv2.GaussianBlur(hm.astype(np.float32), (0, 0), 3)
skin_c = np.median(img[skin & (ys > 120) & (ys < 180) & mask], 0)
hand_c = np.median(img[skin & (ys > 700) & mask], 0)
print('colours hair', hair_c, 'jacket', jack_c, 'skin', skin_c, hand_c)


# ------------------------------------------------------------------ rings
def ring(hw, ff, fb, psi, p=2.4, cx=0.0, z=0.0):
    """superellipse ring; psi=0 front, +90deg = +x"""
    c, s = np.cos(psi), np.sin(psi); e = 2 / p; fm = (ff + fb) / 2
    x = cx + hw * np.sign(s) * np.abs(s) ** e
    f = fm + (ff - fm) * np.sign(c) * np.abs(c) ** e
    return np.stack([x, f, np.broadcast_to(z, x.shape)], -1).astype(float)
MIRROR = A([-1, 1, 1])

# ================================================================== HEAD (local: z from chin, f from ear axis)
HZ = float(Z(237)); HF = -1.0
W_ = [(22, 2.2), (20.5, 4.4), (18.5, 5.8), (16.5, 6.4), (14, 6.8), (12, 6.85), (10, 6.75), (8.2, 6.65), (6.5, 6.4),
      (5.2, 6.1), (4, 5.65), (3, 5.25), (1.9, 4.75), (1.0, 4.2), (0.1, 3.6)]
PROF = [(22, 1.5), (20.5, 4.6), (18.5, 6.9), (16.5, 8.2), (14, 8.9), (12, 9.05), (11, 8.8), (10, 8.6), (8.5, 8.65),
        (6.5, 8.85), (5.4, 9.0), (4, 9.0), (3, 8.8), (2.2, 8.5), (1.1, 8.6), (0.1, 7.9)]
BACK = [(22, -4.0), (20.5, -6.6), (18.5, -8.3), (16, -9.1), (12, -9.3), (9, -8.9), (6, -7.8), (3, -6.8), (0, -6.3)]
def face_f(x, z):
    w = tab(z, W_); ax = np.abs(x); t = np.clip(ax / w, 0, 1)
    f = tab(z, PROF) * (1 - t ** 2.5) ** .5
    nose = tab(z, [(11.2, 0), (10.2, .2), (9.2, .62), (8, 1.05), (7, 1.5), (6.4, 1.72), (5.9, 1.4), (5.35, .28), (4.9, 0)])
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
# landmark warp: local front view (x, z) -> reference pixel (the reference head is turned a little)
LM = A([(-1.6, 9.9, 476, 156), (1.6, 9.9, 503, 153), (-3.05, 10.15, 466, 151), (3.05, 10.15, 518, 147), (-4.5, 10.3, 454, 152),
        (4.5, 10.3, 534, 146), (0, 6.4, 489, 181), (-1.55, 6.0, 478, 185), (1.55, 6.0, 505, 184), (0, 5.35, 491, 190),
        (-1.4, 11.5, 475, 141), (1.4, 11.5, 497, 139), (-3.9, 12.1, 458, 137), (3.9, 12.1, 525, 131), (-2.5, 4.25, 473, 202),
        (2.5, 4.25, 520, 197), (0, 3.9, 492, 203), (0, 2.9, 493, 212), (0, 4.6, 490, 199), (0, .1, 499, 237), (-1.9, .6, 481, 232),
        (2.0, .6, 521, 232), (-4.2, 2.1, 462, 216), (4.4, 2.1, 549, 213), (-6.1, 5.6, 449, 186), (6.1, 5.4, 558, 188),
        (-6.6, 8.6, 448, 160), (6.6, 8.6, 561, 160), (0, 9.2, 489, 160), (0, 14, 489, 113), (-.6, 17.4, 482, 85),
        (-4.3, 14.6, 457, 106), (4.6, 14.6, 536, 106)], float)
def tps(src, dst, q, lam=.05):
    k = lambda r2: r2 * np.log(r2 + 1e-9); n = len(src)
    K = k(((src[:, None] - src[None]) ** 2).sum(-1)) + np.eye(n) * lam; Pm = np.c_[np.ones(n), src]
    M = np.block([[K, Pm], [Pm.T, np.zeros((3, 3))]]); c = np.linalg.solve(M, np.r_[dst, np.zeros((3, dst.shape[1]))])
    qf = q.reshape(-1, 2)
    return (k(((qf[:, None] - src[None]) ** 2).sum(-1)) @ c[:n] + np.c_[np.ones(len(qf)), qf] @ c[n:]).reshape(q.shape)
HCX = (506 - CX) * PX                                          # head centre line (the reference head sits a bit left)
def turn(x, f): return f + .16 * x * ss(-2, 4, f)                # slight turn: the right cheek comes forward
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - CX) * PX + (1 - w) * (x + HCX); full[..., 2] = w * ((237 - q[..., 1]) * PX + z - zc) + (1 - w) * z
full[..., 1] = turn(x, f)
for i, k in ((-5, .75), (-4, .35), (-3, .1), (-2, 0), (-1, 0)):      # neck eases from the turned chin to the straight body
    full[i, :, 0] = x[i] + (499 - CX) * PX * k * ss(-4, 4, f[i]); full[i, :, 1] = f[i]
full = full + A([0, HF, HZ])
# face picture: untouched, only the surroundings of the jaw are replaced by skin
JAW = A([(440, 150), (449, 185), (455, 203), (462, 216), (470, 226), (481, 233), (490, 236), (500, 237), (510, 236), (521, 232), (535, 223), (548, 213), (556, 195), (560, 180), (575, 150)], np.int32)
jaw = np.zeros((H, W), np.uint8); cv2.fillPoly(jaw, [JAW], 1); jaw = cv2.erode(jaw, ker(5)) > 0
FACE = fill((jaw & (ys > 170) & ~((ys > 192) & ((xs < 478) | (xs > 530)) & (lum < 92)) & ~((ys > 214) & ((xs < 488) | (xs > 516)) & (lum < 108))) | ((ys <= 182) & (ys > 60) & me), 1.0)
def paint_head(d):
    x, z, f, g, py = d['x'], d['z'] - HZ, d['f'] - HF, d['grid'], d['py']
    c = sample(FACE, CX + x / PX, np.maximum(py, 70))                         # straight front projection
    side = ss(2.0, -.5, f)[..., None]; c = c * (1 - side) + (skin_c * .80 + noise(x.shape, 3, 3, 2)[..., None]) * side
    nk = sample(img, reflect(CX + x / PX, 485, 528), np.clip(py, 243, 300))
    nk = nk * (1 - .28 * ss(2.2, 4.6, np.abs(x)) * ss(286, 270, py) - .5 * ss(0, -4.5, f) - .20 * ss(268, 238, py))[..., None]
    k = ss(g.V[-6] + .002, g.V[-5], d['v'])[..., None]; c = c * (1 - k) + nk * k
    scalp = np.clip(ss(17.6, 18.6, z) + ss(-1.5, -3.5, f) * ss(1.0, 4.0, z), 0, 1)[..., None]
    return c * (1 - scalp) + hair_c * .8 * scalp
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45      # more texels for the face
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)

# ================================================================== HAIR
def hair_rows(T):
    """open rings measured on the reference: (py, left outer, left edge, right edge, right outer, back f, front f or None)"""
    out = []; layer = .35 if T[0][0] < 100 else 0
    for py, lo_, le, re_, ro, fb, ff in T:
        z = (237 - py) * PX; sides = []
        for outer, edge, sg in ((ro, re_, 1), (lo_, le, -1)):
            wh, xo_ = (outer - 506) * sg * PX, (edge - 506) * sg * PX; closed = le == re_
            fe_ = ff if closed else max(float(face_f(A(xo_), A(z))) + .7, 4.2)
            if not closed: fe_ += (1.3 if sg < 0 else .6) * ss(105, 135, py) * ss(190, 168, py)      # fringe hangs in front of the temple
            if py > 165:                                             # beside the jaw the hair falls behind the earrings
                k_ = ss(165, 192, py); fe_ = fe_ * (1 - k_) + k_ * (float(tab(py, [(190, 2.0), (222, 2.0), (240, 3.2), (261, 4.2), (290, 4.4)])) + layer)
            fs = -.6; q = np.radians([0, 28, 58, 90]); q2 = np.radians([22, 45, 67, 90])
            x = np.r_[xo_ + (wh - xo_) * np.sin(q), wh * np.cos(q2) ** .88]
            f = np.r_[fs + (fe_ - fs) * np.maximum(np.cos(q), 0) ** .85, fs + (fb - fs) * np.sin(q2) ** .92]; x[-1] = 0
            body = np.stack([x * sg, turn(x * sg, f), np.full(8, z)], -1)
            lip = body[:1] if closed else body[:1] + A([[.6 * sg, -1.7, 0]])
            sides.append(np.concatenate([lip, body]))
        out.append(np.concatenate([sides[0], sides[1][-2::-1]]))
    return A(out) + A([HCX, 0, 0])
up = hair_rows([(32, 478, 490, 490, 534, -4.6, 2.4), (42, 462, 488, 488, 554, -7.3, 5.0), (60, 438, 485, 485, 573, -9.3, 7.6), (78, 427, 483, 483, 583, -10.4, 9.0),
                (87, 424, 468, 494, 588, -10.7, 0), (100, 420, 458, 511, 594, -11.0, 0), (120, 416, 453, 527, 599, -11.1, 0), (141, 413, 449, 541, 601, -11.0, 0),
                (160, 411, 448, 553, 602, -10.7, 0), (180, 415, 448, 558, 606, -10.3, 0), (199, 420, 451, 557, 604, -10.0, 0), (218, 423, 460, 552, 603, -10.1, 0)])
top = up[0].copy(); top[:, 0] = HCX; top[:, 1] = -.8; top[:, 2] = 23.9; up = np.concatenate([top[None], up])
lo = hair_rows([(163, 415, 447, 555, 600, -9.8, 0), (193, 424, 449, 557, 602, -9.1, 0), (220, 431, 462, 551, 598, -8.4, 0), (240, 437, 477, 546, 599, -8.3, 0),
                (261, 420, 474, 537, 620, -9.3, 0), (290, 406, 466, 528, 632, -10.8, 0)])
def clumps(h, rows):                                                             # strands in front of / behind each other
    s0 = np.where(np.arange(h.shape[1]) % 2 == 0, 1, -1.0)
    for i, a in rows:
        r = h[i, :, :2]; n = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), .1)
        h[i, :, :2] += n * s0[:, None] * a; h[i, :, 2] += s0 * a * .9
clumps(up, [(11, .12), (12, .3)]); clumps(lo, [(4, .1), (5, .25)])
hA = hm.copy(); hA = cv2.GaussianBlur(hA.astype(np.float32), (0, 0), .8)
ear = np.clip(cv2.GaussianBlur(((xs > 556) & (xs < 578) & (ys > 130) & (ys < 184)).astype(np.float32), (0, 0), 2), 0, 1)[..., None]
HAIR = HAIR * (1 - ear) + img * ear                             # the ear peeks out of the hair as in the reference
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
add('Hair', up + off, (384, 0, 768, 208), paint_hair(.17, .12), mat=1, group=1)
add('Hair', lo + off, (384, 208, 768, 352), paint_hair(.28, .05, True), mat=1, group=2)
for ex, ey, rx, rf, rz, ef in ((454, 206, 1.15, .7, 2.4, 3.4), (566, 202, .15, 1.0, 2.3, 4.3)):     # hoops as seen in the reference
    cen = A([(ex - CX) * PX, ef + HF, (237 - ey) * PX + HZ]); r = .08; P = []
    for a in np.linspace(0, 2 * np.pi, 10):
        e = A([np.cos(a) * rx, np.cos(a) * rf, np.sin(a) * rz]); n_ = unit(A([rf, -rx, 0.])); t_ = unit(e)
        P.append([cen + e + t_ * r * np.cos(b) + n_ * r * np.sin(b) for b in np.linspace(0, 2 * np.pi, 4)])
    add('Earrings', P, (1012, 452, 1022, 462), lambda d: np.broadcast_to(A([158, 130, 90.]), d['P'].shape))

# ================================================================== TORSO (tank top + skin)
TT = [(float(PY(HZ - 5.6)), 4.8, 1.6, -8.0), (291, 5.2, 1.75, -8.1), (299, 9.0, 2.9, -8.3), (308, 11.8, 4.4, -8.6), (322, 12.8, 5.8, -9.2), (345, 12.8, 7.2, -9.6),
      (366, 12.6, 8.5, -9.7), (392, 12.3, 9.7, -9.6), (414, 12.0, 10.1, -9.4), (438, 11.5, 9.5, -8.8), (470, 10.6, 8.4, -7.4),
      (510, 10.0, 7.7, -6.2), (545, 10.0, 7.6, -5.7), (566, 10.15, 7.8, -5.8), (590, 10.8, 8.0, -6.5), (628, 11.5, 8.0, -7.6)]
tor = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 17), 2.1 if py < 292 else 2.3, 0, Z(py)) for py, hw, ff, fb in TT])
def bust(P, amp):
    py = PY(P[..., 2]); fr = P[..., 1] > 0
    P[..., 1] += fr * amp * (G(np.abs(P[..., 0]), 5.2, 2.7) - .45 * G(P[..., 0], 0, 1.9)) * G(py, 409, 27); return P
tor = bust(tor, 1.2)
def paint_torso(d):
    uq, q = wrapmap(d, .2); py = d['py']; px = 512 + uq * (d['x'].max(1) / PX)[:, None]
    a = np.where(py < 577, 485, 436.); b = np.where(py < 577, np.where(py < 320, 528, 538.), 592)
    k = ss(286, 310, py); px = (CX + d['x'] / PX) * (1 - k) + px * k; b = 528 * (1 - k) + b * k     # continues the neck
    c = sample(img, reflect(px, a, b), py)
    bk = sample(img, reflect(px, 440, 494), np.clip(py, 576, 603))
    bk = bk * (.93 - .10 * G(d['x'], 0, .9) + .05 * G(np.abs(d['x']), 3, 2))[..., None]
    k = (ss(.15, -.25, q) * (py > 548))[..., None]
    return c * (1 - k) + bk * k
add('Torso', tor, (768, 0, 1024, 352), paint_torso).cull = lambda c: (c[:, 1] < -1) & (c[:, 2] > Z(540))   # hidden by the jacket

# ================================================================== JACKET
JT = [(283, 6.4, 2.3, -8.1), (289, 9.6, 3.5, -8.7), (296, 12.4, 4.9, -9.3), (307, 13.9, 6.1, -9.9), (330, 14.2, 7.8, -10.5),
      (370, 13.9, 9.7, -10.8), (412, 13.2, 11.1, -10.5), (450, 11.95, 10.8, -9.5), (485, 11.0, 9.8, -8.1), (520, 10.95, 9.3, -7.3),
      (543, 11.5, 9.3, -7.3), (569, 11.95, 9.7, -7.9)]
OPEN = [(283, 5.0), (300, 5.0), (330, 4.1), (400, 4.7), (500, 4.5), (569, 4.4)]   # half width of the open front
rows = []
for py, hw, ff, fb in JT:
    fm = (ff + fb) / 2; s0 = np.arcsin((float(tab(py, OPEN)) / hw) ** 1.25)
    r = ring(hw, ff, fb, np.r_[np.linspace(s0, np.pi / 2, 5), np.linspace(np.pi / 2, np.pi, 6)[1:]], 2.5, 0, Z(py)); r[-1, 0] = 0
    if py > 540: r[:, 2] -= .55 * np.clip((r[:, 1] - fm) / (ff - fm), 0, 1)     # front hem a touch lower
    rows.append(np.concatenate([r, r[-2::-1] * MIRROR]))
jac = bust(A(rows), .9)
jac[-1, 3:-3, 1] += .25 * np.cos(np.arange(jac.shape[1] - 6) * 2.1)
def edge_blend(uq, q, a, b): return (1 - ss(a, b, np.abs(uq))) * (q < 0)         # 1 = pure back texture
def jacket_back(d):
    x, py = d['x'], d['py']; sh = x.shape; k = RES / 1024
    c = jack_c * .98 + (noise(sh, 9 * k, 9 * k, 4) + noise(sh, 2.2 * k, 3 * k, 2.2) + noise(sh, 5 * k, 22 * k, 2.5))[..., None] * A([.9, .9, 1.1])
    below = py > 342
    s = -12 * G(x, 0, .22) * below - 12 * G(py, 342 + 5 * (x / 12) ** 2, 1.8) - 13 * G(py, 541, 1.8) + 5 * G(py, 545, 1.8)
    s = s - 8 * G(np.abs(x), 6.6 - 1.6 * ss(350, 540, py), .22) * below - 9 * ss(318, 296, py)
    s = s + 7 * G(np.abs(x), 4.5, 2.5) * G(py, 375, 24) - 5 * G(np.abs(x), 2.4, 1.2) * G(py, 490, 30)
    return c + s[..., None]
def paint_jacket(d):
    uq, q = wrapmap(d, .30); py = d['py']; px = 513 + uq * (d['x'].max(1) / PX)[:, None] * .97
    k = edge_blend(uq, q, .72, .98)[..., None]
    c = sample(JACK, px, np.clip(py, 300, 562)) * (1 - k) + jacket_back(d) * k
    ex, ey = 524 + d['x'] / PX - 573, py - 338; on = (ex > 1) & (ex < 57) & (ey > 1) & (ey < 50) & (q > 0)
    e = sample(EMB, ex, ey); w = (ss(55, 80, e.mean(-1)) * on)[..., None]; c = c * (1 - w) + e * w
    e = np.where(q > 0, np.abs(d['x']) - tab(py, OPEN), 9)
    c = c + (9 * G(e, .25, .25) - 12 * G(e, 1.15, .18))[..., None]
    return c * (1 - .25 * ss(563, 570, py))[..., None]
add('Jacket', jac, (0, 352, 448, 640), paint_jacket, group=1)
DARK = (832, 552, 892, 576)
def paint_lining(d): return jack_c * .55 + noise(d['x'].shape, 2, 2, 2)[..., None]
inn = jac[-1].copy(); inn[:, :2] *= .93; inn2 = jac[-2].copy(); inn2[:, :2] *= .90
for q, k in ((inn, -1), (inn2, -2)): q[[0, -1], 0] = jac[k][[0, -1], 0] * 1.04            # stay behind the front edge
add('Jacket', A([jac[-1], inn, inn2]), DARK, paint_lining, inward=True, group=2)          # hem thickness + lining
for s, sx in ((0, 1.0), (-1, -1.0)):                                                        # front edge thickness
    e = jac[1:, s]
    add('Jacket', np.stack([e, e + A([0, -.7, 0]), e + A([2.2 * sx, -1.1, 0])], 1), DARK, paint_lining, group=4 + s, ref=e.mean(0) + A([3 * sx, -1.5, 0]))
# collar: stand + folded leaf, front end -> back centre
row3 = lambda x, f, p: np.stack([A(x, float), A(f, float), Z(p)], -1)
c_in = row3([4.7, 5.3, 5.6, 5.5, 3.9, 0], [5.2, 3.6, .8, -3.4, -7.0, -8.3], [300, 291, 281, 275, 273, 272])
c_top = row3([4.9, 5.7, 6.2, 6.1, 4.3, 0], [5.8, 4.1, 1.0, -3.7, -7.5, -8.9], [297, 284, 273, 267, 265, 264])
c_out = row3([10.6, 11.3, 11.2, 9.6, 5.8, 0], [5.3, 3.8, -.8, -6.0, -9.6, -10.6], [312, 304, 296, 294, 296, 297])
c_mid = (c_top + c_out) / 2; c_mid[:, 2] += .7; c_mid[:, 1] += [.5, .4, 0, -.3, -.4, -.4]
col = A([c_in, c_top, c_mid, c_out]); col = np.concatenate([col, col[:, -2::-1] * MIRROR], 1)
def paint_collar(d):
    k = RES / 1024; v, u = d['v'], d['u']; sh = u.shape; vt = d['grid'].V[1]
    c = jack_c * 1.03 + (noise(sh, 5 * k, 5 * k, 4) + noise(sh, k, k, 2))[..., None]
    e = np.minimum.reduce([(1 - v) * 7, u * 34, (1 - u) * 34])                              # cm from the edge
    c = c + ((26 * G(e, .5, .28) - 10 * G(e, 1.1, .25)) * (v > vt) + 10 * G(v, vt, .03))[..., None]
    return c * np.where(v < vt, .68, 1)[..., None]
add('Jacket', col, (832, 352, 1024, 448), paint_collar, group=6, ref=A([0, -3, float(Z(330))]))

# ---- sleeves
SL = [(424, 331, 36, -1.6), (388, 334, 38.5, -1.6), (376, 364, 39.5, -1.7), (366, 400, 39, -1.9), (348, 445, 37.5, -2.2), (333, 477, 37.5, -2.4),
      (325, 493, 34.5, -2.4), (316, 511, 36, -2.2), (299, 548, 35.5, -1.6), (270, 608, 33, -.7), (247, 656, 31, .2), (231, 689, 30, .8)]  # px, py, radius px, f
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
    if sg > 0: Cp[:, 0] = 1027 - Cp[:, 0]                                          # measured mirror axis
    def fn(d):
        g, v, u = d['grid'], d['v'], d['u']; I = lambda q: np.interp(v, g.V, q)
        cx, cy, r, tx, ty = I(Cp[:, 0]), I(Cp[:, 1]), I(rp), I(np.gradient(Cp[:, 0])), I(np.gradient(Cp[:, 1]))
        l = np.hypot(tx, ty); s = np.where(ty * sg < 0, -1, 1); ox, oy = ty / l * s, -tx / l * s
        a = u * 2 * np.pi + np.pi; t = np.cos(a); uq = .62 * t + .38 * np.arcsin(np.clip(t, -1, 1)) / (np.pi / 2)
        c = sample(JACK, cx + ox * uq * r * .9, np.maximum(cy + oy * uq * r * .9, 303))
        c = c * np.where(np.sin(a) < 0, .96, 1)[..., None]
        c = c * (1 - .28 * G(v, .925, .006) - .25 * ss(.988, 1, v))[..., None] + (8 * G(v, .935, .005))[..., None]
        ex = (-(u - .5) * 27 / 5.6 * sg + .5) * EMB.shape[1]; ey = ((v - .31) * 48 / 5.0 + .5) * EMB.shape[0]   # emblem, outer arm
        inside = (ex > 1) & (ex < EMB.shape[1] - 2) & (ey > 1) & (ey < EMB.shape[0] - 2)
        e = sample(EMB, ex, ey); w = (ss(58, 85, e.mean(-1)) * inside)[..., None]
        return c * (1 - w) + e * w
    return fn
# ---- hands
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
    u = unit(A([sg * .40, .05, -.91])); w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n                                                         # palm faces the thigh
    ph = lambda a, b, c: o + u * a + w * b + n * c
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a, hw, th, cn in [(-5, 2.35, 2.1, 0), (.3, 2.35, 1.75, 0), (2.6, 2.9, 1.6, .1), (5.2, 3.5, 1.45, .12), (7.6, 3.65, 1.15, .05), (8.5, 3.3, .75, 0)]:
        P.append([ph(a - .7 * (a > 7) * max(0, -np.sin(q)), hw * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, cn + th * np.cos(q)) for q in t])
    P.append([ph(8.6, 0, 0)] * 9)
    PR, FR = (832, 448, 924, 552), (924, 448, 1010, 552)
    add('Hands', P, PR, paint_skin('palm'), group=idx)
    for j, (b, a0, L, r, curl, spr) in enumerate([(2.65, 7.7, 6.6, .80, (6, 12, 10), 5), (.9, 8.0, 7.3, .83, (10, 16, 12), 1),
                                                  (-.85, 7.8, 6.8, .79, (14, 21, 14), -3), (-2.45, 7.0, 5.4, .70, (19, 25, 16), -8)]):
        p = ph(a0 - .6, b, .05); pts = [p]; th = 0; d0 = u * np.cos(np.radians(spr)) + w * np.sin(np.radians(spr))
        for seg, cu in zip((.46, .30, .24), curl):
            th += np.radians(cu); p = p + (d0 * np.cos(th) + n * np.sin(th)) * L * seg; pts.append(p)
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r, 5, n), FR, paint_skin('finger'), group=idx + 1 + j)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.4; p2 = p1 + d2 * 2.6; p3 = p2 + d3 * 1.9
    add('Hands', tube([b0, p1, p2, p3], [1.35, 1.02, .88, .66], 5, unit(n - w * .35)), FR, paint_skin('finger'), group=idx + 6)
for i, sg in enumerate((-1, 1)):
    S, fr = sleeve(sg); x0 = 448 + 192 * i
    add('Jacket', S, (x0, 352, x0 + 192, 640), paint_sleeve(sg), group=10 + i)
    C, T = fr[-1]; e = S[-1]
    add('Jacket', A([e, C + (e - C) * .84 - T * .1, C + (e - C) * .8 - T * 3.5]), DARK, paint_lining, inward=True, group=12 + i)
    hand(sg, fr[-1], i * 10)

# ================================================================== JEANS
PT = [(606, 12.0, 8.9, -8.2), (622, 12.35, 9.1, -8.7), (642, 12.95, 9.2, -9.6), (668, 13.6, 9.2, -10.9), (700, 14.6, 9.1, -12.0),
      (735, 15.6, 8.8, -12.2), (765, 16.2, 8.5, -11.6), (787, 16.8, 8.3, -10.7)]
pel = []
for k, (py, hw, ff, fb) in enumerate(PT):
    r = ring(hw, ff, fb, np.linspace(0, 2 * np.pi, 21), 2.35); fr = np.clip(r[:, 1] / ff, 0, 1)
    r[:, 2] = Z(py + 12 * fr ** 2 * max(0, 1 - k / 3))                            # waistband dips at the front
    r[:, 1] += (r[:, 1] < -3) * (-.5 * G(np.abs(r[:, 0]), 6.0, 3.6) + .9 * G(r[:, 0], 0, 1.8)) * G(py, 725, 36)   # seat
    r[[0, 10, 20], 0] = 0; r[20] = r[0]; pel.append(r)
pel = A(pel)
# py, outer, inner (px from the body centre), front f, back f
LEG = [(826, 155.5, 7, 8.3, -9.9), (870, 165.5, 18.5, 8.3, -9.2), (975, 184, 38, 8.0, -8.1), (1030, 191.5, 48, 8.1, -7.7),
       (1140, 210, 61, 7.5, -8.9), (1200, 222.5, 64.5, 7.9, -9.9), (1262, 236, 64.5, 8.6, -10.9), (1312, 246, 64, 9.3, -11.5),
       (1340, 251.5, 65, 10.2, -11.7), (1364, 246, 65.5, 8.9, -11.2), (1390, 242.5, 69, 9.7, -11.4), (1418, 240.5, 82, 8.5, -10.9), (1455, 236, 95, 8.9, -10.9)]
psi_leg = np.pi / 2 + (np.arange(15) - 5) * 2 * np.pi / 14
IMG_L = A([(780, 368.7, 514), (826, 361, 508), (870, 353, 499.5), (920, 343, 491), (975, 335.5, 481), (1030, 327.5, 471), (1080, 320, 465), (1140, 310, 459), (1200, 298, 456),
           (1262, 286, 458), (1312, 278, 459), (1340, 273, 459), (1364, 278, 459), (1390, 283, 455), (1418, 285, 444), (1455, 291, 430), (1500, 295, 425)])
IMG_R = A([(780, 668, 514), (826, 675, 527), (870, 684.5, 537), (920, 695, 545), (975, 703, 557), (1030, 711.5, 567), (1080, 720, 574), (1140, 730, 581), (1200, 743, 585),
           (1262, 758, 587), (1312, 770, 587), (1340, 776, 589), (1364, 772.5, 591), (1390, 767.5, 595.5), (1418, 766, 606), (1455, 762, 620), (1500, 758, 624)])
def legs(sg):
    half = (pel[-1][:11] if sg > 0 else pel[-1][20:9:-1]).copy(); half[:, 0] = np.abs(half[:, 0])
    R = [np.concatenate([half, A([[0, f, float(Z(y))] for f, y in ((-6.5, 797), (-1.0, 803), (4.6, 797))]), half[:1]])]
    c, s = np.cos(psi_leg), np.sin(psi_leg)
    for i, (py, o, n, ff, fb) in enumerate(LEG):
        r = ring((o - n) / 2 * PX, ff, fb, psi_leg, 2.2, (o + n) / 2 * PX); y = np.full(15, float(py))
        if i == len(LEG) - 1:                                                      # hem: arched over the shoe, long at the heel
            y = 1452 + np.where(c > 0, -25 * np.abs(c) ** 1.5, 36 * np.abs(c) ** 1.2) + np.where(s < 0, 15 * s * s * (1 - np.abs(c)), 0)
        elif i >= 7:                                                               # stacked folds above the shoe
            y = y + [6, -7, 8, -5, 0][i - 7] * np.sin(psi_leg * 2 + .6) - 8 * c * (i - 6) / 5
            r[:, 1] += [0, .35, -.35, .4, -.2][i - 7] * np.sin(psi_leg * 3)
        if i in (2, 3): r[:, 1] += .5 * G(s, .1, .5) * (c > 0)                     # knee
        r[:, 2] = Z(y); r[-1] = r[0]; R.append(r)
    R = A(R); R[:, :, 0] *= sg; return R
def jeans_tone(c, f): return c * (1 - .07 * ss(1, -5, f))[..., None]
def pelvis_px(x, f, hw=16.8, ff=8.3, fb=-10.7):
    """the pelvis' own wrap mapping at its last ring, so the legs start exactly where it ends"""
    t = np.clip(x / hw, -1, 1); psi = np.arctan2(t, (f - (ff + fb) / 2) / ((ff - fb) / 2))
    a = np.where(np.abs(psi) <= np.pi / 2, psi, np.sign(psi) * (np.pi - np.abs(psi))) / (np.pi / 2)
    return 519 + (t * .66 + a * .34) * hw / PX * .975
def paint_leg(sg):
    T = IMG_R if sg > 0 else IMG_L
    def fn(d):
        uq, q = wrapmap(d, .42); py = d['py']; o, n = np.interp(py, T[:, 0], T[:, 1]), np.interp(py, T[:, 0], T[:, 2])
        pl = (o + n) / 2 + uq * np.abs(o - n) / 2 * .95; pp = pelvis_px(d['x'], d['f'])
        k = ss(787, 880, py); px = pp * (1 - k) + pl * k
        hb = py[-1:, :]; pe = py + (tab(px, hemR if sg > 0 else hemL) - 2 - hb) * ss(1290, hb, py) + 45 * ss(0, -.7, q) * k * (1 - ss(1180, 1290, py))   # back is not a mirror of the front
        c = sample(JEANS, px, pe) + denim_hf(d['u'] * 260 + 385, py) * (ss(.75, .97, np.abs(uq)) * .8 * k)[..., None]
        c = c * (1 - .16 * G(uq, sg * 1.0, .035))[..., None]                        # outer side seam
        knee = G(py, 1040, 26) * ss(0, -.6, q) * (1 + np.sin(py / 5.5)) / 2
        return jeans_tone(c, d['f']) * (1 - .12 * knee)[..., None]
    return fn
denim_mid = np.median(img[jm & (ys > 700) & (ys < 780)], 0)
def paint_pelvis(d):
    uq, q = wrapmap(d, .34); py = d['py']; x = d['x']; ax = np.abs(x)
    px = np.interp(py, [606, 700, 790], [517, 518, 519]) + uq * (x.max(1) / PX)[:, None] * .975
    fr = sample(JEANS, px, np.maximum(py, tab(px, WAIST) + 2.5))
    # back: plain denim, lighter on the seat, with yoke, pockets, loops
    b = denim_mid * (.92 + .30 * G(ax, 6.2, 4.0) * G(py, 745, 45) - .10 * G(x, 0, 1.6) * ss(660, 760, py))[..., None] + denim_hf(x / PX + 430, py + 190) * 1.1
    dk, li = A([30, 34, 40.]), A([150, 128, 98.])
    def stroke(b, dist, w, colr, a, on=True):
        m = (np.clip(1.3 - np.abs(dist) / w, 0, 1) * a * on)[..., None]; return b * (1 - m) + colr * m
    b = b * np.where(py < 637, .93, 1)[..., None]
    b = stroke(b, py - 637.5, 2.0, dk, .75); b = stroke(b, py - 609, 1.2, li, .25)
    yk = 655 + 17 * (1 - ax / 13); b = stroke(b, py - yk, 2.2, dk, .55); b = stroke(b, py - yk - 4, 1.2, li, .5)
    b = stroke(b, x, .22, dk, .6, py > 640); b = stroke(b, x - .42, .14, li, .45, py > 640)
    c0 = 6.2; top_ = 683 - (ax - c0); bot = 741 + 10 * (1 - np.abs(ax - c0) / 3.6); dx = (3.9 - .5 * ss(683, 745, py) - np.abs(ax - c0)) / PX
    din = np.minimum(np.minimum(dx, py - top_), bot - py); ins = din > 0
    b = b * np.where(ins, 1.07, 1)[..., None]; b = stroke(b, din, 2.2, dk, .75); b = stroke(b, din - 5, 1.3, li, .55, ins); b = stroke(b, py - top_ - 12, 1.2, li, .5, ins)
    for c1 in (0, 7.4):
        m = np.abs(ax - c1) - .55; b = b * np.where((m < 0) & (py < 643), 1.12, 1)[..., None] * np.where((np.abs(m) < .14) & (py < 643), .55, 1)[..., None]
    k = (edge_blend(uq, q, .66, .95) * (1 - ss(738, 786, py)))[..., None]; c = fr * (1 - k) + b * k
    return jeans_tone(c * (1 - .16 * G(np.abs(uq), 1, .03))[..., None], d['f'])
add('Jeans', np.concatenate([pel[:, 10:20], pel[:, :11]], 1), (0, 640, 448, 800), paint_pelvis)
def paint_dark(d): return np.broadcast_to(A([24, 27, 34.]), d['P'].shape)
DK2 = (896, 552, 1008, 576)
wl = pel[0].copy(); wl[:, :2] *= .955; wl2 = wl.copy(); wl2[:, 2] -= 3
add('Jeans', A([pel[0], wl, wl2]), DK2, paint_dark, inward=True, group=1)
for i, sg in enumerate((-1, 1)):
    L = legs(sg); L = np.concatenate([L[:, 11:-1], L[:, :12]], 1)                   # UV seam inside the leg
    add('Jeans', L, (448 + 288 * i, 640, 736 + 288 * i, 1024), paint_leg(sg))
    e = L[-1]; c = e.mean(0); i2 = c + (e - c) * A([.9, .9, 1]); i2[:, 2] += 7
    add('Jeans', A([e, c + (e - c) * A([.93, .93, 1]), i2]), DK2, paint_dark, inward=True, group=2 + i)

# ================================================================== SNEAKERS  (f, half width, -, top z)
ST = [(-9.0, 2.6, 6.6), (-8.6, 3.5, 8.6), (-6, 4.2, 9.3), (-2, 4.35, 9.9), (2, 4.6, 9.8), (5.5, 5.1, 8.6), (9, 5.5, 7.1), (12.5, 5.5, 6.0),
      (15.5, 4.9, 5.1), (17.6, 3.5, 4.2), (18.5, 1.9, 3.2)]
R = []
for f, w, t in ST:
    b = .7 * ss(13, 18.5, f) if f > 0 else .25 * ss(-7, -9, f); tp = ss(2, 9, f)
    h = [(0, b), (w * .92, b), (w, b + 1.0), (w * .97, min(2.9, t * .75)), (w * (.80 + .08 * tp), t * .74 + .1), (w * (.34 + .2 * tp), t * .97), (0, t)]
    R.append([(x, f, z) for x, z in h] + [(-x, f, z) for x, z in h[-2::-1]])
R = A(R, float); e0 = R[0].copy(); e0[:, 0] = 0; e0[:, 2] = 4; e1 = R[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 2.2
SHOE = np.concatenate([e0[None], R, e1[None]])
def paint_shoe(d):
    d = d['grid'].dense(RES, P=SHOE)[1]; x, f, z = d['x'], d['f'], d['z']; k = RES / 1024; sh = x.shape; ax = np.abs(x)
    hw = tab(f, [(a, b) for a, b, _ in ST]); tz = tab(f, [(a, t) for a, _, t in ST]); light = A([214, 212, 206.])
    c = A([205, 203, 198.]) + (noise(sh, 5 * k, 5 * k, 4) + noise(sh, k, k, 2))[..., None]
    c = c * (1 - .16 * ss(tz * .9, 2.8, z))[..., None]
    def put(c, m, colr, a=1.0): m = np.asarray(m, float)[..., None] * a; return c * (1 - m) + A(colr, float) * m
    for q in range(3): c = put(c, (np.abs(f - (3.6 - q * 2.5 - (z - 5) * .75)) < .62) & (z > 3) & (z < tz * .93) & (ax > hw * .62), [38, 37, 38])
    c = put(c, np.abs(f - (12.1 - (ax / 5) ** 2 * 2.6)) < .3, [150, 149, 147], .8)            # toe cap seam
    c = put(c, (np.abs(ax - 2.7) < .22) & (f > -1) & (f < 10.2) & (z > 5), [140, 139, 138], .8)
    ton = (ax < 2.45) & (f > .5) & (f < 9.9) & (z > 5); c = put(c, ton, [52, 51, 53])         # tongue + laces
    for q in range(5): c = put(c, ton & (np.abs(f - 1.6 - q * 1.85 - .25 * np.sin(x * 1.3)) < .62), light)
    c = put(c, (f < -6.8) & (z > 5.4), [46, 45, 47])
    c = put(c, z < 2.75, light); c = put(c, np.abs(z - 2.75) < .2, [140, 139, 136], .8)
    return put(c, z < 1.15 + .5 * ss(13, 18, f), [44, 40, 38])
for i, sg in enumerate((-1, 1)):
    a = np.radians(8 * sg); x, f = SHOE[..., 0] * sg, SHOE[..., 1]
    add('Sneakers', np.stack([x * np.cos(a) + f * np.sin(a) + sg * 19.2, -x * np.sin(a) + f * np.cos(a) - 1.2, SHOE[..., 2]], -1), (0, 800, 448, 1024), paint_shoe, group=i, uw=A([.25] + [1] * 10 + [.25]))

# ------------------------------------------------------------------ bake
atlas = np.zeros((RES, RES, 4), np.float32); atlas[..., :3] = jack_c; atlas[..., 3] = 255; done = set()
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
for name in ['Head', 'Hair', 'Earrings', 'Torso', 'Jacket', 'Hands', 'Jeans', 'Sneakers']:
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
    meshes.append(dict(name='Kristin_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Kristin_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Kristin_PS2_V9', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='kristin build_v9'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Kristin_Body'), mt('Kristin_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
