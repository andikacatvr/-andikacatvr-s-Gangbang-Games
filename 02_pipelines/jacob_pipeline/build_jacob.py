"""Jacob V1: lean young man, street look. Thick messy shaggy black hair (fringe to the brows, layers over the ears, down to the nape);
white ribbed tank top (A-shirt: wide straps, deep scoop neck), two thin gold chains, small black tattoos on both shoulders and one under
the collarbone; navy track pants with a red stripe down the outer seam, wide straight legs breaking over chunky white low-top sneakers.
Same grid pipeline as Ellu / Steve, the cast's 1.70 m frame and rig proportions, so rig_pipeline/rig.py rules apply:
  Head (face, neck), Hair, Shirt (tank body + bare shoulders), Arms (bare arms), Hands, Pants (pelvis + one tube per leg), Sneakers.
Only a front photo exists (prep_jacob.py: Jacob_fb.png, A-pose, head enlarged 1.07x). It is projected where the surface faces forward;
the back is painted from the part's own colour (tank white, navy fleece, skin, hair).
usage: build_jacob.py Jacob_fb.png out.glb [atlas_res]
Work space: x = image right (= the figure's left), f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, os, json, struct
import numpy as np, cv2
REF, OUT = sys.argv[1:3]
RES = int(sys.argv[3]) if len(sys.argv) > 3 else 512
BOT, CHIN = 1868, 272
PX = 169.85 / (BOT - 44)   # same height as the rest of the cast (the rig skeleton is shared)
Z = lambda py: (BOT - np.asarray(py, float)) * PX
PY = lambda z: BOT - np.asarray(z, float) / PX
A = np.array
rng = np.random.default_rng(29)
DIR = os.path.dirname(os.path.abspath(REF))
img = cv2.cvtColor(cv2.imread(REF), cv2.COLOR_BGR2RGB).astype(np.float32)
MASK = cv2.imread(os.path.join(DIR, 'mask.png'), 0) > 0
H, W = img.shape[:2]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
lum = img.mean(2); R_, G_, B_ = img[..., 0], img[..., 1], img[..., 2]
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
def normals(P):
    c = P.mean(1, keepdims=True); du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0); n = np.cross(du, dv)
    n = n * np.sign((n * (P - c)).sum(-1, keepdims=True) + 1e-9); return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


# ------------------------------------------------------------------ centre lines + colours of the photo
CX = 540.0                                                                       # body: torso 391/691 under the arms, legs 358/721 below the crotch
HCP = 540.0                                                                      # head: between the pupils (500 / 580)
skinlike = (R_ - B_ > 22) & (lum > 60)
skin_c = np.median(img[(ys > 212) & (ys < 232) & (((xs > 480) & (xs < 496)) | ((xs > 584) & (xs < 600)))].reshape(-1, 3), 0)
hand_c = np.median(img[MASK & skinlike & (ys > 900) & (ys < 980) & ((xs < 180) | (xs > 900))].reshape(-1, 3), 0)
arm_c = np.median(img[MASK & skinlike & (ys > 560) & (ys < 760) & ((xs < 330) | (xs > 750))].reshape(-1, 3), 0)
TANK_C = np.median(img[(ys > 520) & (ys < 800) & (np.abs(xs - CX) < 100)].reshape(-1, 3), 0)
PANT_C = np.median(img[(ys > 1080) & (ys < 1600) & MASK & (lum < 80)].reshape(-1, 3), 0)
STRIPE_C = A([122, 34, 36.])
print('skin', skin_c.round(1), 'hand', hand_c.round(1), 'arm', arm_c.round(1), 'tank', TANK_C.round(1), 'pants', PANT_C.round(1))
def back_cloth(base, amp=.06, sx=6, sy=14, seed=0):
    """back of a garment we never saw: its colour, darker than the lit front, with soft vertical folds"""
    n = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=sx, sigmaY=sy); n = n / n.std()
    n2 = cv2.GaussianBlur(np.random.default_rng(seed + 1).normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=1.5, sigmaY=sy * 2.5); n = n + .6 * n2 / n2.std()
    return np.clip(base * .92 * (1 + amp * n)[..., None], 0, 255).astype(np.float32)


# ================================================================== HEAD (generic head in local cm: z from chin, f from ear axis), bent onto Jacob's face
HZ = float(Z(CHIN)); HF = -1.0
W_ = [(22, 2.2), (20.5, 4.4), (18.5, 5.9), (16.5, 6.7), (14, 7.1), (12, 7.2), (10, 7.1), (8.2, 6.95), (6.5, 6.75),
      (5.2, 6.55), (4, 6.3), (3, 6.0), (1.9, 5.5), (1.0, 4.8), (0.1, 4.1)]                     # broad face, wide straight jaw
PROF = [(22, 1.5), (20.5, 4.6), (18.5, 6.9), (16.5, 8.2), (14, 8.9), (12, 9.05), (11, 8.9), (10, 8.6), (8.5, 8.65),
        (6.5, 8.85), (5.4, 9.0), (4, 9.0), (3, 8.8), (2.2, 8.5), (1.1, 8.7), (0.1, 8.1)]
BACK = [(22, -4.0), (20.5, -6.8), (18.5, -8.6), (16, -9.5), (12, -9.6), (9, -9.0), (6, -7.8), (3, -6.8), (0, -6.3)]
def face_f(x, z):
    w = tab(z, W_); ax = np.abs(x); t = np.clip(ax / w, 0, 1)
    f = tab(z, PROF) * (1 - t ** 2.5) ** .5
    nose = tab(z, [(11.2, 0), (10.2, .2), (9.2, .6), (8, 1.05), (7, 1.5), (6.4, 1.75), (5.9, 1.55), (5.35, .3), (4.9, 0)])   # straight nose
    f = f + nose * np.exp(-(ax / tab(z, [(10, .7), (8, .85), (6.4, 1.15), (5.4, 1.35)])) ** 2)
    f = f - .65 * G(ax, 2.9, 1.4) * G(z, 10.1, 1.0) + .40 * G(ax, 2.6, 2.4) * G(z, 11.9, .7)     # brow ridge, deep-set eyes
    f = f + .40 * G(ax, 4.4, 1.4) * G(z, 7.8, 1.2) - .25 * G(ax, 4.0, 1.5) * G(z, 5.8, 1.2)       # cheekbones, hollow below
    f = f + (.42 * G(z, 4.45, .40) + .50 * G(z, 3.3, .45)) * np.exp(-(ax / 2.2) ** 2)              # full lips
    f = f - .12 * G(z, 3.95, .25) * np.exp(-(ax / 2) ** 2) + .55 * G(z, 1.1, .8) * np.exp(-(ax / 1.9) ** 2)
    return f
SX = A([0, .12, .24, .40, .58, .76, .91, 1.0]); rowsP = []
for zf in [21.5, 20.5, 19.6, 18.6, 17.6, 16.5, 15.2, 14, 12.2, 11.1, 10.1, 9.1, 8.0, 7.1, 6.45, 5.9, 5.35, 4.5, 3.95, 3.3, 2.3, 1.2, .2]:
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
rowsP += [neckrow(-.15, 4.6, 5.4, -6.4, 2.6), neckrow(-.9, 4.9, 3.8, -6.6, 1.5), neckrow(-3.0, 5.2, 3.6, -6.8, .5),
          neckrow(-4.4, 5.5, 3.6, -7.0), neckrow(-6.4, 6.4, 4.0, -7.4)]       # a solid neck; last ring = first ring of the top (py 330)
def tps(src, dst, q, lam=.05):
    k = lambda r2: r2 * np.log(r2 + 1e-9); n = len(src)
    K = k(((src[:, None] - src[None]) ** 2).sum(-1)) + np.eye(n) * lam; Pm = np.c_[np.ones(n), src]
    M = np.block([[K, Pm], [Pm.T, np.zeros((3, 3))]]); c = np.linalg.solve(M, np.r_[dst, np.zeros((3, dst.shape[1]))])
    qf = q.reshape(-1, 2)
    return (k(((qf[:, None] - src[None]) ** 2).sum(-1)) @ c[:n] + np.c_[np.ones(len(qf)), qf] @ c[n:]).reshape(q.shape)
# generic head landmark (x, z) -> where it is in the frame (measured on Jacob_fb.png)
LM = A([(-1.6, 9.9, 514, 170), (1.6, 9.9, 567, 170), (-3.05, 10.15, 504, 169), (3.05, 10.15, 579, 169), (-4.5, 10.3, 493, 168), (4.5, 10.3, 591, 168),
        (0, 6.4, 541, 209), (-1.55, 6.0, 527, 213), (1.55, 6.0, 554, 213), (0, 5.35, 541, 218), (-1.4, 11.5, 520, 158), (1.4, 11.5, 562, 158),
        (-3.9, 12.1, 490, 156), (3.9, 12.1, 591, 156), (-2.5, 4.0, 512, 241), (2.5, 4.0, 567, 241), (0, 3.95, 540, 241), (0, 2.9, 540, 248), (0, 4.6, 540, 233),
        (0, .1, 540, 271), (-1.9, .6, 518, 268), (2.0, .6, 562, 268), (-4.2, 2.1, 484, 258), (4.4, 2.1, 598, 258), (-6.1, 5.6, 471, 222), (6.1, 5.4, 609, 222),
        (-6.6, 8.6, 467, 190), (6.6, 8.6, 612, 190), (0, 9.2, 541, 182), (0, 14, 540, 128), (0, 17.4, 540, 95), (-4.3, 14.6, 495, 123), (4.6, 14.6, 587, 123)], float)
FS = ENV('FS', .96); XS = ENV('XS', .98)
ZT = [(-12, -11.6), (0, 0), (10, 9.8), (14, 13.8), (17.4, 16.6), (22.2, 18.8)]       # skull top ~2.4 cm under the top of his hair (py 44)
zt = lambda z: tab(z, ZT)
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-6, 0, f) * ss(19, 16.5, z); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - HCP) * PX + (1 - w) * (x * XS)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
full[..., 1] = f * FS; full = full + A([0, HF, HZ])

# face paint: the photo inside the face oval, the row's skin tone outside it
OVAL = [(540, 140), (515, 142), (494, 147), (476, 158), (467, 178), (466, 200), (469, 222), (474, 240), (481, 256), (496, 268), (518, 275), (540, 278),
        (562, 275), (584, 268), (600, 256), (607, 240), (611, 222), (614, 200), (613, 178), (604, 158), (586, 147), (565, 142)]
NECK = [(482, 262), (598, 262), (600, 300), (604, 330), (540, 346), (476, 330), (480, 300)]
oval = poly(OVAL) | poly(NECK)
valid = cv2.erode((oval & (skinlike | poly(OVAL, -14)) & ~((lum < 60) & ~poly(OVAL, -14))).astype(np.uint8), ker(3)) > 0          # no hair strands at the face edge
FACEF = fill_on(img, valid, 2.0); FACEF = np.clip(FACEF * 1.6 - cv2.GaussianBlur(FACEF, (0, 0), 1.6) * .6, 0, 255)
FM = FACEF.mean(-1, keepdims=True); FACEF = np.clip(FACEF + (FM - cv2.GaussianBlur(FM, (0, 0), 12)[..., None]) * .35, 0, 255)   # deeper sockets, darker brows and lips: the render light flattens them   # a little crisper: the face is small in the atlas
rows_ok = np.zeros(H, bool); rowsk = np.zeros((H, 3), np.float32)
for y in range(140, 345):
    m_ = valid[y] & skinlike[y]
    if 160 < y < 255: m_ &= np.abs(np.arange(W) - HCP) > 30                      # cheeks, not the nose and mouth
    if m_.sum() > 8: rowsk[y] = np.median(img[y, m_], 0); rows_ok[y] = True
rowsk = np.stack([np.interp(np.arange(H), np.flatnonzero(rows_ok), rowsk[rows_ok, j]) for j in range(3)], -1)
rowsk = cv2.GaussianBlur(rowsk.reshape(-1, 1, 3), (1, 0), sigmaX=1, sigmaY=10).reshape(-1, 3)
skin_at = lambda py: np.stack([np.interp(py, np.arange(H), rowsk[:, j]) for j in range(3)], -1)
inside = cv2.GaussianBlur(cv2.erode(valid.astype(np.uint8), ker(9)).astype(np.float32), (0, 0), 4)[..., None]
FACE2 = FACEF * inside + rowsk[:, None, :] * .97 * (1 - inside)
def paint_head(d):
    x, py = d['x'], d['py']
    n = normals(d['P']); pyc = np.clip(py, 130, 345); sk_ = skin_at(pyc) * (.95 + noise(x.shape, 2, 2, .02))[..., None]
    fr = sample(FACE2, HCP + x / PX, pyc)
    wf = ss(-.15, .30, n[..., 1])[..., None]
    c = fr * wf + sk_ * .92 * (1 - wf)
    scalp = (sample(HDS, HCP + x / PX, np.clip(py, 0, 400)) * wf[..., 0] + ss(250, 238, py) * ss(-1.5, -3.0, d['f']) * (1 - wf[..., 0]))[..., None]
    c = c * (1 - scalp) + A([24, 23, 23.]) * scalp
    gold = (np.abs(py - 334 + 6 * ss(-2, -6, d['f'])) < 1.0) & (d['f'] < -2.5)                  # the chains round the back of the neck
    return np.where(gold[..., None], A([168, 132, 62.]), c)
HDS = cv2.GaussianBlur((((MASK & (lum < 70) & (ys < 300) & ~poly(OVAL, -3)) & ~poly(NECK)) | (ys < 146)).astype(np.float32), (0, 0), 2)
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)

# ================================================================== HAIR: thick, messy shag; fringe to the brows, full sides over the ears, down to the nape
def resample(Gr, nr, nc):
    r = np.linspace(0, Gr.shape[0] - 1, nr); c = np.linspace(0, Gr.shape[1] - 1, nc)
    r0 = np.clip(np.floor(r).astype(int), 0, Gr.shape[0] - 2); c0 = np.clip(np.floor(c).astype(int), 0, Gr.shape[1] - 2); a = (r - r0)[:, None, None]; b = (c - c0)[None, :, None]
    g = lambda i, j: Gr[i][:, j]
    return (g(r0, c0) * (1 - b) + g(r0, c0 + 1) * b) * (1 - a) + (g(r0 + 1, c0) * (1 - b) + g(r0 + 1, c0 + 1) * b) * a
HG = resample(full[:-2], 58, 61)                                                 # down into the neck: the shag covers the nape
hd = MASK & (lum < 90) & (ys < 300) & ~(cv2.erode(poly(OVAL).astype(np.uint8), ker(9)) > 0) & ~poly(NECK, -2)
hd = cv2.morphologyEx(hd.astype(np.uint8), cv2.MORPH_OPEN, ker(3)) > 0
def outline(y):
    c = np.flatnonzero(hd[int(y)]); return ((HCP - c.min()) + (c.max() - HCP)) / 2 * PX if len(c) > 4 else 0
HOUT = np.array([outline(y) for y in range(H)], np.float32); HOUT = cv2.GaussianBlur(HOUT.reshape(-1, 1), (1, 0), sigmaX=1, sigmaY=4).ravel()
print('hair outline cm py 60/120/160/200/240:', [round(float(HOUT[y]), 1) for y in (60, 120, 160, 200, 240)])
n_ = normals(HG); xl = HG[..., 0]; fl = HG[..., 1] - HF; pyh = PY(HG[..., 2])
OPENP = [(548, 152), (543, 163), (537, 152), (528, 147), (520, 156), (512, 146), (503, 150), (494, 145), (484, 153), (472, 162), (466, 185), (465, 210), (468, 240), (478, 300), (602, 300), (612, 240),
         (615, 210), (614, 185), (608, 162), (596, 152), (588, 145), (579, 153), (570, 146), (562, 155), (555, 147)]          # the fringe ends at the brows; the sides frame the cheeks
OPENM = cv2.GaussianBlur(poly(OPENP).astype(np.float32), (0, 0), 2.5)
face_ = sample(OPENM, HCP + xl / PX, pyh) * ss(-4.0, -1.5, fl)
col = np.arange(HG.shape[1]); jag = (4 * np.sin(col * 1.9) + 3 * np.sin(col * 3.7 + 1))[None, :] * (1 + 1.6 * ss(-2, -7, HG[..., 1] - HF))   # uneven tips, longest pieces at the nape       # uneven tips round the lower edge
bottom = 262 + 6 * ss(1.0, -1.5, fl) + 40 * ss(-1.5, -7, fl) + jag                   # lowest hair: 256 beside the cheeks, 266 over the ears, ~300 at the nape
hair = (1 - face_) * ss(bottom + 5, bottom - 5, pyh)
rowhw = np.abs(xl).max(1, keepdims=True)
TSIDE = np.clip(np.interp(pyh, np.arange(H), HOUT) * (.86 + .08 * ss(190, 240, pyh)) - rowhw + .3 + .9 * ss(200, 245, pyh), .6, 3.0)     # the photo's outline is the loose tips: the shell sits a little inside it
TFB = tab(pyh, [(0, 2.1), (60, 2.3), (120, 2.4), (180, 2.4), (230, 2.1), (270, 1.6), (300, .9)])     # full at the back down to the nape: no mushroom step
TFR = tab(pyh, [(0, 2.2), (60, 2.2), (100, 1.7), (130, .9), (145, .45), (160, .3)])     # the fringe lies close over the forehead
nx, nf = np.abs(n_[..., 0]), n_[..., 1]
T = nx ** 1.5 * np.maximum(TSIDE, 1.6 * ss(-1.5, -4, fl) * ss(300, 240, pyh)) * (.55 + .45 * ss(bottom - 2, bottom - 20, pyh)) + (1 - nx ** 1.5) * (ss(0, .5, nf) * TFR + (1 - ss(0, .5, nf)) * TFB)
lump = cv2.GaussianBlur(rng.normal(0, 1, HG.shape[:2]).astype(np.float32), (0, 0), 1.1); lump = lump / lump.std() * .11       # messy all over
t = hair * T * (1 + lump) - (1 - hair) * .5
C0 = A([0, HF - 1, HZ + 9.0]); rad = HG - C0; rad /= np.linalg.norm(rad, axis=-1, keepdims=True)
dirn = n_ * .55 + rad * .45; dirn /= np.linalg.norm(dirn, axis=-1, keepdims=True)
HAIR = HG + dirn * t[..., None]
# below the widest part of the skull the hair falls straight down instead of following the head in to the neck (no mushroom step)
for i in range(1, HAIR.shape[0]):                                               # each column only ever falls: the head's back rows fold over each other at the jaw line
    HAIR[i, :, 2] = np.minimum(HAIR[i, :, 2], HAIR[i - 1, :, 2] - .35 * ss(0, -2, fl[i]))
HC = A([0, HF - 1.5]); rr = np.linalg.norm(HAIR[..., :2] - HC, axis=-1); behind = ss(-.5, -3, fl)
for i in range(1, HAIR.shape[0]):
    drop = HAIR[i - 1, :, 2] - HAIR[i, :, 2]; lim = rr[i - 1] - .10 * np.maximum(drop, 0)          # may only come in 1 mm per cm of fall
    k_ = np.where((pyh[i] > 150) & (hair[i] > .05), behind[i], 0); want = np.maximum(rr[i], lim * k_ + rr[i] * (1 - k_))
    v = HAIR[i, :, :2] - HC; HAIR[i, :, :2] = HC + v / np.maximum(rr[i], 1e-6)[:, None] * want[:, None]; rr[i] = want
for _ in range(14):                                                              # relax the back rows: no crease where the skull rows meet the neck rows
    sm = HAIR.copy(); sm[1:-1] = (HAIR[:-2] + 2 * HAIR[1:-1] + HAIR[2:]) / 4; k_ = (ss(0, -2, fl) * ss(120, 160, pyh))[..., None]; HAIR = HAIR * (1 - k_) + sm * k_
KEEP = int(np.flatnonzero(hair.max(1) > .02).max()) + 2; HAIR = HAIR[:KEEP]
HAIR[:, 0] = HAIR[:, -1] = (HAIR[:, 0] + HAIR[:, -1]) / 2                                # close the seam down the back of the head
HM = (cv2.erode(hd.astype(np.uint8), ker(3)) > 0) & (lum < 75)
FRH = fill_on(img, HM, 2.0)
HT = img[60:130, 470:610]; HT2 = np.concatenate([HT, HT[:, ::-1]], 1); HT2 = np.concatenate([HT2, HT2[::-1]], 0)
TILE = np.tile(HT2, (H // HT2.shape[0] + 1, W // HT2.shape[1] + 1, 1))[:H, :W].astype(np.float32)
TILE = np.minimum(TILE, cv2.GaussianBlur(TILE, (0, 0), 3) * 1.2)
HAIR_C = np.median(img[HM & (ys > 60) & (ys < 260)].reshape(-1, 3), 0); print('hair', HAIR_C.round(1))
TILE = TILE * (HAIR_C / np.median(TILE.reshape(-1, 3), 0)) * .9
def paint_hair(d):
    P = d['P']; n = normals(P); py = d['py']; x = d['x']; k = RES / 1024
    c0 = P[..., 0].mean(1, keepdims=True); xs_ = c0 + (x - c0) * (1 - .3 * ss(.3, .9, np.abs(n[..., 0])))
    fr = sample(FRH, HCP + xs_ / PX, np.clip(py, 40, 290)); bk_ = sample(TILE, HCP - x / PX + 300, np.clip(py, 0, 1900) + 200)
    wf = ss(-.1, .4, n[..., 1])[..., None]; c = fr * wf + bk_ * (1 - wf)
    st = noise(x.shape, .8 * k + .3, 10 * k, 1) + .5 * noise(x.shape, 3 * k, 3 * k, 1)                 # strands falling down
    c = c * np.clip(1 + .28 * st, .55, 1.5)[..., None]
    l_ = c.mean(-1, keepdims=True); c = c * .3 + l_ / HAIR_C.mean() * HAIR_C * .7                   # his hair's own hue: no skin from the face edge
    return np.minimum(c, 95)
add('Hair', HAIR, (384, 0, 768, 352), paint_hair)

# side locks: the shag hangs beside the cheeks down to the jaw (y 190-266), hugging the face edge, wrapping back into the shell
def side_lock(sg):
    rows = []
    for py in np.linspace(165, 268, 14):
        xo = float(np.interp(py, np.arange(H), HOUT)) * (.80 + .17 * ss(165, 215, py)); xi = float(tab(py, [(165, 6.9), (185, 6.8), (222, 6.6), (240, 6.2), (256, 5.6), (268, 5.1)])) - .15
        xo = max(xo, xi + .7); fz = float(Z(py)) + 2.0 * ss(250, 268, py) * 0
        tk = ss(165, 200, py); prof = [(xi, 1.3 * tk - .5 * (1 - tk)), (xi + (xo - xi) * .5, 1.0 * tk - .5 * (1 - tk)), (xo, -.3), (xo - .2, -2.4), (xo - 1.4, -4.4), (xo - 3.4, -5.6)]     # wraps back into the shell
        rows.append([(sg * x_, f_, fz) for x_, f_ in prof])
    R = A(rows); jagb = A([0, 1.2, -.6, .9, -.3, .5])                                # uneven tips
    R[-1, :, 2] += jagb; R[-2, :, 2] += jagb * .5
    return R
def paint_lock(sg):
    def fn(d):
        x, py = d['x'], d['py']; n = normals(d['P']); k = RES / 1024
        fr = sample(FRH, HCP + x / PX, np.clip(py, 150, 266)); wf = ss(-.3, .3, n[..., 1])[..., None]
        c = fr * wf + sample(TILE, HCP - x / PX + 300, py + 200) * (1 - wf)
        st = noise(x.shape, .6 * k + .3, 8 * k, 1); c = c * np.clip(1 + .28 * st, .55, 1.5)[..., None]
        l_ = c.mean(-1, keepdims=True); c = c * .3 + l_ / HAIR_C.mean() * HAIR_C * .7
        return np.minimum(c, 95)
    return fn
for i, sg in enumerate((-1, 1)):
    add('Hair', side_lock(sg), (768 + 128 * i, 0, 896 + 128 * i, 208), paint_lock(sg), group=2 + i, ref=[0, HF - 2, HZ + 8])

# ================================================================== TANK TOP (+ bare shoulders): deep scoop neck, wide straps, hem over the waistband at y 822
CT = [(330, 5.4, 3.2, -6.6), (338, 8.5, 4.6, -7.8), (346, 11.0, 5.4, -8.5), (356, 13.2, 6.2, -9.1), (368, 14.6, 7.0, -9.6), (385, 15.3, 7.8, -9.9),
      (410, 15.2, 8.6, -10.1), (440, 14.9, 9.2, -10.1), (470, 14.5, 9.4, -9.9), (500, 14.0, 9.2, -9.6), (540, 13.8, 8.8, -9.3), (600, 12.6, 8.3, -8.9),
      (650, 11.6, 8.0, -8.6), (690, 11.2, 7.9, -8.5), (720, 11.9, 7.9, -8.7), (760, 12.6, 8.0, -9.1), (800, 13.4, 8.3, -9.6), (822, 13.9, 8.5, -9.9)]
pec = lambda x, py: .6 * G(np.abs(x), 5.5, 3.5) * G(py, 470, 30)                  # a lean chest
TA = np.linspace(-np.pi, np.pi, 41)
def trow(py, hw, ff, fb):
    r = ring(hw, ff, fb, TA, 2.4, 0, Z(py)); r[:, 1] += (r[:, 1] > 0) * pec(r[:, 0], py) * ss(0, 2, r[:, 1]); return r
sh = [trow(*r) for r in CT]
e = sh[-1]; m = e.mean(0); sh.append(m + (e - m) * .93 + A([0, 0, .8]))                       # hem turns in
sh = A(sh)
tv = MASK & (np.abs(xs - CX) <= np.interp(ys, [r[0] for r in CT], [r[1] / PX for r in CT]) + 2) & (ys > 300)
tv &= ~((ys < 500) & (np.abs(xs - CX) > 150))                                     # not the arms beside the armpits
TOPF = fill_on(img, cv2.erode(tv.astype(np.uint8), ker(3)) > 0, 2.0)
TBK = back_cloth(TANK_C, .05, 8, 14, 5)
NECKB = 392                                                                      # the back of the tank: a shallow scoop under the shoulder blades' top
def paint_shirt(d):
    P = d['P']; n = normals(P); py = d['py']; x = d['x']; k = RES / 1024
    c0 = P[..., 0].mean(1, keepdims=True); xx = c0 + (x - c0) * (1 - .25 * ss(.2, .85, np.abs(n[..., 0])))
    fr = sample(TOPF, CX + xx / PX, np.clip(py, 300, 830))
    ax_ = np.abs(x); strap = ss(8.6, 9.2, ax_) * ss(12.6, 12.0, ax_)                # straps over the shoulders, x 9-12 cm
    arm_h = tab(py, [(380, 12.3), (440, 12.6), (490, 13.6), (510, 20)])            # armholes
    nb = NECKB + 22 * np.clip(1 - (ax_ / 9.0) ** 2, 0, 1)                                      # scooped: 392 beside the straps, ~414 down the spine
    tank = np.maximum(ss(nb - 3, nb + 3, py) * ss(arm_h + .4, arm_h - .4, ax_), strap * (py < 420))[..., None]
    rib = 1 + .03 * np.sin(x * 2 * np.pi / .55)                                    # ribbed knit
    sk_ = arm_c * .88 * (1 + noise(x.shape, 3, 3, .02))[..., None]
    bk = sample(TBK, CX - x / PX, py) * rib[..., None] * tank + sk_ * (1 - tank)
    bk = bk * (1 - .25 * tank * G(py, nb + 4, 3)[..., None])                    # the bound edge of the back scoop
    wf = ss(-.25, .3, n[..., 1])[..., None]; c = fr * wf + bk * (1 - wf)
    return c * (1 - .3 * G(py, 823, 2.5))[..., None]
add('Shirt', sh, (0, 352, 640, 672), paint_shirt, group=1)

# ================================================================== ARMS (bare, shoulder to wrist; A-pose) + hands
AP = [(384, 15.4, -1.2), (420, 16.4, -1.2), (460, 18.0, -1.0), (500, 19.7, -.9), (550, 21.6, -.7), (600, 23.6, -.5), (650, 25.9, -.3),
      (700, 28.1, -.1), (750, 30.2, 0), (800, 32.3, .1), (840, 34.0, .2), (872, 35.4, .3)]
AR = [(384, 4.7), (430, 4.9), (480, 4.6), (520, 4.45), (560, 4.2), (600, 3.9), (640, 3.6), (680, 3.85), (720, 3.95), (760, 3.7), (800, 3.1), (840, 2.6), (872, 2.45)]
def arm_path(sg):
    C = A([[sg * xo, f_, float(Z(py))] for py, xo, f_ in AP]); return C
def tube_rows(C, pys_from, pys_to, n_rows, radf, nseg=15, sg=1):
    """rings along the arm centre line between two photo heights"""
    cz = C[:, 2]; py_all = PY(cz); rows, frames = [], []
    for py in np.linspace(pys_from, pys_to, n_rows):
        cp = lambda q: np.stack([np.interp(q, py_all, C[:, j]) for j in range(3)], -1)
        c = cp(py); T_ = unit(cp(py + 2) - cp(py - 2))                               # centred difference: one side still moves at the ends
        e2 = unit(A([0, 1, 0]) - T_ * T_[1]); e1 = np.cross(T_, e2)
        if e1[0] * sg < 0: e1 = -e1
        a = np.linspace(0, 2 * np.pi, nseg) + np.pi; r = float(radf(py))
        rows.append(c + (np.cos(a) * r)[:, None] * e1 + (np.sin(a) * r * .94)[:, None] * e2); frames.append((c, T_))
    return rows, frames
ARMC = {}
for sg in (-1, 1):                                                               # arm centre per row in the photo (below the armpit the arm is its own run)
    pts = []
    for y in range(500, 876, 4):
        w_ = np.flatnonzero(MASK[y]); b = np.flatnonzero(np.diff(w_) > 1); runs_ = list(zip(np.r_[w_[0], w_[b + 1]], np.r_[w_[b], w_[-1]]))
        r_ = [q for q in runs_ if (q[0] + q[1]) / 2 < CX - 170] if sg < 0 else [q for q in runs_ if (q[0] + q[1]) / 2 > CX + 170]
        if r_: q = r_[0] if sg < 0 else r_[-1]; pts.append((y, (q[0] + q[1]) / 2))
    ARMC[sg] = pts
TAT = poly([(355, 378), (415, 378), (415, 408), (355, 408)]) | poly([(676, 386), (722, 386), (722, 420), (676, 420)])   # shoulder tattoos
ARMF = fill_on(img, MASK & (skinlike | (TAT & (lum < 90))) & ~((ys < 500) & (np.abs(xs - CX) < 134)), 2.0)     # arm skin + tattoos: no tank strap, no torso
def paint_arm(sg):
    def fn(d):
        x, py = d['x'], d['py']; n = normals(d['P']); c_m = sg * tab(py, [(p, xo) for p, xo, _ in AP])
        c_p = tab(py, ARMC[sg] + [(p, CX + sg * xo / PX) for p, xo, _ in AP if p < 500])
        px = c_p + (x - c_m) / PX * (1 - .35 * ss(.3, .9, np.abs(n[..., 0]))); pyc = np.clip(py, 352, 872)
        fr = sample(ARMF, px, pyc); wf = ss(-.2, .35, n[..., 1])[..., None]
        bk_ = arm_c * .88 * (1 + noise(x.shape, 3, 3, .03))[..., None]
        return fr * wf + bk_ * (1 - wf)
    return fn
def paint_hand(kind):
    def fn(d):
        u, v = d['u'], d['v']; k = RES / 1024; sk_ = hand_c * .97 + noise(u.shape, 3 * k, 3 * k, 2.5)[..., None]
        if kind == 'finger':
            s = -14 * (G(v, .52, .025) + G(v, .76, .02)) * (1 - .4 * G(u, .5, .22)) - 9 * (G(u, .25, .05) + G(u, .75, .05))
            sk_ = sk_ + s[..., None] * A([.8, 1, 1]); nail = (np.abs(u - .5) < .095) & (v > .82) & (v < .955); sk_[nail] = hand_c * 1.06 + A([10, 4, 6])
            return sk_
        kn = -10 * sum(G(v, .9, .03) * G(u, q, .04) for q in (.37, .46, .55, .64)) + 6 * G(u, .5, .25) - 8 * G(v, .05, .08)
        return sk_ + kn[..., None]
    return fn
def hand(sg, C, T, idx):
    """palm + 4 fingers + thumb (same build as the cast so rig.py finds wrist, knuckles and thumb), hanging along the arm, relaxed curl"""
    o = C + T * .2; med = A([-sg * 1., 0, 0]); u = unit(T * .85 + A([0, 0, -1.]) * .15)
    w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n
    HS = 1.04
    ph = lambda a, b, c: o + (u * a + w * b + n * c) * HS
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a_, hw, th, cn in [(-2.2, 1.9, 1.5, 0), (.3, 2.3, 1.6, 0), (2.6, 2.9, 1.5, .1), (5.2, 3.3, 1.4, .12), (7.6, 3.45, 1.1, .05), (8.5, 3.1, .72, 0)]:
        P.append([ph(a_ - .7 * (a_ > 7) * max(0, -np.sin(q)), hw * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, cn + th * np.cos(q)) for q in t])
    P.append([ph(8.6, 0, 0)] * 9); add('Hands', P, (768, 280, 864, 352), paint_hand('palm'), group=idx)
    for j, (b, a0, L_, r, curl, spr) in enumerate([(2.55, 7.7, 6.8, .78, (14, 22, 16), 5), (.85, 8.0, 7.5, .80, (18, 26, 18), 1), (-.8, 7.8, 7.0, .77, (22, 30, 20), -3), (-2.35, 7.0, 5.6, .68, (26, 32, 22), -8)]):
        p = ph(a0 - .6, b, .05); pts = [p]; th = 0; d0 = u * np.cos(np.radians(spr)) + w * np.sin(np.radians(spr))
        for seg, cu_ in zip((.46, .30, .24), curl): th += np.radians(cu_); p = p + (d0 * np.cos(th) + n * np.sin(th)) * L_ * HS * seg; pts.append(p)
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r * HS, 5, n), (864, 280, 960, 352), paint_hand('finger'), group=idx + 1 + j)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.4 * HS; p2 = p1 + d2 * 2.6 * HS; p3 = p2 + d3 * 1.9 * HS
    add('Hands', tube([b0, p1, p2, p3], A([1.3, 1.0, .86, .65]) * HS, 5, unit(n - w * .35)), (864, 280, 960, 352), paint_hand('finger'), group=idx + 6)
for i, sg in enumerate((-1, 1)):
    C = arm_path(sg); rf = lambda py: tab(py, AR)
    rows, fr_ = tube_rows(C, 384, 872, 23, rf, 17, sg)
    c0_, T0 = fr_[0]; e = rows[0]
    for k_, (sc, up) in enumerate(((.25, 3.0), (.62, 2.4), (.88, 1.4))):                           # domed deltoid cap, leaning in to the neck
        rows.insert(k_, c0_ + (e - c0_) * sc - T0 * up + A([-sg * .6 * (1 - sc), 0, 0]))
    e = rows[-1]; m = e.mean(0); rows.append(m + (e - m) * .5 + fr_[-1][1] * .3)
    add('Arms', A(rows), (640 + 192 * i, 352, 832 + 192 * i, 672), paint_arm(sg), group=12 + i)
    c_end, T_ = fr_[-1]
    hand(sg, c_end - T_ * 1.2, T_, 20 + 10 * i)

# ================================================================== TRACK PANTS: navy fleece, elastic waist at y 822, red stripe down the outer seams, wide straight legs
PT = [(814, 13.5, 8.0, -9.8), (830, 14.0, 8.2, -10.2), (860, 14.3, 8.4, -10.6), (900, 14.8, 8.6, -11.0), (940, 15.4, 8.6, -11.2), (980, 15.9, 8.4, -11.0),
      (1010, 16.2, 7.8, -10.4), (1028, 15.8, 6.8, -9.4)]
PSIJ = np.linspace(-np.pi, np.pi, 33)
pel = A([ring(hw, ff, fb, PSIJ, 2.3, 0, Z(py)) for py, hw, ff, fb in PT])
PANTF = fill_on(img, cv2.erode((MASK & (ys > 822) & (lum < 120)).astype(np.uint8), ker(3)) > 0, 2.0)
PBK = back_cloth(PANT_C, .16, 6, 16, 7)
def stripe(d, cx_, sg_):
    """the red stripe down the outer seam: the band of the surface that faces straight out sideways"""
    a = np.arctan2(d['f'] - d['P'][..., 1].mean(1, keepdims=True), (d['x'] - cx_) * sg_)
    return (ss(.14, .09, np.abs(a - .03)) * ss(870, 900, d['py']))[..., None]
def paint_pelvis(d):
    P = d['P']; n = normals(P); py = np.clip(d['py'], 824, 1028); x = d['x']
    c0 = P[..., 0].mean(1, keepdims=True); xx = c0 + (x - c0) * (1 - .25 * ss(.2, .85, np.abs(n[..., 0])))
    fr = sample(PANTF, CX + xx / PX, np.where((py > 1005) & (np.abs(xx) < 4), 1005 - (py - 1005) * .6, py))     # under the crotch: fleece mirrored from above
    bk = sample(PBK, CX - x / PX, py)
    wf = ss(-.25, .3, n[..., 1])[..., None]; c = fr * wf + bk * (1 - wf)
    c = c * (1 + .18 * G(d['py'], 818, 4) - .2 * G(d['py'], 838, 2))[..., None]                     # the elastic waistband
    st = stripe(d, 0, np.sign(x)) * (np.abs(x) > 8)[..., None]
    return c * (1 - st) + STRIPE_C * (1 + noise(x.shape, 1, 3, .08))[..., None] * st
add('Pants', pel, (0, 672, 384, 800), paint_pelvis, group=1)
e = pel[-1]; m = e.mean(0)
add('Pants', A([e, m + (e - m) * .7 + A([0, 0, 2.5]), np.tile(m + A([0, 0, 5.0]), (len(e), 1))]), (960, 316, 1024, 352), lambda d: np.broadcast_to(PANT_C * .6, d['P'].shape), inward=True, group=2)

def runs(y):
    w_ = np.flatnonzero(MASK[int(y)])
    if not len(w_): return []
    b = np.flatnonzero(np.diff(w_) > 1); return list(zip(np.r_[w_[0], w_[b + 1]], np.r_[w_[b], w_[-1]]))
LE = np.zeros((2, H, 2))                                                         # each leg's (outer, inner) photo edges
for y in range(1000, H):
    r = [q for q in runs(y) if q[1] - q[0] > 30 and abs((q[0] + q[1]) / 2 - CX) < 300]
    l_ = [q for q in r if (q[0] + q[1]) / 2 < CX]; r_ = [q for q in r if (q[0] + q[1]) / 2 > CX]
    if y > 1036 and y < 1700 and l_ and r_: LE[0, y] = (l_[0][0], min(l_[-1][1], CX - 4)); LE[1, y] = (r_[-1][1], max(r_[0][0], CX + 4))
    elif y > 1036: LE[:, y] = LE[:, y - 1]
LE[:, :1037] = LE[:, 1037:1038]
for j in range(2):
    for c_ in range(2): LE[j, :, c_] = cv2.blur(LE[j, :, c_].reshape(-1, 1), (1, 31)).ravel()
def edges(y, j):
    y = int(np.clip(y, 0, H - 1)); o, n = LE[j, y]; return abs(o - CX), abs(n - CX)
LGD = [(960, 7.8, -8.8, -.4), (1100, 7.4, -8.2, -.2), (1300, 7.0, -7.6, 0), (1500, 6.9, -7.5, 0), (1700, 7.1, -7.7, .3), (1790, 7.3, -7.9, .5)]
LY = [960, 990, 1020, 1050, 1090, 1130, 1180, 1230, 1280, 1330, 1380, 1440, 1500, 1560, 1620, 1680, 1730, 1765, 1790]
LA = np.radians(np.linspace(-180, 180, 25))
def legrings(sg, j):
    R = []
    for y in LY:
        o, n = edges(min(y, 1690), j); hw = (o - n) / 2 * PX; cx = (o + n) / 2 * PX
        if y < 1037: hw -= (1037 - y) * PX * .15; cx = max(cx - (1037 - y) * PX * .12, hw + .4)     # into the pelvis, each leg on its own side
        hw += .25 * ss(1700, 1790, y)                                            # the hem breaks wider over the shoe
        ff, fb, fc = [tab(y, [(r_[0], r_[k]) for r_ in LGD]) for k in (1, 2, 3)]
        r = ring(hw, ff + fc, fb + fc, LA, 2.2, cx, Z(y))
        if y == 1790: r[:, 2] += 4.2 * G(np.cos(LA), 1, .7)                          # the hem rides up over the toe of the shoe at the front
        if y == 1765: r[:, 2] += 2.4 * G(np.cos(LA), 1, .7)
        r[-1] = r[0]; R.append(r)
    R = A(R) * A([sg, 1, 1]); e = R[-1]; m = e.mean(0)
    return A(list(R) + [m + (e - m) * .9 + A([0, 0, 1.2])])                         # hem turns in
LEGF = fill_on(img, cv2.erode((MASK & (ys > 1036) & (ys < 1712) & (lum < 110)).astype(np.uint8), ker(5)) > 0, 2.0)
def paint_leg(sg, j):
    E = LE[j]
    def fn(d):
        x, py = d['x'] * sg, np.clip(d['py'], 1040, 1708); n = normals(d['P']); I = lambda c: np.interp(py, np.arange(H), E[:, c])
        o, nn = np.abs(CX - I(0)), np.abs(CX - I(1)); cxp = (I(0) + I(1)) / 2; hwp = (I(0) - I(1)) / 2
        t_ = np.clip((x - (o + nn) / 2 * PX) / np.maximum((o - nn) / 2 * PX, .5), -1, 1)                    # across the leg, -1 inner .. 1 outer
        px = cxp + t_ * hwp * (.90 - .30 * ss(.4, .95, np.abs(n[..., 0])))
        fr = sample(LEGF, px, py)
        bk = sample(PBK, CX - d['x'] / PX, py)
        wf = ss(-.25, .35, n[..., 1])[..., None]; c = fr * wf + bk * (1 - wf)
        cxr = d['P'][..., 0].mean(1, keepdims=True)
        st = stripe(d, cxr, sg)
        c = c * (1 - st) + STRIPE_C * (1 + noise(x.shape, 1, 3, .08))[..., None] * st
        return c * (1 - .35 * G(d['py'], 1792, 4) * ss(-.2, .3, -n[..., 1]))[..., None]
    return fn
for i, sg in enumerate((-1, 1)):
    add('Pants', legrings(sg, i), (768 + 128 * i, 672, 896 + 128 * i, 1024), paint_leg(sg, i), group=3 + i)

# ================================================================== SNEAKERS: chunky white leather low-tops, thick cupsole, toes out a little
FT = [(-10.0, 3.9, 0, 7.4), (-9.4, 4.7, 0, 9.0), (-7.8, 5.1, 0, 9.6), (-5.0, 5.2, 0, 9.4), (-2.0, 5.2, 0, 9.0), (1.0, 5.2, 0, 9.6), (3.8, 5.3, 0, 9.2),
      (6.4, 5.5, 0, 8.2), (9.0, 5.6, 0, 7.4), (11.6, 5.6, 0, 6.8), (14.0, 5.4, 0, 6.2), (16.0, 5.0, .1, 5.6), (17.8, 4.2, .3, 4.8), (19.0, 2.8, .7, 3.8)]
SO = 3.0
R_ = []
for f_, w_, b, t in FT:
    h = [(0, b), (w_ * .98, b), (w_ * 1.04, b + .5 * SO), (w_ * 1.04, b + SO), (w_ * .97, b + SO + (t - b - SO) * .5), (w_ * .66, b + (t - b) * .95), (0, t)]
    R_.append([(x_, f_, z_) for x_, z_ in h] + [(-x_, f_, z_) for x_, z_ in h[-2::-1]])
R_ = A(R_, float); e0 = R_[0].copy(); e0[:, 0] = 0; e0[:, 2] = 5.0; e1 = R_[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 2.2; FOOT = np.concatenate([e0[None], R_, e1[None]])
SHOEF = fill_on(img, cv2.erode((MASK & (ys > 1748) & (lum > 95)).astype(np.uint8), ker(3)) > 0, 1.5)
LEATHER = A([206, 201, 196.])
def paint_shoe(sg, xc, a, fo):
    def fn(d):
        x, f, z, py = d['x'], d['f'], d['z'], d['py']; k = RES / 1024
        lf = (x - sg * xc) * np.sin(a) + (f - fo) * np.cos(a); lx = (x - sg * xc) * np.cos(a) - (f - fo) * np.sin(a)        # shoe's own axes
        n = normals(d['P'])
        c = LEATHER * (1 + noise(z.shape, 1.5 * k, 1.5 * k, .04))[..., None] - (22 * ss(.4, 1, noise(z.shape, 5 * k, 5 * k, 1)))[..., None]   # scuffed white leather
        c = c * (1 - .12 * G(np.abs(lx), 0, 9) * G(z, 6, 3) * ss(-6, -2, lf) * ss(14, 10, lf))[..., None]
        seam = (np.abs(lf - 11.0 + (z - SO) * .6) < .18) | (np.abs(lf + 5.5 - (z - SO) * .35) < .18)                    # toe-cap and heel-panel stitch lines
        c = np.where((seam & (z > SO + .3))[..., None], c * .82, c)
        sole = z < SO
        c = np.where(sole[..., None], A([222, 219, 212.]) * (1 + noise(z.shape, 2 * k, 2 * k, .03))[..., None], c)
        c = c * (1 - .35 * G(z, SO * .55, .14) - .25 * G(z, SO + .1, .12))[..., None]                                    # sole line + the welt
        front = (lf > 3.0) & (lf < 11.0) & (np.abs(lx) < 1.8) & (z > SO + 2.5)
        lace = front & (np.abs(np.mod(lf - 3, 1.5) - .75 - lx * .35) < .2)
        c = np.where(lace[..., None], A([232, 230, 225.]), c * np.where(front, .92, 1)[..., None])
        ph = sample(SHOEF, CX + x / PX, np.clip(py, 1752, 1866)); wf = ss(.2, .6, n[..., 1])[..., None] * ss(10.5, 9.5, z)[..., None]
        return ph * wf * .75 + c * (1 - wf * .75)
    return fn
for i, sg in enumerate((-1, 1)):
    xc = 17.6; a = np.radians(12 * sg); fo = 1.6; x_, f_ = FOOT[..., 0], FOOT[..., 1]
    P = np.stack([x_ * np.cos(a) + f_ * np.sin(a) + sg * xc, -x_ * np.sin(a) + f_ * np.cos(a) + fo, FOOT[..., 2]], -1)
    add('Sneakers', P, (192 * i, 848, 192 + 192 * i, 1024), paint_shoe(sg, xc, a, fo), group=4 + i)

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
for name in ['Head', 'Hair', 'Shirt', 'Arms', 'Hands', 'Pants', 'Sneakers']:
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
    meshes.append(dict(name='Jacob_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Jacob_' + name, mesh=len(meshes) - 1)); print('%-12s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Jacob_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_jacob'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Jacob_Body')], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh_:
    fh_.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
