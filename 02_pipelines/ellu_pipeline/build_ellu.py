"""Ellu V1: slim young woman, punk-rock street look. Dark-brown hair pulled back, messy on top, loose strands at the temples, a ponytail
falling forward over her left shoulder; black square-neck tank top (wide straps), triple-row silver pyramid-stud belt, dark washed denim
hot pants, a studded black garter with an O-ring round her right thigh, black thigh-high socks, black canvas high-top sneakers
(off-white toe caps and soles, white laces). Studded black wristband + black fingerless glove on her right hand, black wristband
with a red patch and thin bracelets on her left wrist.
Same grid pipeline as Mikell / Kirana, the cast's 1.70 m frame and rig proportions, so rig_pipeline/rig.py rules apply:
  Head (face, neck), Hair (shell + ponytail), Shirt (tank top body, bare shoulders), Arms (bare arms), Accessories (wristbands),
  Hands, Belt, Shorts, Legs (bare thighs + socks + garter, one tube per leg), Sneakers.
Only a front photo exists (prep_ellu.py: Ellu_fb.png). It is projected where the surface faces forward; the back is painted from the
part's own colour (tank black, denim, skin, a tile of the belt studs).
usage: build_ellu.py Ellu_fb.png out.glb [atlas_res]
Work space: x = image right (= the figure's left), f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, os, json, struct
import numpy as np, cv2
REF, OUT = sys.argv[1:3]
RES = int(sys.argv[3]) if len(sys.argv) > 3 else 512
BOT, CHIN = 1868, 278
PX = 169.85 / (BOT - 44)   # same height as the rest of the cast (the rig skeleton is shared)
Z = lambda py: (BOT - np.asarray(py, float)) * PX
PY = lambda z: BOT - np.asarray(z, float) / PX
A = np.array
rng = np.random.default_rng(28)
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
CX = 539.5                                                                       # body: waist 444/636, hips at the belt 378/702
HCP = 530.0                                                                      # head: her face is a little off the body line (between the eyes 511/547, nose 527, chin 535)
skinlike = (R_ - B_ > 22) & (lum > 85)
skin_c = np.median(img[(ys > 196) & (ys < 214) & (((xs > 480) & (xs < 494)) | ((xs > 580) & (xs < 594)))].reshape(-1, 3), 0)
hand_c = np.median(img[MASK & skinlike & (ys > 880) & (ys < 960) & (xs > 820)].reshape(-1, 3), 0)
leg_c = np.median(img[MASK & skinlike & (ys > 1040) & (ys < 1180)].reshape(-1, 3), 0)
arm_c = np.median(img[MASK & skinlike & (ys > 560) & (ys < 700) & ((xs < 330) | (xs > 750))].reshape(-1, 3), 0)
TANK_C = np.median(img[(ys > 520) & (ys < 700) & (np.abs(xs - CX) < 60)].reshape(-1, 3), 0)
DEN_C = np.median(img[(ys > 830) & (ys < 900) & (np.abs(xs - CX) > 40) & (np.abs(xs - CX) < 140)].reshape(-1, 3), 0)
print('skin', skin_c.round(1), 'hand', hand_c.round(1), 'leg', leg_c.round(1), 'arm', arm_c.round(1), 'tank', TANK_C.round(1), 'denim', DEN_C.round(1))
def back_cloth(base, amp=.06, sx=6, sy=14, seed=0):
    """back of a garment we never saw: its colour, darker than the lit front, with soft vertical folds"""
    n = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=sx, sigmaY=sy); n = n / n.std()
    n2 = cv2.GaussianBlur(np.random.default_rng(seed + 1).normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=1.5, sigmaY=sy * 2.5); n = n + .6 * n2 / n2.std()
    return np.clip(base * .92 * (1 + amp * n)[..., None], 0, 255).astype(np.float32)


# ================================================================== HEAD (generic head in local cm: z from chin, f from ear axis), bent onto Ellu's face
HZ = float(Z(CHIN)); HF = -1.2
W_ = [(22, 2.2), (20.5, 4.4), (18.5, 5.8), (16.5, 6.4), (14, 6.8), (12, 6.85), (10, 6.75), (8.2, 6.65), (6.5, 6.4),
      (5.2, 6.1), (4, 5.7), (3, 5.3), (1.9, 4.9), (1.0, 4.5), (0.1, 4.2)]
PROF = [(22, 1.5), (20.5, 4.6), (18.5, 6.9), (16.5, 8.2), (14, 8.9), (12, 9.05), (11, 8.8), (10, 8.6), (8.5, 8.65),
        (6.5, 8.85), (5.4, 9.0), (4, 9.0), (3, 8.8), (2.2, 8.5), (1.1, 8.6), (0.1, 7.9)]
BACK = [(22, -4.0), (20.5, -6.6), (18.5, -8.3), (16, -9.1), (12, -9.3), (9, -8.9), (6, -7.8), (3, -6.8), (0, -6.3)]
def face_f(x, z):
    w = tab(z, W_); ax = np.abs(x); t = np.clip(ax / w, 0, 1)
    f = tab(z, PROF) * (1 - t ** 2.5) ** .5
    nose = tab(z, [(11.2, 0), (10.2, .1), (9.2, .35), (8, .75), (7, 1.15), (6.4, 1.4), (5.9, 1.3), (5.35, .28), (4.9, 0)])     # small soft nose
    f = f + nose * np.exp(-(ax / tab(z, [(10, .8), (8, .95), (6.4, 1.25), (5.4, 1.45)])) ** 2)
    f = f - .70 * G(ax, 2.9, 1.4) * G(z, 10.1, 1.0) + .22 * G(ax, 2.6, 2.4) * G(z, 11.9, .7)     # sockets, brow
    f = f + .60 * G(ax, 4.1, 1.7) * G(z, 7.2, 1.6)                                                # round cheeks lifted by the big smile
    f = f + (.55 * G(z, 4.5, .42) + .50 * G(z, 3.2, .45)) * np.exp(-(ax / 2.3) ** 2)              # lips (wide smile)
    f = f - .12 * G(z, 3.95, .25) * np.exp(-(ax / 2.2) ** 2) + .55 * G(z, 1.1, .8) * np.exp(-(ax / 1.7) ** 2)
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
rowsP += [neckrow(-.15, 4.2, 5.4, -6.2, 2.6), neckrow(-.9, 4.25, 3.4, -6.2, 1.5), neckrow(-3.0, 4.3, 3.0, -6.4, .5),
          neckrow(-4.4, 4.6, 3.0, -6.8), neckrow(-5.4, 5.2, 3.2, -7.2)]       # last ring = first ring of the top (py 332)
def tps(src, dst, q, lam=.05):
    k = lambda r2: r2 * np.log(r2 + 1e-9); n = len(src)
    K = k(((src[:, None] - src[None]) ** 2).sum(-1)) + np.eye(n) * lam; Pm = np.c_[np.ones(n), src]
    M = np.block([[K, Pm], [Pm.T, np.zeros((3, 3))]]); c = np.linalg.solve(M, np.r_[dst, np.zeros((3, dst.shape[1]))])
    qf = q.reshape(-1, 2)
    return (k(((qf[:, None] - src[None]) ** 2).sum(-1)) @ c[:n] + np.c_[np.ones(len(qf)), qf] @ c[n:]).reshape(q.shape)
# generic head landmark (x, z) -> where it is in the frame (measured on the 4x grid of the face, prep frame)
LM = A([(-1.6, 9.9, 511, 175), (1.6, 9.9, 547.5, 177.5), (-3.05, 10.15, 497.5, 175), (3.05, 10.15, 561, 177.5), (-4.5, 10.3, 484, 174), (4.5, 10.3, 577.5, 176),
        (0, 6.4, 527.5, 208), (-1.55, 6.0, 515, 212), (1.55, 6.0, 541, 213), (0, 5.35, 528, 217), (-1.4, 11.5, 515, 155), (1.4, 11.5, 545, 157),
        (-3.9, 12.1, 484, 150), (3.9, 12.1, 580, 155), (-2.5, 4.0, 499, 232), (2.5, 4.0, 562.5, 236), (0, 3.95, 530, 237), (0, 2.9, 531, 246), (0, 4.6, 530, 230),
        (0, .1, 535, 278), (-1.9, .6, 518, 274), (2.0, .6, 552, 274), (-4.2, 2.1, 492, 262), (4.4, 2.1, 585, 262), (-6.1, 5.6, 474, 228), (6.1, 5.4, 603, 230),
        (-6.6, 8.6, 470, 195), (6.6, 8.6, 608, 195), (0, 9.2, 529, 185), (0, 14, 530, 130), (0, 17.4, 531, 100), (-4.3, 14.6, 487, 125), (4.6, 14.6, 585, 125)], float)
FS = ENV('FS', .95); XS = ENV('XS', .96)
ZT = [(-12, -11.6), (0, 0), (10, 9.5), (14, 13.6), (17.4, 16.4), (22.2, 19.0)]       # skull top ~1.3 cm under the top of her hair (py 48)
zt = lambda z: tab(z, ZT)
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-5, 1, f) * ss(19, 16.5, z); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - HCP) * PX + (1 - w) * (x * XS)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, s_ in ((-5, .88), (-4, .87), (-3, .88), (-2, .92), (-1, 1.0)): full[i, :, 0] = x[i] * s_      # slim neck
full[..., 1] = f * FS; full = full + A([0, HF, HZ])

# face paint: the photo inside the face oval, the row's skin tone outside it
OVAL = [(530, 97), (512, 102), (495, 112), (484, 128), (477, 148), (473, 170), (471, 195), (473, 220), (479, 240), (489, 257), (503, 270), (518, 277), (535, 281),
        (552, 277), (568, 270), (582, 257), (594, 240), (603, 220), (608, 195), (607, 170), (602, 148), (593, 128), (578, 112), (560, 102)]
NECK = [(495, 262), (585, 262), (588, 300), (592, 330), (530, 346), (486, 330), (490, 300)]
oval = poly(OVAL) | poly(NECK)
valid = cv2.erode((oval & ~((poly([(556, 102), (612, 102), (612, 145), (556, 145)]) | poly([(588, 145), (612, 145), (612, 252), (582, 252)])) & ~(skinlike & (lum > 125))) & (skinlike | poly(OVAL, -16)) & ~((lum < 70) & ~poly(OVAL, -16))).astype(np.uint8), ker(3)) > 0          # no hair strands at the face edge
FACEF = fill_on(img, valid, 2.0); FACEF = np.clip(FACEF * 1.5 - cv2.GaussianBlur(FACEF, (0, 0), 1.6) * .5, 0, 255)   # a little crisper: the face is small in the atlas
rows_ok = np.zeros(H, bool); rowsk = np.zeros((H, 3), np.float32)
for y in range(100, 340):
    m_ = valid[y] & skinlike[y]
    if 165 < y < 250: m_ &= np.abs(np.arange(W) - HCP) > 30                      # cheeks, not the nose and mouth
    if m_.sum() > 8: rowsk[y] = np.median(img[y, m_], 0); rows_ok[y] = True
rowsk = np.stack([np.interp(np.arange(H), np.flatnonzero(rows_ok), rowsk[rows_ok, j]) for j in range(3)], -1)
rowsk = cv2.GaussianBlur(rowsk.reshape(-1, 1, 3), (1, 0), sigmaX=1, sigmaY=10).reshape(-1, 3)
skin_at = lambda py: np.stack([np.interp(py, np.arange(H), rowsk[:, j]) for j in range(3)], -1)
inside = cv2.GaussianBlur(cv2.erode(valid.astype(np.uint8), ker(9)).astype(np.float32), (0, 0), 4)[..., None]
FACE2 = FACEF * inside + rowsk[:, None, :] * .97 * (1 - inside)
def paint_head(d):
    x, py = d['x'], d['py']
    n = normals(d['P']); pyc = np.clip(py, 90, 345); sk_ = skin_at(pyc) * (.95 + noise(x.shape, 2, 2, .02))[..., None]
    fr = sample(FACE2, HCP + x / PX, pyc)
    wf = ss(-.15, .30, n[..., 1])[..., None]
    return fr * wf + sk_ * .92 * (1 - wf)
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)

# ================================================================== HAIR: pulled back close to the skull, messy on top, loose strands at the temples
def resample(Gr, nr, nc):
    r = np.linspace(0, Gr.shape[0] - 1, nr); c = np.linspace(0, Gr.shape[1] - 1, nc)
    r0 = np.clip(np.floor(r).astype(int), 0, Gr.shape[0] - 2); c0 = np.clip(np.floor(c).astype(int), 0, Gr.shape[1] - 2); a = (r - r0)[:, None, None]; b = (c - c0)[None, :, None]
    g = lambda i, j: Gr[i][:, j]
    return (g(r0, c0) * (1 - b) + g(r0, c0 + 1) * b) * (1 - a) + (g(r0 + 1, c0) * (1 - b) + g(r0 + 1, c0 + 1) * b) * a
HG = resample(full[:-3], 54, 57)                                                 # down to the top of the neck: the hair covers the nape
hd = MASK & (lum < 95) & (ys < 300) & ~(cv2.erode(poly(OVAL).astype(np.uint8), ker(9)) > 0) & ~poly(NECK, -2)
hd = cv2.morphologyEx(hd.astype(np.uint8), cv2.MORPH_OPEN, ker(3)) > 0
def outline(y):
    c = np.flatnonzero(hd[int(y), :int(HCP)]); return (HCP - c.min()) * PX if len(c) > 3 else 0     # her right side only: the left has the ponytail
HOUT = np.array([outline(y) for y in range(H)], np.float32); HOUT = cv2.GaussianBlur(HOUT.reshape(-1, 1), (1, 0), sigmaX=1, sigmaY=4).ravel()
print('hair outline cm py 60/120/160/200:', [round(float(HOUT[y]), 1) for y in (60, 120, 160, 200)])
n_ = normals(HG); xl = HG[..., 0]; fl = HG[..., 1] - HF; pyh = PY(HG[..., 2])
OPENP = [(532, 109), (512, 111), (497, 118), (488, 131), (483, 148), (480, 168), (479, 200), (482, 240), (500, 290), (560, 290), (591, 240), (597, 200),
         (597, 168), (593, 148), (588, 131), (578, 118), (556, 111)]          # strands frame the face as in the photo, over the edge of the cheeks                     # the hairline round the face, open below the ears
OPENM = cv2.GaussianBlur(poly(OPENP).astype(np.float32), (0, 0), 2.5)
face_ = sample(OPENM, HCP + xl / PX, pyh) * ss(-3.0, -.5, fl)
bottom = 232 + 10 * ss(1.0, -1.5, fl) + 40 * ss(-1.5, -7, fl)                           # lowest hair: 232 beside the cheeks, 242 over the ears, 276 at the nape
hair = (1 - face_) * ss(bottom + 5, bottom - 5, pyh)
rowhw = np.abs(xl).max(1, keepdims=True)
TSIDE = np.clip(np.interp(pyh, np.arange(H), HOUT) - rowhw + .4, .7, 2.8)
TFB = tab(pyh, [(0, .9), (60, 1.5), (100, 1.7), (150, 1.5), (190, 1.0), (220, .65), (250, .45), (280, .3)])
TFR = tab(pyh, [(0, 1.1), (60, 1.5), (88, 1.0), (104, .35), (120, .2)])     # thin at the hairline: no helmet edge                            # the messy top stands up over the forehead
nx, nf = np.abs(n_[..., 0]), n_[..., 1]
T = nx ** 1.5 * TSIDE * (.25 + .75 * ss(bottom - 4, bottom - 34, pyh)) + (1 - nx ** 1.5) * (ss(0, .5, nf) * TFR + (1 - ss(0, .5, nf)) * TFB)   # thins out to its lower edge: hair pulled back, not a bob
lump = cv2.GaussianBlur(rng.normal(0, 1, HG.shape[:2]).astype(np.float32), (0, 0), 1.2); lump = lump / lump.std() * .22 * ss(110, 60, pyh)   # messy on top only
t = hair * T * (1 + lump) - (1 - hair) * .5
C0 = A([0, HF - 1, HZ + 9.0]); rad = HG - C0; rad /= np.linalg.norm(rad, axis=-1, keepdims=True)
dirn = n_ * .55 + rad * .45; dirn /= np.linalg.norm(dirn, axis=-1, keepdims=True)
HAIR = HG + dirn * t[..., None]
HAIR[:, 0] = HAIR[:, -1] = (HAIR[:, 0] + HAIR[:, -1]) / 2                                # close the seam down the back of the head
HM = (cv2.erode(hd.astype(np.uint8), ker(3)) > 0) & (lum < 80)
FRH = fill_on(img, HM, 2.0)
HT = img[56:96, 500:590]; HT2 = np.concatenate([HT, HT[:, ::-1]], 1); HT2 = np.concatenate([HT2, HT2[::-1]], 0)
TILE = np.tile(HT2, (H // HT2.shape[0] + 1, W // HT2.shape[1] + 1, 1))[:H, :W].astype(np.float32)
TILE = np.minimum(TILE, cv2.GaussianBlur(TILE, (0, 0), 3) * 1.2)
HAIR_C = np.median(img[HM & (ys > 120) & (ys < 260)].reshape(-1, 3), 0); print('hair', HAIR_C.round(1))
TILE = TILE * (HAIR_C / np.median(TILE.reshape(-1, 3), 0)) * .85
def paint_hair(d):
    P = d['P']; n = normals(P); py = d['py']; x = d['x']; k = RES / 1024
    c0 = P[..., 0].mean(1, keepdims=True); xs_ = c0 + (x - c0) * (1 - .3 * ss(.3, .9, np.abs(n[..., 0])))
    fr = sample(FRH, HCP + xs_ / PX, np.clip(py, 46, 290)); bk_ = HAIR_C * (.85 + .12 * G(py, 90, 40))[..., None]
    wf = ss(-.1, .4, n[..., 1])[..., None]; c = fr * wf + bk_ * (1 - wf)
    st = noise(x.shape, .8 * k + .3, 14 * k, 1) + .5 * noise(x.shape, 3 * k, 3 * k, 1)                 # strands combed back
    c = c * np.clip(1 + .22 * st, .6, 1.4)[..., None]
    l_ = c.mean(-1, keepdims=True); c = c * .35 + l_ / HAIR_C.mean() * HAIR_C * .65                   # her hair's own hue: no pink scalp from the parting
    return np.minimum(c, 150)
add('Hair', HAIR, (384, 0, 768, 352), paint_hair)

# ponytail: from behind her left ear, forward over the left shoulder onto the top of the chest
PTP = A([(2.4, -9.4, 222), (5.2, -8.4, 238), (7.6, -6.0, 258), (9.0, -2.8, 282), (9.4, .2, 304), (9.2, 2.4, 324), (8.8, 3.6, 340)], float)
PTP = np.stack([PTP[:, 0], PTP[:, 1] + HF, Z(PTP[:, 2])], -1)
L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PTP, axis=0), axis=1))]; ts = np.linspace(0, L[-1], 16)
PC = np.stack([np.interp(ts, L, PTP[:, j]) for j in range(3)], -1)
prad = np.interp(ts / L[-1], [0, .12, .4, .7, .9, 1], [1.6, 2.1, 2.0, 1.6, 1.0, .4])
pt = tube(PC, prad, 12, A([1., 0, 0]))
PTH = fill_on(img, MASK & (lum < 75) & (xs > 596) & (xs < 652) & (ys > 186) & (ys < 334), 2.0)
def paint_tail(d):
    n = normals(d['P']); py = d['py']; k = RES / 1024; x = d['x']
    fr = sample(PTH, np.clip(HCP + x / PX, 600, 648), np.clip(py, 190, 332))
    bk_ = HAIR_C * .8
    wf = ss(-.2, .4, n[..., 1])[..., None]; c = fr * wf + bk_ * (1 - wf)
    st = noise(x.shape, 4 * k, .7 * k + .3, 1)                                                   # strands along the tail (u goes round it)
    return np.minimum(c * np.clip(1 + .25 * st, .6, 1.4)[..., None], 150)
add('Hair', pt, (896, 0, 1024, 208), paint_tail, group=2)

# ================================================================== TANK TOP (+ bare shoulders): square neckline at y 416, wide straps, tucked under the belt
CT = [(330, 4.7, 2.7, -6.7), (336, 7.6, 3.1, -7.6), (343, 10.2, 3.7, -8.3), (352, 12.0, 4.4, -8.9), (364, 13.1, 5.3, -9.3), (385, 13.4, 6.6, -9.6), (410, 13.2, 7.8, -9.7),
      (440, 12.9, 9.4, -9.6), (470, 12.6, 10.0, -9.4), (500, 11.6, 9.6, -9.0), (530, 10.6, 8.4, -8.6), (570, 9.7, 7.4, -8.2), (610, 9.1, 6.9, -7.9),
      (640, 9.1, 6.9, -7.9), (670, 9.9, 7.1, -8.4), (700, 11.4, 7.3, -9.0), (730, 12.8, 7.6, -9.7), (760, 13.9, 7.9, -10.4), (790, 14.6, 8.1, -10.9),
      (820, 15.0, 8.2, -11.1)]
bust = lambda x, py: 1.3 * (G(np.abs(x), 4.8, 2.8) - .35 * G(x, 0, 1.6)) * G(py, 478, 40)
TA = np.linspace(-np.pi, np.pi, 41)
def trow(py, hw, ff, fb):
    r = ring(hw, ff, fb, TA, 2.4, 0, Z(py)); r[:, 1] += (r[:, 1] > 0) * bust(r[:, 0], py) * ss(0, 2, r[:, 1]); return r
sh = A([trow(*r) for r in CT])
CTH = lambda py: tab(py, [(r[0], r[1]) for r in CT])
tv = MASK & (np.abs(xs - CX) <= np.interp(ys, [r[0] for r in CT], [r[1] / PX for r in CT]) + 2) & (ys > 300)
tv &= ~((ys < 470) & (np.abs(xs - CX) > 128))                                     # not the arms beside the armpits
TOPF = fill_on(img, cv2.erode(tv.astype(np.uint8), ker(3)) > 0, 2.0)
TBK = back_cloth(TANK_C, .10, 8, 30, 5)
NECKB = 384                                                                      # the back of the tank comes up higher than the front
def paint_shirt(d):
    P = d['P']; n = normals(P); py = d['py']; x = d['x']
    c0 = P[..., 0].mean(1, keepdims=True); xx = c0 + (x - c0) * (1 - .25 * ss(.2, .85, np.abs(n[..., 0])))
    fr = sample(TOPF, CX + xx / PX, np.clip(py, 300, 830))
    ax_ = np.abs(x); strap = ss(6.0, 6.6, ax_) * ss(9.6, 9.0, ax_)                  # straps over the shoulders, x 6-10 cm
    tank = np.maximum(ss(NECKB - 3, NECKB + 3, py), strap)[..., None]
    sk_ = skin_at(np.clip(py, 300, 340)) * .9 * (1 + noise(x.shape, 3, 3, .02))[..., None]
    bk = sample(TBK, CX - x / PX, py) * tank + sk_ * (1 - tank)
    wf = ss(-.25, .3, n[..., 1])[..., None]; c = fr * wf + bk * (1 - wf)
    return c
add('Shirt', sh, (0, 352, 640, 672), paint_shirt, group=1)

# ================================================================== ARMS (bare, shoulder to wrist) + wristbands + hands
AP = [(366, 12.7, -1.5), (380, 13.1, -1.5), (420, 14.3, -1.4), (480, 16.8, -1.2), (540, 19.25, -1.0), (600, 22.1, -.8), (660, 24.8, -.6),
      (720, 27.65, -.4), (760, 29.6, -.2), (790, 31.0, 0), (812, 32.2, .1)]
AR = [(366, 3.9), (380, 4.0), (430, 3.85), (480, 3.5), (540, 3.2), (595, 3.05), (650, 3.25), (700, 3.0), (750, 2.55), (790, 2.3), (812, 2.2)]
apy = lambda t_: np.interp(t_, np.linspace(0, 1, len(AP)), [p[0] for p in AP])
def arm_path(sg):
    C = A([[sg * xo, f_, float(Z(py))] for py, xo, f_ in AP]); return C
def tube_rows(C, pys_from, pys_to, n_rows, radf, nseg=15, sg=1):
    """rings along the arm centre line between two photo heights"""
    cz = C[:, 2]; py_all = PY(cz); rows, frames = [], []
    for py in np.linspace(pys_from, pys_to, n_rows):
        c = np.stack([np.interp(py, py_all, C[:, j]) for j in range(3)], -1)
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
    for y in range(482, 815, 4):
        w_ = np.flatnonzero(MASK[y]); b = np.flatnonzero(np.diff(w_) > 1); runs = list(zip(np.r_[w_[0], w_[b + 1]], np.r_[w_[b], w_[-1]]))
        r_ = [q for q in runs if (q[0] + q[1]) / 2 < CX - 150] if sg < 0 else [q for q in runs if (q[0] + q[1]) / 2 > CX + 150]
        if r_: q = r_[0] if sg < 0 else r_[-1]; pts.append((y, (q[0] + q[1]) / 2))
    ARMC[sg] = pts
ARMF = fill_on(img, MASK & skinlike & ~((ys < 470) & (np.abs(xs - CX) < 122)), 2.0)     # arm skin only: no tank strap, no torso
def paint_arm(sg):
    def fn(d):
        x, py = d['x'], d['py']; n = normals(d['P']); c_m = sg * tab(py, [(p, xo) for p, xo, _ in AP])
        c_p = tab(py, ARMC[sg] + [(p, CX + sg * xo / PX) for p, xo, _ in AP if p < 480])
        px = c_p + (x - c_m) / PX * (1 - .35 * ss(.3, .9, np.abs(n[..., 0]))); pyc = np.clip(py, 352, 812)
        fr = sample(ARMF, px, pyc); wf = ss(-.2, .35, n[..., 1])[..., None]
        bk_ = arm_c * .88 * (1 + noise(x.shape, 3, 3, .03))[..., None]
        return fr * wf + bk_ * (1 - wf)
    return fn
def paint_band(sg):
    def fn(d):
        u, v = d['u'], d['v']; k = RES / 1024; py = d['py']
        c = A([22, 21, 22.]) * (1 + noise(u.shape, 1.5 * k, 1.5 * k, .10))[..., None]
        if sg < 0:                                                               # her right: two rows of round silver studs on a wide cuff + a thin strap below
            for row in (.3, .62):
                st = G(np.mod(u * 16, 1), .5, .07) * G(v, row, .045); c = c + (185 * st)[..., None] * A([1, 1, .97])
            c = c * (1 - .5 * G(v, .84, .03))[..., None]
        else:                                                                    # her left: a red patch on the back of the wrist + thin light bracelets
            patch = (np.abs(np.mod(u + .25, 1) - .5) < .09) & (v > .2) & (v < .6); c = np.where(patch[..., None], A([150, 28, 30.]), c)
            for row in (.72, .82, .9): c = c + (70 * G(v, row, .02))[..., None]
        return c
    return fn
def paint_hand(kind, glove=False):
    def fn(d):
        u, v = d['u'], d['v']; k = RES / 1024; sk_ = hand_c * .97 + noise(u.shape, 3 * k, 3 * k, 2.5)[..., None]
        if kind == 'finger':
            s = -14 * (G(v, .52, .025) + G(v, .76, .02)) * (1 - .4 * G(u, .5, .22)) - 9 * (G(u, .25, .05) + G(u, .75, .05))
            sk_ = sk_ + s[..., None] * A([.8, 1, 1]); nail = (np.abs(u - .5) < .095) & (v > .82) & (v < .955); sk_[nail] = hand_c * 1.06 + A([10, 4, 6])
            if glove: sk_ = np.where((v < .3)[..., None], A([20, 19, 20.]) + noise(u.shape, k, k, 2)[..., None], sk_)        # the glove's finger stubs
            return sk_
        kn = -9 * sum(G(v, .9, .03) * G(u, q, .04) for q in (.37, .46, .55, .64)) + 6 * G(u, .5, .25) - 8 * G(v, .05, .08)
        c = sk_ + kn[..., None]
        if glove:
            gl = A([20, 19, 20.]) * (1 + noise(u.shape, 1.5 * k, 1.5 * k, .12))[..., None] + (14 * G(v, .45, .05))[..., None]   # strap across the back
            c = gl + (190 * G(np.mod(u * 4, 1), .5, .12) * G(v, .22, .05))[..., None]                                          # studs on the cuff
        return c
    return fn
def hand(sg, C, T, idx, glove):
    """palm + 4 fingers + thumb (same build as the cast so rig.py finds wrist, knuckles and thumb), hanging along the arm, relaxed curl"""
    o = C + T * .2; med = A([-sg * 1., 0, 0]); u = unit(T * .85 + A([0, 0, -1.]) * .15)
    w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n
    HS = .93
    ph = lambda a, b, c: o + (u * a + w * b + n * c) * HS
    PR, FR = ((768, 208, 864, 280), (864, 208, 960, 280)) if glove else ((768, 280, 864, 352), (864, 280, 960, 352))
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a_, hw, th, cn in [(-2.2, 1.8, 1.4, 0), (.3, 2.2, 1.5, 0), (2.6, 2.8, 1.45, .1), (5.2, 3.2, 1.35, .12), (7.6, 3.35, 1.05, .05), (8.5, 3.0, .70, 0)]:
        P.append([ph(a_ - .7 * (a_ > 7) * max(0, -np.sin(q)), hw * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, cn + th * np.cos(q)) for q in t])
    P.append([ph(8.6, 0, 0)] * 9); add('Hands', P, PR, paint_hand('palm', glove), group=idx)
    for j, (b, a0, L_, r, curl, spr) in enumerate([(2.55, 7.7, 6.6, .72, (12, 18, 14), 5), (.85, 8.0, 7.3, .75, (16, 24, 16), 1), (-.8, 7.8, 6.8, .72, (20, 28, 18), -3), (-2.35, 7.0, 5.5, .64, (24, 30, 20), -8)]):
        p = ph(a0 - .6, b, .05); pts = [p]; th = 0; d0 = u * np.cos(np.radians(spr)) + w * np.sin(np.radians(spr))
        for seg, cu_ in zip((.46, .30, .24), curl): th += np.radians(cu_); p = p + (d0 * np.cos(th) + n * np.sin(th)) * L_ * HS * seg; pts.append(p)
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r * HS, 5, n), FR, paint_hand('finger', glove), group=idx + 1 + j)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.3 * HS; p2 = p1 + d2 * 2.5 * HS; p3 = p2 + d3 * 1.85 * HS
    add('Hands', tube([b0, p1, p2, p3], A([1.25, 1.0, .85, .64]) * HS, 5, unit(n - w * .35)), FR, paint_hand('finger', glove), group=idx + 6)
for i, sg in enumerate((-1, 1)):
    C = arm_path(sg); rf = lambda py: tab(py, AR)
    rows, fr_ = tube_rows(C, 366, 812, 22, rf, 17, sg)
    c0_, T0 = fr_[0]; e = rows[0]
    for k_, (sc, up) in enumerate(((.25, 1.5), (.62, 1.25), (.88, .7))):                           # domed deltoid cap, leaning in to the neck
        rows.insert(k_, c0_ + (e - c0_) * sc - T0 * up + A([-sg * .5 * (1 - sc), 0, 0]))
    e = rows[-1]; m = e.mean(0); rows.append(m + (e - m) * .5 + fr_[-1][1] * .3)
    add('Arms', A(rows), (640 + 192 * i, 352, 832 + 192 * i, 672), paint_arm(sg), group=12 + i)
    b0, b1 = (752, 810) if sg < 0 else (760, 802)                     # the arm's centre line ends at 812
    brow, _ = tube_rows(C, b0, b1, 6, lambda py: rf(py) + .3 + .12 * (sg < 0), 17, sg)
    for j in (0, -1):                                                            # band edges turn in to the skin
        e = brow[j]; m = e.mean(0); brow.insert(0 if j == 0 else len(brow), m + (e - m) * .86)
    add('Accessories', A(brow), (384 + 192 * i, 736, 576 + 192 * i, 800), paint_band(sg), group=1 + i)
    c_end, T_ = fr_[-1]
    hand(sg, c_end - T_ * 1.2, T_, 20 + 10 * i, glove=sg < 0)

# ================================================================== BELT: three rows of silver pyramid studs, y 762-812, worn low on the hips
BT = [(760, 14.3, 8.3, -10.9), (775, 14.8, 8.5, -11.1), (790, 15.2, 8.6, -11.3), (805, 15.5, 8.7, -11.5), (814, 15.6, 8.7, -11.6)]
belt = A([ring(hw, ff, fb, np.linspace(-np.pi, np.pi, 41), 2.3, 0, Z(py)) for py, hw, ff, fb in BT])
BELTF = img.copy()
BTILE = img[764:812, 452:628]; BTILE = np.concatenate([BTILE, BTILE[:, ::-1]], 1)
def paint_belt(d):
    x, py, n = d['x'], d['py'], normals(d['P']); u = d['u']
    fr = sample(BELTF, CX + x / PX * .96, np.clip(py, 762, 812))
    L_ = BTILE.shape[1]; bx = np.mod(u * 4 * L_, L_); bk = sample(BTILE, bx, np.clip(py - 764, 0, 47))
    wf = ss(.0, .45, n[..., 1])[..., None]; return fr * wf + bk * (1 - wf)
add('Belt', belt, (384, 672, 768, 736), paint_belt, group=1)

# ================================================================== SHORTS: dark washed denim hot pants, frayed hem at y ~918
PT = [(795, 14.9, 8.4, -11.0), (820, 15.4, 8.5, -11.3), (850, 16.0, 8.4, -11.5), (880, 16.4, 8.1, -11.3), (905, 16.6, 7.6, -10.8), (922, 16.4, 6.8, -10.0)]
PSIJ = np.linspace(-np.pi, np.pi, 33)
pel = A([ring(hw, ff, fb, PSIJ, 2.3, 0, Z(py)) for py, hw, ff, fb in PT])
SHF = fill_on(img, MASK & (ys > 812) & (ys < 925) & ~((ys > 905) & (np.abs(xs - CX) < 14)) & (lum < 140), 2.0)
SBK = back_cloth(DEN_C, .14, 5, 12, 7)
FRP = lambda x, py: sample(SHF, CX + x / PX, np.where((py > 900) & (np.abs(x) < 4), 900 - (py - 900) * .6, py))
def paint_shorts(d):
    P = d['P']; n = normals(P); py = np.clip(d['py'], 812, 922); x = d['x']
    c0 = P[..., 0].mean(1, keepdims=True); xx = c0 + (x - c0) * (1 - .25 * ss(.2, .85, np.abs(n[..., 0])))
    fr = FRP(xx, py)
    bk = sample(SBK, CX - x / PX, py)
    pocket = (np.abs(np.abs(x) - 7.5) < 4.2) & (py > 822) & (py < 880 - 6 * np.abs(np.abs(x) - 7.5) / 4)            # back pockets: seams
    edge = pocket & ~((np.abs(np.abs(x) - 7.5) < 3.8) & (py > 826) & (py < 874 - 6 * np.abs(np.abs(x) - 7.5) / 4))
    bk = np.where(edge[..., None], bk * 1.5 + 10, bk)
    wf = ss(-.25, .3, n[..., 1])[..., None]; c = fr * wf + bk * (1 - wf)
    hem = (ss(908, 920, py) * ss(3, 6, np.abs(x)))[..., None]; fray = A([80, 92, 104.]) * (1 + noise(x.shape, .6, 2, .2))[..., None]          # light frayed hem all round
    return c * (1 - hem * .6) + fray * hem * .6
add('Shorts', pel, (0, 672, 384, 800), paint_shorts, group=1)
e = pel[-1]; m = e.mean(0)
add('Shorts', A([e, m + (e - m) * .7 + A([0, 0, 2.5]), np.tile(m + A([0, 0, 5.0]), (len(e), 1))]), (960, 316, 1024, 352), lambda d: np.broadcast_to(DEN_C * .5, d['P'].shape), inward=True, group=2)

# ================================================================== LEGS: bare thighs, black thigh-high socks from y 1195, into the high-tops
def runs(y):
    w_ = np.flatnonzero(MASK[int(y)])
    if not len(w_): return []
    b = np.flatnonzero(np.diff(w_) > 1); return list(zip(np.r_[w_[0], w_[b + 1]], np.r_[w_[b], w_[-1]]))
LE = np.zeros((2, H, 2))                                                         # each leg's (outer, inner) photo edges
for y in range(900, H):
    r = [q for q in runs(y) if q[1] - q[0] > 30 and abs((q[0] + q[1]) / 2 - CX) < 260]
    l_ = [q for q in r if (q[0] + q[1]) / 2 < CX]; r_ = [q for q in r if (q[0] + q[1]) / 2 > CX]
    if y > 924 and l_ and r_: LE[0, y] = (l_[0][0], min(l_[-1][1], CX - 4)); LE[1, y] = (r_[-1][1], max(r_[0][0], CX + 4))
    elif y > 924: LE[:, y] = LE[:, y - 1]
LE[:, :925] = LE[:, 925:926]
for j in range(2):
    for c_ in range(2): LE[j, :, c_] = cv2.blur(LE[j, :, c_].reshape(-1, 1), (1, 21)).ravel()
GTL = (985, 1012)                                                                # the garter (her right thigh) is not leg outline
for c_ in range(2): LE[0, GTL[0]:GTL[1], c_] = np.linspace(LE[0, GTL[0] - 1, c_], LE[0, GTL[1], c_], GTL[1] - GTL[0])
def edges(y, j):
    y = int(np.clip(y, 0, H - 1)); o, n = LE[j, y]; return abs(o - CX), abs(n - CX)
LGD = [(905, 7.6, -7.9, -.4), (1000, 7.1, -7.4, -.4), (1100, 6.3, -6.6, -.2), (1200, 5.3, -5.6, .1), (1270, 4.6, -4.7, .4), (1340, 4.3, -5.3, .2),
       (1400, 4.2, -5.8, 0), (1500, 3.8, -5.1, -.2), (1600, 3.1, -3.9, -.4), (1700, 2.6, -3.0, -.6), (1760, 2.6, -3.0, -.7)]
LY = [905, 930, 960, 1000, 1040, 1080, 1120, 1160, 1195, 1200, 1240, 1280, 1320, 1360, 1400, 1450, 1500, 1550, 1600, 1650, 1700, 1730, 1760]
LA = np.radians(np.linspace(-180, 180, 21))
def legrings(sg, j, rows=LY, grow=0.0, p=2.2):
    R = []
    for y in rows:
        o, n = edges(min(y, 1740), j); hw = (o - n) / 2 * PX + grow; cx = (o + n) / 2 * PX
        if y < 925: hw += (925 - y) * PX * .1
        if y >= 1195: hw += .12                                                  # the sock's thickness
        ff, fb, fc = [tab(y, [(r_[0], r_[k]) for r_ in LGD]) for k in (1, 2, 3)]
        r = ring(hw, ff + fc + grow, fb + fc - grow, LA, p, cx, Z(y)); r[-1] = r[0]; R.append(r)
    return A(R) * A([sg, 1, 1])
LEGF = fill_on(img, cv2.erode((MASK & (ys > 920)).astype(np.uint8), ker(5)) > 0, 2.0)
SOCK_C = np.median(img[(ys > 1300) & (ys < 1600) & MASK].reshape(-1, 3), 0)
def paint_leg(sg, j):
    E = LE[j]
    def fn(d):
        x, f, py = d['x'] * sg, d['f'], np.clip(d['py'], 938, 1700); n = normals(d['P']); I = lambda c: np.interp(py, np.arange(H), E[:, c])     # under the hem: thigh skin, not the gap between the legs; I = lambda c: np.interp(py, np.arange(H), E[:, c])
        o, nn = np.abs(CX - I(0)), np.abs(CX - I(1)); cxp = (I(0) + I(1)) / 2; hwp = (I(0) - I(1)) / 2
        t_ = np.clip((x - (o + nn) / 2 * PX) / np.maximum((o - nn) / 2 * PX, .5), -1, 1)                    # across the leg, -1 inner .. 1 outer
        px = cxp + t_ * hwp * (.92 - .25 * ss(.4, .95, np.abs(n[..., 0])))
        fr = sample(LEGF, px, py)
        sock = ss(1192, 1198, d['py'])[..., None]
        bk = leg_c * .9 * (1 + noise(x.shape, 4, 4, .02))[..., None] * (1 - sock) + SOCK_C * .9 * (1 + noise(x.shape, 2, 8, .06))[..., None] * sock
        wf = ss(-.25, .35, n[..., 1])[..., None]; c = fr * wf + bk * (1 - wf)
        c = c * (1 + .25 * G(d['py'], 1199, 2.5) * (d['py'] > 1195))[..., None]                         # the sock's knit band catches light
        return c
    return fn
for i, sg in enumerate((-1, 1)):
    add('Legs', legrings(sg, i), (768 + 128 * i, 672, 896 + 128 * i, 1024), paint_leg(sg, i), group=i)
# garter round her right thigh: studded black strap, O-ring at the front
gr = legrings(-1, 0, [GTL[0] - 2, GTL[0], (GTL[0] + GTL[1]) / 2, GTL[1], GTL[1] + 2], .45)
gr[0] = gr[1] + (gr[0] - gr[1]) * 0; gr[-1] = gr[-2]
for k_ in (0, -1):
    m = gr[k_].mean(0); gr[k_] = m + (gr[k_] - m) * .93
def paint_garter(d):
    u, v = d['u'], d['v']; k = RES / 1024
    c = A([20, 19, 20.]) * (1 + noise(u.shape, 1.2 * k, 1.2 * k, .1))[..., None]
    st = G(np.mod(u * 9, 1), .5, .14) * G(v, .5, .16); c = c + (190 * st)[..., None]
    ringm = np.abs(np.hypot((np.mod(u + .5, 1) - .5 + .05) * 30, (v - .5) * 4) - 2.1) < .5                 # O-ring at the front outer side
    return np.where(ringm[..., None], A([175, 172, 168.]), c)
add('Legs', gr, (384, 800, 576, 848), paint_garter, group=5)

# ================================================================== SNEAKERS: black canvas high-tops, off-white toe cap + sole, white laces up to the top, toes out a little
FS_ = .9
FT = [(-9.6, 3.0, 0, 6.0), (-9.3, 3.8, 0, 12.0), (-8.6, 4.1, 0, 15.6), (-7.0, 4.3, 0, 16.6), (-4.5, 4.4, 0, 16.8), (-2.0, 4.4, 0, 16.4), (.5, 4.4, 0, 14.4),
      (2.8, 4.5, 0, 11.4), (5.0, 4.7, 0, 9.2), (7.5, 4.8, 0, 7.8), (10, 4.8, 0, 6.8), (12.5, 4.7, 0, 5.9), (14.8, 4.4, .1, 5.1), (16.6, 3.8, .3, 4.3),
      (17.8, 2.6, .6, 3.4), (18.4, 1.4, 1.0, 2.7)]
SO = 2.4
R_ = []
for f_, w_, b, t in FT:
    if t > 9: hh = [(w_ * .95, b + SO + (t - b - SO) * .45), (w_ * .80, b + (t - b) * .97)]
    else: hh = [(w_ * .97, b + SO + (t - b - SO) * .5), (w_ * .62, b + (t - b) * .95)]
    h = [(0, b), (w_ * .98, b), (w_ * 1.04, b + .5 * SO), (w_ * 1.04, b + SO)] + hh + [(0, t)]
    R_.append([(x_, f_ * FS_, z_) for x_, z_ in h] + [(-x_, f_ * FS_, z_) for x_, z_ in h[-2::-1]])
R_ = A(R_, float); e0 = R_[0].copy(); e0[:, 0] = 0; e0[:, 2] = 4.0; e1 = R_[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 1.8; FOOT = np.concatenate([e0[None], R_, e1[None]])
SHOEF = fill_on(img, cv2.erode((MASK & (ys > 1686)).astype(np.uint8), ker(3)) > 0, 1.5)
ANK = -3.6                                                                       # local f of the shaft's centre
def paint_shoe(sg, xc, a, fo):
    def fn(d):
        x, f, z = d['x'], d['f'], d['z']; k = RES / 1024
        lf = (x - sg * xc) * np.sin(a) + (f - fo) * np.cos(a); lx = (x - sg * xc) * np.cos(a) - (f - fo) * np.sin(a)        # shoe's own axes
        c = A([34, 33, 35.]) * (1 + noise(z.shape, 1.5 * k, 1.5 * k, .12))[..., None]                                     # black canvas
        rub = A([214, 208, 192.]) * (1 + noise(z.shape, 2 * k, 2 * k, .05))[..., None] - (34 * ss(.3, 1, noise(z.shape, 4 * k, 4 * k, 1)))[..., None]   # scuffed off-white rubber
        sole = (z < SO) | ((lf > 12.6) & (z < 4.4 - (lf - 12.6) * .2))                                                   # sole all round + the toe cap
        c = np.where(sole[..., None], rub, c)
        c = c * (1 - .5 * G(z, SO * .55, .16))[..., None]                                                                   # the dark line round the sole
        c = np.where(((z > SO) & (z < SO + .5) & (lf > 12.6))[..., None], c * .6, c)
        front = (lf > ANK + 1.2) & (np.abs(lx) < 1.8)
        sl = np.where(z < 9.5, lf, ANK + 1.2 + (16.6 - z) * .55)                                                           # lace position along the tongue, up the shaft
        mm_ = np.mod(sl + z * .35, 1.5) - .75; lace = front & (z > 4.6) & (sl < 11.0) & ((np.abs(mm_ - lx * .36) < .17) | (np.abs(mm_ + lx * .36) < .17))
        c = np.where(lace[..., None], A([222, 218, 210.]), c)
        eye = front & (z > 4.6) & (np.abs(np.abs(lx) - 1.85) < .3) & (np.abs(np.mod(sl + z * .35, 1.5) - .75) < .3)
        c = np.where(eye[..., None], A([170, 170, 172.]), c)
        c = c * (1 + .35 * G(z, 16.3, .35))[..., None]                                                                      # padded collar edge
        ph = sample(SHOEF, CX + x / PX, np.clip(PY(z), 1688, 1866))                                                     # the photo on everything seen from the front
        wf = (ss(ANK + .5, ANK + 3, lf) * ss(1.2, .5, np.abs(lx) / np.maximum(tab(lf, [(r_[0] * FS_, r_[1]) for r_ in FT]), 1)))[..., None]
        return ph * wf + c * (1 - wf)
    return fn
for i, sg in enumerate((-1, 1)):
    o, n = edges(1700, i); ax_ = (o + n) / 2 * PX                                # the shaft sits round the ankle
    a = np.radians(6 * sg); fo = -.7 - ANK * FS_ * np.cos(a); xc = ax_ - ANK * FS_ * np.sin(abs(a))
    x_, f_ = FOOT[..., 0], FOOT[..., 1]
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
for name in ['Head', 'Hair', 'Shirt', 'Arms', 'Accessories', 'Hands', 'Belt', 'Shorts', 'Legs', 'Sneakers']:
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
    meshes.append(dict(name='Ellu_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Ellu_' + name, mesh=len(meshes) - 1)); print('%-12s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Ellu_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_ellu'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Ellu_Body'), mt('Ellu_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh_:
    fh_.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
