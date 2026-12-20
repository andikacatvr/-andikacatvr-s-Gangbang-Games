"""Kirana V1: slim young woman. Dark-brown A-line bob (centre part, face-framing, covers the ears, ends at the collar); black fitted zip jacket
(stand-up collar open in a V, silver zip, grey distressed print across the chest, peplum hem flaring over the hips, long sleeves), thin necklace,
dark belt with an antique-gold buckle, black flared jeans with a gold embroidered motif on her right thigh, chunky black ankle boots.
Same grid pipeline as Steve / Louisa, the cast's 1.70 m frame and rig proportions, so rig_pipeline/rig.py rules apply:
  Head (face, neck), Hair (alpha tips), Jacket (body + collar + two long sleeves), Hands, Pants (pelvis + two one-sided legs), Boots.
The reference is a turnaround sheet (prep_kirana.py): front, back and side frames + a face close-up.
  front frame  = paint for every surface that faces forward; shapes (widths) are measured on it
  back frame   = paint for every surface that faces away (registered to the front frame: BY / BCX / KX)
  side frame   = depth of every ring (f = (x_side - 570) * PX - 1)
  close-up     = the face paint (registered to the front frame by SIFT: CU_M)
usage: build_kirana.py Kirana_fb.png out.glb [atlas_res]
Work space: x = image right (= the figure's left), f = forward, z = up, all in cm. 1 reference pixel = PX cm."""
import sys, os, json, struct
import numpy as np, cv2
REF, OUT = sys.argv[1:3]
RES = int(sys.argv[3]) if len(sys.argv) > 3 else 512
BOT, CHIN = 1868, 258
PX = 169.85 / (BOT - 44)   # same height as the rest of the cast (the rig skeleton is shared)
Z = lambda py: (BOT - np.asarray(py, float)) * PX
PY = lambda z: BOT - np.asarray(z, float) / PX
A = np.array
rng = np.random.default_rng(22)
DIR = os.path.dirname(os.path.abspath(REF))
rd = lambda p: cv2.cvtColor(cv2.imread(os.path.join(DIR, p)), cv2.COLOR_BGR2RGB).astype(np.float32)
img = rd(os.path.basename(REF)); bk = rd('Kirana_bk.png'); cu = rd('Kirana_face.png')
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


# ------------------------------------------------------------------ the photos as paint
CX = 546.0                                                                       # body centre (waist 441/645) = head centre (face 550) within 0.4 cm
MASK = cv2.imread(os.path.join(DIR, 'mask.png'), 0) > 0; IN = cv2.erode(MASK.astype(np.uint8), ker(9)) > 0
MBK = cv2.imread(os.path.join(DIR, 'mask_bk.png'), 0) > 0; INB = cv2.erode(MBK.astype(np.uint8), ker(9)) > 0
CLEAN = fill_on(img, IN, 2.0); BCLEAN = fill_on(bk, INB, 2.0)                    # the figure's colours carried out past its outline: no grey backdrop at the edges
BCX, KX = 543.5, .955                                                            # the back view is a little smaller in the sheet
BY = lambda py: tab(py, [(0, 0), (44, 44), (300, 265), (340, 328), (745, 728), (915, 912), (1868, 1868)])
FR_ = lambda x, py: sample(CLEAN, CX + x / PX, py)
BK_ = lambda x, py: sample(BCLEAN, BCX - x / PX * KX, BY(py))
def proj(lo=0, hi=H, front=None, back=None, soft=.28, shrink=.78):
    """front photo where the surface faces forward, back photo where it faces away, a soft cross-fade over the sides.
    Where the surface turns sideways the sample is pulled in towards the part's centre line (shrink): the photo's outline is backdrop, not cloth."""
    front = front or FR_; back = back or BK_
    def fn(d):
        P = d['P']; n = normals(P); wf = ss(-soft, soft, n[..., 1])[..., None]; py = np.clip(d['py'], lo, hi)
        c0 = P[..., 0].mean(1, keepdims=True); x = c0 + (d['x'] - c0) * (1 - (1 - shrink) * ss(.2, .85, np.abs(n[..., 0])))
        return front(x, py) * wf + back(x, py) * (1 - wf)
    return fn
def top_hide(c, d):
    n = normals(d['P']); t = (ss(.35, .75, n[..., 2]) * (1 - ss(6, 4, np.abs(d['x'])) * ss(-1, 1, d['f'])))[..., None]; return c * (1 - t) + BK_(d['x'], d['py']) * t      # not in the open V at the throat


# ================================================================== HEAD: the cast's female head (Louisa), bent onto Kirana's face
HZ = float(Z(CHIN)); HF = -2.6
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
    f = f + .55 * G(ax, 4.2, 1.7) * G(z, 7.4, 1.6)                                                # round cheeks (she smiles)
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
rowsP += [neckrow(-.15, 4.3, 6.0, -6.4, 2.6), neckrow(-.9, 4.35, 5.2, -6.4, 1.5), neckrow(-3.2, 4.4, 5.0, -6.6, .5),
          neckrow(-5.0, 4.7, 5.0, -7.0), neckrow(-6.4, 5.4, 5.4, -7.6)]
def tps(src, dst, q, lam=.05):
    k = lambda r2: r2 * np.log(r2 + 1e-9); n = len(src)
    K = k(((src[:, None] - src[None]) ** 2).sum(-1)) + np.eye(n) * lam; Pm = np.c_[np.ones(n), src]
    M = np.block([[K, Pm], [Pm.T, np.zeros((3, 3))]]); c = np.linalg.solve(M, np.r_[dst, np.zeros((3, dst.shape[1]))])
    qf = q.reshape(-1, 2)
    return (k(((qf[:, None] - src[None]) ** 2).sum(-1)) @ c[:n] + np.c_[np.ones(len(qf)), qf] @ c[n:]).reshape(q.shape)
# generic head landmark (x, z) -> where it is in the front frame (measured on Kirana_fb.png)
LM = A([(-1.6, 9.9, 536, 178), (1.6, 9.9, 566, 177), (-3.05, 10.15, 523, 177), (3.05, 10.15, 579, 176), (-4.5, 10.3, 508, 177), (4.5, 10.3, 594, 175),
        (0, 6.4, 550, 204), (-1.55, 6.0, 538, 208), (1.55, 6.0, 562, 207), (0, 5.35, 550, 211), (-1.4, 11.5, 537, 160), (1.4, 11.5, 563, 159),
        (-3.9, 12.1, 508, 157), (3.9, 12.1, 595, 156), (-2.5, 4.0, 528, 222), (2.5, 4.0, 577, 220), (0, 3.95, 551, 225), (0, 2.9, 551, 233), (0, 4.6, 551, 218),
        (0, .1, 550, 259), (-1.9, .6, 535, 256), (2.0, .6, 566, 256), (-4.2, 2.1, 512, 245), (4.4, 2.1, 588, 245), (-6.1, 5.6, 497, 215), (6.1, 5.4, 603, 214),
        (-6.6, 8.6, 494, 188), (6.6, 8.6, 607, 187), (0, 9.2, 550, 183), (0, 14, 549, 127), (0, 17.4, 548, 101), (-4.3, 14.6, 516, 124), (4.6, 14.6, 583, 123)], float)
FS = ENV('FS', .81); XS = ENV('XS', .84)                                         # her face is small in the generic head's terms (eyes 81 px over the chin)
ZT = [(-12, -11.6), (0, 0), (6.4, 5.1), (10, 7.5), (14, 11.8), (17.4, 14.9), (22.2, 18.3)]
zt = lambda z: tab(z, ZT); izt = lambda z: tab(z, [(b, a) for a, b in ZT])
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - CX) * PX + (1 - w) * (x * XS)
full[..., 2] = w * ((CHIN - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
for i, s_ in ((-5, .84), (-4, .83), (-3, .85), (-2, .90), (-1, .98)): full[i, :, 0] = x[i] * s_      # slim neck
full[..., 1] = f * FS; full = full + A([0, HF, HZ])

# face paint: the close-up, registered to the front frame (SIFT, see prep notes), sampled at 2x
CU_M = A([[6.94894455e-01, -5.04992902e-02, 4.41535371e+02], [5.04992902e-02, 6.94894455e-01, 3.45429275e+01]])
FX0, FY0, FK = 420, 40, 2.0                                                      # the 2x face layer covers frame x 420.., y 40..
S2 = A([[FK, 0, -FK * FX0], [0, FK, -FK * FY0], [0, 0, 1]]) @ np.r_[CU_M, [[0, 0, 1]]]
FACEHI = cv2.warpAffine(cu, S2[:2], (int(260 * FK), int(330 * FK)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
fh = lambda px, py: ((np.asarray(px) - FX0) * FK, (np.asarray(py) - FY0) * FK)
OVAL = [(548, 99), (532, 107), (520, 123), (513, 139), (506, 155), (500, 171), (494, 187), (493, 203), (496, 219), (502, 235), (512, 249), (530, 258), (550, 261),
        (568, 258), (586, 249), (595, 235), (601, 219), (608, 203), (607, 187), (604, 171), (598, 155), (591, 139), (581, 123), (566, 107)]
NECK = [(512, 246), (588, 246), (590, 300), (582, 318), (550, 330), (518, 318), (510, 300)]
ov = lambda pts, g=0: poly([((p[0] - FX0) * FK, (p[1] - FY0) * FK) for p in pts], g, FACEHI.shape[:2])
fl = FACEHI.mean(2); fskin = (FACEHI[..., 0] - FACEHI[..., 2] > 14) & (fl > 70)
valid = (ov(OVAL, -3) | (ov(NECK, -2) & fskin)) & ~((fl < 70) & ~ov(OVAL, -8))         # no hair strands at the face edge, no collar in the neck
FACE = fill_on(FACEHI, valid, 2.0)
skin_c = np.median(FACEHI[ov([(505, 200), (520, 200), (520, 212), (505, 212)]) | ov([(582, 200), (597, 200), (597, 212), (582, 212)])], 0); print('skin', skin_c.round(1))
hairm = (lum < 70) & MASK & (ys < 300) & ~poly(OVAL, 2) & ~poly(NECK, 2)
HAIRF = fill_on(img, cv2.erode(hairm.astype(np.uint8), ker(3)) > 0, 1.0)
hairb = (bk.mean(2) < 70) & MBK & (ys < 270)
HAIRB = fill_on(bk, cv2.erode(hairb.astype(np.uint8), ker(3)) > 0, 1.0)
HAIR_C = np.median(img[hairm & (ys > 120) & (ys < 260)], 0); print('hair', HAIR_C.round(1))
OVF = cv2.GaussianBlur(poly(OVAL, -2).astype(np.float32), (0, 0), 2.0)
def paint_head(d):
    x, py, f = d['x'], d['py'], d['f'] - HF; n = normals(d['P'])
    px, pyc = CX + x / PX, np.clip(py, 95, 330)
    c = sample(FACE, *fh(px, pyc))
    wf = ss(-.1, .35, n[..., 1])[..., None]; sk = skin_c * .86 + noise(x.shape, 3, 3, 2)[..., None]
    c = c * wf + sk * (1 - wf)
    nk = ss(CHIN + 6, CHIN + 22, py)[..., None]; c = c * (1 - .45 * nk) + skin_c * .9 * .45 * nk                 # the photo's neck is in the hair's shadow: even it out
    inface = np.maximum(sample(OVF, px, pyc), ss(CHIN + 4, CHIN + 14, py) * 1.0) * ss(-1.5, 1.5, f)     # face oval or the neck, and facing forward
    hairc = HAIR_C * .75 + noise(x.shape, 2, 2, 2)[..., None]                                    # under the hair: dark, never skin showing through gaps
    k = (1 - inface)[..., None] * ss(CHIN + 12, CHIN - 2, py)[..., None]
    return c * (1 - k) + hairc * k
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)

# ================================================================== HAIR: A-line bob, centre part, ends at the collar, covers the ears
def hair_rows(T):
    out = []
    for py, lo_, le, re_, ro, fb, fs, fe in T:
        z = (CHIN - py) * PX; sides = []
        for outer, edge, sg in ((ro, re_, 1), (lo_, le, -1)):
            wh, xo_ = (outer - CX) * sg * PX, (edge - CX) * sg * PX
            fe_ = fe if fe is not None else max(float(face_f(A(xo_ / XS), A(izt(z)))) * FS + .7, 3.6)
            q = np.radians([0, 28, 58, 90]); q2 = np.radians([22, 45, 67, 90])
            x = np.r_[xo_ + (wh - xo_) * np.sin(q), wh * np.cos(q2) ** .88]
            f = np.r_[fs + (fe_ - fs) * np.maximum(np.cos(q), 0) ** .85, fs + (fb - fs) * np.sin(q2) ** .92]; x[-1] = 0
            body = np.stack([x * sg, f, np.full(8, z)], -1)
            lip = body[:1] if py < 100 else body[:1] + A([[.35 * sg, -.9, 0]])                 # the edge strands curl in to the face
            sides.append(np.concatenate([lip, body]))
        out.append(np.concatenate([sides[0], sides[1][-2::-1]]))
    return A(out)
N_ = None   # (py, outer left, face edge left, face edge right, outer right) in front-frame px; back f, side f, front-edge f in head cm (from the side view)
HROWS = [(52, 504, 548, 548, 574, -3.8, .2, 2.8), (64, 490, 548, 548, 598, -5.2, .0, 6.0), (80, 476, 548, 548, 608, -6.2, -.2, 7.6), (94, 466, 545, 551, 616, -7.0, -.4, 8.4),
         (106, 462, 533, 564, 622, -7.7, -.5, 8.4), (122, 457, 521, 580, 628, -8.4, -.6, N_), (140, 451, 513, 591, 636, -8.8, -.8, N_), (158, 446, 506, 598, 643, -9.0, -1.0, N_),
         (176, 440, 500, 605, 650, -9.2, -1.3, N_), (194, 438, 494, 608, 655, -9.4, -1.6, N_), (212, 437, 495, 606, 653, -9.6, -1.9, N_), (230, 437, 499, 598, 651, -9.8, -2.2, N_),
         (246, 437, 507, 591, 647, -10.0, -2.5, N_), (260, 439, 512, 587, 637, -10.2, -2.8, 3.4), (276, 441, 511, 586, 634, -10.4, -3.1, 2.6), (290, 444, 510, 586, 633, -10.6, -3.3, 2.0),
         (302, 448, 512, 585, 634, -10.7, -3.4, 1.6)]
up = hair_rows(HROWS)
top = up[0].copy(); top[:, 0] = (548 - CX) * PX; top[:, 1] = 1.0; top[:, 2] = (CHIN - 44) * PX; up = np.concatenate([top[None], up])
HAIRP = up + A([0, HF, HZ])
def paint_hair(tipamp, shade):
    def fn(d):
        sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024; n = normals(d['P'])
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.2, .11) + one(4, .12) + one(12, .10) + noise(sh, max(1.2 * k, .4), 40 * k, .10) + noise(sh, 5 * k, 26 * k, .07)
        x, py = d['x'], np.clip(d['py'], 44, 304)
        c0 = x.mean(1, keepdims=True); xs_ = c0 + (x - c0) * (1 - .25 * ss(.3, .9, np.abs(n[..., 0])))
        fr = sample(HAIRF, CX + xs_ / PX, py); bkc = sample(HAIRB, BCX - xs_ / PX * KX, 44 + (py - 44) * .86)
        wf = ss(-.25, .25, n[..., 1])[..., None]; c = fr * wf + bkc * (1 - wf)
        c = cv2.GaussianBlur(c.astype(np.float32), (0, 0), .8 * k) * np.clip(1 + .45 * st, .7, 1.3)[..., None]
        c = c * (1 - shade * ss(.6, 1, v))[..., None] * (1 - .25 * ss(-2, -6, d['f'] - HF))[..., None]
        e = np.cumsum(rng.uniform(.5, 1.8, 34)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, 33)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = rng.uniform(.0, .6, 34)[i]
        al = np.where(v <= (1 - tipamp * (ln + (1 - ln) * t ** 1.3))[None], 255, 0).astype(np.float32)
        return np.concatenate([np.clip(c, 4, 200), np.broadcast_to(al, sh)[..., None]], -1)
    return fn
add('Hair', HAIRP, (384, 0, 768, 352), paint_hair(.022, .06), mat=1, group=1)

# ================================================================== JACKET BODY: fitted, bust, nipped waist, peplum hem flaring over the hips at y 738
# (py, half width, front f, back f): widths from the front frame (inside the arms), depths from the side frame
CT = [(322, 5.0, 1.4, -7.6), (332, 9.6, 3.4, -9.4), (346, 14.0, 4.4, -10.4), (362, 15.6, 4.9, -11.0), (385, 15.4, 5.5, -11.3), (420, 13.4, 6.6, -10.9),
      (460, 11.6, 7.2, -10.3), (500, 11.0, 7.1, -9.8), (540, 10.2, 6.8, -9.2), (580, 9.7, 6.5, -8.7), (610, 9.5, 6.4, -8.5), (640, 9.9, 6.6, -8.4),
      (670, 10.9, 6.9, -8.8), (700, 12.2, 7.4, -9.4), (722, 13.0, 7.9, -10.0), (738, 13.4, 8.3, -10.5)]
S_HW, S_FF, S_FB = [(r[0], r[1]) for r in CT], [(r[0], r[2]) for r in CT], [(r[0], r[3]) for r in CT]
bust = lambda x, py: 1.9 * (G(np.abs(x), 4.6, 2.8) - .35 * G(x, 0, 1.6)) * G(py, 478, 42)
TA = np.linspace(-np.pi, np.pi, 41)
def trow(py, hw, ff, fb):
    r = ring(hw, ff, fb, TA, 2.4, 0, Z(py)); r[:, 1] += (r[:, 1] > 0) * bust(r[:, 0], py) * ss(0, 2, r[:, 1]); return r
sh = [trow(*r) for r in CT]
e = sh[-1]; m = e.mean(0); sh.append(m + (e - m) * .93 + A([0, 0, .8]))                         # hem turns in
def paint_jacket(d):
    c = top_hide(proj(315, 742, shrink=.82)(d), d); py = d['py']
    return c * (1 - .30 * G(py, 739, 3))[..., None]
add('Jacket', A(sh), (0, 352, 640, 672), paint_jacket, group=1)

# collar: a stand round the neck, open in a V at the front, the tips a little apart at the top
COL = [(342, 7.6, 4.0, -9.4, 30), (328, 7.0, 3.7, -8.8, 32), (314, 6.7, 3.9, -8.4, 36), (302, 7.0, 4.3, -8.6, 42)]
def collar():
    return A([ring(hw, ff, fb, np.linspace(np.radians(op), 2 * np.pi - np.radians(op), 41), 2.2, 0, Z(py)) for py, hw, ff, fb, op in COL])
def paint_collar(d):
    n = normals(d['P']); wf = ss(.1, .5, n[..., 1])[..., None]
    c = FR_(d['x'], np.clip(d['py'], 300, 360)) * wf + BK_(d['x'], np.clip(d['py'], 300, 360)) * (1 - wf)
    return c * (1 - .25 * ss(.85, 1, d['v']))[..., None] * (1 + .25 * G(d['v'], .02, .05))[..., None]   # lit fold at the top edge, dark where it meets the shoulders
add('Jacket', collar(), (768, 0, 1024, 96), paint_collar, group=2)

# ================================================================== LONG SLEEVES (to the wrist at y 872) + hands
def tube_path(C, ts, radf, nseg=15, flat=1.0, sg=1):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    cen = np.stack([np.interp(ts * L[-1], L, C[:, j]) for j in range(3)], -1); a = np.linspace(0, 2 * np.pi, nseg) + np.pi; rows = []
    for i, t_ in enumerate(ts):
        T_ = unit(cen[min(i + 1, len(ts) - 1)] - cen[max(i - 1, 0)]); e2 = unit(A([0, 1, 0]) - T_ * T_[1]); e1 = np.cross(T_, e2)
        if e1[0] * sg < 0: e1 = -e1
        r = float(radf(t_)); rows.append(cen[i] + (np.cos(a) * r)[:, None] * e1 + (np.sin(a) * r * flat)[:, None] * e2)
    return rows, cen, T_
hand_c = np.median(img[IN & (ys > 885) & (ys < 955) & ((xs < 330) | (xs > 730)) & (R_ - B_ > 18) & (lum > 90)], 0); print('hand', hand_c.round(1))
def paint_hand(kind):
    def fn(d):
        u, v = d['u'], d['v']; k = RES / 1024; sk_ = hand_c * .95 + noise(u.shape, 3 * k, 3 * k, 2.5)[..., None]
        if kind == 'finger':
            s = -14 * (G(v, .52, .025) + G(v, .76, .02)) * (1 - .4 * G(u, .5, .22)) - 9 * (G(u, .25, .05) + G(u, .75, .05))
            sk_ = sk_ + s[..., None] * A([.8, 1, 1]); nail = (np.abs(u - .5) < .095) & (v > .82) & (v < .955); sk_[nail] = hand_c * 1.06 + A([10, 4, 6])
            return sk_
        kn = -9 * sum(G(v, .9, .03) * G(u, q, .04) for q in (.37, .46, .55, .64)) + 6 * G(u, .5, .25) - 8 * G(v, .05, .08)
        return sk_ + kn[..., None]
    return fn
def hand(sg, C, T, idx):
    """palm + 4 fingers + thumb (same build as the cast so rig.py finds wrist, knuckles and thumb), hanging along the arm, relaxed curl"""
    o = C + T * .2; med = A([-sg * 1., 0, 0]); u = unit(T * .85 + A([0, 0, -1.]) * .15)
    w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n
    HS = .93
    ph = lambda a, b, c: o + (u * a + w * b + n * c) * HS
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a_, hw, th, cn in [(-2.2, 1.8, 1.4, 0), (.3, 2.2, 1.5, 0), (2.6, 2.8, 1.45, .1), (5.2, 3.2, 1.35, .12), (7.6, 3.35, 1.05, .05), (8.5, 3.0, .70, 0)]:
        P.append([ph(a_ - .7 * (a_ > 7) * max(0, -np.sin(q)), hw * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, cn + th * np.cos(q)) for q in t])
    P.append([ph(8.6, 0, 0)] * 9); add('Hands', P, (768, 280, 864, 352), paint_hand('palm'), group=idx)
    for j, (b, a0, L, r, curl, spr) in enumerate([(2.55, 7.7, 6.6, .72, (12, 18, 14), 5), (.85, 8.0, 7.3, .75, (16, 24, 16), 1), (-.8, 7.8, 6.8, .72, (20, 28, 18), -3), (-2.35, 7.0, 5.5, .64, (24, 30, 20), -8)]):
        p = ph(a0 - .6, b, .05); pts = [p]; th = 0; d0 = u * np.cos(np.radians(spr)) + w * np.sin(np.radians(spr))
        for seg, cu_ in zip((.46, .30, .24), curl): th += np.radians(cu_); p = p + (d0 * np.cos(th) + n * np.sin(th)) * L * HS * seg; pts.append(p)
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r * HS, 5, n), (864, 280, 960, 352), paint_hand('finger'), group=idx + 1 + j)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.3 * HS; p2 = p1 + d2 * 2.5 * HS; p3 = p2 + d3 * 1.85 * HS
    add('Hands', tube([b0, p1, p2, p3], A([1.25, 1.0, .85, .64]) * HS, 5, unit(n - w * .35)), (864, 280, 960, 352), paint_hand('finger'), group=idx + 6)

SL = [(368, 13.4, -2.8), (420, 14.3, -2.5), (480, 14.8, -2.1), (550, 15.2, -1.6), (640, 16.7, -1.0), (700, 17.9, -.6), (790, 20.0, .0), (872, 21.4, .5)]
SR = [(0, 3.9), (.05, 4.4), (.15, 4.15), (.3, 3.75), (.5, 3.45), (.7, 3.15), (.9, 2.9), (1.0, 2.8)]
def sleeve(sg):
    C = A([[sg * xo, f_, float(Z(py))] for py, xo, f_ in SL])
    ts = np.r_[0, .02, .05, .09, .14, .2, .27, .34, .42, .5, .58, .66, .74, .82, .89, .95, 1.0]
    rows, cen, T_ = tube_path(C, ts, lambda t_: tab(t_, SR), 17, 1.0, sg)
    top = cen[0] + A([0, 0, 1.5]); rows.insert(0, np.tile(top, (len(rows[0]), 1)))                                 # round shoulder cap
    e = rows[-1]; m = e.mean(0); rows.append(m + (e - m) * .82 + T_ * -.8)                                         # cuff turned in
    return A(rows), (cen[-1], T_)
def paint_sleeve(d):
    c = top_hide(proj(345, 870, shrink=.80)(d), d); py = d['py']
    return c * (1 - .30 * G(py, 871, 3))[..., None]
for i, sg in enumerate((-1, 1)):
    S_, (end, T_) = sleeve(sg)
    add('Jacket', S_, (640 + 192 * i, 352, 832 + 192 * i, 672), paint_sleeve, group=10 + i)
    hand(sg, end - T_ * 1.6, T_, 20 + 10 * i)                                                       # the wrist starts just inside the cuff

# ================================================================== JEANS: belt under the peplum, flared legs, hem breaking over the boots
PT = [(732, 12.6, 6.8, -9.4), (760, 13.4, 7.3, -9.9), (800, 14.2, 7.1, -10.7), (840, 14.8, 6.7, -10.9), (880, 15.2, 6.5, -10.3), (910, 15.3, 6.3, -9.7), (935, 14.8, 5.6, -8.8)]
PSIJ = np.linspace(-np.pi, np.pi, 33)
pel = A([ring(hw, ff, fb, PSIJ, 2.3, 0, Z(py)) for py, hw, ff, fb in PT])
FRP = lambda x, py: FR_(x, np.where((py > 905) & (np.abs(x) < 5), 905 - (py - 905) * .6, py))          # below the fly: denim mirrored from above, not the gap between the legs
BKP = lambda x, py: BK_(x, np.where((py > 905) & (np.abs(x) < 5), 905 - (py - 905) * .6, py))
add('Pants', pel, (0, 672, 384, 800), proj(735, 940, front=FRP, back=BKP), group=1)
PT_C = np.median(img[1050:1400, 400:450].reshape(-1, 3), 0)
e = pel[-1]; m = e.mean(0)
add('Pants', A([e, m + (e - m) * .7 + A([0, 0, 2.5]), np.tile(m + A([0, 0, 5.0]), (len(e), 1))]), (960, 316, 1024, 352), lambda d: np.broadcast_to(PT_C * .7, d['P'].shape), inward=True, group=2)
# each leg tube must stay on its own side of the centre line (x > 0), or rig.py weights it as the pelvis and it never bends
LG = [(925, 7.9, 7.1), (960, 8.3, 7.0), (1000, 8.6, 6.85), (1040, 8.9, 6.5), (1100, 9.35, 5.9), (1160, 9.75, 5.45), (1220, 10.2, 5.45), (1280, 10.85, 5.55), (1340, 11.45, 5.7),
      (1400, 11.95, 5.9), (1460, 12.45, 6.05), (1520, 13.05, 6.2), (1580, 13.55, 6.3), (1640, 13.95, 6.5), (1700, 14.4, 6.75), (1740, 14.7, 6.85), (1770, 14.95, 6.9), (1796, 15.1, 6.95)]
LA = np.linspace(-np.pi, np.pi, 21)
def leg(sg):
    R = []
    for py, cx, hw in LG:
        fc = float(tab(py, [(925, -1.6), (1300, -1.2), (1600, -1.6), (1796, -1.9)])); r = ring(hw, fc + hw * .92, fc - hw * .98, LA, 2.2, sg * cx, Z(py))
        if py == 1796: r[:, 2] += 1.8 * G(np.cos(LA), 1, .5)                                   # the hem breaks over the boot at the front
        r[-1] = r[0]; R.append(r)
    R = A(R); e = R[-1]; m = e.mean(0); return A(list(R) + [m + (e - m) * .9 + A([0, 0, 1.2])])
def paint_leg(d):
    c = proj(930, 1790, soft=.35, shrink=.80)(d); return c * (1 - .30 * G(d['py'], 1793, 3))[..., None]
for i, sg in enumerate((-1, 1)):
    add('Pants', leg(sg), (768 + 128 * i, 672, 896 + 128 * i, 1024), paint_leg, group=3 + i)

# ================================================================== BOOTS: chunky black leather ankle boots, thick sole, low block heel, toes out a little
FT = [(-8.4, 3.4, 0, 10.4), (-7.9, 4.1, 0, 11.6), (-6.6, 4.3, 0, 11.8), (-4.2, 4.4, 0, 11.8), (-1.7, 4.4, 0, 11.4), (.8, 4.4, 0, 10.4), (3.2, 4.5, 0, 8.6),
      (5.4, 4.6, 0, 7.2), (7.6, 4.7, 0, 6.6), (9.8, 4.7, 0, 6.1), (11.8, 4.5, 0, 5.6), (13.5, 4.1, .1, 5.1), (15.0, 3.4, .3, 4.3), (16.0, 2.2, .6, 3.3)]
SO = 2.6
R_ = []
for f_, w_, b, t in FT:
    h = [(0, b), (w_ * .98, b), (w_ * 1.04, b + .5 * SO), (w_ * 1.04, b + SO), (w_ * .97, b + SO + (t - b - SO) * .5), (w_ * .66, b + (t - b) * .95), (0, t)]
    R_.append([(x_, f_, z_) for x_, z_ in h] + [(-x_, f_, z_) for x_, z_ in h[-2::-1]])
R_ = A(R_, float); e0 = R_[0].copy(); e0[:, 0] = 0; e0[:, 2] = 5.2; e1 = R_[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 1.9; FOOT = np.concatenate([e0[None], R_, e1[None]])
BOOTF = fill_on(img, IN & (ys > 1800), 2.0)
def paint_boot(sg, xc, a):
    def fn(d):
        x, f, z, py = d['x'], d['f'], d['z'], d['py']; k = RES / 1024; lf = (x - sg * xc) * np.sin(a) + (f + 1.2) * np.cos(a); lx = (x - sg * xc) * np.cos(a) - (f + 1.2) * np.sin(a)
        n = normals(d['P'])
        lea = A([40, 37, 36.]) * (1 + noise(z.shape, 1.5 * k, 1.5 * k, .10))[..., None]
        lea = lea + (30 * G(z, 5.6, 2.0) * ss(10, 14, lf) * (1 - ss(.5, 1, np.abs(lx) / 4.6)))[..., None]     # polished shine on the toe
        ph = sample(BOOTF, CX + x / PX, np.clip(py, 1805, 1866)); wf = ss(.2, .6, n[..., 1])[..., None] * (z < 8)[..., None]
        c = ph * wf * .85 + lea * (1 - wf * .85)
        sole = z < SO
        c = np.where(sole[..., None], A([22, 21, 21.]) * (1 + noise(z.shape, 2 * k, 2 * k, .08))[..., None], c)
        return c * (1 - .5 * G(z, SO * .5, .2) * (lf > -7))[..., None] + (18 * G(z, SO + .12, .12))[..., None]   # tread line + the welt round the top of the sole
    return fn
for i, sg in enumerate((-1, 1)):
    xc = 15.1; a = np.radians(9 * sg); x_, f_ = FOOT[..., 0], FOOT[..., 1]
    P = np.stack([x_ * np.cos(a) + f_ * np.sin(a) + sg * xc, -x_ * np.sin(a) + f_ * np.cos(a) - 1.2, FOOT[..., 2]], -1)
    add('Boots', P, (192 * i, 848, 192 + 192 * i, 1024), paint_boot(sg, xc, a), group=4 + i)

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
for name in ['Head', 'Hair', 'Jacket', 'Hands', 'Pants', 'Boots']:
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
    meshes.append(dict(name='Kirana_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Kirana_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Kirana_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_kirana'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Kirana_Body'), mt('Kirana_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh_:
    fh_.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
