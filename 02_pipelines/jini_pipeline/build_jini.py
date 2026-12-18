"""Jini V1: every body part is a real cross-section loft; the textures come from the three views of the
reference sheet (front, back, side) and the face detail from its close-up bust.
usage: build_jini.py ref.png mask.png out.glb [atlas_res]
Work space: x = image right, f = forward, z = up, all in cm. py = row in the FRONT view; 1 reference pixel = PX cm."""
import sys, json, struct
import numpy as np, cv2
REF, MASK, OUT = sys.argv[1:4]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
PX = 169.85 / (921 - 22); CX = 233.5; GAIN = 1.15   # same height as Kristin
Z = lambda py: (921 - np.asarray(py, float)) * PX
PY = lambda z: 921 - np.asarray(z, float) / PX
BY = lambda py: tab(py, [(22, 25), (147, 150), (168, 174), (300, 304), (347, 360), (357, 369), (366, 375), (488, 497), (590, 600), (705, 729), (800, 818), (921, 937)])   # front row -> back row
SY = lambda py: tab(py, [(22, 25), (147, 149), (168, 168), (300, 303), (347, 354), (366, 370), (488, 494), (590, 600), (705, 727), (800, 815), (921, 931)])              # front row -> side row
BX = lambda x: 621 - np.asarray(x) / PX * .975
SX_ = lambda f: 908 + np.asarray(f) / PX
A = np.array
rng = np.random.default_rng(8)
img = cv2.cvtColor(cv2.imread(REF), cv2.COLOR_BGR2RGB).astype(np.float32)
mask = cv2.imread(MASK, 0) > 0
mask[945:] = False; H, W = mask.shape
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
    return cv2.remap(L, px.copy(), py.copy(), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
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
def poly(pts, grow=0):
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    if grow > 0: m = cv2.dilate(m, ker(2 * grow + 1))
    if grow < 0: m = cv2.erode(m, ker(-2 * grow + 1))
    return m > 0
def tps(src, dst, q, lam=.05):
    k = lambda r2: r2 * np.log(r2 + 1e-9); n = len(src)
    K = k(((src[:, None] - src[None]) ** 2).sum(-1)) + np.eye(n) * lam; Pm = np.c_[np.ones(n), src]
    M = np.block([[K, Pm], [Pm.T, np.zeros((3, 3))]]); c = np.linalg.solve(M, np.r_[dst, np.zeros((3, dst.shape[1]))])
    qf = q.reshape(-1, 2)
    return (k(((qf[:, None] - src[None]) ** 2).sum(-1)) @ c[:n] + np.c_[np.ones(len(qf)), qf] @ c[n:]).reshape(q.shape)
me = erode(mask, 5); front, back, sidev = xs < 440, (xs > 440) & (xs < 800), xs > 800
dark = lambda t, n: cv2.dilate(((lum < t) & mask).astype(np.uint8), ker(n)) > 0
# ---- shirt
SHF = fill(poly([(162, 171), (186, 166), (213, 166), (221, 182), (232, 197), (243, 182), (259, 153), (284, 166), (306, 171), (304, 185), (299, 210), (298, 232), (288, 262), (285, 300), (290, 320), (299, 344), (262, 353), (236, 355),
                 (232, 349), (228, 355), (205, 353), (169, 345), (178, 320), (181, 300), (176, 270), (168, 232), (168, 215), (163, 190)], -1) & ~(dark(72, 7) & (ys < 184)), 1.2)
src = img.copy(); yy = np.arange(170, 214); src[yy, 561:682] = img[428 - yy, 561:682]                        # cloth under the hanging hair: continue the pattern from below
SHB = fill(poly([(552, 177), (689, 177), (684, 220), (680, 245), (672, 285), (671, 304), (676, 330), (684, 357), (650, 362), (621, 363), (590, 362), (558, 357), (565, 330), (569, 304), (567, 270), (561, 240), (556, 215)], -1), 1.2, src)
# ---- skirt (the metal buckle is geometry, so it is removed from the cloth)
buck = (xs > 214) & (xs < 251) & (ys > 367) & (ys < 411); bm = cv2.dilate((buck & (lum > 78)).astype(np.uint8), ker(5)) > 0
SKF = fill(me & front & (ys > 367) & (ys < 485) & (np.abs(xs - 234) < tab(ys, [(365, 70), (405, 78), (486, 95)])), 1.2, inpaint(img, bm))
SKB = fill(me & back & (ys > 376) & (ys < 494) & (np.abs(xs - 621) < tab(ys, [(375, 66), (420, 78), (496, 92)])), 1.2)
BAND = fill(me & front & (ys > 358) & (ys < 365) & (xs > 173) & (xs < 295), .6)
# ---- skin, boots
SKINF = fill(me & front & (lum > 78) & (((ys > 494) & (ys < 700)) | ((ys > 178) & (ys < 428) & ((xs < tab(ys, [(178, 157), (214, 162), (232, 164), (255, 163)])) | (xs > tab(ys, [(178, 310), (214, 305), (232, 302), (255, 304)]))) & ~((ys > 340) & (xs > 125) & (xs < 340)))), 1.2)
SKINB = fill(me & back & (lum > 78) & (((ys > 506) & (ys < 724)) | ((ys > 186) & (ys < 445) & ((xs < tab(ys, [(186, 547), (232, 554), (260, 552)])) | (xs > tab(ys, [(186, 694), (232, 687), (260, 688)]))) & ~((ys > 345) & (xs > 530) & (xs < 712)))), 1.2)
BOOT = fill(me & (lum < 95) & (sat < 16) & (ys < 932) & ((front & (ys > 713) & (ys < 918)) | (back & (ys > 738)) | (sidev & (ys > 731))), 1.0)
# ---- hair
face_hole = poly([(231, 54), (222, 60), (214, 74), (206, 88), (200, 100), (201, 118), (211, 141), (212, 160), (222, 180), (245, 180), (257, 150), (258, 132), (266, 120), (278, 114), (280, 88), (268, 82), (256, 70), (240, 57)], -1)
hf = mask & front & (ys < 182) & (lum < np.where(ys > 158, 52, 72)) & (sat < 34) & ~face_hole; hb = mask & back & (ys < 208) & (lum < np.where(ys > 168, 62, 78)); hs = mask & sidev & (ys < 190) & (lum < np.where(ys > 146, 40, 72)) & (((xs - 906) / 10) ** 2 + ((ys - 101) / 15) ** 2 > 1) & ((xs < 914) | (ys < 86))
op = lambda m: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
HAIRF, HAIRB, HAIRS = fill(op(hf), .7), fill(erode(op(hb & (lum < 60)), 2), .7), fill(erode(op(hs), 3), .7); hair_c = np.median(img[hf], 0)
hAb = cv2.GaussianBlur(hb.astype(np.float32), (0, 0), 1.1)
NECK = fill(poly([(215, 152), (253, 152), (251, 160), (242, 175), (233, 191), (223, 178), (216, 163)], -2) & (lum > 72) & (sat > 24), 1.5)
skin_c = np.median(img[front & (ys > 100) & (ys < 112) & (xs > 246) & (xs < 264)], 0); hand_c = np.median(img[me & front & (ys > 425) & (ys < 450) & ((xs < 90) | (xs > 376)) & (lum > 85)], 0)
shirt_c = np.median(img[front & (ys > 240) & (ys < 340) & (xs > 190) & (xs < 220)], 0)
print('colours hair', hair_c, 'skin', skin_c, 'hand', hand_c, 'shirt', shirt_c)
# ---- face: position and proportions = front view; detail = close-up bust bent onto it
JAW = [(200, 92), (200, 110), (202, 119), (206, 128), (212, 138), (221, 145), (232, 147), (243, 145), (252, 138), (257, 131), (263, 122), (266, 116), (268, 108), (269, 95), (267, 86), (262, 78)]
FACE = fill((poly(JAW, -1) & (ys > 82)) | ((ys <= 92) & (ys > 30) & me & front & (xs > 196) & (xs < 270)), .7)
FB = A([(242.5, 95, 267, 1150), (260, 93.5, 320, 1147), (251, 90.5, 292, 1139.5), (251, 96.5, 293, 1151.5), (241, 86.5, 268, 1123), (251, 82, 299, 1114), (260, 85, 322, 1122), (212, 90.7, 200, 1131), (221.5, 95, 218, 1142),
        (212, 83, 202, 1111), (221.5, 86, 225, 1121), (232, 111.5, 240, 1190), (220, 111, 211, 1190), (242.5, 111, 267, 1195), (225, 117, 224, 1208), (238, 117, 260, 1206), (214, 123, 203, 1215), (248, 123, 286, 1224),
        (231, 120.5, 243, 1220), (231, 124, 243, 1227), (231, 130.3, 242, 1241), (232, 136, 246, 1254), (232, 147.5, 247, 1282), (212, 139, 216, 1272), (203, 122, 181, 1205), (200.5, 108, 172, 1162), (256, 133, 335, 1232), (265, 118, 346, 1196),
        (269, 100, 354, 1153), (268, 89, 352, 1127), (232, 56, 253, 1043), (222, 63, 226, 1060), (250, 68, 300, 1083), (262, 78, 332, 1102), (277, 90, 378, 1122), (278, 99, 384, 1143), (271, 112, 364, 1184), (271, 95, 360, 1142)], float)
FK, FX0, FY0, FX1, FY1 = 6, 190, 30, 290, 170
gx, gy = np.meshgrid(np.arange(FX0, FX1, 1 / FK), np.arange(FY0, FY1, 1 / FK)); base = sample(FACE, gx, gy)
raw = sample(img, gx, gy)
wq = np.concatenate([tps(FB[:, :2] / 30, FB[:, 2:], np.stack([a, b], -1) / 30, .02) for a, b in zip(np.array_split(gx, 12), np.array_split(gy, 12))])
det = sample(img, wq[..., 0], wq[..., 1])
tri = lambda pts, e: cv2.GaussianBlur(cv2.erode(cv2.fillPoly(np.zeros(gx.shape, np.float32), [np.array([((x - FX0) * FK, (y - FY0) * FK) for x, y in pts], np.int32)], 1), ker(e)), (0, 0), 6)[..., None]
fm = tri([(222, 64), (214, 78), (204, 92)] + JAW[1:] + [(250, 69), (238, 60), (230, 59)], 13)
wm = fm[..., 0] > .5
det = (det - det[wm].mean(0)) * np.clip(base[wm].std(0) / det[wm].std(0), .9, 1.2) + base[wm].mean(0)
FH = base * (1 - fm) + det * fm
mir = sample(FH, (464 - gx - FX0) * FK, (gy - FY0) * FK) * .95                                               # the cheek below the loose strands is clean skin; the strands themselves are geometry
cm = cv2.GaussianBlur(((gx < 216) & (gy > 98.5) & (gy < 115)).astype(np.float32), (0, 0), 10)[..., None]; FH = (FH * (1 - cm) + mir * cm).astype(np.float32)
FH8 = np.clip(FH, 0, 255).astype(np.uint8)
for _ in range(3): FH8 = cv2.bilateralFilter(FH8, 9, 16, 5)                                                  # flat brush-like planes, as on the other characters
FH = (FH8 * .8 + FH * .2).astype(np.float32)
if '--debug' in sys.argv: cv2.imwrite(OUT.replace('.glb', '_dbgface.png'), np.clip(np.hstack([raw, FH]), 0, 255).astype(np.uint8)[..., ::-1])
FS_ = cv2.GaussianBlur(FH, (0, 0), 14)
def cheek(px, py):
    """soft skin tone continuing the visible cheek around the side of the head (the strand-covered side borrows the clear one)"""
    return sample(FS_, (232 + np.minimum(np.abs(px - 232), tab(py, [(84, 25), (112, 27), (122, 23), (134, 15), (145, 6)])) - FX0) * FK, (np.clip(py, 88, 141) - FY0) * FK)
def faceimg(px, py): return sample(FH, (px - FX0) * FK, (py - FY0) * FK)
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
HZ = float(Z(147.5)); HF = .9
W_ = [(22, 2.0), (20.5, 3.9), (18.5, 5.3), (16.5, 6.2), (14, 6.8), (12, 6.85), (10, 6.75), (8.2, 6.65), (6.5, 6.4),
      (5.2, 6.1), (4, 5.7), (3, 5.4), (1.9, 5.1), (1.0, 4.8), (0.1, 4.5)]
PROF = [(22, .8), (20.5, 3.4), (18.5, 5.6), (16.5, 7.5), (14, 9.0), (12, 9.3), (11, 9.1), (10, 8.7), (8.5, 8.6),
        (6.5, 8.6), (5.4, 8.6), (4, 8.0), (3, 7.2), (2.2, 6.9), (1.1, 6.5), (0.1, 5.9)]                       # measured on the side view
BACK = [(22, -4.0), (20.5, -6.6), (18.5, -8.3), (16, -9.1), (12, -9.3), (9, -8.9), (6, -7.8), (3, -6.8), (0, -6.3)]
def face_f(x, z):
    w = tab(z, W_); ax = np.abs(x); t = np.clip(ax / w, 0, 1)
    f = tab(z, PROF) * (1 - t ** 2.5) ** .5
    nose = tab(z, [(11.2, 0), (10.2, .1), (9.2, .4), (8, .8), (7, 1.2), (6.4, 1.4), (5.9, 1.3), (5.35, .3), (4.9, 0)])
    f = f + nose * np.exp(-(ax / tab(z, [(10, .8), (8, .95), (6.4, 1.25), (5.4, 1.45)])) ** 2)
    f = f - .75 * G(ax, 2.9, 1.4) * G(z, 10.1, 1.0) + .25 * G(ax, 2.6, 2.4) * G(z, 11.9, .7)     # sockets, brow
    f = f + .55 * G(ax, 4.0, 1.6) * G(z, 7.6, 1.5)                                                # cheekbones, lifted by the smile
    f = f + (.5 * G(z, 4.5, .42) + .5 * G(z, 2.9, .45)) * np.exp(-(ax / 2.2) ** 2)                # lips
    return f + .5 * G(z, 1.0, .8) * np.exp(-(ax / 1.7) ** 2)
SX = A([0, .12, .24, .40, .58, .76, .91, 1.0]); rowsP = []
for zf in [20.5, 18.6, 16.5, 14, 12.2, 11.1, 10.1, 9.1, 8.0, 7.1, 6.45, 5.9, 5.35, 4.5, 3.8, 2.9, 2.0, 1.1, .2]:
    w, fb = float(tab(zf, W_)), float(tab(zf, BACK)); x = SX * w; f = face_f(x, zf)
    low = 1 - ss(0, 6.5, zf)                                   # the jaw line climbs from the chin to the ear
    z = np.minimum(zf + .42 * low * (f.max() - f), zf + 4.2 * low)
    q = np.radians([40, 90])
    x = np.r_[x, w * np.cos(q) * .97]; f = np.r_[f, fb * np.sin(q)]; z = np.r_[z, z[-1], z[-1]]
    x[-1] = 0; rowsP.append(np.stack([x, f, z], -1))
cap = rowsP[0].copy(); cap[:, 0] = 0; cap[:, 1] = -1.2; cap[:, 2] = 22.2; rowsP.insert(0, cap)
NPSI = np.radians(A([0, 8, 17, 28, 42, 58, 75, 92, 135, 180.]))
def neckrow(zf, hw, ff, fb, dz=0):
    r = ring(hw, ff, fb, NPSI, 2.1, 0, zf); r[-1, 0] = 0
    r[:, 2] += dz * (1 - (r[:, 1] - fb) / (ff - fb)); return r
rowsP += [neckrow(-.15, 4.2, 4.3, -6.2, 2.6), neckrow(-.9, 4.2, 2.6, -6.2, 1.5), neckrow(-2.4, 4.25, 2.2, -6.5, .5), neckrow(-3.6, 4.5, 2.3, -7.0), neckrow(-4.4, 5.0, 2.6, -7.4)]
LM = A([(-1.6, 9.9, 221.5, 95), (1.6, 9.9, 242.5, 95), (-3.05, 10.15, 214, 92.5), (3.05, 10.15, 251, 93.3), (-4.5, 10.3, 206, 91.5), (4.5, 10.3, 261, 93.3),
        (0, 6.4, 232, 111.5), (-1.55, 6.0, 220.5, 112), (1.55, 6.0, 242.5, 112), (0, 5.35, 232, 117.5), (-1.4, 11.5, 221, 86), (1.4, 11.5, 241, 86.5),
        (-3.9, 12.1, 209, 82), (3.9, 12.1, 259, 83), (-2.7, 4.1, 214.5, 123.5), (2.7, 4.1, 248, 123.5), (0, 3.7, 231, 127.5), (0, 2.8, 232, 134), (0, 4.6, 231, 121.5),
        (0, .1, 232, 147.5), (-1.9, .6, 221.5, 144.5), (2.0, .6, 243, 145), (-4.2, 2.1, 211, 137), (4.4, 2.1, 254.5, 135), (-6.1, 5.6, 201, 118.5), (6.1, 5.4, 266.5, 117),
        (-6.6, 8.6, 199, 100), (6.6, 8.6, 269.5, 100), (0, 9.2, 232, 99), (0, 14, 232, 68), (0, 17.4, 232, 47), (-4.3, 14.6, 209, 63), (4.6, 14.6, 257, 63)], float)
HCX = .1
zt = lambda z: tab(z, [(-12, -12), (0, 0), (10, 10.5), (17.4, 18.8), (22.2, 22.4)])
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - CX) * PX + (1 - w) * (x + HCX)
full[..., 2] = w * ((147.5 - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
full = full + A([0, HF, HZ])
def paint_head(d):
    x, z, f, g, py = d['x'], d['z'] - HZ, d['f'] - HF, d['grid'], d['py']
    c = faceimg(CX + x / PX, np.clip(py, 34, 168))                            # straight front projection
    side = ss(4.6, 1.2, f)[..., None]; c = c * (1 - side) + (cheek(CX + x / PX, py) * .95 + noise(x.shape, 3, 3, 1.5)[..., None]) * side
    nk = sample(NECK, CX + x / PX, np.maximum(py, 152)) * (1 - .45 * ss(0, -4.5, f) - .16 * ss(158, 149, py))[..., None]
    k = ss(g.V[-6] + .002, g.V[-5], d['v'])[..., None]; c = c * (1 - k) + nk * k
    scalp = np.clip(ss(18.0, 18.8, z) + ss(-1.5, -3.5, f) * ss(1.0, 4.0, z), 0, 1)[..., None]
    return c * (1 - scalp) + hair_c * .8 * scalp
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw)
def paint_ear(d):
    """plain painted ear: skin of the cheek, shaded bowl, lighter rim"""
    u, v = d['u'], d['v']; c = cheek(np.full(u.shape, 258.), d['py']) * A([.92, .88, .88])
    bowl = np.exp(-(((u - .50) / .24) ** 2 + ((v - .42) / .27) ** 2) ** 1.4); fold = G(u, .74, .055) * ss(.04, .2, v) * ss(.78, .6, v)
    return c * (1 - .36 * bowl - .20 * fold + .07 * G(u, .9, .07) - .10 * ss(.16, 0, u))[..., None]
# the visible ear with its small gold hoop (the other ear is under the hair)
ear = A([[[(p - CX) * PX, ff + HF, float(Z(y))] for p, ff in zip(np.linspace(a, b, 4), (1.6, 1.3, .6, -.9))] for y, a, b in ((87.5, 268, 274), (91, 267, 278.5), (97, 267, 279), (104, 266.5, 277.5), (109.5, 266, 274), (113.5, 267, 269.5))])
add('Head', ear, (960, 0, 1024, 60), paint_ear, group=1, ref=A([0, -3, HZ + 8]))
hc = A([(270.5 - CX) * PX, HF + .9, float(Z(116))]); hoop = []
for a in np.linspace(0, 2 * np.pi, 9):
    o_ = A([.35 * np.sin(a), .30 * np.sin(a), np.cos(a)]); hoop.append([hc + o_ * (.42 + .09 * np.cos(b)) + A([.06, -.07, 0]) * np.sin(b) for b in np.linspace(0, 2 * np.pi, 4)])
add('Head', hoop, (960, 90, 1024, 120), lambda d: A([150, 112, 72.]) * (.8 + .35 * np.cos(d['v'] * 12.6))[..., None], group=2)

# ================================================================== HAIR
def hair_rows(T, layer):
    """(py, left outer, left edge, right edge, right outer, back f, front f when closed), px measured on the front view, depth on the side view"""
    out = []
    for py, lo_, le, re_, ro, fb, ff in T:
        z = (147.5 - py) * PX; sides = []
        for outer, edge, sg in ((ro, re_, 1), (lo_, le, -1)):
            wh, xo_ = (outer - 234) * sg * PX, (edge - 234) * sg * PX; closed = le == re_
            if closed: fe_ = ff
            else:
                fe_ = max(float(face_f(A(min(xo_, 6.2)), A(z / 1.05))) + .55, 4.0) + .4 * ss(57, 70, py) * ss(112, 95, py)
                k_ = ss(96, 116, py); low = float(tab(py, [(96, 5.0), (116, 3.2), (144, 2.8), (156, 4.0), (168, 5.9), (182, 7.2), (200, 7.4)]))
                if sg > 0: k_ = ss(84, 92, py); low = float(tab(py, [(92, -.2), (116, -.4), (130, .6), (156, -.6), (200, -2.5)]))        # tucked behind the ear and the collar
                fe_ = fe_ * (1 - k_) + k_ * (low + layer)
            fs = -1.2; q = np.radians([0, 28, 58, 90]); q2 = np.radians([22, 45, 67, 90])
            x = np.r_[xo_ + (wh - xo_) * np.sin(q), wh * np.cos(q2) ** .88]
            f = np.r_[fs + (fe_ - fs) * np.maximum(np.cos(q), 0) ** .85, fs + (fb - fs) * np.sin(q2) ** .92]; x[-1] = 0
            body = np.stack([x * sg, f, np.full(8, z)], -1)
            lip = body[:1] if closed else body[:1] + A([[.6 * sg, -1.6, 0]])
            sides.append(np.concatenate([lip, body]))
        out.append(np.concatenate([sides[0], sides[1][-2::-1]]))
    return A(out) + A([.1, 0, 0])
up = hair_rows([(27, 206, 231, 231, 256, -5.8, 3.2), (34, 198, 231, 231, 267, -7.6, 5.0), (43, 191, 231, 231, 274, -8.8, 6.9), (51, 187, 232, 232, 278, -9.6, 8.6), (57, 184, 226, 240, 281, -10.1, 0), (64, 181, 220, 248, 284, -10.4, 0),
                (74, 178, 214, 259, 286, -10.7, 0), (83, 175, 209, 267, 288, -11, 0), (94, 169, 204, 279, 291, -11.4, 0), (106, 170, 201, 279, 290, -11.4, 0), (118, 166, 203, 273, 294, -12.2, 0), (134, 170, 208, 265, 296, -12.3, 0)], .4)
top = up[0].copy(); top[:, 0] = .1; top[:, 1] = -.8; top[:, 2] = (147.5 - 22) * PX; up = np.concatenate([top[None], up])
lo = hair_rows([(108, 172, 201, 277, 289, -11.1, 0), (124, 172, 205, 268, 293, -11.5, 0), (140, 172, 212, 262, 293, -11.9, 0), (154, 175, 213, 262, 291, -12.2, 0), (168, 178, 214, 264, 288, -12, 0), (184, 180, 213, 267, 286, -11.4, 0), (201, 185, 210, 270, 282, -11, 0)], 0)
def clumps(h, rows):                                                             # strands in front of / behind each other
    s0 = np.where(np.arange(h.shape[1]) % 2 == 0, 1, -1.0)
    for i, a in rows:
        r = h[i, :, :2]; n = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), .1)
        h[i, :, :2] += n * s0[:, None] * a; h[i, :, 2] += s0 * a * .9
clumps(up, [(9, .15), (10, -.2), (11, .25), (12, .55)]); clumps(lo, [(2, .2), (3, -.25), (4, .25), (5, .3), (6, .5)])
def paint_hair(tipamp, lower):
    def fn(d):
        sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024; fl = d['f'] - HF; py = d['py']
        wf, wb = ss(.5, 4.0, fl), ss(-5, -9, fl); ws = 1 - wf - wb
        F, B, S = sample(HAIRF, CX + d['x'] / PX, py), sample(HAIRB, BX(d['x']), BY(py)), sample(HAIRS, np.minimum(SX_(d['f']), 925), SY(py))
        c = F * wf[..., None] + B * wb[..., None] + S * ws[..., None]
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.2, 2.2) + one(4, 2.2) + noise(sh, max(1.2 * k, .4), 30 * k, 2.5); c = c * 1.12 + st[..., None] * A([1.05, 1.0, .95])
        if lower: c = c * (.82 + .18 * ss(112, 140, py))[..., None]
        e = np.cumsum(rng.uniform(.6, 1.5, 34)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, 33)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = rng.uniform(.0, .6, 34)[i]
        al = v <= (1 - tipamp * (ln + (1 - ln) * t ** 1.3))[None]
        if lower:                                                                # silhouette of the tips = the photo
            px = CX + d['x'] / PX; tooth = lambda w_: np.abs(np.mod(px / w_, 1) * 2 - 1)
            al = np.where((wf > .5) & (py > 128), py < tab(px, [(174, 167), (186, 172), (197, 177), (206, 183), (215, 174), (250, 178)]) - 9 * tooth(7.3) ** 1.5, al)
            al = np.where((wb > .5) & (py > 150), sample(hAb, BX(d['x']), BY(py)) > .4, al)
        return np.concatenate([np.clip(c, 4, 255), np.where(al, 255, 0)[..., None]], -1).astype(np.float32)
    return fn
off = A([0, HF, HZ])
add('Hair', up + off, (384, 0, 768, 208), paint_hair(.16, False), mat=1, group=1)
add('Hair', lo + off, (384, 208, 768, 352), paint_hair(.30, True), mat=1, group=2)

def strand(deg, y0, y1, out, w, sway):
    """tapered wavy lock that leaves the hair surface; deg = direction around the head, 0 front, + image right"""
    L = []; t_ = np.linspace(0, 1, 7)
    for t in t_:
        py = y0 + (y1 - y0) * t; a = np.radians(deg + sway * np.sin(t * 5.2)); hw = float(tab(py, [(60, 49), (84, 56), (106, 59), (134, 61), (154, 57), (200, 50)])) * PX; r = out * t ** 1.4 + .28 * np.sin(t * 7 + deg) + .1
        ba = float(tab(py, [(60, -10.4), (94, -11.2), (134, -12.0), (200, -11.2)])); c, s_ = np.cos(a), np.sin(a); fr = 3.2
        P = A([hw * s_, -1.2 + (fr + 1.2 if c > 0 else -1.2 - ba) * c, (147.5 - py) * PX]); n = unit(A([s_, c, 0])); tg = A([c, -s_, 0]); ww = w * (1 - t ** 2.2) * (.6 + .4 * np.sin(np.pi * min(t * 1.6, 1)))
        P = P + n * (r - .25 * (t < .01)); L.append([P - tg * ww, P + n * .16 * (ww > .05), P + tg * ww])
    return A(L) + off
for i, (deg, y0, y1, out, w, sway) in enumerate([(-58, 92, 150, .7, .75, 7), (-70, 74, 112, 1.9, .7, -6), (-80, 88, 134, 2.0, .8, 6), (-90, 80, 124, 1.7, .7, -7), (-98, 104, 160, 1.3, .9, 7), (-116, 88, 150, 1.3, .9, -6), (-134, 110, 176, 1.1, 1.0, 6),
                                                  (-152, 120, 192, .9, 1.0, -5), (172, 128, 204, .8, 1.0, 5), (154, 112, 190, 1.0, 1.0, 6), (136, 100, 172, 1.2, .9, -6), (118, 112, 162, 1.2, .9, 6), (102, 86, 138, 1.4, .8, -6), (90, 108, 158, 1.0, .8, 6), (80, 70, 108, .9, .6, -4)]):
    x0 = 420 + 20 * (i % 8); add('Hair', strand(deg, y0, y1, out, w, sway), (x0, 60, x0 + 16, 160), None, mat=1, group=10 + i, ref=A([0, HF - 1.2, float(Z(120))]))

# thin loose strands crossing the covered side of the face, lying just above the skin
fv = full.reshape(-1, 3); fv = fv[fv[:, 1] > HF + 1]
for i, (w, x0_, y0_, bow, dx, y1_) in enumerate([(.19, 210, 74, 2.0, -6, 119), (.15, 214, 76, 1.5, -4, 113), (.10, 212, 78, -1.2, -5, 108)]):
    pts = [(x0_ + dx * t + bow * np.sin(np.pi * t), y0_ + (y1_ - y0_) * t) for t in np.linspace(0, 1, 8)]
    L = []
    for j, (px, py) in enumerate(pts):
        q_ = A([(px - CX) * PX, float(Z(py))]); dd = ((fv[:, [0, 2]] - q_) ** 2).sum(1); k = np.argsort(dd)[:6]; fz = (fv[k, 1] / (dd[k] + .01)).sum() / (1 / (dd[k] + .01)).sum() + .22
        ww = w * (1 - (j / (len(pts) - 1)) ** 2); L.append([[q_[0] - ww, fz - .04, q_[1]], [q_[0], fz + .05 * (ww > 0), q_[1]], [q_[0] + ww, fz, q_[1]]])
    add('Hair', L, (560 + 20 * i, 60, 576 + 20 * i, 160), None, mat=1, group=40 + i, ref=A([0, 0, HZ + 8]))

# ================================================================== CHEST (welded to the last neck ring) + waist
full_psi = np.r_[-NPSI[:0:-1], NPSI]; CT = [(176, 34, 4.3, -7.2), (184, 48, 5.2, -7.4), (196, 58, 5.9, -7.4), (212, 58, 6.4, -7.0)]
chest = A([full[-1]] + [ring(hw * PX, ff, fb, full_psi, 2.2, 0, Z(py)) for py, hw, ff, fb in CT])
add('Torso', chest, (768, 0, 960, 120), lambda d: sample(NECK, CX + d['x'] / PX, np.maximum(d['py'], 152)))
p21 = np.linspace(-np.pi, np.pi, 21)
waist = A([ring(hw * PX, ff, fb, p21, 2.4, 0, Z(py)) for py, hw, ff, fb in ((334, 57, 7.2, -6.2), (348, 61, 7.5, -6.5), (354.5, 63.5, 7.7, -6.7), (355, 64.5, 7.9, -6.9), (368, 67, 8.0, -7.2))])
def paint_waist(d):
    py = d['py']; bx = np.clip(CX + d['x'] / PX, 174, 294); b = sample(BAND, np.where(d['f'] < 1, reflect(bx, 250., 290.), bx), np.clip(py, 359, 364)); s = skin_c * .80 + noise(py.shape, 3, 3, 2)[..., None]
    k = (py > 354.7)[..., None]; return np.where(k, b, s)
add('Torso', waist, (0, 672, 448, 700), paint_waist, group=3)

# ================================================================== SHIRT
P_ = lambda t: [(a, b * PX) for a, b in t]
S_HW = P_([(156, 25), (160, 38), (163.5, 51), (166.5, 63), (169, 72), (172, 73.5), (182, 73), (200, 70), (215, 66.5), (232, 66.5), (250, 62), (280, 57), (300, 54.5), (320, 59), (335, 64), (347, 68), (357, 69)])
S_FF = [(156, .5), (163, 1.0), (167, 2.0), (170, 3.2), (176, 4.7), (183, 6.0), (200, 7.0), (215, 8.3), (232, 9.9), (245, 10.4), (258, 10.0), (275, 9.3), (300, 8.9), (345, 9.2), (357, 9.4)]
S_FB = [(156, -7.0), (163, -8.0), (167, -8.6), (172, -9.0), (183, -9.2), (200, -8.9), (216, -8.3), (232, -7.9), (280, -7.2), (300, -6.9), (320, -7.2), (345, -8.1), (357, -8.5)]
def bust(ax, py): return .7 * (G(ax, 5.4, 2.8) - .5 * G(ax, 0, 2.0)) * G(py, 241, 20)
def shirt_f(px, py):
    """front surface of the shirt under an image position"""
    hw, ff, fb = tab(py, S_HW), tab(py, S_FF), tab(py, S_FB); m = (ff + fb) / 2; t = np.clip(np.abs(px - CX) * PX / hw, 0, .98)
    return m + (ff - m) * (1 - t ** 2.4) ** (1 / 2.4) + bust(np.abs(px - CX) * PX, py)
PSI = [0, 9, 20, 34, 52, 72, 90, 112, 135, 158, 180]
TOP = [197, 172, 163, 160, 158.5, 157.5, 157, 157, 157, 157, 157]; HEM = [356.5, 357, 355.5, 354, 352, 350, 349, 350, 352, 354, 354.5]
R = []
for v in [0, .03, .065, .1, .16, .23, .30, .37, .44, .52, .62, .74, .86, .95, 1.0]:
    py = A(TOP) + (A(HEM) - A(TOP)) * v; r = ring(tab(py, S_HW), tab(py, S_FF), tab(py, S_FB), np.radians(PSI), 2.4, 0, Z(py)); r[-1, 0] = 0
    r[:, 1] += (r[:, 1] > 0) * bust(r[:, 0], py) + .2 * np.sin(np.arange(11) * 2.0) * ss(325, 350, py) * (np.arange(11) > 1); R.append(np.concatenate([r[:0:-1] * MIRROR, r]))
shirt = A(R)
def paint_shirt(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, S_HW); uq, q = wrapq(x, f, hw, tab(py, S_FF), tab(py, S_FB)); x = uq * hw * .97; k = ((1 - ss(.84, .99, np.abs(uq))) * (q < 0))[..., None]
    return (sample(SHF, CX + x / PX, np.minimum(py, 353)) * (1 - k) + sample(SHB, BX(x), BY(py)) * k) * (1 - .16 * ss(.985, 1, d['v']) - .12 * G(np.abs(uq), 1, .02))[..., None]
add('Shirt', shirt, (0, 352, 640, 672), paint_shirt, group=1)
DARK, DK2 = (960, 280, 1024, 316), (960, 316, 1024, 352)
def paint_lining(d): return shirt_c * .5 + noise(d['x'].shape, 2, 2, 3)[..., None]
e = shirt[-1]; add('Shirt', A([e, e * A([.97, .97, 1]), e * A([.93, .93, 1]) + A([0, 0, 2.6]), e * A([.80, .74, 1]) + A([0, 0, 2.8])]), DARK, paint_lining, inward=True, group=2)
# ruffles: two layers of real frills standing off the chest, cut along the edges seen in the reference
A_L = [(207, 182), (192, 190), (180, 199), (181, 205), (190, 208), (186, 219), (191, 229), (200, 236), (207, 234), (213, 230), (222, 237)], [(214, 183), (212, 188), (210, 192), (212, 197), (213, 202), (214, 207), (216, 212), (218, 217), (220, 220), (222, 224), (225, 230)]
A_R = [(259, 183), (272, 190), (284, 197), (282, 203), (270, 208), (277, 219), (272, 226), (262, 229), (256, 236), (248, 237), (239, 232)], [(251, 183), (253, 188), (255, 192), (253, 197), (252, 202), (251, 207), (249, 212), (247, 217), (245, 220), (242, 224), (239, 228)]
B_L = [(214, 187), (206, 196), (201, 202), (205, 210), (209, 218), (213, 224), (219, 227), (225, 233)], [(226, y) for y in (192, 197, 201, 206, 212, 218, 222, 226)]
B_R = [(251, 187), (258, 196), (261, 203), (257, 211), (252, 217), (247, 219), (243, 224), (239, 229)], [(238, y) for y in (192, 197, 201, 206, 212, 218, 222, 226)]
for i, ((o, n), lift) in enumerate(zip((A_L, A_R, B_L, B_R), (1.0, 1.0, 1.5, 1.5))):
    o, n = A(o, float), A(n, float); rows = []
    for j in range(len(o)):
        wv = 1 + .35 * (-1) ** j; row = []
        for s, l in ((0, .12), (.5, lift * .75), (1, lift * wv)):
            p = n[j] + (o[j] - n[j]) * s; row.append([(p[0] - CX) * PX, float(shirt_f(p[0], p[1])) + l, float(Z(p[1]))])
        rows.append(row)
    x0 = 768 + 128 * (i % 2); y0 = 120 + 40 * (i // 2)
    add('Shirt', rows, (x0, y0, x0 + 128, y0 + 40), lambda d: sample(SHF, CX + d['x'] / PX, d['py']) * (.95 + .10 * d['u'])[..., None], group=20 + i, ref=A([0, -20, float(Z(215))]))
# collar
row3 = lambda t: A([[a * PX, f, float(Z(p))] for a, f, p in t])
c_in = row3([(9, 4.9, 187), (16.5, 2.9, 175), (23.5, .2, 167), (24, -3.3, 163), (13.5, -6.3, 160), (0, -6.9, 159)])
c_top = row3([(9.5, 5.8, 185), (17.5, 3.9, 168), (25, .6, 157), (25.5, -3.5, 151), (14.5, -7.0, 148), (0, -7.7, 147)])
c_out = row3([(21, 7.3, 184), (40, 6.3, 192), (54, 4.0, 179), (53, -2.6, 161), (34, -9.0, 163), (0, -9.9, 164)])
c_mid = (c_top + c_out) / 2; c_mid[:, 2] += [.2, .5, .9, .8, .6, .6]; c_mid[:, 1] += [.5, .6, .4, -.2, -.4, -.4]
col = A([c_in, c_top, c_mid, c_out]); col = np.concatenate([col, col[:, -2::-1] * MIRROR], 1)
def paint_collar(d):
    v, u, py = d['v'], d['u'], d['py']; px = CX + np.abs(d['x']) / PX; vt = d['grid'].V[1]                    # image-left side is hidden by hair: use the visible lapel
    k = ss(0, 2.5, d['f'])[..., None]; c = sample(SHF, px, np.maximum(py, 160)) * k + sample(SHB, BX(d['x'] * 1.4), 222 + v * 14) * (1 - k)
    e = np.minimum.reduce([(1 - v) * 7, u * 34, (1 - u) * 34]); c = c * (1 - .26 * G(e, .8, .22) * (v > vt) + .08 * G(e, .3, .25))[..., None]
    return c * np.where(v < vt, .66, 1.0)[..., None]
add('Shirt', col, (768, 200, 1024, 280), paint_collar, group=6, ref=A([0, -3, float(Z(190))]))

# ================================================================== ARMS + HANDS
SL = [(181, 186, 13, -3.6), (170, 186, 16.5, -3.6), (160, 192, 18.5, -3.5), (154.5, 207, 18.5, -3.4), (151, 232, 17, -3.9), (145, 256, 16.2, -4.4), (137.5, 282, 15.6, -4.8), (129, 306, 15.6, -5.0), (120.5, 328, 15.6, -4.8),
      (113, 344, 15, -4.4), (105, 362, 13.8, -3.9), (96, 382, 12, -3.3), (88, 400, 10.2, -2.8), (81.5, 416, 8.8, -2.4), (78, 427, 8.3, -2.2)]       # px, py, radius px, f
def sleeve(sg):
    C = A([[sg * (CX - x) * PX, f, float(Z(y))] for x, y, r, f in SL]); n = len(C); rows, frames = [], []
    a = np.linspace(0, 2 * np.pi, 11) + np.pi                                     # seam on the inner arm
    for i in range(n):
        T = unit(A([sg * 1., 0, -.05])) if i == 0 else unit(C[min(i + 1, n - 1)] - C[i - 1])
        e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2)
        if e1[0] * sg < 0: e1 = -e1                                                # outward / up
        r = SL[i][2] * PX
        rows.append(C[i] + (np.cos(a) * r)[:, None] * e1 + (np.sin(a) * r * tab(i, [(0, 1.1), (9, 1.06), (14, 1.12)]))[:, None] * e2); frames.append((C[i], T))
    return A(rows), frames
def runs(y0, y1, x0, x1, last):
    """first / last silhouette run of every row -> (row, left, right)"""
    o = []
    for y in range(y0, y1):
        r = np.diff(np.r_[0, mask[y, x0:x1], 0].astype(int)); s, e = np.where(r == 1)[0] + x0, np.where(r == -1)[0] + x0 - 1; b = [(p, q) for p, q in zip(s, e) if q - p > 8]
        if b: o.append((y,) + b[-1 if last else 0])
    o = A(o, float); return np.c_[o[:, 0], cv2.blur(o[:, 1:].astype(np.float32), (1, 5))]
def limb(head, y0, y1, x0, x1, last): return np.concatenate([A(head, float).reshape(-1, 3), runs(y0, y1, x0, x1, last)])
flip = lambda t, m: [(y, m - b, m - a) for y, a, b in t]
aF, aB = [(176, 148, 168), (190, 143, 164), (200, 141, 162), (216, 138, 164), (232, 135, 166), (248, 131, 163)], [(184, 535, 550), (200, 531, 551), (216, 529, 553), (232, 527, 555), (248, 524, 554)]
ARM = {-1: (limb(aF, 262, 430, 30, 160, False), limb(flip(aB, 1242), 262, 448, 685, 800, True)), 1: (limb(flip(aF, 467), 262, 430, 305, 430, True), limb(aB, 262, 448, 440, 556, False))}
LEG = {-1: (runs(492, 918, 90, 234, False), runs(503, 934, 621, 760, True)), 1: (runs(492, 918, 234, 380, True), runs(503, 934, 480, 621, False))}
def twoview(d, T, LF, LB, w=.4, m=.84):
    """front photo in front, back photo behind, both stretched to the limb's own outline"""
    uq, q = wrapmap(d, w); (a, b), py = T, d['py']; at = lambda t, y, i: np.interp(y, t[:, 0], t[:, i]); yb = BY(py)
    ya, yb = np.clip(py, a[0, 0], a[-1, 0]), np.clip(yb, b[0, 0], b[-1, 0])
    F = sample(LF, (at(a, ya, 1) + at(a, ya, 2)) / 2 + uq * (at(a, ya, 2) - at(a, ya, 1)) / 2 * m, ya); B = sample(LB, (at(b, yb, 1) + at(b, yb, 2)) / 2 - uq * (at(b, yb, 2) - at(b, yb, 1)) / 2 * m, yb)
    k = ss(.55, -.55, q)[..., None]; B = B * (np.median(LF[500:690, 160:210], (0, 1)) / np.median(LB[515:715, 645:690], (0, 1)) if LF is not LB else 1); return F * (1 - k) + B * k, uq, q
def paint_arm(sg):
    def fn(d):
        c, uq, q = twoview(d, ARM[sg], SKINF, SKINB); k = ss(.93, 1, d['v'])[..., None]
        return (c * (1 - k) + hand_c * k) * (1 - .10 * ss(.4, 1, -uq * sg))[..., None]
    return fn
HS = .82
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
    for a, hw, th, cn in [(-5, 1.5, 1.3, 0), (.3, 2.25, 1.9, 0), (2.6, 2.9, 1.6, .1), (5.2, 3.5, 1.45, .12), (7.6, 3.65, 1.15, .05), (8.5, 3.3, .75, 0)]:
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
    add('Arms', S, (x0, 352, x0 + 192, 672), paint_arm(sg), group=10 + i); hand(sg, fr[-1], i * 10)

# ================================================================== SKIRT + BELT BUCKLE
KT = [(364, 67, 7.8, -7.0), (365, 72, 8.1, -7.4), (373, 73.5, 8.2, -7.8), (374.5, 75, 8.6, -8.2), (388, 77.5, 8.6, -9.2), (402, 80.3, 8.6, -10.1), (403.5, 79.5, 8.2, -9.9), (430, 86, 8.3, -10.3), (460, 92, 8.7, -10.4), (480, 96, 9.0, -10.5), (487, 97.3, 9.1, -10.5)]
KT = [(a, b * PX, c, d) for a, b, c, d in KT]; K_ = lambda i: [(r[0], r[i]) for r in KT]
sk = A([ring(hw, ff, fb, p21, 2.5, 0, Z(py)) for py, hw, ff, fb in KT]); sk[-1, :, 2] += .5 * np.sin(np.abs(p21)) ** 2
def paint_skirt(d):
    x, py, f = d['x'], np.minimum(d['py'], 486), d['f']; hw = tab(py, K_(1)); uq, q = wrapq(x, f, hw, tab(py, K_(2)), tab(py, K_(3))); x = uq * hw * .96
    k = ((1 - ss(.80, .98, np.abs(uq))) * (q < 0))[..., None]; c = sample(SKF, CX + x / PX, np.clip(py, 368, 484)) * (1 - k) + sample(SKB, BX(x), np.clip(BY(py), 378, 493)) * k
    return c * 1.06 * (1 - .25 * G(np.abs(uq), 1, .02) - .3 * G(py, 403.6, .8) - .25 * G(py, 373.6, .7))[..., None]
add('Skirt', sk, (0, 700, 448, 848), paint_skirt)
def paint_dark(d): return np.broadcast_to(A([20, 20, 22.]), d['P'].shape)
e = sk[-1]; i1 = e * A([.97, .97, 1]); i2 = e * A([.94, .94, 1]); i2[:, 2] = Z(472); i3 = i2 * A([0, 0, 1]) + A([0, -.7, 0])
add('Skirt', A([e, i1, i2, i3]), DK2, paint_dark, inward=True, group=1)                # closed dark lining
def bar(pts, w, t):
    """flat metal bar along pts (image px), mitred corners given by the caller: rows = path, cols = square section, closed ends"""
    R = []
    for (px, py), (nx, ny) in pts:
        f0 = 8.75 - .012 * ((px - CX) * PX) ** 2; R.append([[(px + nx * s * w - CX) * PX, f0 + g, float(Z(py + ny * s * w))] for s, g in ((-1, 0), (-1, t), (1, t), (1, 0), (-1, 0))])
    cap_ = lambda r: [np.mean(r[:4], 0)] * 5
    return A([cap_(R[0])] + R + [cap_(R[-1])])
def paint_metal(d): return A([150, 146, 140.]) * (.78 + .3 * ss(.15, .35, d['u']) * ss(.8, .6, d['u']))[..., None] + noise(d['u'].shape, 2, 2, 6)[..., None]
for j, (w, t, pts) in enumerate([(2.1, .6, [((218, 372), (0, -1)), ((246, 372), (1, -1))]), (2.1, .6, [((246, 372), (1, -1)), ((246, 406), (1, 1))]), (2.1, .6, [((246, 406), (1, 1)), ((218, 406), (0, 1))]), (.7, .4, [((232, 389), (0, -1)), ((246, 390), (0, -1))])]):
    g = bar(pts, w, t); add('Skirt', g, (960, 60, 1024, 90), paint_metal, group=5 + j, ref=g[1:3].mean((0, 1)))

# ================================================================== LEGS + BOOTS
psi12 = np.linspace(-np.pi / 2, 1.5 * np.pi, 13)                                     # seam on the inner side
# py, outer, inner (px from the body centre), front f, back f
LG = [(468, 81, 5, 7.0, -6.6), (504, 82, 11, 6.9, -6.3), (520, 83, 15, 6.7, -6.2), (545, 81.5, 20, 6.1, -6.1), (568, 78.5, 25, 5.4, -6), (586, 77.5, 29, 5.1, -5.8), (602, 79.5, 32, 4.8, -5.6), (616, 81.5, 34.5, 4.3, -6), (632, 86.5, 39.5, 3.1, -6.5),
      (648, 91.5, 40.5, 2.1, -7.5), (664, 96, 41.5, 1.5, -8.4), (680, 96.5, 43, 1.1, -9.2), (698, 95, 47, .9, -9.5), (730, 90, 51, .3, -9.3)]
BT = [(704, 104, 43, 2.0, -11), (728, 104, 45, 1.6, -10.9), (752, 103.5, 49, 1.3, -10.8), (776, 104.5, 52, 1.0, -10.6), (792, 103.5, 53, .9, -10.9), (808, 105, 55.5, .7, -11), (824, 109, 58, .6, -10.4), (840, 107, 60, .6, -10.7), (856, 109, 61, .9, -11.1), (872, 107, 63, 1.0, -10.9)]
def column(T, sg, p=2.1):
    R = []
    for py, o, n, ff, fb in T:
        r = ring((o - n) / 2 * PX, ff, fb, psi12, p, (o + n) / 2 * PX, Z(py)); r[-1] = r[0]; r[:, 0] *= sg; R.append(r)
    return A(R)
def paint_leg(sg):
    def fn(d):
        c, uq, q = twoview(d, LEG[sg], SKINF, SKINB); return c * (1 - .35 * ss(500, 480, d['py']) - .8 * ss(706, 712, d['py']))[..., None]      # shadow under the skirt
    return fn
def side_boot(f, py): return sample(BOOT, SX_(f), SY(py))
def paint_shaft(sg):
    def fn(d):
        c, uq, q = twoview(d, LEG[sg], BOOT, BOOT); w = ss(.62, .9, np.abs(uq))[..., None] * .75
        c = c * (1 - w) + side_boot(d['f'], np.maximum(d['py'], 707)) * w; return c * 1.1 * np.where(d['v'] < .014, 1.35, 1)[..., None]
    return fn
# foot: f, half width, bottom z, top z (profile measured on the side view; heel block, arch, thick toe)
FT = [(-11.2, 2.6, 0, 9), (-10.9, 3.7, 0, 12.2), (-8, 4.2, 0, 13.4), (-4.6, 4.3, 0, 13.8), (-4.2, 4.3, 1.9, 13.8), (-1, 4.35, 1.4, 13.2), (1.4, 4.5, .5, 10.9), (4.1, 4.9, 0, 8.7), (7.9, 5.1, 0, 7.7), (9.7, 4.9, .05, 6.9), (10.9, 4.1, .2, 5.5), (11.5, 2.6, .5, 3.6)]
R = []
for f, w, b, t in FT:
    tp = ss(0, 6, f); h = [(0, b), (w * .95, b), (w, b + .5), (w, b + 1.6), (w * .94, b + 1.75), (w * (.90 + .03 * tp), b + (t - b) * .66), (w * (.56 + .10 * tp), b + (t - b) * .94), (0, t)]
    R.append([(x, f, z) for x, z in h] + [(-x, f, z) for x, z in h[-2::-1]])
R = A(R, float); e0 = R[0].copy(); e0[:, 0] = 0; e0[:, 2] = 4; e1 = R[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 1.7; FOOT = np.concatenate([e0[None], R, e1[None]])
def paint_foot(sg):
    cf, cb = (135, 700) if sg < 0 else (326, 533)
    def fn(d):
        L = d['grid'].dense(RES, P=FOOT)[1]; x, f, z = L['x'], L['f'], L['z']; k = RES / 1024; sh = x.shape; py = np.clip(PY(z), 840, 919)
        b = tab(f, [(a, c) for a, _, c, _ in FT]); c = side_boot(np.clip(f, -10.6, 10.8), py)
        wf, wb = ss(9.6, 11.2, f)[..., None] * .8, ss(-10.6, -11.1, f)[..., None]
        c = c * (1 - wf) + sample(BOOT, cf + x * sg / PX * .9, np.clip(py, 880, 917)) * wf; c = c * (1 - wb) + sample(BOOT, cb - x * sg / PX * .85, np.clip(BY(py), 840, 930)) * wb
        c = c * (1 - .10 * ss(1.75, 0, np.abs(x)))[..., None] + (noise(sh, 4 * k, 3 * k, 2.5))[..., None]
        sole = z < b + 1.65; c = np.where(sole[..., None], np.minimum(c, 34) * .85 + 4, c); c = c + (14 * G(z, b + 1.75, .12))[..., None]
        return np.clip(c * 1.1, 6, 255)
    return fn
for i, sg in enumerate((-1, 1)):
    add('Legs', column(LG, sg), (768 + 128 * i, 672, 896 + 128 * i, 1024), paint_leg(sg), group=i)
    B = column(BT, sg, 2.2); B[0, :, 2] = Z(706.5 - 4 * np.sin(psi12) + 3 * np.cos(psi12))                                 # rim a little lower in front and inside
    add('Boots', B, (448 + 160 * i, 672, 608 + 160 * i, 1024), paint_shaft(sg), group=i)
    e = B[0]; m = e.mean(0); i1 = m + (e - m) * A([.94, .94, 1]); i2 = m + (e - m) * A([.82, .82, 1]); i2[:, 2] = Z(722)
    add('Boots', A([e, i1, i2]), DK2, paint_dark, inward=True, group=2 + i)
    a = np.radians(9 * sg); x, f = FOOT[..., 0] * sg, FOOT[..., 1] + 5                                                         # toes turned out around the ankle
    add('Boots', np.stack([x * np.cos(a) + f * np.sin(a) + sg * 86 * PX, -x * np.sin(a) + f * np.cos(a) - 5, FOOT[..., 2]], -1), (224 * i, 848, 224 + 224 * i, 1024), paint_foot(sg), group=4 + i, uw=A([.3] + [1] * 12 + [.3]))

# ------------------------------------------------------------------ bake
atlas = np.zeros((RES, RES, 4), np.float32); atlas[..., :3] = skin_c; atlas[..., 3] = 255; done = set()
for g in grids:
    if g.rect in done or g.paint is None: continue
    done.add(g.rect); (x0, y0, x1, y1), d = g.dense(RES)
    c = np.asarray(g.paint(d), np.float32); atlas[y0:y1, x0:x1, :c.shape[-1]] = c
atlas[..., :3] *= GAIN; atlas = np.clip(atlas, 0, 255).astype(np.uint8)
png = OUT.replace('.glb', '_texture.png'); cv2.imwrite(png, cv2.cvtColor(atlas, cv2.COLOR_RGBA2BGRA))

# ------------------------------------------------------------------ glb
buf = bytearray(); views, accs, meshes, nodes = [], [], [], []; total = 0
def push(a, target, typ, ct, mm=False):
    while len(buf) % 4: buf.append(0)
    views.append(dict(buffer=0, byteOffset=len(buf), byteLength=a.nbytes, target=target)); buf.extend(a.tobytes())
    ac = dict(bufferView=len(views) - 1, componentType=ct, count=a.size if typ == 'SCALAR' else len(a), type=typ)
    if mm: ac['min'], ac['max'] = a.min(0).tolist(), a.max(0).tolist()
    accs.append(ac); return len(accs) - 1
# smooth normals, welded by position inside a smoothing group (no visible UV seams); neck and chest share one group
names = ['Head', 'Hair', 'Torso', 'Shirt', 'Arms', 'Hands', 'Skirt', 'Legs', 'Boots']; tris = [g.faces() for g in grids]
kid = [(0 if g.part == 'Torso' and g.group == 0 else names.index(g.part)) * 100 + g.group for g in grids]
aP = np.concatenate([g.P.reshape(-1, 3) for g in grids]); aK = np.concatenate([np.full(g.P.size // 3, k) for g, k in zip(grids, kid)]); off_ = np.r_[0, np.cumsum([g.P.size // 3 for g in grids])]
aT = np.concatenate([t + s for t, s in zip(tris, off_)]); inv = np.unique(np.c_[np.round(aP, 2), aK], axis=0, return_inverse=True)[1].ravel()
fn = np.cross(aP[aT[:, 1]] - aP[aT[:, 0]], aP[aT[:, 2]] - aP[aT[:, 0]]); aN = np.zeros((inv.max() + 1, 3))
for j in range(3): np.add.at(aN, inv[aT[:, j]], fn)
aN = aN[inv]; aN /= np.maximum(np.linalg.norm(aN, axis=1, keepdims=True), 1e-9)
for name in names:
    Ps, UVs, Ts, Ks, Ns, n0 = [], [], [], [], [], 0
    for i, g in enumerate(grids):
        if g.part != name: continue
        P = g.P.reshape(-1, 3); Ps.append(P); UVs.append(g.uv().reshape(-1, 2)); Ts.append(tris[i] + n0); Ks.append(np.full(len(P), g.group)); Ns.append(aN[off_[i]:off_[i + 1]]); n0 += len(P); mat = g.mat
    P, UV, T, K, N = map(np.concatenate, (Ps, UVs, Ts, Ks, Ns))
    _, first, back = np.unique(np.c_[np.round(P, 3), np.round(UV, 5), K], axis=0, return_index=True, return_inverse=True); T = back.ravel()[T]
    used = np.unique(T); rm = np.full(len(first), -1); rm[used] = np.arange(len(used)); T = rm[T]; sel = first[used]
    P, N, UV = P[sel], N[sel], UV[sel]; N[np.linalg.norm(N, axis=1) < .5] = [0, 0, 1]
    # (x, f, z) -> glTF (x, z, f) swaps two axes, so reverse the winding
    T = T[:, ::-1]; gl = lambda a: np.ascontiguousarray(a[:, [0, 2, 1]].astype('<f4')); total += len(T)
    at = dict(POSITION=push(gl(P / 100), 34962, 'VEC3', 5126, True), NORMAL=push(gl(N), 34962, 'VEC3', 5126), TEXCOORD_0=push(UV.astype('<f4'), 34962, 'VEC2', 5126))
    meshes.append(dict(name='Jini_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=mat)]))
    nodes.append(dict(name='Jini_' + name, mesh=len(meshes) - 1)); print('%-9s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name='Jini_PS2_V1', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_jini'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Jini_Body'), mt('Jini_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
