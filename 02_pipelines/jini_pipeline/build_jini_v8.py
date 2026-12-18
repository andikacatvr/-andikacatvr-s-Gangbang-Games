"""Jini V8: V7 with the face detail from the sheet close-up (env CLOSE=0 for the bust only), sharpened (SHARP), cheeks/jaw 0.45 cm wider each side, nose untouched (JAWW). V7: V6 with fair skin again (only a little darker than V5, no tan shift) and a 7% wider, rounder face like the bust (env FACEW). V6 (SKIN=.84 SKINRGB=1,.975,.93 FACEW=1): V5 + darker, more tan skin (env SKIN) and a cigarette in her right hand (env CIG=0 to leave it out). V5: V4 with the bust's proportions (neck +2.4 cm, hair wider at the cheeks, no curly cut-out cards). V4 was: the V2 shape with the look of the painted bust on the three-view sheet (soft light, muted colours, brown-black hair, natural teeth).
Face, front hair and ear are the bust itself, bent onto the front view; shirt and skin keep the V2 drawing in the tones of the sheet; skirt and boots come from the sheet.
usage: build_jini_v5.py front.png sheet.png sheet_mask.png out.glb [atlas_res]
Work space: x = image right, f = forward, z = up, all in cm. px/py = front position in sheet-sized pixels (1 = PX cm); fx/fy convert from pixels of front.png."""
import sys, os, json, struct
import numpy as np, cv2
FRONT, REF, MASK, OUT = sys.argv[1:5]
RES = int(sys.argv[5]) if len(sys.argv) > 5 else 512
PX = 169.85 / (921 - 22); CX = 233.5; GAIN = 1.10   # same height as Kristin
Z = lambda py: (921 - np.asarray(py, float)) * PX
PY = lambda z: 921 - np.asarray(z, float) / PX
FS = 899 / 1764; fx = lambda X: 233.5 + (np.asarray(X, float) - 541) * FS; fy = lambda Y: 22 + (np.asarray(Y, float) - 79) * FS
NM = [(22, 22), (147.5, 166.5), (168, 183), (197, 214), (232, 250), (300, 322), (347, 363), (357, 368), (365, 379), (403, 402), (487, 499), (600, 612), (632, 648), (680, 698), (705, 720), (800, 806), (921, 921)]   # sheet front row -> new front row
N = lambda py: tab(py, NM); NI = lambda py: np.interp(py, [b for _, b in NM], [a for a, _ in NM])
NT = lambda t: [(float(N(q[0])),) + tuple(q[1:]) for q in t]
BY = lambda py: tab(NI(py), [(22, 25), (147, 150), (168, 174), (300, 304), (347, 360), (357, 369), (366, 375), (488, 497), (590, 600), (705, 729), (800, 818), (921, 937)])   # front row -> back row
SY = lambda py: tab(NI(py), [(22, 25), (147, 149), (168, 168), (300, 303), (347, 354), (366, 370), (488, 494), (590, 600), (705, 727), (800, 815), (921, 931)])              # front row -> side row
BX = lambda x: 621 - np.asarray(x) / PX * .975
SX_ = lambda f: 908 + np.asarray(f) / PX
A = np.array
rng = np.random.default_rng(8)
# working picture = the sheet at double size with the new front figure pasted, registered, over its front view
sheet = cv2.imread(REF); H, W = 2 * sheet.shape[0], 2 * sheet.shape[1]
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32); ys, xs = (ys - .5) / 2, (xs - .5) / 2
img = cv2.resize(sheet, (W, H), interpolation=cv2.INTER_CUBIC); mask = cv2.resize(cv2.imread(MASK, 0), (W, H), interpolation=cv2.INTER_LINEAR) > 127; mask[1890:] = False
# the sheet's own front view, its rows moved to where the new figure has them
img0 = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32); ym_ = np.where(ys < 921, np.interp(ys, [q[1] for q in NM], [q[0] for q in NM]), ys).astype(np.float32) * 2 + .5
img0w = cv2.remap(img0, xs * 2 + .5, ym_, cv2.INTER_CUBIC); mask0w = cv2.remap(mask.astype(np.uint8) * 255, xs * 2 + .5, ym_, cv2.INTER_LINEAR) > 127
fr_ = cv2.imread(FRONT); fm_ = (np.abs(fr_.astype(int) - 255).max(2) > 40).astype(np.uint8); _, lab_, st_, _ = cv2.connectedComponentsWithStats(fm_); fm_ = (lab_ == 1 + np.argmax(st_[1:, 4])).astype(np.uint8) * 255
MX, MY = (541 + (xs - 233.5) / FS)[:1890, :880], (79 + (ys - 22) / FS)[:1890, :880]
img[:1890, :880] = cv2.remap(fr_, MX, MY, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)); mask[:1890, :880] = cv2.remap(fm_, MX, MY, cv2.INTER_LINEAR) > 127
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32); lum = img.mean(2); sat = img.max(2) - img.min(2)


def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def tab(x, pts):
    p = sorted(pts); return np.interp(x, [q[0] for q in p], [q[1] for q in p])
def G(x, c, s): return np.exp(-((x - c) / s) ** 2)
def unit(v): return v / np.linalg.norm(v)


# ------------------------------------------------------------------ grids
class Grid:
    """rows x cols of points + an atlas rectangle (in 1024 units) + a paint function"""
    def __init__(s, part, P, rect, paint, inward=False, uw=None, vw=None, group=0, mat=0, ref=None):
        s.part, s.P, s.rect, s.paint, s.inward = part, np.asarray(P, float), rect, paint, inward
        s.group, s.mat, s.ref = group, mat, ref
        d = np.linalg.norm(np.diff(s.P, axis=1), axis=2).mean(0)
        if uw is not None: d = d * uw
        s.U = np.r_[0, np.cumsum(d)] / d.sum()
        d = np.linalg.norm(np.diff(s.P, axis=0), axis=2).mean(1)
        if vw is not None: d = d * vw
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
def sample(L, px, py): return remap(L, np.asarray(px) * 2 + .5, np.asarray(py) * 2 + .5)
def remap(L, px, py):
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
    """polygon given in pixels of the new front image"""
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.array([(fx(a) * 2 + .5, fy(b) * 2 + .5) for a, b in pts]).round().astype(np.int32)], 1)
    if grow > 0: m = cv2.dilate(m, ker(2 * grow + 1))
    if grow < 0: m = cv2.erode(m, ker(-2 * grow + 1))
    return m > 0
def polyS(pts, grow=0):
    """polygon given in pixels of the three-view sheet"""
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [(np.array(pts) * 2).astype(np.int32)], 1)
    return (cv2.erode(m, ker(-2 * grow + 1)) if grow < 0 else m) > 0
def tps(src, dst, q, lam=.05):
    k = lambda r2: r2 * np.log(r2 + 1e-9); n = len(src)
    K = k(((src[:, None] - src[None]) ** 2).sum(-1)) + np.eye(n) * lam; Pm = np.c_[np.ones(n), src]
    M = np.block([[K, Pm], [Pm.T, np.zeros((3, 3))]]); c = np.linalg.solve(M, np.r_[dst, np.zeros((3, dst.shape[1]))])
    qf = q.reshape(-1, 2)
    return (k(((qf[:, None] - src[None]) ** 2).sum(-1)) @ c[:n] + np.c_[np.ones(len(qf)), qf] @ c[n:]).reshape(q.shape)
me = erode(mask, 9); front, back, sidev = xs < 440, (xs > 440) & (xs < 800), xs > 800; XF, YF = 541 + (xs - 233.5) / FS, 79 + (ys - 22) / FS
med = lambda L, m: np.median(L[m], 0)
# the sheet is darker and greyer than the new front picture: bring its cloth, skin, hair and leather to the same tones
def tone(L, mb, target): return np.clip(L * (target / np.maximum(med(L, mb), 1)), 0, 255).astype(np.float32)
def crush(L, lo=16, k=1.25): return L.astype(np.float32)            # V4 keeps the soft blacks of the sheet
lum0 = img0w.mean(2); me0 = erode(mask0w, 9)
img = np.where(front[..., None], np.maximum(img, 5), img).astype(np.float32)
# ---- shirt
fs_ = poly([(400, 400), (440, 387), (492, 374), (497, 395), (505, 420), (531, 456), (566, 417), (580, 387), (584, 343), (600, 354), (622, 376), (677, 399), (671, 440), (663, 500), (658, 550), (647, 600), (637, 650), (633, 675), (639, 700), (649, 730), (654, 746),
            (600, 751), (540, 755), (480, 752), (422, 746), (429, 725), (441, 695), (446, 672), (441, 640), (429, 600), (419, 555), (414, 500), (406, 450)], -2)
hairy = cv2.dilate(((lum < 92) & front & (YF < 442) & (XF < 500)).astype(np.uint8), ker(7)) > 0
SHF = fill(fs_ & ~hairy, 1.5); shirt_c = med(img, fs_ & (YF > 600) & (YF < 740) & (np.abs(XF - 532) > 25))
src = img.copy(); yy = np.arange(340, 428); src[yy, 1122:1364] = img[856 - yy, 1122:1364]                  # cloth under the hanging hair: continue the pattern from below
bs_ = polyS([(552, 177), (689, 177), (684, 220), (680, 245), (672, 285), (671, 304), (676, 330), (684, 357), (650, 362), (621, 363), (590, 362), (558, 357), (565, 330), (569, 304), (567, 270), (561, 240), (556, 215)], -2)
SHB = tone(fill(bs_, 1.5, src), bs_, shirt_c * .97); SHB = SHB + (shirt_c * .97 - SHB) * .25
# ---- skirt (the metal buckle is geometry, so it is removed from the cloth)
bm = cv2.dilate(((lum0 > 74) & (xs > 213) & (xs < 252) & (ys > 378) & (ys < 412)).astype(np.uint8), ker(9)) > 0
SKF = fill(me0 & front & (ys > 381) & (ys < 496) & (np.abs(xs - 234) < tab(ys, [(379, 69), (402, 77), (498, 94)])), 1.5, inpaint(img0w, bm, 9))
SKB = crush(fill(me & back & (ys > 376) & (ys < 494) & (np.abs(xs - 621) < tab(ys, [(375, 66), (420, 78), (496, 92)])), 1.5), 20, 1.15)
BAND = fill(me0 & front & (ys > 370) & (ys < 376.5) & (xs > 174) & (xs < 293), 1.0, img0w)
# ---- skin, boots
INL, INR = [(400, 398), (450, 403), (500, 410), (555, 413), (580, 420)], [(400, 682), (450, 674), (500, 668), (555, 663), (580, 660)]
SKINF = fill(me & front & (lum > 85) & (((YF > 1030) & (YF < 1432)) | ((YF > 408) & (YF < 905) & ((XF < tab(YF, INL) - 4) | (XF > tab(YF, INR) + 4)) & ~((YF > 570) & (XF > 420) & (XF < 660)))), 1.5)
sb_ = me & back & (lum > 78) & (((ys > 506) & (ys < 724)) | ((ys > 186) & (ys < 445) & ((xs < tab(ys, [(186, 547), (232, 554), (260, 552)])) | (xs > tab(ys, [(186, 694), (232, 687), (260, 688)]))) & ~((ys > 345) & (xs > 530) & (xs < 712))))
SKINB = tone(fill(sb_, 1.5), sb_ & (ys > 515), med(img, me & front & (YF > 1060) & (YF < 1400) & (lum > 85)))
src = np.where(front[..., None], img0w, img)
BOOT = fill(np.where(front, me0 & (lum0 < 95), me & (lum < 95)) & (ys < 932) & ((front & (ys > 728) & (ys < 918)) | (back & (ys > 738) & (sat < 16)) | (sidev & (ys > 731) & (sat < 16))), 1.0, src)
# ---- face (straight from the picture) and hair
JAW = [(458, 246), (457, 262), (459, 280), (464, 300), (475, 320), (485, 340), (498, 356), (511, 362), (522, 364), (537, 361), (552, 350), (567, 336), (580, 319), (591, 302), (598, 282), (602, 262), (606, 240), (604, 225), (598, 210)]
face_hole = poly([(527, 165), (500, 181), (483, 200), (471, 222), (462, 240)] + JAW[1:8] + [(497, 375), (500, 412), (531, 455), (566, 415), (584, 378), (584, 318), (594, 300), (604, 288), (620, 288), (634, 237), (632, 216), (607, 222), (598, 206), (580, 195), (556, 175)], -2)
hf = mask & front & (YF < 440) & (lum < np.where(YF > 375, 66, 88)) & ~face_hole & ((XF < 494) | (YF < 372))
hb = mask & back & (ys < 208) & (lum < np.where(ys > 168, 62, 78)); hs = mask & sidev & (ys < 190) & (lum < np.where(ys > 146, 40, 72)) & (((xs - 906) / 10) ** 2 + ((ys - 101) / 15) ** 2 > 1) & ((xs < 914) | (ys < 86))
soft_ = lambda L: L.astype(np.float32)
op = lambda m: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
HAIRF, HAIRB, HAIRS = fill(op(hf), 1.0), soft_(fill(erode(op(hb & (lum < 60)), 4), 1.2)), soft_(fill(erode(op(hs), 5), 1.2)); hair_c = A([17, 14, 12.])
hAf, hAb = [cv2.GaussianBlur(m.astype(np.float32), (0, 0), s_) for m, s_ in ((hf, .8), (hb, 2.0))]
wisp = np.where(front, np.clip((225 - lum) / 190, 0, 1), 0).astype(np.float32)                               # ink of the loose curls on the white background
_, lab_, st_, _ = cv2.connectedComponentsWithStats((wisp > .2).astype(np.uint8)); wisp = wisp * (st_[lab_, 4] > 400)        # no floating crumbs
NECK = fill(poly([(503, 374), (576, 350), (575, 382), (562, 410), (532, 446), (510, 412), (501, 388)], -2) & (lum > 72) & (sat > 24), 1.5)
skin_c = med(img, front & (XF > 572) & (XF < 594) & (YF > 262) & (YF < 285)); hand_c = med(img, me & front & (YF > 900) & (YF < 965) & ((XF < 300) | (XF > 780)) & (lum > 110))
print('colours hair', hair_c, 'skin', skin_c, 'hand', hand_c, 'shirt', shirt_c)
def recolour(L, m, ref, k=1.0):
    """move mean and contrast of a layer to those of a reference sample"""
    a, b, c_, d = L[m].mean(0), L[m].std(0).mean(), ref.mean(0), ref.std(0).mean(); return np.clip((L - a) * min(1.0, d / b) * k + c_, 0, 255).astype(np.float32)
old_ = lambda x0, y0, x1, y1: img0[2 * y0:2 * y1, 2 * x0:2 * x1].reshape(-1, 3)
sh_ = np.concatenate([old_(182, 240, 224, 340), old_(242, 240, 284, 340)]); SHF = recolour(SHF, fs_ & ~hairy & (YF > 470), sh_, 1.15); SHB = fill(bs_, 1.5, np.where(((ys > 170) & (ys < 214) & (xs > 561) & (xs < 682))[..., None], img[np.clip(856 - np.arange(H), 0, H - 1)], img)); shirt_c = np.median(sh_, 0)
lg_ = np.concatenate([old_(160, 500, 205, 690), old_(262, 500, 305, 690)]); lg_ = lg_[lg_.mean(1) > 85]; SKINF = recolour(SKINF, me & front & (YF > 1060) & (YF < 1400) & (lum > 85), lg_); SKINB = tone(SKINB, sb_ & (ys > 515), np.median(lg_, 0)); hand_c = np.median(lg_, 0) * .97
NECK = recolour(NECK, poly([(503, 374), (576, 350), (575, 382), (562, 410), (532, 446), (510, 412), (501, 388)], -6), lg_ * .86); hair_c = A([32, 28, 25.])
FK, FX0, FY0, FX1, FY1 = 6, 155, 15, 305, 220
gx, gy = np.meshgrid(np.arange(FX0, FX1, 1 / FK), np.arange(FY0, FY1, 1 / FK))
# front.png position -> bust position on the sheet
BL = [(540, 250, 267, 1150), (582, 249, 320, 1147), (560, 241, 292, 1139.5), (560, 251, 293, 1151.5), (540, 230, 268, 1123), (562, 225, 299, 1114), (588, 232, 322, 1122), (478, 236, 200, 1131), (500, 246, 218, 1142), (484, 221, 202, 1111), (504, 227, 225, 1121),
      (520, 281, 240, 1190), (490, 285, 211, 1190), (541, 284, 267, 1195), (511, 300, 224, 1208), (530, 297, 254, 1205.5), (483, 303, 203, 1215), (555, 309, 286, 1224), (520, 307, 243, 1220), (520, 312, 243, 1227), (519, 326, 242, 1241), (518, 338, 246, 1254), (522, 364, 247, 1282),
      (485, 340, 207, 1257), (498, 356, 222, 1278), (464, 300, 180, 1205), (458, 262, 172, 1160), (552, 350, 290, 1272), (567, 336, 316, 1253), (580, 319, 335, 1231), (593, 299, 346, 1196), (602, 262, 354, 1155), (605, 235, 352, 1127), (527, 165, 253, 1043), (500, 181, 226, 1060), (575, 194, 300, 1083), (600, 215, 332, 1102),
      (628, 217, 378, 1122), (633, 228, 384, 1136), (625, 256, 376, 1166), (606, 262, 358, 1170), (618, 287, 371, 1200), (602, 287, 355, 1199)]
BL = [(float(fx(a)), float(fy(b)), c_, d) for a, b, c_, d in BL] + [(230, 23, 268, 951), (196, 36, 207, 970), (182.5, 56, 178, 1012), (177, 79, 158, 1066), (171, 108, 151, 1125), (170, 135, 151, 1190), (170, 155, 152, 1245), (174, 181, 166, 1302), (192, 203, 203, 1342),
      (267, 36, 335, 971), (278, 56, 381, 1017), (285.5, 79, 403, 1064), (289.6, 107, 414, 1130), (289, 135, 418, 1195), (288, 155, 421, 1245), (286, 168, 403, 1278), (231, 45, 264, 1000)]
BL = A(BL, float); wq = np.concatenate([tps(BL[:, :2] / 30, BL[:, 2:], np.stack([a, b], -1) / 30, .03) for a, b in zip(np.array_split(gx, 24), np.array_split(gy, 24))]); WB = sample(img, wq[..., 0], wq[..., 1])
# V8: the face detail comes from the sheet's close-up (same face at ~1.85x, registered to the bust by affine ECC, cc .93)
if os.environ.get('CLOSE', '1') == '1':
    MC = A([[1.80973554, -.311145425, 709.523252], [.0339451358, 1.88336027, -927.671828]])
    cxq, cyq = MC[0, 0] * wq[..., 0] + MC[0, 1] * wq[..., 1] + MC[0, 2], MC[1, 0] * wq[..., 0] + MC[1, 1] * wq[..., 1] + MC[1, 2]
    WC = sample(img, cxq, cyq)
    inb = ss(622, 640, cxq) * ss(1528, 1505, cyq) * ss(1082, 1100, cyq) * ss(968, 950, cxq)
    ell = np.clip(1.15 - np.hypot((wq[..., 0] - 266) / 82, (wq[..., 1] - 1182) / 100), 0, 1); wC = (np.clip(ell / .25, 0, 1) * inb)[..., None].astype(np.float32)
    mm = wC[..., 0] > .5; WC = (WC - WC[mm].mean(0)) * (WB[mm].std(0) / np.maximum(WC[mm].std(0), 1)) + WB[mm].mean(0)
    WB = (WB * (1 - wC) + WC * wC).astype(np.float32)
def wpoly(pts, e): return cv2.erode(cv2.fillPoly(np.zeros(gx.shape, np.uint8), [np.array([((fx(a) - FX0) * FK, (fy(b) - FY0) * FK) for a, b in pts], np.int32)], 1), ker(e)) > 0
upper = [(608, 222), (606, 246), (604, 262)]
skin_ = wpoly(JAW, 9) | (wpoly([(452, 120), (612, 120), (608, 250), (455, 250)], 3)); FH = fill(skin_, 2.0, WB)
out_ = cv2.erode(cv2.fillPoly(np.zeros(gx.shape, np.uint8), [np.array([((a - FX0) * FK, (b - FY0) * FK) for a, b in [(230, 24), (212, 27), (197, 37), (183.5, 57), (178, 80), (172.5, 108), (171.5, 135), (171.5, 155), (175, 180), (192, 201), (204, 190), (211, 176), (211, 165), (258, 152), (264, 150), (285, 166), (287, 155), (288, 135), (288.5, 107), (284.5, 80), (277, 57), (266, 38), (247, 28)]], np.int32)], 1), ker(9)) > 0
face_ = wpoly([(527, 168), (500, 184), (484, 203), (473, 224), (463, 244)] + JAW[1:8] + [(497, 375), (500, 412), (531, 455), (566, 415), (584, 378), (584, 318), (594, 300), (604, 288), (620, 288), (634, 237), (630, 216), (607, 225), (598, 209), (580, 198), (556, 178)], 3)
HW_ = fill(out_ & ~face_ & (WB.mean(2) < 72) & (WB.max(2) - WB.min(2) < 34), 1.5, WB)                      # front hair with its strands
skin_c = np.median(WB[wpoly([(568, 262), (594, 262), (590, 288), (570, 288)], 1)], 0)
FS_ = cv2.GaussianBlur(FH, (0, 0), 14)
if '--debug' in sys.argv: cv2.imwrite(OUT.replace('.glb', '_dbgface.png'), np.clip(np.hstack([WB, FH, HW_]), 0, 255).astype(np.uint8)[..., ::-1])
def cheek(px, py):
    """soft skin tone continuing the visible cheek around the side of the head (the hair-covered side borrows the clear one)"""
    c0 = fx(526); return remap(FS_, (c0 + np.minimum(np.abs(px - c0), tab(py, [(95, 34), (117, 33), (128, 30), (140, 25), (152, 16), (163, 7)])) - FX0) * FK, (np.clip(py, 104, 158) - FY0) * FK)
# hair ends lying on the covered jaw read as dirt on a model: replace them by the cheek tone
jm = cv2.GaussianBlur(cv2.dilate(cv2.fillPoly(np.zeros(gx.shape, np.uint8), [np.array([((fx(a) - FX0) * FK, (fy(b) - FY0) * FK) for a, b in [(440, 290), (466, 300), (480, 322), (494, 340), (514, 352), (520, 372), (498, 385), (470, 360), (440, 330)]], np.int32)], 1), ker(5)).astype(np.float32), (0, 0), 7)[..., None]
FH = (FH * (1 - jm) + cheek(gx, gy) * .92 * jm).astype(np.float32)
SHARP = float(os.environ.get('SHARP', .7)); FH = np.clip(FH + SHARP * (FH - cv2.GaussianBlur(FH, (0, 0), 2.2 * FK / 6)), 0, 255).astype(np.float32)
def hairimg(px, py): return remap(HW_, (px - FX0) * FK, (py - FY0) * FK)
def bustimg(px, py): return remap(WB, (px - FX0) * FK, (py - FY0) * FK)
def faceimg(px, py): return remap(FH, (px - FX0) * FK, (py - FY0) * FK)
class Planar(Grid):
    """grid textured by straight front projection of a fixed window of the picture (px0, py0, px1, py1)"""
    def uv(s, pad=2.5):
        if hasattr(s, 'fix'): return s.fix
        x0, y0, x1, y1 = s.rect; a, b, c, d = s.win
        return np.stack([x0 + pad + (CX + s.P[..., 0] / PX - a) / (c - a) * (x1 - x0 - 2 * pad), y0 + pad + (PY(s.P[..., 2]) - b) / (d - b) * (y1 - y0 - 2 * pad)], 2) / 1024
    def dense(s, res, pad=2.5, P=None):
        k = res / 1024; x0, y0, x1, y1 = [int(round(q * k)) for q in s.rect]; p = pad * k; a, b, c, d = s.win
        u, v = np.meshgrid((np.arange(x1 - x0) + .5 - p) / (x1 - x0 - 2 * p), (np.arange(y1 - y0) + .5 - p) / (y1 - y0 - 2 * p))
        return (x0, y0, x1, y1), dict(px=a + u * (c - a), py=b + v * (d - b), u=u, v=v, grid=s)
def addp(win, *a, **k): g = Planar(*a, **k); g.win = win; g.uvp = g.uv(); grids.append(g); return g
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
CH = float(fy(364.5)); HZ = float(Z(CH)); HF = .7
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
rowsP += [neckrow(-.15, 4.2, 4.3, -6.2, 2.6), neckrow(-.9, 4.2, 2.6, -6.2, 1.5), neckrow(-1.9, 4.25, 2.2, -6.5, .5), neckrow(-2.9, 4.5, 2.3, -7.0), neckrow(-3.7, 5.0, 2.6, -7.4)]
LM = A([(-1.6, 9.9, 500, 246), (1.6, 9.9, 540, 250), (-3.05, 10.15, 489, 240), (3.05, 10.15, 560, 245), (-4.5, 10.3, 474, 238), (4.5, 10.3, 582, 249), (0, 6.4, 522, 281), (-1.55, 6, 508, 284), (1.55, 6, 541, 284), (0, 5.35, 523, 298),
        (-1.4, 11.5, 504, 227), (1.4, 11.5, 540, 230), (-3.9, 12.1, 478, 220), (3.9, 12.1, 588, 231), (-2.7, 4.1, 483, 303), (2.7, 4.1, 554, 309), (0, 3.7, 519, 319), (0, 2.8, 518, 336), (0, 4.6, 520, 307), (0, .1, 522, 364.5), (-1.9, .6, 500, 357.5), (2, .6, 541, 359),
        (-4.2, 2.1, 482, 336), (4.4, 2.1, 570, 332), (-6.1, 5.6, 463, 300), (6.1, 5.4, 593, 299), (-6.6, 8.6, 457, 262), (6.6, 8.6, 602, 262), (0, 9.2, 524, 256), (0, 14, 527, 192), (0, 17.4, 533, 143), (-4.3, 14.6, 480, 187), (4.6, 14.6, 590, 187)], float)
LM[:, 2], LM[:, 3] = fx(LM[:, 2]), fy(LM[:, 3])
HCX = -.35
zt = lambda z: tab(z, [(-12, -12), (0, 0), (10, 11.2), (17.4, 20.6), (22.2, 25.4)])
half = A(rowsP); full = np.concatenate([half[:, :0:-1] * MIRROR, half], 1)
x, f, z = full[..., 0].copy(), full[..., 1].copy(), full[..., 2].copy(); zc = np.clip(z, 0, 18)
q = tps(LM[:, :2], LM[:, 2:], np.stack([x, zc], -1)); w = ss(-4, 2, f); w[-5:] = 0
full[..., 0] = w * (q[..., 0] - CX) * PX + (1 - w) * (x * 1.05 + HCX)
full[..., 2] = w * ((CH - q[..., 1]) * PX + zt(z) - zt(zc)) + (1 - w) * zt(z)
full[-5:, :, 0] = x[-5:] - .25; full[..., 1] *= 1.04; full = full + A([0, HF, HZ])
def paint_head(d):
    x, z, f, g, py = d['x'], d['z'] - HZ, d['f'] - HF, d['grid'], d['py']
    c = faceimg(CX + x / PX, np.clip(py, 34, 186))                            # straight front projection
    side = ss(4.4, 1.4, f)[..., None]; c = c * (1 - side) + (cheek(CX + x / PX, py) * .93 + noise(x.shape, 3, 3, 1.5)[..., None]) * side
    nk = sample(NECK, CX + x / PX, np.maximum(py, 170)) * (1 - .40 * ss(0, -4.5, f))[..., None]
    k = ss(g.V[-6] + .002, g.V[-5], d['v'])[..., None]; c = c * (1 - k) + nk * k
    scalp = np.clip(ss(20.0, 21.0, z) + ss(-1.5, -3.5, f) * ss(1.0, 4.0, z) + ss(5.6, 6.6, x) * ss(float(fy(246)), float(fy(236)), py), 0, 1)[..., None]
    return c * (1 - scalp) + hair_c * scalp
uw = np.ones(full.shape[1] - 1); uw[4:-4] = 1.7; uw[:2] = uw[-2:] = .45
vw = np.ones(len(full) - 1); vw[:4] = [.15, .2, .45, .8]; vw[-4:] = .7
add('Head', full, (0, 0, 384, 352), paint_head, uw=uw, vw=vw)
# the visible ear and its hoops: a curved card cut out of the picture (kept in the hair mesh, which has the cut-out material)
def paint_ear(d):
    px, py = d['px'], d['py']; c = bustimg(px, py) * 1.04; a = sample(np.where(poly([(598, 222), (616, 224), (626, 214), (637, 218), (637, 240), (628, 262), (622, 290), (600, 290), (596, 270)]), lum, 0).astype(np.float32), px, py)
    return np.concatenate([np.clip(c * 1.02, 0, 255), np.where(a > 62, 255, 0)[..., None]], -1)
ear = A([[[(float(fx(X)) - CX) * PX, ff + HF, float(Z(fy(Y)))] for X, ff in zip(np.linspace(a, b, 5), (2.3, 2.2, 1.6, .9, .1))] for Y, a, b in ((213, 600, 638), (228, 600, 638), (245, 598, 636), (262, 597, 630), (276, 597, 624), (291, 597, 624))])
addp((fx(594), fy(210), fx(640), fy(294)), 'Hair', ear, (920, 0, 976, 104), paint_ear, mat=1, group=90, ref=A([0, -3, HZ + 8]))

# ================================================================== HAIR
def hair_rows(T, layer):
    """(py, left outer, left edge, right edge, right outer, back f, front f when closed), px measured on the front view, depth on the side view"""
    out = []
    for py, lo_, le, re_, ro, fb, ff in T:
        z = (CH - py) * PX; sides = []
        for outer, edge, sg in ((ro, re_, 1), (lo_, le, -1)):
            wh, xo_ = (outer - 234) * sg * PX, (edge - 234) * sg * PX; closed = le == re_
            if closed: fe_ = ff
            else:
                fe_ = max(float(face_f(A(min(abs(edge - 228.5) * PX / 1.05, 6.2)), A(z / 1.13))) * 1.04 + .5, 4.0) + .4 * ss(64, 76, py) * ss(125, 108, py)
                k_ = ss(110, 132, py); low = float(tab(py, [(110, 5.0), (132, 3.4), (160, 3.0), (172, 4.2), (184, 6.0), (198, 7.3), (216, 7.5)]))
                if sg > 0: k_ = ss(90, 97, py); low = float(tab(py, [(97, -.1), (132, -.3), (147, .5), (172, -.6), (216, -2.5)]))        # tucked behind the ear and the collar
                fe_ = fe_ * (1 - k_) + k_ * (low + layer)
            fs = -1.2; q = np.radians([0, 28, 58, 90]); q2 = np.radians([22, 45, 67, 90])
            x = np.r_[xo_ + (wh - xo_) * np.sin(q), wh * np.cos(q2) ** .88]
            f = np.r_[fs + (fe_ - fs) * np.maximum(np.cos(q), 0) ** .85, fs + (fb - fs) * np.sin(q2) ** .92]; x[-1] = 0
            body = np.stack([x * sg, f, np.full(8, z)], -1)
            lip = body[:1] if closed else body[:1] + A([[.6 * sg, -1.6, 0]])
            sides.append(np.concatenate([lip, body]))
        out.append(np.concatenate([sides[0], sides[1][-2::-1]]))
    return A(out) + A([.1, 0, 0])
up = hair_rows([(27, 207, 230, 230, 247, -5.8, 3.6), (35, 196, 230, 230, 267, -7.6, 5.6), (45.4, 188.7, 230, 230, 273.8, -8.8, 7.7), (55.6, 182.5, 230, 230, 278.4, -9.6, 9.1), (64.8, 180.5, 229, 229, 281.5, -10.1, 9.4), (71.4, 179.5, 215.5, 239.5, 284, -10.4, 0),
                (78.6, 177, 207, 250.5, 285.5, -10.7, 0), (86.7, 174, 200.5, 260.5, 287, -11, 0), (95, 172.4, 196.5, 267, 288, -11.3, 0), (106.6, 172, 192.5, 267, 289.6, -11.5, 0), (119.3, 170.8, 191.7, 265, 289.6, -11.8, 0), (134.6, 170, 194.5, 260, 289, -12.2, 0), (149, 169.8, 202, 254.5, 288, -12.3, 0)], .4)
top = up[0].copy(); top[:, 0] = .1; top[:, 1] = -.8; top[:, 2] = (CH - 22) * PX; up = np.concatenate([top[None], up])
lo = hair_rows([(117, 174, 192, 265, 287, -11.1, 0), (136, 173, 196, 259, 288, -11.5, 0), (152, 172, 205, 255, 288, -11.9, 0), (167, 173, 209, 256, 286, -12.2, 0), (181, 174, 211, 258, 284, -12, 0), (196, 177, 211, 262, 282, -11.4, 0), (212, 180, 206, 268, 280, -11, 0)], 0)
def clumps(h, rows):                                                             # strands in front of / behind each other
    s0 = np.where(np.arange(h.shape[1]) % 2 == 0, 1, -1.0)
    for i, a in rows:
        r = h[i, :, :2]; n = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), .1)
        h[i, :, :2] += n * s0[:, None] * a; h[i, :, 2] += s0 * a * .9
clumps(up, [(7, .15), (9, .2), (10, -.25), (11, .35), (12, -.35), (13, .6)]); clumps(lo, [(2, .25), (3, -.35), (4, .35), (5, -.35), (6, .5)])
def paint_hair(tipamp, lower):
    def fn(d):
        sh = d['x'].shape; u, v = d['u'], d['v']; k = RES / 1024; fl = d['f'] - HF; py = d['py']
        wf, wb = ss(.5, 4.0, fl), ss(-5, -9, fl); ws = 1 - wf - wb
        F, B, S = hairimg(CX + d['x'] / PX, py), sample(HAIRB, BX(d['x']), BY(py)), sample(HAIRS, np.minimum(SX_(d['f']), 925), SY(py))
        c = F * wf[..., None] + B * wb[..., None] + S * ws[..., None]
        one = lambda s, a: noise((1, sh[1]), max(s * k, .35), .1, a)
        st = one(1.2, 2.2) + one(4, 2.2) + noise(sh, max(1.2 * k, .4), 30 * k, 2.5); c = c + .7 * st[..., None] * A([1.05, 1.0, .95])
        if lower: c = c * (.82 + .18 * ss(125, 152, py))[..., None]
        e = np.cumsum(rng.uniform(.6, 1.5, 34)); e = e / e[-1]; e0 = np.r_[0, e[:-1]]; i = np.clip(np.searchsorted(e, u[0]), 0, 33)
        t = np.abs(u[0] - (e0[i] + e[i]) / 2) / ((e[i] - e0[i]) / 2); ln = rng.uniform(.0, .6, 34)[i]
        al = v <= (1 - tipamp * (ln + (1 - ln) * t ** 1.3))[None]
        if lower:                                                                # silhouette of the tips = the photo
            al = np.where((wf > .5) & (py > 150), sample(hAf, CX + d['x'] / PX, py) > .45, al)
            al = np.where((wb > .5) & (py > 168), sample(hAb, BX(d['x']), BY(py)) > .4, al)
        return np.concatenate([np.clip(c, 4, 255), np.where(al, 255, 0)[..., None]], -1).astype(np.float32)
    return fn
off = A([0, HF, HZ])
add('Hair', up + off, (384, 0, 768, 208), paint_hair(.16, False), mat=1, group=1)
add('Hair', lo + off, (384, 208, 768, 352), paint_hair(.30, True), mat=1, group=2)

def strand(deg, y0, y1, out, w, sway):
    """tapered wavy lock that leaves the hair surface; deg = direction around the head, 0 front, + image right"""
    L = []; t_ = np.linspace(0, 1, 7)
    for t in t_:
        py = y0 + (y1 - y0) * t; a = np.radians(deg + sway * np.sin(t * 8.5)); hw = float(tab(py, [(68, 50), (95, 57), (120, 60), (150, 62), (172, 59), (216, 51)])) * PX; r = out * t ** 1.4 + .42 * np.sin(t * 9.5 + deg) + .1
        ba = float(tab(py, [(68, -10.4), (106, -11.4), (150, -12.2), (216, -11.2)])); c, s_ = np.cos(a), np.sin(a); fr = 3.2
        P = A([hw * s_, -1.2 + (fr + 1.2 if c > 0 else -1.2 - ba) * c, (CH - py) * PX]); n = unit(A([s_, c, 0])); tg = A([c, -s_, 0]); ww = w * (1 - t ** 2.2) * (.6 + .4 * np.sin(np.pi * min(t * 1.6, 1)))
        P = P + n * (r - .25 * (t < .01)); L.append([P - tg * ww, P + n * .16 * (ww > .05), P + tg * ww])
    return A(L) + off
for i, (deg, y0, y1, out, w, sway) in enumerate([(-58, 92, 150, .7, .75, 7), (-70, 74, 112, 1.9, .7, -6), (-80, 88, 134, 2.0, .8, 6), (-90, 80, 124, 1.7, .7, -7), (-98, 104, 160, 1.3, .9, 7), (-116, 88, 150, 1.3, .9, -6), (-134, 110, 176, 1.1, 1.0, 6),
                                                  (-152, 120, 192, .9, 1.0, -5), (172, 128, 204, .8, 1.0, 5), (154, 112, 190, 1.0, 1.0, 6), (136, 100, 172, 1.2, .9, -6), (118, 112, 162, 1.2, .9, 6), (102, 86, 138, 1.4, .8, -6), (90, 108, 158, 1.0, .8, 6), (80, 70, 108, .9, .6, -4)]):
    x0 = 480 + 22 * (i % 8); add('Hair', strand(deg, float(N(y0)), float(N(y1)), out, w, sway), (x0, 60, x0 + 16, 160), None, mat=1, group=10 + i, ref=A([0, HF - 1.2, float(Z(120))]))

# the curly outline: cards cut out of the picture on both sides, repeated (turned) behind so that the side and back outlines are curly too
def paint_card(d):
    c = hair_c * .92 + noise(d['px'].shape, 1.2, 6, 3.5)[..., None] * A([1.05, 1, .95]); a = sample(wisp, d['px'], d['py']) > .24
    e = (d['u'] < .012) | (d['u'] > .988) | (d['v'] < .012) | (d['v'] > .988); return np.concatenate([c, np.where(a & ~e, 255, 0)[..., None]], -1)
WL, WR = (fx(361), fy(166), fx(448), fy(398)), (fx(628), fy(150), fx(669), fy(374)); RL, RR = (920, 352, 984, 672), (984, 352, 1024, 672)
def card(win, rect, f0, f1, paint):
    a, b, c, d = win; P = [[[(x - CX) * PX, HF + f0 + (f1 - f0) * t ** 1.5, float(Z(y))] for x, t in zip(np.linspace(a, c, 4), np.linspace(0, 1, 4))] for y in np.linspace(b, d, 6)]
    addp(win, 'Hair', P, rect, paint, mat=1, group=60 + len(grids), ref=A([0, -20, HZ]))
if 0: card(WL, RL, -2.2, 1.6, paint_card); card(WR, RR, 1.0, -2.4, paint_card)
def turned(deg, rect, k, flip, dz):
    """the same cut-out standing radially out of the hair at another direction"""
    wd = (WL[2] - WL[0]) * PX * k; t = np.linspace(1, 0, 4); R = []
    for y in np.linspace(WL[1], WL[3], 6):
        a = np.radians(deg); hw = 10.9; ba = 11.3; rr = 1 / np.hypot(np.sin(a) / hw, np.cos(a) / ba); o_ = A([np.sin(a), np.cos(a), 0]); R.append([A([.1, HF - 1.2, float(Z(y)) + dz]) + o_ * (rr - wd * .50 + wd * q + 0 * flip) for q in t])
    add('Hair', R, rect, None, mat=1, group=60 + len(grids), ref=A([0, 0, HZ]))
# for deg, k, dz in ((180, .80, 0), (-138, .80, -1.2), (138, .80, .6), (108, .72, -.8), (-108, .72, .8)): turned(deg, RL, k, 0, dz)

# ================================================================== CHEST (welded to the last neck ring) + waist
full_psi = np.r_[-NPSI[:0:-1], NPSI]; CT = [(192, 34, 4.2, -7.2), (200, 46, 5.0, -7.4), (212, 55, 5.7, -7.4), (230, 56, 6.3, -7.0)]
chest = A([full[-1]] + [ring(hw * PX, ff, fb, full_psi, 2.2, 0, Z(py)) for py, hw, ff, fb in CT])
add('Torso', chest, (768, 0, 920, 60), lambda d: sample(NECK, CX + d['x'] / PX, np.maximum(d['py'], 170)))
p21 = np.linspace(-np.pi, np.pi, 21)
waist = A([ring(hw * PX, ff, fb, p21, 2.4, 0, Z(py)) for py, hw, ff, fb in ((348, 51, 7.0, -6.2), (361, 56.5, 7.4, -6.5), (368.6, 59, 7.7, -6.7), (369, 60, 7.9, -6.9), (380, 65, 8.1, -7.3))])
def paint_waist(d):
    py = d['py']; bx = np.clip(CX + d['x'] / PX, 176, 290); b = sample(BAND, np.where(d['f'] < 1, reflect(bx, 271., 286.), bx), np.clip(py, 371, 376)); b = b.mean(2, keepdims=True) * A([1.02, 1, .98]); s = skin_c * .62 + noise(py.shape, 3, 3, 2)[..., None]
    k = (py > 368.8)[..., None]; return np.where(k, b, s)
add('Torso', waist, (0, 672, 448, 700), paint_waist, group=3)

# ================================================================== SHIRT
P_ = lambda t: [(a, b * PX) for a, b in t]
S_HW = P_([(170, 25), (174, 38), (177.5, 51), (180.5, 62), (183, 70.5), (186, 72), (200, 69.5), (222, 65), (250, 63), (264, 62), (278, 59), (292, 55.5), (306, 52.5), (322, 50.5), (334, 52), (348, 56.8), (362, 62), (370, 63)])
S_FF = NT([(156, .5), (163, 1.0), (167, 2.0), (170, 3.2), (176, 4.7), (183, 6.0), (200, 7.0), (215, 8.3), (232, 9.9), (245, 10.4), (258, 10.0), (275, 9.3), (300, 8.9), (345, 9.2), (357, 9.4)])
S_FB = NT([(156, -7.0), (163, -8.0), (167, -8.6), (172, -9.0), (183, -9.2), (200, -8.9), (216, -8.3), (232, -7.9), (280, -7.2), (300, -6.9), (320, -7.2), (345, -8.1), (357, -8.5)])
def bust(ax, py): return .7 * (G(ax, 5.4, 2.8) - .5 * G(ax, 0, 2.0)) * G(py, 254, 20)
def shirt_f(px, py):
    """front surface of the shirt under an image position"""
    hw, ff, fb = tab(py, S_HW), tab(py, S_FF), tab(py, S_FB); m = (ff + fb) / 2; t = np.clip(np.abs(px - CX) * PX / hw, 0, .98)
    return m + (ff - m) * (1 - t ** 2.4) ** (1 / 2.4) + bust(np.abs(px - CX) * PX, py)
PSI = [0, 9, 20, 34, 52, 72, 90, 112, 135, 158, 180]
TOP = [213, 192, 178, 174, 172.5, 171.5, 171, 171, 171, 171, 171]; HEM = [369, 369, 368, 367, 365.5, 364.5, 364, 365, 367, 368.5, 369]
R = []
for v in [0, .03, .065, .1, .16, .23, .30, .37, .44, .52, .62, .74, .86, .95, 1.0]:
    py = A(TOP) + (A(HEM) - A(TOP)) * v; r = ring(tab(py, S_HW), tab(py, S_FF), tab(py, S_FB), np.radians(PSI), 2.4, 0, Z(py)); r[-1, 0] = 0
    r[:, 1] += (r[:, 1] > 0) * bust(r[:, 0], py) + .2 * np.sin(np.arange(11) * 2.0) * ss(340, 362, py) * (np.arange(11) > 1); R.append(np.concatenate([r[:0:-1] * MIRROR, r]))
shirt = A(R)
def paint_shirt(d):
    x, py, f = d['x'], d['py'], d['f']; hw = tab(py, S_HW); uq, q = wrapq(x, f, hw, tab(py, S_FF), tab(py, S_FB)); x = uq * hw * .97; k = ((1 - ss(.84, .99, np.abs(uq))) * (q < 0))[..., None]
    return (sample(SHF, CX + x / PX, np.minimum(py, np.where(np.abs(x) > 7, 363, 366))) * (1 - k) + sample(SHB, BX(x), BY(py)) * k) * (1 - .16 * ss(.985, 1, d['v']) - .12 * G(np.abs(uq), 1, .02))[..., None]
add('Shirt', shirt, (0, 352, 640, 672), paint_shirt, group=1)
DARK, DK2 = (960, 280, 1024, 316), (960, 316, 1024, 352)
def paint_lining(d): return shirt_c * .5 + noise(d['x'].shape, 2, 2, 3)[..., None]
e = shirt[-1]; add('Shirt', A([e, e * A([.97, .97, 1]), e * A([.87, .82, 1]) + A([0, 0, 2.0]), e * A([.76, .66, 1]) + A([0, 0, 2.1])]), DARK, paint_lining, inward=True, group=2)
# ruffles: three tiers of real frills per side, narrowing towards the waist; outline and folds are those of the picture
def paint_ruffle(d): return sample(SHF, d['px'], d['py']) * .95
RWIN, RRECT = (fx(432), fy(428), fx(634), fy(658)), (768, 60, 920, 200)
TIERS = [(.55, 521, 572, 648, [(486, 582), (481, 594), (500, 608), (502, 623), (513, 632), (514, 644), (519, 653)]), (.55, 546, 572, 648, [(580, 582), (579, 594), (564, 606), (561, 622), (553, 632), (552, 644), (548, 653)]),
         (.95, 520, 500, 566, [(470, 508), (465, 520), (482, 530), (467, 545), (473, 557), (486, 559), (480, 575), (504, 580), (518, 574)]), (.95, 546, 500, 566, [(602, 508), (600, 522), (590, 532), (595, 552), (581, 560), (583, 574), (563, 577), (549, 572)]),
         (1.35, 520, 446, 502, [(478, 440), (438, 443), (440, 462), (453, 474), (446, 497), (468, 506), (486, 513), (506, 510)]), (1.35, 546, 446, 502, [(588, 440), (628, 441), (622, 456), (612, 468), (617, 487), (599, 501), (582, 510), (562, 508)])]
for i, (lift, ix, iy0, iy1, o) in enumerate(TIERS):
    rows = []
    for j, (ox, oy) in enumerate(o):
        iy = iy0 + (iy1 - iy0) * j / (len(o) - 1); row = []
        for t, l in ((0, .12), (.5, lift * .7), (1, lift * (1 + .30 * (-1) ** j))):
            X, Y = fx(ix + (ox - ix) * t), fy(iy + (oy - iy) * t); row.append([(X - CX) * PX, float(shirt_f(X, Y)) + l, float(Z(Y))])
        rows.append(row)
    addp(RWIN, 'Shirt', rows, RRECT, paint_ruffle, group=20 + i, ref=A([0, -20, float(Z(230))]))
for X, Y in ((532, 482), (531.5, 541), (532, 608), (533, 675), (532, 740)):                                # round buttons
    c = A([(fx(X) - CX) * PX, float(shirt_f(fx(X), fy(Y))), float(Z(fy(Y)))]); a = np.linspace(0, 2 * np.pi, 7)
    add('Shirt', A([[c + A([np.sin(q) * r, h, np.cos(q) * r]) for q in a] for r, h in ((.80, .05), (.66, .38), (0, .44))]), (976, 30, 1024, 60), lambda d: A([52, 48, 46.]) * (.65 + .5 * d['v'] * (.7 + .3 * np.cos(d['u'] * 6.28)))[..., None], group=30 + int(Y), ref=c - A([0, 3, 0]))
# collar
row3 = lambda t: A([[a * PX, f, float(Z(p))] for a, f, p in t])
c_in = row3([(9, 5.0, 206), (16, 3.4, 195), (22.5, .8, 181), (24, -3.3, 175), (13.5, -6.3, 173), (0, -6.9, 172)])
c_top = row3([(9.5, 5.9, 204), (17, 4.5, 189), (24, 1.2, 171), (25.5, -3.5, 163), (14.5, -7.0, 161), (0, -7.7, 160)])
c_out = row3([(19, 7.2, 197), (39, 6.8, 207.5), (54, 4.4, 195), (53, -2.6, 175), (34, -9.0, 178), (0, -9.9, 179)])
c_mid = (c_top + c_out) / 2; c_mid[:, 2] += [.2, .5, .9, .8, .6, .6]; c_mid[:, 1] += [.5, .6, .4, -.2, -.4, -.4]
col = A([c_in, c_top, c_mid, c_out]); col = np.concatenate([col, col[:, -2::-1] * MIRROR], 1)
def paint_collar(d):
    v, u, py = d['v'], d['u'], d['py']; px = CX + np.abs(d['x']) / PX; vt = d['grid'].V[1]                    # image-left side is hidden by hair: use the visible lapel
    k = ss(0, 2.5, d['f'])[..., None]; c = sample(SHF, px, np.maximum(py, 172)) * k + sample(SHB, BX(d['x'] * 1.4), 222 + v * 14) * (1 - k)
    e = np.minimum.reduce([(1 - v) * 7, u * 34, (1 - u) * 34]); c = c * (1 - .26 * G(e, .8, .22) * (v > vt) + .08 * G(e, .3, .25))[..., None]
    return c * np.where(v < vt, .62, .93)[..., None]
add('Shirt', col, (768, 200, 1024, 280), paint_collar, group=6, ref=A([0, -3, float(Z(206))]))

# ================================================================== ARMS + HANDS
af = lambda py: float(tab(NI(py), [(186, -3.6), (207, -3.4), (232, -3.9), (256, -4.4), (282, -4.8), (306, -5.0), (328, -4.8), (344, -4.4), (362, -3.9), (382, -3.3), (400, -2.8), (427, -2.2)]))
SL = [(x, y, r, af(y)) for x, y, r in [(181, 201, 13), (170, 201, 16.5), (161, 207, 18.3), (156.5, 222, 18.2), (153, 242, 17.3), (148.7, 264, 16.8), (144.7, 284, 16.3), (141, 306, 15.4), (137.5, 322, 15.0), (133.7, 338, 16.0), (129.3, 354, 16.1), (125, 369, 14.9), (119.5, 388, 12.9), (113.6, 404, 11.3), (108.6, 420, 10.0), (104.5, 433, 9.0)]]   # px, py, radius px, f
def sleeve(sg):
    C = A([[sg * (CX - x) * PX, f, float(Z(y))] for x, y, r, f in SL]); n = len(C); rows, frames = [], []
    a = np.linspace(0, 2 * np.pi, 11) + np.pi                                     # seam on the inner arm
    for i in range(n):
        T = unit(A([sg * 1., 0, -.05])) if i == 0 else unit(C[min(i + 1, n - 1)] - C[i - 1])
        e2 = unit(A([0, 1, 0]) - T * T[1]); e1 = np.cross(T, e2)
        if e1[0] * sg < 0: e1 = -e1                                                # outward / up
        r = SL[i][2] * PX
        rows.append(C[i] + (np.cos(a) * r)[:, None] * e1 + (np.sin(a) * r * tab(i, [(0, 1.1), (9, 1.06), (15, 1.04)]))[:, None] * e2); frames.append((C[i], T))
    return A(rows), frames
def runs(y0, y1, x0, x1, last, mask=mask):
    """first / last silhouette run of every row -> (row, left, right)"""
    o = []
    for y in range(y0, y1):
        r = np.diff(np.r_[0, mask[2 * y, 2 * x0:2 * x1], 0].astype(int)); s, e = np.where(r == 1)[0] / 2 + x0, np.where(r == -1)[0] / 2 + x0 - .5; b = [(p, q) for p, q in zip(s, e) if q - p > 8]
        if b: o.append((y,) + b[-1 if last else 0])
    o = A(o, float); return np.c_[o[:, 0], cv2.blur(o[:, 1:].astype(np.float32), (1, 5))]
def limb(head, y0, y1, x0, x1, last): return np.concatenate([A(head, float).reshape(-1, 3), runs(y0, y1, x0, x1, last)])
flip = lambda t, m: [(y, m - b, m - a) for y, a, b in t]
aF, aB = [(186, 148, 160), (194, 143, 159), (208, 140.5, 160), (222, 138.5, 162), (236, 136.5, 164), (250, 134.5, 165), (264, 132, 165)], [(184, 535, 550), (200, 531, 551), (216, 529, 553), (232, 527, 555), (248, 524, 554)]
ARM = {-1: (limb(aF, 282, 434, 60, 168, False), limb(flip(aB, 1242), 262, 448, 685, 800, True)), 1: (limb(flip(aF, 467), 282, 434, 298, 420, True), limb(aB, 262, 448, 440, 556, False))}
LEG = {-1: (runs(505, 918, 90, 234, False), runs(503, 934, 621, 760, True)), 1: (runs(505, 918, 234, 380, True), runs(503, 934, 480, 621, False))}
LEGB = {-1: (runs(724, 918, 90, 234, False, mask0w), LEG[-1][1]), 1: (runs(724, 918, 234, 380, True, mask0w), LEG[1][1])}
def twoview(d, T, LF, LB, w=.4, m=.84):
    """front photo in front, back photo behind, both stretched to the limb's own outline"""
    uq, q = wrapmap(d, w); (a, b), py = T, d['py']; at = lambda t, y, i: np.interp(y, t[:, 0], t[:, i]); yb = BY(py)
    ya, yb = np.clip(py, a[0, 0], a[-1, 0]), np.clip(yb, b[0, 0], b[-1, 0])
    F = sample(LF, (at(a, ya, 1) + at(a, ya, 2)) / 2 + uq * (at(a, ya, 2) - at(a, ya, 1)) / 2 * m, ya); B = sample(LB, (at(b, yb, 1) + at(b, yb, 2)) / 2 - uq * (at(b, yb, 2) - at(b, yb, 1)) / 2 * m, yb)
    k = ss(.55, -.55, q)[..., None]; return F * (1 - k) + B * k, uq, q
def paint_arm(sg):
    def fn(d):
        c, uq, q = twoview(d, ARM[sg], SKINF, SKINB); c = hand_c + np.clip(c - hand_c, -30, 14) * .65; k = ss(.93, 1, d['v'])[..., None]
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
            c = (c + s[..., None] * warm + pal[..., None] * A([5, -2, 0])) * (1 - .06 * ss(.28, .12, v))[..., None]
        return hand_c + (c - hand_c) * .6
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
    u = unit(A([sg * .22, .05, -.95])); w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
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
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r * HS, 5, n), FR, paint_skin('finger'), group=idx + 1 + j); FING.setdefault(sg, []).append(pts)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.4 * HS; p2 = p1 + d2 * 2.6 * HS; p3 = p2 + d3 * 1.9 * HS
    add('Hands', tube([b0, p1, p2, p3], A([1.35, 1.02, .88, .66]) * HS, 5, unit(n - w * .35)), FR, paint_skin('finger'), group=idx + 6)
FING = {}
for i, sg in enumerate((-1, 1)):
    S, fr = sleeve(sg); x0 = 640 + 140 * i
    add('Arms', S, (x0, 352, x0 + 140, 672), paint_arm(sg), group=10 + i); hand(sg, fr[-1], i * 10)

# ================================================================== CIGARETTE (V6): between index and middle finger of her right hand, part of the Hands mesh so it follows the hand
CIG_LEN, CIG_R, CIG_FILT = 8.4, .40, .30
def paint_cig(d):
    u, v = d['u'], d['v']; k = RES / 1024
    paper = A([196, 192, 184.]) + noise(u.shape, 2 * k, 2 * k, 2.5)[..., None]
    cork = A([176, 112, 58.]) + noise(u.shape, 1.2 * k, 1.2 * k, 9)[..., None]
    ash = A([96, 92, 88.]) + noise(u.shape, 1.2 * k, 1.2 * k, 12)[..., None]; ember = A([150, 58, 34.])
    c = np.where((v < CIG_FILT)[..., None], cork, paper)
    c = np.where((np.abs(v - CIG_FILT) < .012)[..., None], A([200, 170, 95.]), c)                       # gold ring at the filter
    c = np.where((v > .93)[..., None], ash, c); c = np.where((v > .99)[..., None], ember, c)
    return c * (.86 + .14 * np.cos((u - .5) * 2 * np.pi) * .5 + .07)[..., None]
def cigarette(sg):
    a, b = FING[sg][0], FING[sg][1]                                                  # index, middle finger points
    m = (a[1] + b[1]) / 2 * .55 + (a[2] + b[2]) / 2 * .45; fd = unit((a[2] - a[1]) + (b[2] - b[1]))
    dr = A([0, 1, 0]) - fd * (fd[1]); dr = unit(dr + A([.35 * sg, 0, .25]))            # points forward and a little out and up
    p0 = m - dr * 1.4; t = np.r_[0, CIG_FILT, .93, 1.0]; pts = [p0 + dr * CIG_LEN * q for q in t]
    up_ = unit(np.cross(dr, A([1, 0, 0]))); ang = np.linspace(0, 2 * np.pi, 9); e1 = np.cross(dr, up_)
    rows = [np.tile(pts[0], (9, 1))] + [p + (np.cos(ang) * CIG_R)[:, None] * up_ + (np.sin(ang) * CIG_R)[:, None] * e1 for p in pts] + [np.tile(pts[-1] + dr * .05, (9, 1))]
    add('Hands', A(rows), (976, 104, 1024, 200), paint_cig, group=50, ref=pts[1] * .5 + pts[2] * .5, vw=A([.02, CIG_FILT, .93 - CIG_FILT, .07, .02]) * CIG_LEN)
if os.environ.get('CIG', '1') == '1': cigarette(-1)

# ================================================================== SKIRT + BELT BUCKLE
KT = [(377, 65, 8.0, -7.1), (378.2, 71, 8.9, -7.9), (388, 73.7, 8.9, -8.5), (400.6, 76.7, 8.9, -9.5), (402, 73.6, 8.3, -9.2), (420, 79.6, 8.3, -10), (441, 85.2, 8.4, -10.3), (466, 92, 8.8, -10.4), (490, 98.3, 9.1, -10.5), (500, 100.3, 9.2, -10.5)]
KT = [(a, b * PX, c, d) for a, b, c, d in KT]; K_ = lambda i: [(r[0], r[i]) for r in KT]
sk = A([ring(hw, ff, fb, p21, 2.5, 0, Z(py)) for py, hw, ff, fb in KT]); sk[-1, :, 2] += .85 * np.sin(np.abs(p21)) ** 2
def paint_skirt(d):
    x, py, f = d['x'], np.minimum(d['py'], 499), d['f']; hw = tab(py, K_(1)); uq, q = wrapq(x, f, hw, tab(py, K_(2)), tab(py, K_(3))); x = uq * hw * .96
    k = ((1 - ss(.80, .98, np.abs(uq))) * (q < 0))[..., None]; c = sample(SKF, 234 + x / PX * .965, np.clip(py, 382, 495)) * (1 - k) + sample(SKB, BX(x), np.clip(BY(py), 378, 493)) * k
    return c * (1 - .25 * G(np.abs(uq), 1, .02) - .3 * G(py, 402.5, .8))[..., None]
add('Skirt', sk, (0, 700, 448, 848), paint_skirt)
def paint_dark(d): return np.broadcast_to(A([20, 20, 22.]), d['P'].shape)
e = sk[-1]; i1 = e * A([.97, .97, 1]); i2 = e * A([.94, .94, 1]); i2[:, 2] = Z(482); i3 = i2 * A([0, 0, 1]) + A([0, -.7, 0])
add('Skirt', A([e, i1, i2, i3]), DK2, paint_dark, inward=True, group=1)                # closed dark lining
def bar(pts, w, t):
    """flat metal bar along pts (image px), mitred corners given by the caller: rows = path, cols = square section, closed ends"""
    R = []
    for (px, py), (nx, ny) in pts:
        f0 = 9.0 - .012 * ((px - CX) * PX) ** 2; R.append([[(px + nx * s * w - CX) * PX, f0 + g, float(Z(py + ny * s * w))] for s, g in ((-1, 0), (-1, t), (1, t), (1, 0), (-1, 0))])
    cap_ = lambda r: [np.mean(r[:4], 0)] * 5
    return A([cap_(R[0])] + R + [cap_(R[-1])])
def paint_metal(d): return A([150, 146, 140.]) * (.78 + .3 * ss(.15, .35, d['u']) * ss(.8, .6, d['u']))[..., None] + noise(d['u'].shape, 2, 2, 6)[..., None]
bx0, bx1, by0, by1, bm_ = fx(501), fx(561), fy(783.5), fy(844), fy(813)
for j, (w, t, pts) in enumerate([(2.35, .6, [((bx0, by0), (0, -1)), ((bx1, by0), (1, -1))]), (2.35, .6, [((bx1, by0), (1, -1)), ((bx1, by1), (1, 1))]), (2.35, .6, [((bx1, by1), (1, 1)), ((bx0, by1), (0, 1))]), (1.2, .5, [((fx(541), bm_), (0, -1)), ((bx1, bm_), (0, -1))])]):
    g = bar(pts, w, t); add('Skirt', g, (976, 0, 1024, 30), paint_metal, group=5 + j, ref=g[1:3].mean((0, 1)))

# ================================================================== LEGS + BOOTS
psi12 = np.linspace(-np.pi / 2, 1.5 * np.pi, 13)                                     # seam on the inner side
# py, outer, inner (px from the body centre), front f, back f
OI = {0: A([(470, 84, 3), (503, 83.2, 7.8), (516, 82.6, 10.7), (530, 81, 13.3), (544, 79.7, 15.8), (558, 78.2, 19), (572, 77, 21.7), (586, 75.6, 24.7), (600, 74.6, 27.5), (614, 76, 30), (628, 78.2, 33), (642, 80.7, 38), (656, 85.6, 39.5), (670, 90.4, 40.2), (684, 92.3, 41.3), (698, 93, 42.5), (712, 92.5, 45.6), (745, 88, 49)]),
      1: A([(719, 102.5, 38), (740, 102, 41.7), (754, 101.4, 43.8), (768, 101, 46.6), (782, 101, 48.7), (796, 101, 50), (810, 99.5, 55), (824, 102.4, 52.2), (838, 100.5, 56.3), (852, 102.2, 56.8), (866, 104.2, 56.6), (876, 104, 57.5)])}   # py, outer, inner (px from the body centre): measured
LD, BD = NT([(468, 7.0, -6.6), (504, 6.9, -6.3), (520, 6.7, -6.2), (545, 6.1, -6.1), (568, 5.4, -6), (586, 5.1, -5.8), (602, 4.8, -5.6), (616, 4.3, -6), (632, 3.1, -6.5), (648, 2.1, -7.5), (664, 1.5, -8.4), (680, 1.1, -9.2), (698, .9, -9.5), (730, .3, -9.3)]), \
         NT([(704, 2.0, -11), (728, 1.6, -10.9), (752, 1.3, -10.8), (776, 1.0, -10.6), (792, .9, -10.9), (808, .7, -11), (824, .6, -10.4), (840, .6, -10.7), (856, .9, -11.1), (872, 1.0, -10.9)])
mk = lambda ys_, oi, dp: [(y, np.interp(y, oi[:, 0], oi[:, 1]), np.interp(y, oi[:, 0], oi[:, 2]), tab(y, [(q[0], q[1]) for q in dp]), tab(y, [(q[0], q[2]) for q in dp])) for y in ys_]
LG = mk((470, 503, 525, 550, 575, 598, 614, 628, 642, 656, 670, 686, 704, 745), OI[0], LD); BT = mk((719, 740, 768, 796, 810, 824, 838, 852, 864, 876), OI[1], BD)
def column(T, sg, p=2.1):
    R = []
    for py, o, n, ff, fb in T:
        r = ring((o - n) / 2 * PX, ff, fb, psi12, p, (o + n) / 2 * PX, Z(py)); r[-1] = r[0]; r[:, 0] *= sg; R.append(r)
    return A(R)
def paint_leg(sg):
    def fn(d):
        c, uq, q = twoview(d, LEG[sg], SKINF, SKINB); return c * (1 - .35 * ss(514, 498, d['py']) - .8 * ss(722, 728, d['py']))[..., None]      # shadow under the skirt
    return fn
def side_boot(f, py): return sample(BOOT, SX_(f), SY(py))
def paint_shaft(sg):
    def fn(d):
        c, uq, q = twoview(d, LEGB[sg], BOOT, BOOT); w = ss(.62, .9, np.abs(uq))[..., None] * .75
        c = c * (1 - w) + side_boot(d['f'], np.maximum(d['py'], 723)) * w; return c * np.where(d['v'] < .016, 1.4, 1)[..., None]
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
        return np.clip(c, 6, 255)
    return fn
for i, sg in enumerate((-1, 1)):
    add('Legs', column(LG, sg), (768 + 128 * i, 672, 896 + 128 * i, 1024), paint_leg(sg), group=i)
    B = column(BT, sg, 2.2); B[0, :, 2] = Z(719.5 - 3 * np.sin(psi12) + 3.5 * np.cos(psi12))                                 # rim a little lower in front and inside
    add('Boots', B, (448 + 160 * i, 672, 608 + 160 * i, 1024), paint_shaft(sg), group=i)
    e = B[0]; m = e.mean(0); i1 = m + (e - m) * A([.94, .94, 1]); i2 = m + (e - m) * A([.82, .82, 1]); i2[:, 2] = Z(738)
    add('Boots', A([e, i1, i2]), DK2, paint_dark, inward=True, group=2 + i)
    a = np.radians(8 * sg); x, f = FOOT[..., 0] * 1.04 * sg, FOOT[..., 1] + 5                                                         # toes turned out around the ankle
    add('Boots', np.stack([x * np.cos(a) + f * np.sin(a) + sg * 79.5 * PX, -x * np.sin(a) + f * np.cos(a) - 5, FOOT[..., 2]], -1), (224 * i, 848, 224 + 224 * i, 1024), paint_foot(sg), group=4 + i, uw=A([.3] + [1] * 12 + [.3]))

# ------------------------------------------------------------------ bake
atlas = np.zeros((RES, RES, 4), np.float32); atlas[..., :3] = skin_c; atlas[..., 3] = 255; done = set()
for g in grids:
    if g.rect in done or g.paint is None: continue
    done.add(g.rect); (x0, y0, x1, y1), d = g.dense(RES)
    c = np.asarray(g.paint(d), np.float32); atlas[y0:y1, x0:x1, :c.shape[-1]] = c
for x0, y0, x1, y1 in ((0, 352, 640, 672), (768, 60, 920, 200), (768, 200, 1024, 280)):                       # shirt: the neutral grey-white of the bust, not cream
    k_ = RES / 1024; r_ = atlas[int(y0 * k_):int(y1 * k_), int(x0 * k_):int(x1 * k_), :3]; l_ = r_.mean(2, keepdims=True); m_ = np.median(l_); r_[:] = np.clip((m_ + (l_ - m_) * np.where(l_ < m_, 1.25, 1.1) + (r_ - l_) * .4) * .90 * A([1.025, 1., .945]), 0, 225)
SKIN_K = float(os.environ.get('SKIN', .92))                                              # V6: skin less bright, a little more tan
for x0, y0, x1, y1 in ((0, 0, 384, 352), (768, 0, 920, 60), (0, 672, 448, 700), (640, 352, 920, 672), (768, 280, 960, 352), (768, 672, 1024, 1024)):
    k_ = RES / 1024; r_ = atlas[int(y0 * k_):int(y1 * k_), int(x0 * k_):int(x1 * k_), :3]; l_ = r_.mean(2); sat_ = r_.max(2) - r_.min(2)
    w_ = (ss(10, 22, sat_) * ss(45, 75, l_) * (r_[..., 0] > r_[..., 2] + 6))[..., None]
    t_ = r_ * SKIN_K * A([float(q) for q in os.environ.get('SKINRGB', '1.0,.985,.985').split(',')]); r_[:] = r_ * (1 - w_) + t_ * w_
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
z0_ = float(full[-1][:, 2].max())
# V5: the bust shows a longer neck and fuller, wider hair than the old front picture
NDZ, HWID = float(os.environ.get('NDZ', 2.4)), float(os.environ.get('HWID', .22)); zn0 = float(full[-6][:, 2].min())
for g in grids:
    if g.part == 'Head': g.P[..., 2] += NDZ * ss(z0_, zn0, g.P[..., 2])
    if g.part == 'Hair':
        g.P[..., 2] += NDZ
        if g.group in (1, 2) or g.group >= 60 and g.group != 90:
            ax_ = np.abs(g.P[..., 0] - .1); lowk = ss(float(Z(70)), float(Z(150)), g.P[..., 2] - NDZ)
            g.P[..., 0] = .1 + (g.P[..., 0] - .1) * (1 + HWID * (.35 + .65 * lowk) * ss(8.2, 11.0, ax_))
FACEW = float(os.environ.get('FACEW', 1.07)); JAWW = float(os.environ.get('JAWW', .45))                                        # rounder, wider face like the bust
for g in grids:
    if g.part in ('Head', 'Hair'): xr_ = g.P[..., 0] - .1; wz_ = ss(z0_ + NDZ, z0_ + NDZ + 5, g.P[..., 2]); g.P[..., 0] = .1 + xr_ * (1 + (FACEW - 1) * wz_) + np.sign(xr_) * JAWW * G(g.P[..., 2], z0_ + NDZ + 6.5, 4.0) * ss(3.0, 6.0, np.abs(xr_)) * wz_
z0_ += NDZ; k_ = 169.85 / (z0_ + (169.85 - z0_) * .94)
for g in grids:
    if g.part in ('Head', 'Hair'): w_ = ss(z0_ - .5, z0_ + 4, g.P[..., 2])[..., None]; c_ = A([0, -1.0, z0_]); g.P = np.where(w_ > 0, c_ + (g.P - c_) * (1 - .06 * np.where(A([True, True, False]), w_, (g.P[..., 2:] > z0_) * 1.0)), g.P)
    if type(g) is Planar: g.fix = g.uvp
    g.P = g.P * k_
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
nodes.append(dict(name='Jini_PS2_V8', children=list(range(len(nodes)))))
mt = lambda n, **k: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1),
                         extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **k)
js = dict(asset=dict(version='2.0', generator='build_jini_v8'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[mt('Jini_Body'), mt('Jini_Hair', alphaMode='MASK', alphaCutoff=.5)], textures=[dict(source=0, sampler=0)],
          images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
