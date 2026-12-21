"""Kimi (Jini's sister), PS2/PS3 style, built from ONE picture: Characters_Female/29_Version_Kimi/references/kimi_front.png
usage (repo root): python 02_pipelines/kimi_pipeline/build_kimi.py
Shape: every part is lofted from the picture's silhouette, row by row (width and centre from the mask, depth from body ratios).
Look:  the picture itself is projected on everything facing the camera; the back half of every part gets a back view painted from
       the same picture (fabric without buttons / embroidery, hair over the back of the head and down the back).
Only the hands' finger layout comes from the cast's generic hand mesh (the rig needs separate fingers, the picture cannot give
them); their colour is Kimi's skin, sampled from her hands in the picture.
Space: metres, y up, she faces +z, her left is +x (picture right). Part names follow rig_pipeline/rig.py."""
import sys, os, json, struct, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rig_pipeline')); import glb
R = os.path.join(os.path.dirname(__file__), '..', '..') + '/'
REF = R + 'Characters_Female/29_Version_Kimi/references/kimi_front.png'
HANDS = R + 'Characters_Female/11_Version_Jini/v18/JINI_PS2_V18_HD.glb'          # finger layout only
OUT = R + 'Characters_Female/29_Version_Kimi/v1/KIMI_PS2_V1_HD.glb'
rng = np.random.default_rng(3)
def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

# ------------------------------------------------------------------ the picture: masks, scale
img = cv2.imread(REF); H0, W0 = img.shape[:2]; f = img.astype(np.float32)
bg = np.median(np.r_[f[:40].reshape(-1, 3), f[:, :40].reshape(-1, 3)], 0)
fig = (np.abs(f - bg).max(2) > 22).astype(np.uint8); fig = cv2.morphologyEx(fig, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))   # small: the arm / body gaps are only ~9 px
n, lab, st, _ = cv2.connectedComponentsWithStats(fig); fig = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
ff = fig.copy(); fl = np.zeros((H0 + 2, W0 + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 1); holes = (1 - ff).astype(np.uint8)   # fill holes (embroidery, shoe greys) ...
nh, hl, hs, _ = cv2.connectedComponentsWithStats(holes)
for k in range(1, nh):
    if hs[k, 4] < 1500: fig[hl == k] = 1                                       # ... but not the backdrop seen between arm and body
b_, g_, r_ = [img[..., i].astype(int) for i in range(3)]; sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].astype(int)
skin = ((r_ > 120) & (r_ > g_ + 8) & (g_ > b_) & (r_ - b_ > 25) & (sat > 30)).astype(np.uint8); skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & fig
TOP, FLOOR = np.where(fig.any(1))[0][[0, -1]]; HEIGHT = 1.70; S = (FLOOR - TOP) / HEIGHT; CX = 561.0
X = lambda px: (np.asarray(px, float) - CX) / S; Y = lambda py: (FLOOR - np.asarray(py, float)) / S
PX = lambda x: CX + np.asarray(x) * S; PY = lambda y: FLOOR - np.asarray(y) * S
def runs(py, lo=0, hi=None):
    r = fig[int(round(py)), lo:hi].astype(int); e = np.diff(np.r_[0, r, 0]); s = np.where(e == 1)[0]; t = np.where(e == -1)[0]; return [(a + lo, b + lo) for a, b in zip(s, t) if b - a > 4]

# ------------------------------------------------------------------ texture atlas: [front picture | painted back view | small patches]
X0, Y0, X1, Y1 = 330, 15, 790, 1375; K = 1.45                                 # crop of the figure, upscale into the atlas
AW = AH = 2048; BX = 690                                                        # back view starts at atlas x = BX
def uv(px, py, back): return np.c_[((BX if back else 0) + (np.asarray(px) - X0) * K) / AW, ((np.asarray(py) - Y0) * K) / AH]
front = f.copy()
# back view, in picture coordinates: what the back of her body looks like at the same (x, y)
back = f.copy()
fabric_hi = f - cv2.GaussianBlur(f, (0, 0), 6)                                 # the picture's own cloth grain, re-used on the back
def flat(region, k=41):
    m = region.astype(np.float32); base = cv2.blur(f * m[..., None], (k, k)) / (cv2.blur(m, (k, k))[..., None] + 1e-4); return base
lum = f.mean(2)
# shirt and jeans: smooth colour + the grain, no buttons, no collar points, no embroidery
cloth = fig.astype(bool) & ~skin.astype(bool); cloth[:258] = False
emb = cloth & ((lum > cv2.GaussianBlur(lum, (0, 0), 9) + 4) | (b_ > r_ + 6) & (lum > 45)) & (np.arange(H0)[:, None] > 600) & (np.arange(H0)[:, None] < 770) & (np.arange(W0)[None, :] < 575)
cm = cloth & ~cv2.dilate(emb.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
sm = flat(cm, 31); grain = fabric_hi * ~cv2.dilate(emb.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)[..., None]; back[cloth] = np.clip(sm + grain * .9, 0, 255)[cloth]
# hair: the strands at the sides of her face, tiled over the back of the head and down the back
hair_src = np.concatenate([f[95:300, 478:508], f[95:300, 618:648]], 1); hm_ = np.abs(hair_src - bg).max(2) > 22; hair_src[~hm_] = np.median(hair_src[hm_], 0)                     # 205 x 60 px of pure hair
hair_tile = cv2.resize(hair_src, (120, 410), interpolation=cv2.INTER_CUBIC); hair_tile = np.concatenate([hair_tile, hair_tile[:, ::-1]], 1); hair_tile = np.concatenate([hair_tile, hair_tile[::-1]], 0)
hb = np.zeros((H0, W0), np.float32)                                            # where the back of the head / hair is, in picture coords
yy, xx = np.mgrid[0:H0, 0:W0]; HB_END = 440                                    # hair ends at mid back
vneck = (skin > 0) & (yy > 230) & (yy < 450); back[vneck] = np.clip(sm + grain * .9, 0, 255)[vneck]   # the back of the shirt has no V-neck
hcx, hcy = CX, 118
for y in range(25, HB_END + 1):
    if y < 205: half = np.sqrt(max(0, 1 - ((y - hcy) / 95.0) ** 2)) * 80 + 8   # skull
    else: half = 88 + (y - 205) * .12
    tip = 1 - ss(HB_END - 70, HB_END, y) * (.5 + .5 * np.sin(xx[y] * .21 + np.sin(xx[y] * .05) * 3))   # ragged ends
    hb[y] = (np.abs(xx[y] - hcx) < half) * (tip > .35)
reps = np.tile(hair_tile, (int(np.ceil(H0 / 820)) + 1, int(np.ceil(W0 / 240)) + 1, 1))[:H0, :W0]; reps = cv2.GaussianBlur(reps, (0, 0), .8)
back_hair = np.where(hb[..., None] > 0, reps * .95, back); back = np.where((hb[..., None] > 0) & (yy[..., None] < 222), reps * .95, back)   # the body's back: hair only on the head; the curtain mesh carries the rest
hair_alpha_back = hb
# hair seen from the front: dark, not skin, above the shoulders
hair_front = (fig.astype(bool) & ~cv2.dilate(skin, np.ones((5, 5), np.uint8)).astype(bool) & (lum < 80) & (yy < 300) & ~((yy > 192) & (np.abs(xx - CX) < 36 + 24 * ss(222, 250, yy))) & ~((yy > 96) & (yy < 205) & (np.abs(xx - CX) < 41)))   # eyes / brows are face, not hair   # no strands glued onto the neck   # the collar under the chin is shirt
def bleed(im, m):   # colour the background with the nearest figure colour, so edge texels never sample the grey backdrop
    out = im.copy(); done = m.astype(bool).copy(); mf = m.astype(np.float32)
    for k in (3, 7, 15, 31, 63, 127):
        w = cv2.blur(mf, (k, k)); c = cv2.blur(im * mf[..., None], (k, k)) / (w[..., None] + 1e-6); new = (~done) & (w > .02); out[new] = c[new]; done |= new
    return out
front = bleed(front, fig); back = bleed(back, np.maximum(fig, (hair_alpha_back > 0) & (yy < 222))); back_hair = bleed(back_hair, np.maximum(fig, hair_alpha_back > 0))
atlas = np.zeros((AH, AW, 4), np.uint8)
def put(src, x0, alpha):
    c = cv2.resize(src[Y0:Y1, X0:X1], None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC); h, w = c.shape[:2]; atlas[:h, x0:x0 + w, :3] = np.clip(c, 0, 255)
    a = cv2.resize(alpha[Y0:Y1, X0:X1].astype(np.float32), None, fx=K, fy=K, interpolation=cv2.INTER_LINEAR); atlas[:h, x0:x0 + w, 3] = (a > .5) * 255
front_t = front.copy()                                                         # body copy: neck skin above / beside the V-neck is shirt (the head has its own cell)
VW = lambda py: np.interp(py, [245, 292], [36, 0]); inV = ((yy >= 245) & (np.abs(xx - CX) < VW(yy))) | ((yy < 245) & (np.abs(xx - CX) < 30))   # the collar is open at the front: the neck shows there
neck_sk = (skin > 0) & (yy > 215) & (yy < 300) & ~inV; front_t[neck_sk] = np.clip(sm + grain * .9, 0, 255)[neck_sk]
put(front_t, 0, np.maximum(fig, hair_front)); put(back, BX, np.maximum(fig, hair_alpha_back))
# patch: Kimi's skin (from her hands in the picture) for the hands mesh
sk = f[(skin > 0) & (yy > 640) & (yy < 740)]; skc = np.median(sk, 0); PATCH = (1400, 0, 1528, 128)
pt = np.clip(skc + rng.normal(0, 3, (128, 128, 1)) + cv2.GaussianBlur(rng.normal(0, 6, (128, 128)), (0, 0), 6)[..., None], 0, 255)
atlas[PATCH[1]:PATCH[3], PATCH[0]:PATCH[2], :3] = pt; atlas[PATCH[1]:PATCH[3], PATCH[0]:PATCH[2], 3] = 255
# hair: own atlas cells (1:1 picture scale) so its alpha (hair only, not face / backdrop) can't leak into the body material
HX0, HY0, HX1, HY1 = 440, 15, 690, 450; HF, HB_ = (1400, 140), (1660, 140)
for (ax, ay), src, al in ((HF, front, hair_front), (HB_, back_hair, hair_alpha_back > 0)):
    cell = np.clip(src[HY0:HY1, HX0:HX1], 0, 255).astype(np.float32); am = al[HY0:HY1, HX0:HX1].astype(bool)
    cell = bleed(cell * am[..., None], am)                                       # texels outside the strands get hair colour, not skin: no light fringe on the cut-out edge
    atlas[ay:ay + HY1 - HY0, ax:ax + HX1 - HX0, :3] = np.clip(cell, 0, 255); atlas[ay:ay + HY1 - HY0, ax:ax + HX1 - HX0, 3] = am * 255
def uv_hair(px, py, back): o = HB_ if back else HF; return np.c_[(o[0] + np.clip(np.asarray(px) - HX0, 0, HX1 - HX0 - 1)) / AW, (o[1] + np.clip(np.asarray(py) - HY0, 0, HY1 - HY0 - 1)) / AH]
atlas_bgra = atlas                                           # already BGR order (from cv2)

# ------------------------------------------------------------------ lofting: every ring = front half (picture) + back half (back view)
NH = 8; NB = 12; SPLIT = 62   # points on the front / back strips, front strip half angle (deg)
def halfring(c, w, zf, zb, back, pw=1.0, split=None):
    A = np.radians(split or SPLIT); t = np.linspace(A, 2 * np.pi - A, NB + 1) if back else np.linspace(-A, A, NH + 1)   # the picture only on what faces the camera
    z = np.cos(t); z = np.where(z > 0, np.abs(z) ** pw * zf, z * zb); return np.c_[c[0] + w * np.sin(t), np.full(len(t), c[1]), c[2] + z]
def loft(spec, uvf=None, pw=None, split=None):
    """spec: rows (y, cx, cz, w, zf, zb) top to bottom -> P, UV, I. Front strip uses the picture, back strip the painted back."""
    Ps, Us, Is = [], [], []; off = 0
    for back in (False, True):
        rings = [halfring((cx, y, cz), w, zf, zb, back, pw(y) if pw else 1.0, split) for y, cx, cz, w, zf, zb in spec]; P = np.concatenate(rings); m = len(rings); n = (NB if back else NH) + 1
        if back:   # back strip: texture x runs with the angle round the ring (no smear on the sides); matches the front at the seam
            A = np.radians(split or SPLIT); t = np.linspace(A, 2 * np.pi - A, NB + 1); ux = np.concatenate([cx + w * np.sin(A) * (np.pi - t) / (np.pi - A) for y, cx, cz, w, zf, zb in spec])
            U = (uvf or uv)(PX(ux), PY(P[:, 1]), back)
        else: U = (uvf or uv)(PX(P[:, 0]), PY(P[:, 1]), back)
        I = []
        for r in range(m - 1):
            for k in range(n - 1):
                a, b, c2, d = r * n + k, r * n + k + 1, (r + 1) * n + k, (r + 1) * n + k + 1; I += [(a, c2, b), (b, c2, d)] if not back else [(a, c2, b), (b, c2, d)]
        Ps.append(P); Us.append(U); Is.append(np.array(I) + off); off += len(P)
    return np.concatenate(Ps), np.concatenate(Us), np.concatenate(Is)
def cat(*ps):
    Ps, Us, Is, off = [], [], [], 0
    for P, U, I in ps: Ps.append(P); Us.append(U); Is.append(I + off); off += len(P)
    return np.concatenate(Ps), np.concatenate(Us), np.concatenate(Is)
parts = {}

# ---- legs (jeans): each leg's run, row by row, below the crotch; above it one pelvis run
legspec = {1: [], -1: []}
for py in list(range(684, 1290, 14)) + [1292]:
    rr = [r for r in runs(py, 380, 760) if r[1] - r[0] > 60]
    if len(rr) < 2: continue
    for (a, b) in rr[:2]:
        sg = 1 if (a + b) / 2 > CX else -1; w = (b - a) / 2 / S; legspec[sg].append((Y(py), X((a + b) / 2), -.012, w, w * .92, w * .92))
pelspec = []
for py in range(596, 700, 10):
    rr = runs(py, 420, 700); a, b = rr[0][0], rr[-1][1]; w = (b - a) / 2 / S; pelspec.append((Y(py), X((a + b) / 2), -.01, w, w * .62, w * .70))
jeans = [loft(pelspec)] + [loft(legspec[sg]) for sg in (1, -1)]
parts['Jeans'] = cat(*jeans)

# ---- shirt torso + sleeves: per picture row, the arm runs and the body run; rows where the peplum touches a sleeve are interpolated
ARM_TOP = 387; RowsY = np.arange(262, 651)
E6 = np.full((len(RowsY), 6), np.nan)   # left arm outer/inner, body left/right, right arm inner/outer
for i, py in enumerate(RowsY):
    rr = runs(py, 330, 800)
    if len(rr) == 3 and 40 < rr[0][1] - rr[0][0] < 90 and 40 < rr[2][1] - rr[2][0] < 90: E6[i] = [rr[0][0], rr[0][1], rr[1][0], rr[1][1], rr[2][0], rr[2][1]]
    elif len(rr) >= 1: E6[i, 0] = rr[0][0]; E6[i, 5] = rr[-1][1]                # outline only
ok = ~np.isnan(E6[:, 1]); ys_ok = RowsY[ok]
for j in (1, 2, 3, 4):
    good = ys_ok[:12]; fit = np.polyfit(good, E6[ok, j][:12], 1)                 # above the armpit: extend the first clean rows' slope
    E6[:, j] = np.where(RowsY < ys_ok[0], np.polyval(fit, RowsY), np.interp(RowsY, ys_ok, E6[ok, j]))
for j in (0, 5):
    m = ~np.isnan(E6[:, j]); E6[:, j] = np.interp(RowsY, RowsY[m], E6[m, j])
row = lambda py: E6[int(round(py)) - 262]
torso = []
for py in list(range(262, 640, 12)) + [640]:
    e = row(py)
    if py < ys_ok[0]:                                                           # shoulders: outline minus the extrapolated sleeve widths
        aw = (e[1] - e[0], e[5] - e[4]); k = ss(262, ys_ok[0], py); a = e[0] + aw[0] * (.35 + .6 * k); b = e[5] - aw[1] * (.35 + .6 * k)
    else: a, b = e[2], e[3]
    w = (b - a) / 2 / S; y = Y(py); chest = ss(300, 360, py) * ss(470, 420, py)
    pk = ss(560, 610, py); zf = w * ((.62 + .16 * chest) * (1 - pk) + .64 * pk); zb = w * (.66 * (1 - pk) + .70 * pk)   # peplum: flares, no shelf
    torso.append((y, X((a + b) / 2), -.012, w + .004, zf + .004, zb + .004))
neck_w = 24 / S
t1 = torso[0]; torso.insert(0, (Y(252), t1[1], -.016, (neck_w + .012 + t1[3]) / 2 + .02, (neck_w + t1[4]) / 2 + .01, (neck_w + t1[5]) / 2 + .01))   # sloping shoulders
torso.insert(0, (Y(240), 0, -.02, neck_w + .012, neck_w + .008, neck_w + .014))   # collar band round the neck
torso.insert(0, (Y(229), 0, -.019, neck_w + .005, neck_w * .95 + .006, neck_w + .006))   # standing collar, snug on the neck: no open rim to look into
NH_ = NH; NH = 16; sh = loft(torso)                                             # finer round the chest: the V-neck needs it
nfr = len(torso) * (NH + 1); Pt = sh[0]; fr_ = np.arange(len(Pt)) < nfr        # shoulder tops face up, not the camera: they take shirt from lower down, not the V-neck skin
tdeg = np.abs(-SPLIT + (np.arange(len(Pt)) % (NH + 1)) * 2 * SPLIT / NH)          # each front vertex's angle round its ring
px_, py_ = PX(Pt[:, 0]), PY(Pt[:, 1]); dxv = np.abs(px_ - CX)
inside = np.where(py_ >= 240, ss(46, 30, tdeg), ss(32, 24, dxv) * ss(40, 25, tdeg))   # faces the camera (collar, V-neck): keep the picture
b_ = (1 - inside) * ss(300, 280, py_) * fr_                                     # everything else up there is shirt: plain chest fabric, no picture skin / outline
Ufab = uv(CX - 45 + (px_ - CX) * .2, 430 + (py_ - 229) * .3, False)
Ut = sh[1].copy(); Ut = Ut * (1 - b_[:, None]) + Ufab * b_[:, None]
inV_ = np.where(py_ >= 245, ss(VW(py_) + 3, VW(py_) - 3, dxv) * ss(296, 288, py_), ss(31, 26, dxv)) * fr_ * (py_ < 300)
Pt = Pt.copy(); Pt[:, 2] -= .016 * inV_                                          # the V-neck opening sits in; the collar stands proud of it
sh = (Pt, Ut, sh[2]); NH = NH_
sleeves = []
for sg in (1, -1):
    sp = []
    for py in list(range(282, 646, 14)) + [646]:
        e = row(py); o, i_ = (e[5], e[4]) if sg > 0 else (e[0], e[1]); c = (o + i_) / 2; w = abs(o - i_) / 2 / S
        if py < ys_ok[0]: w *= 1 - .3 * ss(ys_ok[0], 282, py)                     # the sleeve head rounds into the shoulder
        sp.append((Y(py), X(c), -.018, w, w * .95, w * .95))
    sleeves.append(loft(sp))
parts['Shirt'] = cat(sh, *sleeves)

# ---- neck and head: widths from the picture's face (skin) rows, smoothed; a dome above the brows; neck below the jaw
def smooth(v, sig): k = np.exp(-.5 * (np.arange(-3 * sig, 3 * sig + 1) / sig) ** 2); k /= k.sum(); return np.convolve(np.pad(v, 3 * sig, mode='edge'), k, 'valid')
PYH = np.arange(22, 263); face_half = np.full(len(PYH), np.nan)
for i, py in enumerate(PYH):
    xs = np.where(skin[py, 470:660])[0]
    if 92 <= py < 200 and len(xs) > 10: face_half[i] = (xs.max() - xs.min()) / 2
m = ~np.isnan(face_half); face_half = smooth(np.interp(PYH, PYH[m], face_half[m]), 4)
FH = lambda py: face_half[int(py) - 22]
def head_half(py):
    CW = face_half.max()                                                         # cheekbone width: the picture's widest face row
    if py < 112: return (CW + 1) * np.sqrt(max(0, 1 - ((112 - py) / 88.0) ** 2))                     # skull dome (hair hides the temples in the picture)
    if py < 196: return max(FH(py), CW * (1 - ss(140, 150, py))) + 3 if py < 150 else FH(py) + 3    # forehead as wide as the cheekbones
    return FH(196) + 3 + (24 - FH(196) - 3) * ss(198, 212, py)                                           # jaw into the neck
# head: own atlas cell; below the hairline everything round the face / neck becomes skin (the hair shell on top carries the strands)
GX0, GY0, GX1, GY1 = 470, 20, 655, 263; GK = 1.45; GO = (1400, 600)
hsrc = np.clip(front[GY0:GY1, GX0:GX1], 0, 255).astype(np.uint8).copy(); sk_ = skin[GY0:GY1, GX0:GX1].astype(bool)
gy, gx = np.mgrid[GY0:GY1, GX0:GX1]; fill = np.zeros(sk_.shape, np.uint8)
skv = cv2.dilate(sk_.astype(np.uint8), np.ones((41, 1), np.uint8)).astype(bool)   # face outline per row, robust to brow / eye rows
for r in range(122 - GY0, GY1 - GY0):                                         # temples above the eyes keep the picture's hair                                           # only outside the face's own outline: eyes / brows stay
    xs = np.where(skv[r] if r + GY0 < 196 else sk_[r])[0]                     # neck rows: the neck's own width, not the jaw's
    if len(xs) > 8: lo, hi = xs.min() + 2, xs.max() - 2; fill[r, :int(lo)] = 255; fill[r, int(hi):] = 255
fill[(gy >= 122) & (gy < 205) & (np.abs(gx - CX) > 39)] = 255                 # strands over the temples / cheek edge: the hair shell carries them
fill[sk_ & (np.abs(gx - CX) <= 39)] = 0; fill[sk_ & (gy >= 205)] = 0
fill[(np.abs(gx - CX) < 30) & (np.abs(gy - 172) < 16)] = 0                    # keep teeth / lips
rowc = np.array([np.median(hsrc[r][sk_[r]], 0) if sk_[r].sum() > 8 else [np.nan] * 3 for r in range(len(hsrc))], float)   # each row's cheek colour
ok_ = ~np.isnan(rowc[:, 0]); rowc = np.stack([np.interp(np.arange(len(rowc)), np.where(ok_)[0], rowc[ok_, c]) for c in range(3)], 1); rowc = cv2.GaussianBlur(rowc[:, None, :].astype(np.float32), (1, 25), 0, sigmaY=4)[:, 0]
sidefill = np.repeat(rowc[:, None, :], hsrc.shape[1], 1); fm = cv2.GaussianBlur(fill.astype(np.float32) / 255, (0, 0), 2)[..., None]
hsrc = np.clip(hsrc * (1 - fm) + sidefill * fm, 0, 255).astype(np.uint8)        # plain skin round the sides (no eye / hair smear)
ref = np.median(hsrc[150 - GY0:175 - GY0][sk_[150 - GY0:175 - GY0]].astype(np.float32), 0)   # cheek skin
hf_ = hsrc.astype(np.float32); lumh = hf_.mean(2); sm_l = cv2.GaussianBlur(lumh, (0, 0), 5)
gain = 1 + (np.clip(ref.mean() * .93 / (sm_l + 1), 1, 2.2) - 1) * ss(200, 212, gy) * ss(270, 250, gy)          # lift the chin's baked shadow off the neck (the game lights it already)
hsrc = np.clip(hf_ * gain[..., None], 0, 255).astype(np.uint8)
hc = cv2.resize(hsrc, None, fx=GK, fy=GK, interpolation=cv2.INTER_CUBIC); atlas[GO[1]:GO[1] + hc.shape[0], GO[0]:GO[0] + hc.shape[1], :3] = hc; atlas[GO[1]:GO[1] + hc.shape[0], GO[0]:GO[0] + hc.shape[1], 3] = 255
def uv_head(px, py, back):
    py = np.asarray(py, float)
    if back:                                                                     # back of the head: hair; the neck all round: skin (the hair shell hangs behind it)
        U = uv(px, py, True); nk = py >= 186
        U[nk] = np.c_[np.full(nk.sum(), (GO[0] + (CX + 44 - GX0) * GK) / AW), (GO[1] + (np.clip(py[nk], GY0, GY1 - 1) - GY0) * GK) / AH]; return U
    return np.c_[(GO[0] + np.clip(np.asarray(px) - GX0, 0, GX1 - GX0 - 1) * GK) / AW, (GO[1] + np.clip(np.asarray(py) - GY0, 0, GY1 - GY0 - 1) * GK) / AH]
head = []
for py in [24, 26, 29, 33, 38, 44] + sorted(set(range(50, 263, 6)) | {202, 205, 208, 211}):
    w = max(head_half(py), 1.5) / S; hk = ss(222, 196, py); zb = w * (1.0 + .75 * hk)                    # a head is ~1.6x deeper than wide
    prof = np.interp(py, [96, 118, 134, 150, 172, 192, 204, 210], [1.0, 1.02, .97, 1.0, .93, .82, .68, .34])   # chin ends where the picture's chin does (y 208): below is upright neck, not an under-chin slope   # brow, eyes, nose, mouth, chin, jaw
    zf = .092 * prof if 96 <= py < 210 else w * (.95 + .55 * hk)
    if py < 96: zf = max(w * (.95 + .55 * hk), .092 * ss(30, 96, py) * 1.0)
    head.append((Y(py), 0.0, -.012 if py < 205 else -.018, w, zf, zb))
P, U, I = loft(head, uv_head, split=88, pw=lambda y: .55 if PY(y) < 205 else 1.0)    # flatter front: a face, not an egg
fr = P[:, 2] > 0; px_, py_ = PX(P[:, 0]), PY(P[:, 1])                          # nose and lips stand out a little
P[fr, 2] += (.012 * np.exp(-((px_ - CX) / 9) ** 2 - ((py_ - 146) / 14) ** 2) + .006 * np.exp(-((px_ - CX) / 22) ** 2 - ((py_ - 172) / 12) ** 2))[fr]
parts['Head'] = (P, U, I)

# ---- hair: one smooth shell round the head (its front passes behind the face, so only hair beside the face shows), down the back
hl_, hr_ = np.zeros(len(PYH)), np.zeros(len(PYH))
for i, py in enumerate(PYH):
    rr = runs(py, 440, 690); hl_[i], hr_[i] = (rr[0][0], rr[-1][1]) if rr else (CX, CX)
hl_, hr_ = smooth(hl_, 5), smooth(hr_, 5)
hairspec = []
for py in [23, 25, 28, 32, 37, 43] + list(range(50, 263, 6)):
    i = py - 22; w = max((hr_[i] - hl_[i]) / 2 / S + .006, .004); cx = X((hl_[i] + hr_[i]) / 2)
    hw = head_half(py) / S; zh = hw * (.95 + .55 * ss(222, 196, py)); zbh = hw * (1.0 + .75 * ss(222, 196, py))
    zf = zh + .012 if py < 96 else max(.03, zh * .45) + (zh * .55 + .012) * ss(110, 96, py)
    if py > 184: k = ss(184, 200, py); w = w * (1 - .12 * ss(214, 262, py)); zf = zf * (1 - k) - .008 * k   # behind the neck by the jaw line: no mip-blurred alpha haze across the throat   # behind the neck: strands beside it, not on it
    zbk = max(zbh + .028, (hairspec[-1][5] if hairspec and py > 150 else 0));   # no pinch at the nape: long hair falls straight; zbk = zbk * (1 - ss(200, 262, py)) + .125 * ss(200, 262, py)            # hangs onto the upper back
    hairspec.append((Y(py), cx, -.012, max(w, hw + .012), zf, zbk))
for py in range(270, HB_END + 1, 12):                                          # down the back, behind the shoulders
    t = (py - 262) / (HB_END - 262); w0 = hairspec[-1][3]; hairspec.append((Y(py), 0, -.012 - .045 * t, w0 * (1 - .25 * t), .004 + .006 * t, .125 - .06 * t))
P, U, I = loft(hairspec, uv_hair); nfh = len(hairspec) * (NH + 1)                  # front strip = first nfh vertices
HAl = cv2.dilate(hair_front.astype(np.uint8), np.ones((7, 7), np.uint8)); HAl[:, :] = HAl; ii = cv2.integral(HAl)
def any_alpha(x0, y0, x1, y1):
    x0, y0 = np.clip([x0, y0], 0, [W0 - 1, H0 - 1]).astype(int); x1, y1 = np.clip([x1 + 1, y1 + 1], 0, [W0, H0]).astype(int); return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0] > 0
pxh, pyh = PX(P[:, 0]), PY(P[:, 1]); keep = []
for t in I:
    if (t < nfh).all() and not any_alpha(pxh[t].min(), pyh[t].min(), pxh[t].max(), pyh[t].max()): continue   # empty in the picture (in front of face / neck): no geometry, so no mip haze or shadow
    keep.append(t)
parts['Hair'] = (P, U, np.array(keep))

# ---- sneakers: a lofted shoe per foot at the picture's feet; front = the picture, back = the same pixels
shoes = []
for sg in (1, -1):
    rr = runs(1347); r = rr[-1] if sg > 0 else rr[0]; cx = X((r[0] + r[1]) / 2); hw = (r[1] - r[0]) / 2 / S * .92
    spec = []
    for y, wk, zf, zb in ((.125, .62, .045, .05), (.105, .78, .075, .07), (.08, .92, .115, .085), (.055, 1.0, .14, .092), (.028, 1.02, .15, .095), (.004, 1.0, .145, .093)):   # ~24 cm long
        spec.append((y, cx, .02, hw * wk, zf, zb))
    P, U, I = loft(spec); top = P[:, 1] > .12                                   # front surface: the toe box faces the camera, so the picture's shoe
    shoes.append((P, U, I))
parts['Sneakers'] = cat(*shoes)

# ---- hands: the cast's generic finger layout (no cigarette), moved to Kimi's wrists, in Kimi's skin colour
jh, Bh = glb.load(HANDS); Bh = bytes(Bh[:jh['buffers'][0]['byteLength']])
for nd in jh['nodes']:
    if nd.get('name') == 'Jini_Hands': hp = jh['meshes'][nd['mesh']]['primitives'][0]
Hp = glb.acc(jh, Bh, hp['attributes']['POSITION']).astype(float); Hi = glb.acc(jh, Bh, hp['indices']).reshape(-1, 3).astype(int); comp = glb.comps(len(Hp), Hi)
rod = [c for c in np.unique(comp) if (lambda e: e[2] > .06 and e[1] < .03)(np.ptp(Hp[comp == c], 0))]
keep = ~np.isin(comp, rod); idx = -np.ones(len(Hp), int); idx[keep] = np.arange(keep.sum()); Hi = idx[Hi[keep[Hi].all(1)]]; Hp = Hp[keep]
for sg in (1, -1):
    m = Hp[:, 0] * sg > 0; top_ = Hp[m][Hp[m][:, 1] > Hp[m][:, 1].max() - .02].mean(0)
    rr = runs(648); r = rr[-1] if sg > 0 else rr[0]; wx = X((r[0] + r[1]) / 2); wy = Y(645)
    Hp[m] = (Hp[m] - top_) * .92 + np.array([wx, wy + .01, -.012])
Hu = np.tile([(PATCH[0] + 64) / AW, (PATCH[1] + 64) / AH], (len(Hp), 1)) + rng.normal(0, .01, (len(Hp), 2))
parts['Hands'] = (Hp, Hu, Hi)

# ------------------------------------------------------------------ normals, write
def normals(P, I):
    N = np.zeros_like(P); fn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    for k in range(3): np.add.at(N, I[:, k], fn)
    key = np.round(P / 1e-5).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); Sm = np.zeros((inv.max() + 1, 3)); np.add.at(Sm, inv, N); N = Sm[inv]
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)
buf = bytearray(); views, accs, meshes, nodes = [], [], [], []
def add(arr, target=None, minmax=False):
    while len(buf) % 4: buf.append(0)
    a = np.ascontiguousarray(arr); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=a.nbytes, **({'target': target} if target else {}))); buf.extend(a.tobytes())
    acc = dict(bufferView=len(views) - 1, componentType=5125 if a.dtype == np.uint32 else 5126, count=len(a), type='SCALAR' if a.ndim == 1 else {2: 'VEC2', 3: 'VEC3'}[a.shape[1]])
    if minmax: acc['min'] = a.min(0).tolist(); acc['max'] = a.max(0).tolist()
    accs.append(acc); return len(accs) - 1
tri = 0
for name in ('Head', 'Hair', 'Shirt', 'Hands', 'Jeans', 'Sneakers'):
    P, U, I = parts[name]; I = np.asarray(I, int); N = normals(P, I); tri += len(I)
    if name == 'Head':                                                           # under the chin / the throat: normals level, not facing the floor (top-lit game: no black band)
        k = (ss(188, 200, PY(P[:, 1])) * ss(240, 228, PY(P[:, 1])))[:, None]; Nl = N.copy(); Nl[:, 1] = np.maximum(Nl[:, 1], .05); Nl /= np.linalg.norm(Nl, axis=1, keepdims=True) + 1e-9
        N = N * (1 - k) + Nl * k; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
        # the face: normals mostly forward, so the photo's own jaw shading shapes it. A top-lit game otherwise darkens the lower cheeks
        # into a ring and washes out the jawline: the face reads round instead of slim
        py_ = PY(P[:, 1]); a = (ss(60, 80, py_) * ss(212, 196, py_) * ss(0, .03, P[:, 2]))[:, None]
        Nf = np.stack([N[:, 0] * .45, np.maximum(N[:, 1], 0) * .4 + .08, np.maximum(N[:, 2], .2) + .6], 1); Nf /= np.linalg.norm(Nf, axis=1, keepdims=True)
        N = N * (1 - a) + Nf * a; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    if name == 'Hair':                                                           # strands that face the floor go near black under the top light
        N[:, 1] = np.maximum(N[:, 1], 0); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    prim = dict(attributes=dict(POSITION=add(P.astype('<f4'), 34962, True), NORMAL=add(N.astype('<f4'), 34962), TEXCOORD_0=add(U.astype('<f4'), 34962)), indices=add(I.astype('<u4').ravel(), 34963), material=1 if name == 'Hair' else 0)
    meshes.append(dict(name='Kimi_' + name, primitives=[prim])); nodes.append(dict(name='Kimi_' + name, mesh=len(meshes) - 1))
ok, png = cv2.imencode('.png', atlas_bgra); png = png.tobytes()
while len(buf) % 4: buf.append(0)
views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(png))); buf.extend(png); nodes.append(dict(name='Kimi', children=list(range(len(meshes)))))
mat = lambda n, extra={}: dict(name=n, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1), extensions=dict(KHR_materials_specular=dict(specularFactor=0)), **extra)
J = dict(asset=dict(version='2.0', generator='build_kimi.py'), scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
         materials=[mat('Kimi_Body'), mat('Kimi_Hair', dict(alphaMode='MASK', alphaCutoff=.5))], textures=[dict(source=0, sampler=0)],
         samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)], images=[dict(bufferView=len(views) - 1, mimeType='image/png')], extensionsUsed=['KHR_materials_specular'])
js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); buf += b'\0' * (-len(buf) % 4)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'wb') as fo: fo.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
cv2.imwrite(OUT.replace('.glb', '_atlas.png'), atlas_bgra)
print(OUT, tri, 'triangles', os.path.getsize(OUT) // 1024, 'KB', ' scale', round(S, 1), 'px/m')
