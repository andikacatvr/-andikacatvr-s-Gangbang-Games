"""Crowd NPC: black hoodie with the hood up (no face, a black void), black gloves, black cargo joggers, tall lace-up combat boots.
Built like the cast (rings fitted to the photo outline row by row, at the cast's 1.70 m and rig proportions), textured by projecting the
front photo, the back filled with the row's own cloth colour. Parts are named so rig_pipeline/rig.py rules apply:
  Hoodie = hood (top > 1.6 m -> head), body (spine) and the two sleeves (arms); Hands; Pants (hip piece + one tube per leg); Boots; Hair (female strand).
usage: build_npc.py NAME_fb.png NAME_mask.png out.glb [atlas_res] [female]      env NPC = mesh prefix (no '_'), default Npc
Work space: x = image right (= the figure's left), f = forward, z = up, all in cm. Frame 1400 x 1920, hood centre x 700, crown y 44, soles y 1868."""
import sys, os, json, struct
import numpy as np, cv2
REF, MASK, OUT = sys.argv[1:4]
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
FEM = len(sys.argv) > 5 and sys.argv[5] == 'female'
PRE = os.environ.get('NPC', 'Npc')
BOT, HCP = 1868, 700.0
PX = 169.85 / (BOT - 44)
Z = lambda py: (BOT - np.asarray(py, float)) * PX
PY = lambda z: BOT - np.asarray(z, float) / PX
A = np.array
rng = np.random.default_rng(11)
img = cv2.cvtColor(cv2.imread(REF), cv2.COLOR_BGR2RGB).astype(np.float32)
mask = cv2.imread(MASK, 0) > 0
H, W = mask.shape
lum = img.mean(2)


def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def tab(x, pts): p = sorted(pts); return np.interp(x, [q[0] for q in p], [q[1] for q in p])
def G(x, c, s): return np.exp(-((x - c) / s) ** 2)
def unit(v): return v / np.linalg.norm(v)
def noise(shape, sx, sy, amp):
    n = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), sigmaX=max(sx, .3), sigmaY=max(sy, .3)); return n / (n.std() + 1e-6) * amp
def runs(y):
    w_ = np.flatnonzero(mask[int(y)])
    if not len(w_): return []
    b = np.flatnonzero(np.diff(w_) > 1); return list(zip(np.r_[w_[0], w_[b + 1]], np.r_[w_[b], w_[-1]]))
def ring(hw, ff, fb, psi, p=2.4, cx=0.0, z=0.0, fc=0.0):
    """superellipse ring; psi=0 front, +90deg = +x"""
    c, s = np.cos(psi), np.sin(psi); e = 2 / p; fm = (ff + fb) / 2
    x = cx + hw * np.sign(s) * np.abs(s) ** e; f = fc + fm + (ff - fm) * np.sign(c) * np.abs(c) ** e
    return np.stack([x, f, np.broadcast_to(z, x.shape)], -1).astype(float)


# ------------------------------------------------------------------ grids (same as the cast builders)
class Grid:
    def __init__(s, part, P, rect, paint, inward=False, group=0, mat=0):
        s.part, s.P, s.rect, s.paint, s.inward, s.group, s.mat = part, np.asarray(P, float), rect, paint, inward, group, mat
        d = np.linalg.norm(np.diff(s.P, axis=1), axis=2).mean(0); s.U = np.r_[0, np.cumsum(d)] / max(d.sum(), 1e-9)
        d = np.linalg.norm(np.diff(s.P, axis=0), axis=2).mean(1); s.V = np.r_[0, np.cumsum(d)] / max(d.sum(), 1e-9)
    def faces(s):
        r, c = s.P.shape[:2]; i = np.arange(r * c).reshape(r, c)
        a, b, d, e = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        T = np.concatenate([np.c_[a, b, d], np.c_[a, d, e]]); V = s.P.reshape(-1, 3)
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); ok = np.linalg.norm(n, axis=1) > 1e-5; T, n = T[ok], n[ok]
        cen = s.P.mean(1)[T[:, 0] // c]; o = (n * (V[T].mean(1) - cen)).sum()
        if (o < 0) != s.inward: T = T[:, ::-1]
        return T
    def uv(s, pad=2.5):
        x0, y0, x1, y1 = s.rect; u = x0 + pad + s.U * (x1 - x0 - 2 * pad); v = y0 + pad + s.V * (y1 - y0 - 2 * pad); r, c = s.P.shape[:2]
        return np.stack([np.tile(u, (r, 1)), np.tile(v[:, None], (1, c))], 2) / 1024
    def dense(s, res, pad=2.5):
        k = res / 1024; x0, y0, x1, y1 = [int(round(q * k)) for q in s.rect]; p = pad * k
        tu = np.clip((np.arange(x1 - x0) + .5 - p) / (x1 - x0 - 2 * p), 0, 1); tv = np.clip((np.arange(y1 - y0) + .5 - p) / (y1 - y0 - 2 * p), 0, 1)
        ci = np.clip(np.searchsorted(s.U, tu, 'right') - 1, 0, len(s.U) - 2); ri = np.clip(np.searchsorted(s.V, tv, 'right') - 1, 0, len(s.V) - 2)
        fu = ((tu - s.U[ci]) / np.maximum(s.U[ci + 1] - s.U[ci], 1e-9))[None, :, None]; fv = ((tv - s.V[ri]) / np.maximum(s.V[ri + 1] - s.V[ri], 1e-9))[:, None, None]
        g = lambda a, b: s.P[a][:, b]
        Q = (g(ri, ci) * (1 - fu) + g(ri, ci + 1) * fu) * (1 - fv) + (g(ri + 1, ci) * (1 - fu) + g(ri + 1, ci + 1) * fu) * fv
        uu, vv = np.meshgrid(tu, tv)
        return (x0, y0, x1, y1), dict(P=Q, x=Q[..., 0], f=Q[..., 1], z=Q[..., 2], py=PY(Q[..., 2]), u=uu, v=vv, grid=s)
grids = []
def add(*a, **k): grids.append(Grid(*a, **k)); return grids[-1]


# ------------------------------------------------------------------ image layers
def fill(valid, src, soft=2.0):
    _, lab = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.nonzero(valid); lut = np.zeros((lab.max() + 1, 3), np.float32); lut[lab[yy, xx]] = src[yy, xx]
    return np.where(valid[..., None], src, cv2.GaussianBlur(lut[lab], (0, 0), soft * 3)).astype(np.float32)
def sample(L, px, py):
    px, py = np.broadcast_arrays(np.asarray(px, np.float32), np.asarray(py, np.float32))
    return cv2.remap(L, px.copy(), py.copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
me = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
FRONT = fill(me, img)
cloth = me & (lum > 14)                                                          # no void / glove pixels in the back colour
rowc = A([np.median(img[y, cloth[y]], 0) if cloth[y].sum() > 6 else [0, 0, 0] for y in range(H)], np.float32)
ok = rowc.sum(1) > 0; rowc = np.stack([np.interp(np.arange(H), np.flatnonzero(ok), rowc[ok, j]) for j in range(3)], -1)
rowc = cv2.GaussianBlur(rowc.reshape(-1, 1, 3), (1, 0), sigmaX=1, sigmaY=9).reshape(-1, 3)
back_at = lambda py: np.stack([np.interp(py, np.arange(H), rowc[:, j]) for j in range(3)], -1)
VOID = cv2.GaussianBlur(((lum < 13) & me & (np.abs(np.arange(W) - HCP)[None] < 110) & (np.arange(H)[:, None] < 350)).astype(np.float32), (0, 0), 2.5)
print('cloth colour chest', rowc[500].round(1), 'pants', rowc[1300].round(1), 'boots', rowc[1800].round(1))


def proj(back_shade=.9, fold=.10):
    """texel colour = the front photo where the surface faces the camera, the row's cloth colour (with soft folds) where it faces away"""
    def fn(d):
        P = d['P']; c = P.mean(1, keepdims=True)
        du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0); n = np.cross(du, dv)
        n = n * np.sign((n * (P - c)).sum(-1, keepdims=True) + 1e-9); n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
        wf = ss(-.30, .30, n[..., 1])[..., None]
        fr = sample(FRONT, HCP + d['x'] / PX, d['py'])
        sh = d['x'].shape; k = RES / 1024
        bk = back_at(np.clip(d['py'], 0, H - 1)) * back_shade * (1 + .45 * fold * noise(sh, 5 * k, 16 * k, 1) + .35 * fold * noise(sh, 12 * k, 7 * k, 1))[..., None]
        return fr * wf + bk * (1 - wf)
    return fn


# ================================================================== HOOD (hood up, deep black opening where the face would be)
PSIH = np.linspace(-np.pi, np.pi, 41)
HR = [44, 52, 64, 80, 98, 120, 145, 170, 195, 220, 245, 270, 295, 318, 338, 352, 364]
def hood_hw(py):
    r = [q for q in runs(py) if q[0] < HCP < q[1]]
    return ((r[0][1] - r[0][0]) / 2 * PX) if r and py < 320 else float(tab(py, [(318, 10.0), (338, 11.4), (352, 12.8), (364, 14.2)]))
HF = [(44, (0, -1.5)), (52, (2.0, -4.0)), (64, (4.6, -7.0)), (80, (6.8, -9.4)), (98, (8.4, -11.0)), (120, (9.4, -12.0)), (145, (10.0, -12.6)), (195, (10.4, -13.0)),
      (245, (10.4, -13.0)), (295, (10.0, -12.6)), (318, (9.4, -12.2)), (338, (8.0, -11.8)), (352, (7.0, -11.4)), (364, (6.8, -11.2))]
hood = []
for py in HR:
    hw = max(hood_hw(py), .05); ff, fb = float(tab(py, [(a, b[0]) for a, b in HF])), float(tab(py, [(a, b[1]) for a, b in HF]))
    hood.append(ring(hw, ff, fb, PSIH, 2.2, 0, Z(py)))
hood = A(hood)
px, pyy = HCP + hood[..., 0] / PX, PY(hood[..., 2]); vw = sample(np.repeat(VOID[..., None], 3, 2), px, pyy)[..., 0]
front = ss(0, 4, hood[..., 1])
hood[..., 1] -= 5.5 * np.clip(vw * 1.25, 0, 1) * front                         # the opening is recessed: from the side it reads as a hole, not a black mask
add('Hoodie', hood, (0, 0, 384, 352), proj(.92, .08))

# ================================================================== HOODIE BODY
PSIT = np.linspace(-np.pi, np.pi, 33)
def mask_hw(py):
    r = [q for q in runs(py) if q[0] < HCP < q[1]]; return (r[0][1] - r[0][0]) / 2 * PX + .2
HW620 = mask_hw(620)
def body_hw(py):
    if py < 620:                                                                  # shoulders/chest hidden behind the arms in the photo: table, eased into the measured waist
        t = float(tab(py, [(330, 8.5), (345, 10.5), (362, 13.0), (378, 15.2), (398, 17.2), (420, 18.5), (460, 19.2), (520, 19.0), (600, 18.6), (620, 18.4)]))
        return t + (HW620 - 18.4) * ss(400, 620, py)
    return mask_hw(py)
BUST = 1.4 if FEM else 0.0
BFF = [(330, 4.0), (360, 6.5), (400, 9.0), (460, 11.2 + BUST * .6), (520, 11.8 + BUST), (580, 11.4 + BUST * .5), (660, 10.6), (760, 10.8), (860, 10.8), (935, 10.4)]
BFB = [(330, -7.0), (360, -9.0), (400, -10.6), (460, -11.2), (600, -10.6), (760, -10.4), (860, -10.6), (935, -10.6)]
TR = [330, 345, 362, 378, 398, 420, 460, 520, 600, 660, 720, 780, 840, 890, 912, 926, 932]
body = []
for py in TR:
    g = .35 if 900 < py < 931 else 0.0                                             # ribbed hem band stands out a little
    body.append(ring(body_hw(py) + g, float(tab(py, BFF)) + g, float(tab(py, BFB)) - g, PSIT, 2.3, 0, Z(py)))
e = body[-1]; m = e.mean(0); body.append(m + (e - m) * .82 + A([0, 0, .4]))       # hem turns inward (no see-through to the inside)
add('Hoodie', A(body), (0, 352, 640, 672), proj(.9, .10))

# ================================================================== SLEEVES (straight A-pose tubes measured on the photo) + gloves
def glove_start(sg, line):
    for py in range(760, 1000, 4):
        x = HCP + sg * line(py) / PX; xs = np.arange(int(x) - 6, int(x) + 7)
        if (lum[py, np.clip(xs, 0, W - 1)] < 11).mean() > .7: return py
    return 900
ARMS = {}
for sg in (-1, 1):
    C, Wd = [], []
    for py in range(640, 900, 20):
        r = runs(py); q = r[0] if sg < 0 else r[-1]
        if (q[0] < HCP < q[1]) or len(r) < 3: continue
        C.append(((q[0] + q[1]) / 2 - HCP) * PX * sg); Wd.append((q[1] - q[0]) * PX)
    pys = np.arange(640, 640 + 20 * len(C), 20)[:len(C)]; k, b = np.polyfit(pys, C, 1); line = lambda py, k=k, b=b: k * np.asarray(py, float) + b
    cuff = glove_start(sg, line); r0 = np.median(Wd) / 2 * np.cos(np.arctan(abs(k) / PX))       # horizontal run -> tube diameter (the arm leans out)
    ARMS[sg] = dict(line=line, k=k, cuff=cuff, r=r0); print('arm', sg, 'slope', round(k / PX, 3), 'cuff py', cuff, 'radius', round(r0, 2))
def sleeve(sg):
    a = ARMS[sg]; top = A([sg * 10.5, -1.0, float(Z(392))]); end = A([sg * float(a['line'](a['cuff'])), -1.2, float(Z(a['cuff']))])
    T = unit(end - top); L = np.linalg.norm(end - top); e2 = unit(A([0, 1., 0]) - T * T[1]); e1 = np.cross(T, e2)
    if e1[0] * sg < 0: e1 = -e1
    an = np.linspace(0, 2 * np.pi, 13) + np.pi; rows = []
    for t, rs in [(0, 1.22), (.07, 1.16), (.16, 1.06), (.3, 1.0), (.46, .98), (.62, .96), (.76, .93), (.86, .90), (.88, .78), (.95, .74), (1.0, .74), (1.0, .50)]:
        c = top + T * L * t - (T * .9 if t == 1.0 and rs < .6 else 0); r = a['r'] * rs; w = 1 + .03 * np.sin(an * 3 + t * 9); w[-1] = w[0]
        rows.append(c + (np.cos(an) * r * w)[:, None] * e1 + (np.sin(an) * r * 1.05 * w)[:, None] * e2)
    return A(rows), (end, T)
GLOVE = A([22, 22, 24.])
def paint_glove(kind):
    def fn(d):
        u, v = d['u'], d['v']; k = RES / 1024; c = GLOVE + noise(u.shape, 3 * k, 3 * k, 1.6)[..., None]
        if kind == 'finger': s = -5 * (G(v, .36, .025) + G(v, .66, .02)) + 6 * G(u, .5, .2) * ss(.2, .9, v)
        else: s = 7 * sum(G(v, .9, .04) * G(u, q, .04) for q in (.37, .46, .55, .64)) + 4 * G(u, .5, .25)
        return c + s[..., None]
    return fn
def tube(pts, rad, n, upv):
    rows = []
    for i, p in enumerate(pts):
        T = unit(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]); e2 = unit(upv - T * (upv @ T)); e1 = np.cross(T, e2); a = np.linspace(0, 2 * np.pi, n + 1)
        rows.append(p + (np.cos(a) * rad[i])[:, None] * e2 + (np.sin(a) * rad[i])[:, None] * e1)
    rows.append(np.tile(pts[-1] + unit(pts[-1] - pts[-2]) * rad[-1] * .45, (n + 1, 1))); return A(rows)
def hand(sg, C, T, idx):
    """palm + 4 fingers + thumb (same build as the cast so rig.py finds wrist, knuckles and thumb), hanging along the arm"""
    o = C + T * .2; med = A([-sg * 1., 0, 0]); u = unit(T * .85 + A([0, 0, -1.]) * .15)
    w = A([0, 1, 0]) * .86 + med * .50; w = unit(w - u * (w @ u)); n = np.cross(u, w)
    if n @ med < 0: n = -n
    ph = lambda a, b, c: o + (u * a + w * b + n * c)
    P = []; t = np.linspace(0, 2 * np.pi, 9)
    for a, hw, th, cn in [(-2.2, 1.9, 1.6, 0), (.3, 2.3, 1.7, 0), (2.6, 2.9, 1.6, .1), (5.2, 3.4, 1.45, .12), (7.6, 3.55, 1.15, .05), (8.5, 3.2, .75, 0)]:
        P.append([ph(a - .7 * (a > 7) * max(0, -np.sin(q)), hw * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, cn + th * np.cos(q)) for q in t])
    P.append([ph(8.6, 0, 0)] * 9); add('Hands', P, (768, 280, 864, 352), paint_glove('palm'), group=idx)
    for j, (b, a0, L, r, curl, spr) in enumerate([(2.55, 7.7, 6.4, .80, (10, 16, 12), 5), (.85, 8.0, 7.1, .83, (12, 18, 14), 1), (-.8, 7.8, 6.6, .79, (14, 22, 16), -3), (-2.35, 7.0, 5.3, .70, (18, 26, 18), -8)]):
        p = ph(a0 - .6, b, .05); pts = [p]; th = 0; d0 = u * np.cos(np.radians(spr)) + w * np.sin(np.radians(spr))
        for seg, cu_ in zip((.46, .30, .24), curl): th += np.radians(cu_); p = p + (d0 * np.cos(th) + n * np.sin(th)) * L * seg; pts.append(p)
        add('Hands', tube(pts, A([1.06, 1, .9, .72]) * r, 5, n), (864, 280, 960, 352), paint_glove('finger'), group=idx + 1 + j)
    d1, d2, d3 = unit(u * .72 + w * .62 + n * .30), unit(u * .86 + w * .36 + n * .36), unit(u * .93 + w * .12 + n * .34)
    b0 = ph(1.6, 1.7, .7); p1 = b0 + d1 * 3.3; p2 = p1 + d2 * 2.5; p3 = p2 + d3 * 1.85
    add('Hands', tube([b0, p1, p2, p3], A([1.35, 1.05, .9, .68]), 5, unit(n - w * .35)), (864, 280, 960, 352), paint_glove('finger'), group=idx + 6)
for i, sg in enumerate((-1, 1)):
    S, (end, T) = sleeve(sg); add('Hoodie', S, (640 + 192 * i, 352, 832 + 192 * i, 672), proj(.88, .12), group=10 + i)
    hand(sg, end, T, 20 + 10 * i)

# ================================================================== PANTS: black cargo joggers (hip piece + one tube per leg, cuffs bunched on the boots)
PSIJ = np.linspace(-np.pi, np.pi, 33)
hip_hw = lambda py: float(tab(py, [(925, 17.4), (960, 17.8), (1000, 18.2), (1040, 18.4), (1075, 18.2), (1095, 17.6)]))
PFF = [(925, 9.6), (1000, 9.8), (1060, 9.4), (1095, 8.6)]; PFB = [(925, -10.6), (1000, -11.6), (1060, -12.0), (1095, -11.2)]
pel = A([ring(hip_hw(py), float(tab(py, PFF)), float(tab(py, PFB)), PSIJ, 2.3, 0, Z(py)) for py in (925, 960, 1000, 1040, 1075, 1095)])
add('Pants', pel, (0, 672, 384, 848), proj(.9, .10), group=1)
e = pel[-1]; m = e.mean(0)
add('Pants', A([e, m + (e - m) * .7 + A([0, 0, 2.5]), np.tile(m + A([0, 0, 5.0]), (len(e), 1))]), (960, 280, 1024, 352), lambda d: np.broadcast_to(A([16, 16, 17.]), d['P'].shape), inward=True, group=2)
LY = [1085, 1110, 1160, 1220, 1280, 1340, 1400, 1460, 1520, 1570, 1600, 1625, 1645]
def leg_row(sg, py):
    r = [q for q in runs(min(py, 1590)) if ((q[0] + q[1]) / 2 - HCP) * sg > 0 and q[1] - q[0] > 60]
    if py < 1110 or not r: r = [q for q in runs(1110) if ((q[0] + q[1]) / 2 - HCP) * sg > 0]
    q = r[0] if sg < 0 else r[-1]; cx = ((q[0] + q[1]) / 2 - HCP) * PX; hw = (q[1] - q[0]) / 2 * PX
    if py < 1100: hw -= .8                                                         # top ring hidden in the hip piece
    if py >= 1600: hw = float(tab(py, [(1600, 6.0), (1625, 6.3), (1645, 5.6)]))       # jogger cuff bunched over the boot shaft
    fc = float(tab(py, [(1085, 0), (1300, .6), (1500, -.6), (1645, -2.4)]))
    return ring(hw, fc + hw * .92, fc - hw * 1.0, PSIJ[::2], 2.2, cx, Z(py))
for i, sg in enumerate((-1, 1)):
    Lg = A([leg_row(sg, py) for py in LY]); add('Pants', Lg, (768 + 128 * i, 672, 896 + 128 * i, 1024), proj(.88, .14), group=3 + i)

# ================================================================== BOOTS: tall lace-up combat boots, lug sole
FT = [(-9.6, 3.2, 0, 14.0), (-9.1, 4.0, 0, 21.5), (-7.4, 4.6, 0, 25.0), (-4.5, 4.9, 0, 25.6), (-1.5, 4.8, 0, 25.6), (1.4, 4.7, 0, 24.6), (3.4, 4.8, 0, 20.5), (5.4, 5.0, 0, 15.0),
      (7.6, 5.1, 0, 11.6), (10.0, 5.2, 0, 9.8), (12.6, 5.1, 0, 8.6), (14.6, 4.8, .15, 7.4), (16.1, 4.1, .45, 6.2), (17.1, 2.9, .9, 5.0), (17.6, 1.6, 1.4, 4.0)]
SO = 3.0
R_ = []
for f_, w_, b, t in FT:
    h = [(0, b), (w_ * .97, b), (w_ * 1.06, b + .45 * SO), (w_ * 1.06, b + SO), (w_ * .95, b + SO + (t - b - SO) * .5), (w_ * .62, b + (t - b) * .95), (0, t)]
    R_.append([(x_, f_, z_) for x_, z_ in h] + [(-x_, f_, z_) for x_, z_ in h[-2::-1]])
R_ = A(R_, float); e0 = R_[0].copy(); e0[:, 0] = 0; e0[:, 2] = 6.0; e1 = R_[-1].copy(); e1[:, 0] = 0; e1[:, 2] = 2.4; FOOT = np.concatenate([e0[None], R_, e1[None]])
def paint_boot(sg, xc, a):
    pr = proj(.85, .10)
    def fn(d):
        c = pr(d); x, f, z = d['x'], d['f'], d['z']; lx = (x - sg * xc) * np.cos(a) - f * np.sin(a) * sg; lf = (x - sg * xc) * np.sin(a) * sg + f * np.cos(a)
        sole = z < SO; c = np.where(sole[..., None], A([20, 20, 21.]) + noise(z.shape, 2, 1, 2)[..., None], c)
        lug = sole & (np.mod(lf + 40, 2.2) < .7) & (z < 1.2); c = np.where(lug[..., None], c * .6, c)
        c = c * (1 - .35 * G(z, SO, .15))[..., None]
        return c
    return fn
for i, sg in enumerate((-1, 1)):
    r = [q for q in runs(1840) if ((q[0] + q[1]) / 2 - HCP) * sg > 0]; q = r[0] if sg < 0 else r[-1]; xc = abs((q[0] + q[1]) / 2 - HCP) * PX - .8
    a = np.radians(9 * sg); x_, f_ = FOOT[..., 0], FOOT[..., 1]
    P = np.stack([x_ * np.cos(a) + f_ * np.sin(a) + sg * xc, -x_ * np.sin(a) + f_ * np.cos(a) + .6, FOOT[..., 2]], -1)
    add('Boots', P, (192 * i, 848, 192 + 192 * i, 1024), paint_boot(sg, xc, a), group=4 + i)

# ================================================================== HAIR (female): one black strand falling out of the hood on her left
if FEM:
    dark = (lum < 12) & me & (np.arange(W)[None] > HCP + 45)
    pts = []
    for py in range(336, 480, 12):
        xs = np.flatnonzero(dark[py, int(HCP + 45):int(HCP + 140)]) + HCP + 45
        if len(xs) > 2: pts.append((py, xs.mean(), max(xs.max() - xs.min(), 8)))
    if len(pts) >= 3:
        rows = []
        for py, xm, wd in pts:
            x0 = (xm - HCP) * PX; ww = min(wd * PX, 2.6) / 2; ffr = float(tab(py, BFF)) * .9 + .9 if py > 360 else 8.0
            rows.append([(x0 - ww, ffr, float(Z(py))), (x0, ffr + .35, float(Z(py))), (x0 + ww, ffr, float(Z(py)))])
        rows = A(rows); rows[-1, :, 0] = rows[-1, 1, 0]
        add('Hair', rows, (384, 0, 448, 352), lambda d: A([13, 12, 12.]) + noise(d['x'].shape, .5, 8, 3)[..., None] + 0 * d['P'], group=1)
        print('hair strand rows', len(rows))

# ------------------------------------------------------------------ bake
atlas = np.zeros((RES, RES, 4), np.float32); atlas[..., :3] = 20; atlas[..., 3] = 255; done = set()
for g in grids:
    if g.rect in done: continue
    done.add(g.rect); (x0, y0, x1, y1), d = g.dense(RES); c = np.asarray(g.paint(d), np.float32); atlas[y0:y1, x0:x1, :3] = c[..., :3]
atlas = np.clip(atlas, 0, 255).astype(np.uint8); png = OUT.replace('.glb', '_texture.png'); cv2.imwrite(png, cv2.cvtColor(atlas, cv2.COLOR_RGBA2BGRA))

# ------------------------------------------------------------------ glb
buf = bytearray(); views, accs, meshes, nodes = [], [], [], []; total = 0
def push(a, target, typ, ct, mm=False):
    while len(buf) % 4: buf.append(0)
    views.append(dict(buffer=0, byteOffset=len(buf), byteLength=a.nbytes, target=target)); buf.extend(a.tobytes())
    ac = dict(bufferView=len(views) - 1, componentType=ct, count=a.size if typ == 'SCALAR' else len(a), type=typ)
    if mm: ac['min'], ac['max'] = a.min(0).tolist(), a.max(0).tolist()
    accs.append(ac); return len(accs) - 1
for name in ['Hoodie', 'Hair', 'Hands', 'Pants', 'Boots']:
    gs = [g for g in grids if g.part == name]
    if not gs: continue
    Ps, UVs, Ts, Ks, n0 = [], [], [], [], 0
    for g in gs:
        P = g.P.reshape(-1, 3); Ps.append(P); UVs.append(g.uv().reshape(-1, 2)); Ts.append(g.faces() + n0); Ks.append(np.full(len(P), g.group)); n0 += len(P)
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
    meshes.append(dict(name=PRE + '_' + name, primitives=[dict(attributes=at, indices=push(np.ascontiguousarray(T.astype('<u2')).ravel(), 34963, 'SCALAR', 5123), material=0)]))
    nodes.append(dict(name=PRE + '_' + name, mesh=len(meshes) - 1)); print('%-7s %5d tris' % (name, len(T)))
while len(buf) % 4: buf.append(0)
raw = open(png, 'rb').read(); views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(raw))); buf.extend(raw)
while len(buf) % 4: buf.append(0)
nodes.append(dict(name=PRE + '_NPC', children=list(range(len(nodes)))))
js = dict(asset=dict(version='2.0', generator='build_npc'), extensionsUsed=['KHR_materials_specular'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])],
          nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(buf))],
          materials=[dict(name=PRE + '_Body', doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1), extensions=dict(KHR_materials_specular=dict(specularFactor=0)))],
          textures=[dict(source=0, sampler=0)], images=[dict(bufferView=len(views) - 1, mimeType='image/png')], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)])
j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh:
    fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', total, 'tris', RES, 'px atlas')
