"""Storm-drain pit fight map (PS2/PS3 style): a sunken concrete basin inside a brick chamber, trash and puddles on the floor,
and a 24 s flood loop: outflow pipes gush, the water climbs to knee height, then drains away.
usage: build_sewer.py out.glb
Work space in metres: x = along the pit, y = depth (camera side negative), z = up, pit floor = 0.
glTF: X = x, Y = z, Z = -y; the fight area (glTF Z .32..6.75, X +-9.3) is the same as on the subway map."""
import sys, json, struct, io
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
OUT = sys.argv[1]; A = np.array; rng = np.random.default_rng(7)
FB, FI = 'C:/Windows/Fonts/arialbd.ttf', 'C:/Windows/Fonts/impact.ttf'
font = lambda s, f=FB: ImageFont.truetype(f, s)
CY = -3.6                                   # pit centre (depth)
PHX, PHY, PCH, PD = 10.5, 4.6, 1.8, 1.8     # pit half size, corner chamfer, depth (= walkway height)
HCY, HHX, HHY, HCH, HZ = -5.0, 16.0, 11.0, 3.5, 10.0   # chamber
KNEE = .48

# ================================================================== TEXTURES
def wn(h, w, s, amp=1.0):
    n = rng.normal(0, 1, (h, w)).astype(np.float32); p = int(min(4 * s + 2, min(h, w))); n = cv2.copyMakeBorder(n, p, p, p, p, cv2.BORDER_WRAP); n = cv2.GaussianBlur(n, (0, 0), s)[p:-p, p:-p]; return n / n.std() * amp
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def dirt(c, amt=1.0):
    h, w = c.shape[:2]; n = wn(h, w, w / 14) + .6 * wn(h, w, w / 45) + .35 * wn(h, w, 2); return c * (1 - amt * .035 * n - amt * .07 * ss(.9, 2.6, n))[..., None] + wn(h, w, .8, 3 * amt)[..., None]
def solid(h, w, c): return np.ones((h, w, 3), np.float32) * A(c, np.float32)
def grid(c, dx, dy, w, col, brick=False):
    h, W = c.shape[:2]; yy, xx = np.mgrid[0:h, 0:W]; row = yy // dy; ox = (row % 2) * (dx // 2) if brick else 0
    m = ((xx + ox) % dx < w) | (yy % dy < w); tone = np.random.default_rng(2).normal(1, .05, (h // dy + 1, W // dx + 2)); c = c * tone[row, ((xx + ox) // dx) % (W // dx)][..., None]
    hi = (((xx + ox) % dx < w + 2) | (yy % dy < w + 2)) & ~m; c[hi] *= 1.08; c[m] = A(col); return c
def streaks(h, w, k=1.0, s=2.5):
    """vertical run-down stains, strongest at the top"""
    v = wn(1, w, s) + .6 * wn(1, w, s * 4); return (ss(.6, 2.0, v) * k)[0][None, :] * (.4 + .6 * np.linspace(1, 0, h)[:, None] ** .6)
TEX = {}
def T_pfloor():
    N = 1024; c = grid(solid(N, N, (98, 99, 88)), 512, 512, 3, (40, 40, 36)); c = dirt(c, 2.2); c *= (1 - .10 * ss(0, 2, wn(N, N, 60)))[..., None]
    p = wn(N, N, 46) + .55 * wn(N, N, 14); m = ss(1.0, 1.25, p)[..., None]; rim = (ss(.75, 1.0, p) - m[..., 0])[..., None]
    c = c * (1 - rim * .25) + A([88, 80, 60.]) * rim * .25
    sky = ss(1.4, 2.4, wn(N, N, 5) + .5 * wn(N, N, 22))[..., None]; c = c * (1 - m) + (A([36, 46, 38.]) * (1 + .15 * wn(N, N, 9))[..., None] + sky * A([70, 80, 76.])) * m
    for _ in range(150):
        x, y = rng.integers(0, N, 2); r = int(rng.integers(3, 8)); col = A([(120, 72, 30), (96, 70, 36), (140, 98, 40)][rng.integers(0, 3)], float) * rng.uniform(.6, 1)
        cv2.ellipse(c, (int(x), int(y)), (r, r // 2 + 1), float(rng.uniform(0, 180)), 0, 360, col.tolist(), -1, cv2.LINE_AA)
    for _ in range(14):
        p0 = rng.integers(0, N, 2).astype(float); d = rng.normal(0, 1, 2); pts = [p0]
        for _ in range(9): d = d + rng.normal(0, .6, 2); pts.append(pts[-1] + d / np.linalg.norm(d) * rng.uniform(10, 26))
        cv2.polylines(c, [np.int32(pts)], False, (44, 44, 40), 1, cv2.LINE_AA)
    return c
def T_pwall():                                                                    # 4 m wide x 1.8 m high, row 0 = top of the wall
    H, W = 512, 512; c = dirt(solid(H, W, (116, 113, 102)), 1.6); yy = np.arange(H)[:, None]; z = (1 - yy / H) * 1.8
    c[(yy % 85) < 2 + 0 * np.arange(W)[None]] *= .82; c *= (1 - .45 * streaks(H, W, 1, 2))[..., None]
    edge = .55 + .05 * wn(1, W, 3)[0][None] + .03 * wn(1, W, 1)[0][None]; sl = ss(edge, edge - .12, z)[..., None]
    c = c * (1 - sl * .8) + A([58, 72, 44.]) * (1 + .25 * wn(H, W, 3))[..., None] * sl * .8; c *= (1 - .35 * np.exp(-((z - edge) / .025) ** 2))[..., None]
    c *= (.72 + .28 * ss(0, .25, z))[..., None]; return c
def T_brick():
    c = grid(solid(512, 512, (128, 110, 92)), 52, 18, 3, (74, 68, 60), True); c = dirt(c, 1.8); c *= (1 - .38 * streaks(512, 512, 1, 3))[..., None]
    e = ss(1.2, 2.2, wn(512, 512, 10))[..., None]; return c * (1 - e * .25) + A([170, 168, 156.]) * e * .25
def T_walk():
    c = grid(solid(512, 512, (114, 112, 104)), 256, 256, 3, (60, 58, 54)); c = dirt(c, 1.8); o = ss(1.4, 2.4, wn(512, 512, 18))[..., None]; return c * (1 - .4 * o) + A([40, 38, 36.]) * .4 * o
def T_conc(): return dirt(solid(512, 512, (100, 98, 92)), 2.2)
def T_paint():
    c = dirt(solid(256, 256, (70, 82, 74)), 1.5); r = ss(1.3, 1.8, wn(256, 256, 7) + .6 * wn(256, 256, 2))[..., None]; return c * (1 - r) + A([118, 62, 32.]) * (1 + .15 * wn(256, 256, 2))[..., None] * r
def T_hazard():
    yy, xx = np.mgrid[0:256, 0:256]; m = ((xx + yy) // 64) % 2 == 0; c = np.where(m[..., None], A([214, 168, 30.]), A([26, 24, 22.])).astype(np.float32); return dirt(c, 2.4)
def T_water():
    c = solid(512, 512, (64, 72, 44)) * (1 + .12 * wn(512, 512, 30) + .08 * wn(512, 512, 6))[..., None]; r = np.abs(wn(512, 512, 5)); c += (ss(.0, .1, .1 - r) * 70)[..., None] * A([.85, 1, .9]); f = ss(1.6, 2.4, wn(512, 512, 8)); c = c * (1 - .5 * f[..., None]) + 150 * .5 * f[..., None]; return c
def T_fence():
    N = 256; im = np.zeros((N, N, 4), np.float32); yy, xx = np.mgrid[0:N, 0:N]
    for a, b in ((xx + yy, 1), (xx - yy + N, 1)):
        d = np.abs(((a + 16) % 32) - 16); w = d < 1.6; im[w, :3] = (172, 174, 168); im[w, 3] = 255; im[(d >= 1.6) & (d < 2.4), :3] = (90, 92, 90); im[(d >= 1.6) & (d < 2.4), 3] = 255
    return im
def T_gush():
    H, W = 256, 128; v = wn(1, W, 2)[0] + .5 * wn(1, W, .7)[0]; a = np.clip(.55 + .3 * v[None, :] + .15 * wn(H, W, 3), 0, 1); a *= ss(0, 10, np.arange(W))[None] * ss(W, W - 10, np.arange(W))[None]
    c = np.zeros((H, W, 4), np.float32); c[..., :3] = A([188, 204, 184.]) * (.85 + .3 * a[..., None]); c[..., 3] = a * 235; return c
R = {}
def T_atlas():
    im = Image.new('RGBA', (1024, 1024), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    def put(n, r, c, al=None):
        R[n] = r; x0, y0, x1, y1 = r; c = np.clip(c, 0, 255).astype(np.uint8); a = np.full(c.shape[:2], 255, np.uint8) if al is None else np.clip(al, 0, 255).astype(np.uint8); im.paste(Image.fromarray(np.dstack([c, a])), (x0, y0))
    def bag(col):
        c = solid(256, 256, col); cr = np.abs(wn(256, 256, 3)) < .12; c[cr] = c[cr] * 2.4 + 18; c *= (1 + .25 * wn(256, 256, 14))[..., None]; return c
    put('bag', (0, 0, 256, 256), bag((22, 24, 27))); put('bag2', (256, 0, 512, 256), bag((30, 46, 32)))
    c = solid(256, 256, (152, 114, 72)) * (1 + .03 * np.sin(np.arange(256) / 2.2))[None, :, None]; c[110:146] = (176, 156, 116); c = dirt(c, 2)
    j = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)); q = ImageDraw.Draw(j); q.text((128, 60), 'THIS SIDE UP', font=font(20), fill=(40, 30, 22), anchor='mm'); [q.polygon([(x, 200), (x + 14, 176), (x + 28, 200)], fill=(40, 30, 22)) for x in (60, 114, 168)]; put('card', (512, 0, 768, 256), A(j))
    c = solid(128, 256, (30, 30, 32)); xx = np.arange(256); c[:, (xx // 16) % 2 == 0] *= .55; c[60:68] *= .4; put('tire', (768, 0, 1024, 128), dirt(c, 1)); c = solid(128, 256, (34, 34, 36)); c[20:26] = 46; c[100:106] = 46; put('tireside', (768, 128, 1024, 256), dirt(c, 1))
    c = solid(128, 256, (196, 30, 36)); c[50:80] = (236, 232, 224); c[:10] = c[-10:] = (170, 172, 176); c[:, :8] *= .6; put('can', (0, 256, 256, 384), c)
    j = Image.new('RGB', (256, 128), (204, 200, 184)); q = ImageDraw.Draw(j); q.text((10, 8), 'METRO DAILY', font=font(22), fill=(30, 30, 30)); q.rectangle((10, 40, 100, 116), fill=(110, 110, 104))
    for y in range(40, 120, 7): q.line((110, y, 246, y), fill=(120, 120, 116), width=3)
    put('paper', (256, 256, 512, 384), dirt(A(j).astype(np.float32), 1.5)); put('paper2', (512, 256, 640, 384), solid(128, 128, (216, 214, 206)) * (1 + .12 * wn(128, 128, 4))[..., None])
    c = solid(128, 128, (226, 224, 214)); c[:16] = (150, 120, 80); put('cup', (640, 256, 768, 384), dirt(c, 1))
    yy, xx = np.mgrid[0:256, 0:256]; r = np.hypot(xx - 128, yy - 128); c = solid(256, 256, (54, 54, 50)); c[(np.abs(xx - 128) < 92) & ((yy % 22) < 9) & (r < 100)] = (8, 8, 8); c[(r > 104) & (r < 124)] *= 1.3; put('drain', (0, 384, 256, 640), dirt(c, 1.5), (r < 125) * 255)
    a_ = np.arctan2(yy - 128, xx - 128); c = solid(256, 256, (70, 76, 72)); c[(r < 108) & ((yy % 14) < 7)] = (10, 10, 10); c[(r < 108) & (np.abs(np.sin(a_ * 3)) < .06)] = (74, 80, 76); c[(r > 108)] *= 1.2; put('vent', (256, 384, 512, 640), dirt(c, 1.5), (r < 126) * 255)
    yy, xx = np.mgrid[0:128, 0:128]; r = np.hypot(xx - 64, yy - 64) / 62; put('glow', (512, 384, 640, 512), solid(128, 128, (255, 250, 232)) * (1 - .25 * r[..., None]), (r < 1) * 255)
    j = Image.new('RGB', (384, 256), (226, 186, 30)); q = ImageDraw.Draw(j); q.rectangle((6, 6, 377, 249), outline=(20, 20, 20), width=10); q.polygon([(70, 40), (124, 136), (16, 136)], outline=(20, 20, 20), width=8)
    for k in range(3): q.arc((30 + k * 26, 96, 58 + k * 26, 120), 180, 360, fill=(20, 20, 20), width=5)
    q.text((250, 62), 'DANGER!', font=font(58, FI), fill=(20, 20, 20), anchor='mm'); q.text((192, 192), 'WATER MAY RISE\nWITHOUT WARNING', font=font(34), fill=(20, 20, 20), anchor='mm', align='center'); put('warn', (640, 384, 1024, 640), dirt(A(j).astype(np.float32), 1.2))
    j = Image.new('L', (512, 128), 0); q = ImageDraw.Draw(j); q.text((256, 52), 'DRAIN 07', font=font(84, FI), fill=255, anchor='mm'); q.text((256, 112), 'OVERFLOW ZONE', font=font(26), fill=255, anchor='mm')
    a = A(j).astype(np.float32) * (1 - .45 * ss(.5, 1.6, wn(128, 512, 3))); put('drain7', (0, 640, 512, 768), solid(128, 512, (222, 220, 206)), a * .85)
    def graf(txt, fill, out, size, w=512, h=128):
        j = Image.new('RGBA', (w, h), (0, 0, 0, 0)); q = ImageDraw.Draw(j); q.text((w // 2, h // 2), txt, font=font(size, FI), fill=fill, anchor='mm', stroke_width=7, stroke_fill=out); return A(j)
    g = graf('SLUDGE', (150, 220, 60), (40, 20, 70), 96); put('graf1', (512, 640, 1024, 768), g[..., :3], g[..., 3]); g = graf('KING OF THE PIT', (236, 90, 40), (20, 20, 20), 60); put('graf2', (0, 768, 512, 896), g[..., :3], g[..., 3])
    c = solid(256, 256, (44, 72, 120)); c[40:56] *= .6; c[200:216] *= .6; r_ = ss(1.2, 1.8, wn(256, 256, 6) + .5 * wn(256, 256, 2))[..., None]; put('barrel', (512, 768, 768, 1024), dirt(c * (1 - r_) + A([116, 60, 30.]) * r_, 1.5))
    c = solid(256, 256, (128, 98, 64)) * (1 + .10 * np.sin(np.arange(256) / 3 + wn(256, 1, 8)))[..., None]; put('wood', (768, 768, 1024, 1024), dirt(c, 1.5))
    yy, xx = np.mgrid[0:128, 0:256]; f_ = np.clip(1 - np.hypot((xx - 128) / 126, (yy - 64) / 62), 0, 1) * (.6 + .6 * wn(128, 256, 3)); put('foam', (0, 896, 256, 1024), solid(128, 256, (226, 232, 222)), np.clip(f_ * 400, 0, 255))
    put('dark', (256, 896, 384, 1024), solid(128, 128, (6, 6, 6))); yy, xx = np.mgrid[0:128, 0:128]; put('lens', (384, 896, 512, 1024), solid(128, 128, (255, 252, 236)) * (1 - .2 * ((yy // 16 + xx // 16) % 2))[..., None])
    return A(im)
for n in ('pfloor', 'pwall', 'brick', 'walk', 'conc', 'paint', 'hazard', 'water', 'fence', 'gush', 'atlas'): TEX[n] = np.clip(globals()['T_' + n](), 0, 255).astype(np.uint8)
SIZE = dict(pfloor=7., brick=2.4, walk=3., conc=4., paint=1.6, hazard=.8, water=3., fence=1.)
def aw(n, u, v):
    x0, y0, x1, y1 = R[n]; return np.stack([(x0 + .5 + (x1 - x0 - 1) * np.asarray(u)) / 1024, (y0 + .5 + (y1 - y0 - 1) * np.asarray(v)) / 1024], -1)

# ================================================================== LIGHTS (baked per vertex)
def oct(hx, hy, ch, cy):
    return A([(hx, -hy + ch), (hx, hy - ch), (hx - ch, hy), (-hx + ch, hy), (-hx, hy - ch), (-hx, -hy + ch), (-hx + ch, -hy), (hx - ch, -hy)]) + (0, cy)
PIT = oct(PHX, PHY, PCH, CY); HALL = oct(HHX, HHY, HCH, HCY)
def inward(poly): t = np.roll(poly, -1, 0) - poly; t /= np.linalg.norm(t, axis=1, keepdims=True); return np.c_[-t[:, 1], t[:, 0]]
PN = inward(PIT)
def pitdist(P): return np.min([(P[:, :2] - a) @ n for a, n in zip(PIT, PN)], 0)
FLOODS = [(sx * 12.4, y, 6.4) for sx in (-1, 1) for y in (2.4, -11.4)]
RIG = [(x, CY + y, 6.55) for x in (-2.4, 0, 2.4) for y in (-.75, .75)]
LAMPS = [(p, 150., A([.92, .96, 1.0]), A([0, CY, 0]) - A(p), .55, .86) for p in FLOODS] + [(p, 9., A([1.0, .86, .62]), A([0, 0, -1.]), .0, .5) for p in RIG] + \
        [((x, 5.7, 7.0), 6., A([1.0, .8, .55]), A([0, -1, -.6]), -.2, .3) for x in (-8, 0, 8)] + [((sx * 15.7, -5, 7.0), 5., A([1.0, .8, .55]), A([-sx, 0, -.6]), -.2, .3) for sx in (-1, 1)]
LP = A([l[0] for l in LAMPS], float); LW = A([l[1] for l in LAMPS]); LC = A([l[2] for l in LAMPS]); LD = A([l[3] / np.linalg.norm(l[3]) for l in LAMPS]); LO = A([l[4] for l in LAMPS]); LI = A([l[5] for l in LAMPS])
AMB = A([.075, .09, .08])
def light(P, N):
    d = LP[None] - P[:, None]; r2 = (d ** 2).sum(-1); u = d / np.sqrt(r2 + 1e-6)[..., None]; lam = np.clip((u * N[:, None]).sum(-1) * .85 + .15, 0, 1); cs = -(u * LD[None]).sum(-1); sp = ss(LO, LI, cs)
    e = ((lam * sp * LW / (r2 + 3.0))[..., None] * LC[None]).sum(1); x, y, z = P.T; ao = np.ones(len(P))
    inpit = (z < PD - .01) & (pitdist(P) > -.05); dp = pitdist(P)
    ao = np.where(inpit & (N[:, 2] > .5), .50 + .50 * ss(0, 2.2, dp), ao); ao = np.where(inpit & (N[:, 2] < .5), .55 + .45 * ss(0, 1.4, z), ao)
    ao = np.where((z >= PD - .01) & (np.abs(N[:, 2]) < .5), ao * (.7 + .3 * ss(PD, PD + 1, z)) * (1 - .45 * ss(5, 10, z)), ao)
    col = e * ao[:, None] + AMB * ao[:, None]; return np.clip(1.25 * (1 - np.exp(-1.15 * col)) ** 1.55, 0, 1)

# ================================================================== GEOMETRY
G, ORG = {}, {}; XF = [np.eye(3), np.zeros(3)]
def rot(yaw=0, pitch=0, roll=0):
    y, p, r = np.radians([yaw, pitch, roll]); Rz = A([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]]); Rx = A([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]); Ry = A([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]]); return Rz @ Rx @ Ry
def place(x=0, y=0, z=0, yaw=0, pitch=0, roll=0): XF[0] = rot(yaw, pitch, roll); XF[1] = A([x, y, z], float)
def unplace(): XF[0] = np.eye(3); XF[1] = np.zeros(3)
def surf(node, tex, P, UV, face=None, glow=None, mul=None, N=None):
    """P (nv+1, nu+1, 3) grid, UV (nv+1, nu+1, 2). face = a direction the surface should face (flips it if needed)"""
    P = np.asarray(P, float) @ XF[0].T + XF[1]; UV = np.asarray(UV, float)
    Pu = np.gradient(P, axis=1) if P.shape[1] > 1 else np.zeros_like(P); Pv = np.gradient(P, axis=0) if P.shape[0] > 1 else np.zeros_like(P); Ng = np.cross(Pu, Pv)
    N = Ng if N is None else np.broadcast_to(np.asarray(N, float) @ XF[0].T, P.shape).copy()
    if face is not None and (Ng.reshape(-1, 3) @ (XF[0] @ A(face, float))).sum() < 0:                   # the winding decides which side is drawn
        P, UV, N = P[:, ::-1], UV[:, ::-1], N[:, ::-1]
    nl = np.linalg.norm(N, axis=-1, keepdims=True); N = np.where(nl > 1e-9, N / np.maximum(nl, 1e-9), A([0, 0, 1.]))
    nv, nu = P.shape[0] - 1, P.shape[1] - 1; Pf, Nf = P.reshape(-1, 3), N.reshape(-1, 3)
    C = np.tile(A(glow, float), (len(Pf), 1)) if glow is not None else light(Pf, Nf)
    if mul is not None: C = C * np.asarray(mul, float).reshape(-1)[:, None]
    i = np.arange((nu + 1) * (nv + 1)).reshape(nv + 1, nu + 1); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    g = G.setdefault((node, tex), dict(P=[], N=[], UV=[], C=[], T=[], n=0)); g['T'].append(np.r_[np.c_[a, b, c], np.c_[a, c, d]] + g['n']); g['n'] += len(Pf)
    for k, q in zip(('P', 'N', 'UV', 'C'), (Pf, Nf, UV.reshape(-1, 2), C)): g[k].append(q)
def quad(node, tex, p, eu, ev, uv=None, step=1.2, glow=None, face=None):
    p, eu, ev = A(p, float), A(eu, float), A(ev, float); lu, lv = np.linalg.norm(eu), np.linalg.norm(ev); nu, nv = max(1, int(np.ceil(lu / step))), max(1, int(np.ceil(lv / step)))
    s, t = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)); P = p + s[..., None] * eu + t[..., None] * ev
    if isinstance(uv, str): UV = aw(uv, s, 1 - t)
    elif uv is None: sz = SIZE[tex]; au = p @ (eu / lu) / sz; av = -(p @ (ev / lv)) / sz; UV = np.stack([au + s * lu / sz, av - t * lv / sz], -1)
    else: u0, v0, u1, v1 = uv; UV = np.stack([u0 + (u1 - u0) * s, v0 + (v1 - v0) * t], -1)
    surf(node, tex, P, UV, face if face is not None else np.cross(eu, ev), glow)
def box(node, tex, lo, hi, uv=None, faces='xXyYzZ', step=1.2, glow=None):
    (x0, y0, z0), (x1, y1, z1) = lo, hi; dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    F = dict(y=((x0, y0, z0), (dx, 0, 0), (0, 0, dz)), Y=((x1, y1, z0), (-dx, 0, 0), (0, 0, dz)), x=((x0, y1, z0), (0, -dy, 0), (0, 0, dz)), X=((x1, y0, z0), (0, dy, 0), (0, 0, dz)), Z=((x0, y0, z1), (dx, 0, 0), (0, dy, 0)), z=((x0, y1, z0), (dx, 0, 0), (0, -dy, 0)))
    for f in faces: quad(node, tex, *F[f], uv=uv, step=step, glow=glow)
def cyl(node, tex, p, q, r, n=8, uv=None, step=2.5, glow=None, r2=None, caps=False):
    p, q = A(p, float), A(q, float); d = q - p; L = np.linalg.norm(d); a = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 * L else [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(d / L, a); r2 = r if r2 is None else r2
    th = np.linspace(0, 2 * np.pi, n + 1); nv = max(1, int(np.ceil(L / step))); t = np.linspace(0, 1, nv + 1); rr = r + (r2 - r) * t
    ring = np.cos(th)[None, :, None] * a + np.sin(th)[None, :, None] * b; P = p + t[:, None, None] * d + rr[:, None, None] * ring
    if isinstance(uv, str): UV = aw(uv, np.broadcast_to(th / (2 * np.pi), (nv + 1, n + 1)), np.broadcast_to(1 - t[:, None], (nv + 1, n + 1)))
    else: sz = SIZE[tex]; UV = np.stack(np.broadcast_arrays(th[None] * max(r, r2) / sz, -t[:, None] * L / sz), -1)
    N = np.broadcast_to(ring, P.shape) if r == r2 else None; surf(node, tex, P, UV, None, glow, N=N)
    if caps:
        for c_, rad, sg in ((p, r, -1), (q, r2, 1)): P2 = c_ + np.linspace(0, 1, 2)[:, None, None] * rad * ring[0][None]; surf(node, tex, P2, aw('dark', np.zeros(P2.shape[:2]), np.zeros(P2.shape[:2])) if tex == 'atlas' else P2[..., :2] / 2, sg * d, glow)
def fan(node, tex, poly, z, face, c=None, nu=4, nv=4, uv=None, glow=None, mul=None):
    """fills a convex polygon with one grid per edge (rings toward the centre)"""
    c = poly.mean(0) if c is None else A(c)
    for a_, b_ in zip(poly, np.roll(poly, -1, 0)):
        s, t = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)); e = a_ + (b_ - a_) * s[..., None]; XY = c + (e - c) * t[..., None]
        P = np.dstack([XY, np.full(s.shape, z)]); UV = XY / SIZE[tex] * A([1, -1]) if uv is None else uv(XY)
        surf(node, tex, P, UV, face, glow, N=A([0, 0, 1.]) * np.sign(face[2]), mul=None if mul is None else mul(P))
def ring_(node, tex, inner, outer, z, face, nu=4, nv=2):
    for i in range(len(inner)):
        j = (i + 1) % len(inner); s, t = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)); a_ = inner[i] + (inner[j] - inner[i]) * s[..., None]; b_ = outer[i] + (outer[j] - outer[i]) * s[..., None]; XY = a_ + (b_ - a_) * t[..., None]
        surf(node, tex, np.dstack([XY, np.full(s.shape, z)]), XY / SIZE[tex] * A([1, -1]), face, N=A([0, 0, 1.]) * np.sign(face[2]))
def blob(node, tex, x, y, z, rx, ry, rz, yaw=0, n=9, m=6, flat=0, knot=True, uvname=None, seed=0):
    """lumpy squashed sphere (rubbish bag)"""
    g_ = np.random.default_rng(seed); th = np.linspace(0, 2 * np.pi, n + 1); ph = np.linspace(-np.pi / 2, np.pi / 2, m + 1); T_, Ph = np.meshgrid(th, ph); k = 1 + .14 * g_.normal(0, 1, T_.shape); k[:, -1] = k[:, 0]; k[0] = k[0].mean(); k[-1] = k[-1].mean()
    P = np.stack([rx * k * np.cos(Ph) * np.cos(T_), ry * k * np.cos(Ph) * np.sin(T_), rz * np.maximum(np.sin(Ph) * k, -flat if flat else -9)], -1)
    place(x, y, z, yaw); surf(node, tex, P, aw(uvname, T_ / (2 * np.pi), (Ph + np.pi / 2) / np.pi), None)
    if knot: cyl(node, tex, (0, 0, rz * .9), (0, 0, rz * 1.25), .05, 5, uvname, r2=.09, step=9)
    unplace()

# ------------------------------------------------------------------ pit
S = 'Sewer'
for i in range(8):                                                               # walls lean back a little; batter 0.12 m
    a, b = PIT[i], PIT[(i + 1) % 8]; L = np.linalg.norm(b - a); t = (b - a) / L; n = PN[i]; nu = max(1, int(np.ceil(L / 1.0))); s = np.linspace(0, L, nu + 1); zz = np.linspace(0, PD, 4)
    XY = a + s[None, :, None] * t - zz[:, None, None] / PD * .12 * n; P = np.dstack([XY, np.broadcast_to(zz[:, None], (4, nu + 1))]); UV = np.stack(np.broadcast_arrays((s + 3.1 * i)[None] / 4, (1 - zz / PD)[:, None] * .999), -1)
    surf(S, 'pwall', P, UV, np.r_[n, 0])
fan(S, 'pfloor', PIT, 0, (0, 0, 1), nu=6, nv=6)
CO = oct(PHX + .12, PHY + .12, PCH + .05, CY); CO2 = oct(PHX + .55, PHY + .55, PCH + .23, CY)
ring_(S, 'hazard', CO, CO2, PD, (0, 0, 1), nu=6, nv=1)
for i in range(8): a, b = CO[i], CO[(i + 1) % 8]; quad(S, 'hazard', (*a, PD - .16), (*(b - a), 0), (0, 0, .16), step=2, face=np.r_[PN[i], 0])
# walkway + chamber floor
ring_(S, 'walk', CO2, HALL, PD, (0, 0, 1), nu=6, nv=3)
# chamber walls with arched tunnel mouths
HN = inward(HALL); Z0, Z1 = PD, HZ
ARCH = {2: [(4.5, 1.7, 2.0), (12.5, 1.9, 2.2), (20.5, 1.7, 2.0)], 0: [(7.5, 1.7, 2.0)], 4: [(7.5, 1.7, 2.0)], 6: [(12.5, 1.7, 2.0)]}      # edge -> (s centre, radius, spring height)
TUN = []
for i in range(8):
    a, b = HALL[i], HALL[(i + 1) % 8]; L = np.linalg.norm(b - a); t = (b - a) / L; n = HN[i]; cols = [(s, Z0) for s in np.linspace(0, L, int(np.ceil(L / 1.1)) + 1)]
    for c, r, h in ARCH.get(i, []):
        cols = [q for q in cols if abs(q[0] - c) > r + .05]; cols += [(c - r, Z0), (c - r, Z0 + h)] + [(c + r * np.cos(th), Z0 + h + r * np.sin(th)) for th in np.linspace(np.pi, 0, 11)[1:-1]] + [(c + r, Z0 + h), (c + r, Z0)]; TUN.append((a, t, n, c, r, h))
    cols.sort(key=lambda q: (q[0], q[1] if any(abs(q[0] - (c - r)) < 1e-6 for c, r, h in ARCH.get(i, [])) else -q[1]))
    s_ = A([q[0] for q in cols]); b0 = A([q[1] for q in cols]); vv = np.linspace(0, 1, 9)[:, None]; z = b0[None] + (Z1 - b0[None]) * vv; XY = a + s_[None, :, None] * t
    P = np.dstack([np.broadcast_to(XY, z.shape + (2,)), z]); UV = np.stack(np.broadcast_arrays((s_ + 5.3 * i)[None] / SIZE['brick'], -z / SIZE['brick']), -1); surf(S, 'brick', P, UV, np.r_[n, 0])
    quad(S, 'conc', (*(a + n * .3), 4.9), (*(b - a), 0), (0, 0, .32), step=2, face=np.r_[n, 0]); quad(S, 'conc', (*(a + n * .3), 5.22), (*(b - a), 0), (*(-n * .3), 0), step=2, face=(0, 0, 1))
    quad(S, 'paint', (*(a + n * .02), Z0), (*(b - a), 0), (0, 0, .9), step=1.4, face=np.r_[n, 0]) if not ARCH.get(i) else None
for a, t, n, c, r, h in TUN:                                                     # vaults going back into the dark
    o = -n; th = np.linspace(np.pi, 0, 11); prof = [(c - r, Z0), (c - r, Z0 + h)] + [(c + r * np.cos(x), Z0 + h + r * np.sin(x)) for x in th[1:-1]] + [(c + r, Z0 + h), (c + r, Z0)]
    D = np.linspace(0, 7, 6); P = A([[np.r_[a + t * s + o * d, z] for s, z in prof] for d in D]); UV = np.stack(np.broadcast_arrays(A([q[0] + q[1] for q in prof])[None] / 2.4, D[:, None] / 2.4), -1); dm = np.broadcast_to(np.exp(-D / 2.2)[:, None], P.shape[:2])
    surf(S, 'brick', P, UV, (0, 0, -1), mul=dm); fl = A([[np.r_[a + t * s + o * d, Z0 + .002] for s in np.linspace(c - r, c + r, 3)] for d in D]); surf(S, 'walk', fl, fl[..., :2] / 3, (0, 0, 1), mul=np.broadcast_to(np.exp(-D / 2.2)[:, None], fl.shape[:2]))
    quad(S, 'atlas', np.r_[a + t * (c + r) + o * 7, Z0], np.r_[-t * 2 * r, 0], (0, 0, h + r), uv='dark', glow=(0, 0, 0), face=np.r_[n, 0])
fan(S, 'conc', HALL, HZ, (0, 0, -1), nu=4, nv=3)
for x in np.arange(-14, 15, 4.):
    box(S, 'conc', (x - .2, HALL[3][1] - 22, HZ - .45), (x + .2, HALL[3][1], HZ), faces='xXz', step=2)
# pipes: two long mains under the ceiling, a riser, a thin bundle on the far wall
for y in (2.6, -12.6):
    cyl(S, 'paint', (-HHX, y, 8.7), (HHX, y, 8.7), .46, 10, step=3)
    for x in np.arange(-14, 15, 4.): cyl(S, 'paint', (x - .09, y, 8.7), (x + .09, y, 8.7), .54, 10, step=1, caps=False)
for x0, y0 in ((13.6, 4.3), (-13.6, 4.3)): cyl(S, 'paint', (x0, y0, PD), (x0, y0, HZ), .32, 9, step=2.5)
for k in range(3): cyl(S, 'paint', (-12.5, 5.85 - k * .14, 6.1 + k * .08), (12.5, 5.85 - k * .14, 6.1 + k * .08), .06, 6, step=4)
quad(S, 'atlas', (11.6 + 1.2, 5.97, 6.2), (-2.4, 0, 0), (0, 0, 2.4), uv='vent', face=(0, -1, 0)); quad(S, 'atlas', (-HHX + .03, -3.2 + 1.1, 6.6), (0, -2.2, 0), (0, 0, 2.2), uv='vent', face=(1, 0, 0))
quad(S, 'atlas', (-2.6, 5.97, 6.9), (5.2, 0, 0), (0, 0, 1.3), uv='drain7', face=(0, -1, 0))
# fence on the rim
FE = oct(PHX + .32, PHY + .32, PCH + .13, CY)
for i in range(8):
    a, b = FE[i], FE[(i + 1) % 8]; L = np.linalg.norm(b - a); k = max(1, int(np.ceil(L / 2.6)))
    for j in range(k):
        p0 = a + (b - a) * j / k; p1 = a + (b - a) * (j + 1) / k; cyl(S, 'paint', (*p0, PD), (*p0, PD + 1.3), .035, 5, step=3); quad(S, 'fence', (*p0, PD + .05), (*(p1 - p0), 0), (0, 0, 1.2), step=1.4, face=np.r_[PN[i], 0])
    cyl(S, 'paint', (*a, PD + 1.3), (*b, PD + 1.3), .03, 5, step=3)
for p, (x, y) in ((('warn'), (-6.5, FE[2][1])), (('warn'), (6.8, FE[6][1]))): quad(S, 'atlas', (x - .45 if y > CY else x + .45, y - .01 if y > CY else y + .01, PD + .5), ((.9 if y > CY else -.9), 0, 0), (0, 0, .6), uv='warn', face=(0, -np.sign(y - CY), 0))
# floodlight towers
for p in FLOODS:
    x, y, z = p; cyl(S, 'paint', (x, y, PD), (x, y, z - .2), .09, 7, step=3); box(S, 'paint', (x - .25, y - .25, z - .32), (x + .25, y + .25, z - .2))
    dvec = A([0, CY, 0]) - A(p); dvec /= np.linalg.norm(dvec); u_ = np.cross([0, 0, 1.], dvec); u_ /= np.linalg.norm(u_); v_ = np.cross(dvec, u_)
    for o in (-.36, .36):
        c_ = A(p) + u_ * o; box_c = c_ - dvec * .22; quad(S, 'atlas', c_ - u_ * .28 - v_ * .2 + dvec * .02, u_ * .56, v_ * .4, uv='lens', glow=(1.6, 1.6, 1.5), face=dvec)
        for q0, q1 in ((-u_ * .3, u_ * .3), (-v_ * .22, v_ * .22)): pass
        cyl(S, 'paint', box_c, c_, .34, 4, step=2)
# hanging lamp rig over the pit (truss frame, chains, six caged lamps)
rz = 6.9; box(S, 'paint', (-3.4, CY - 1.05, rz), (3.4, CY - .9, rz + .15)); box(S, 'paint', (-3.4, CY + .9, rz), (3.4, CY + 1.05, rz + .15)); box(S, 'paint', (-3.4, CY - .9, rz), (-3.25, CY + .9, rz + .15)); box(S, 'paint', (3.25, CY - .9, rz), (3.4, CY + .9, rz + .15))
for x in (-3.3, 3.3):
    for y in (-1., 1.): cyl(S, 'paint', (x, CY + y, rz + .15), (x * .6, CY + y * .6, HZ - .45), .02, 4, step=9)
for x, y, z in RIG:
    cyl(S, 'paint', (x, y, rz), (x, y, z + .32), .015, 4, step=9); cyl(S, 'paint', (x, y, z + .32), (x, y, z), .07, 8, r2=.30, step=9)
    quad(S, 'atlas', (x - .26, y + .26, z - .005), (.52, 0, 0), (0, -.52, 0), uv='glow', glow=(1.7, 1.55, 1.3), face=(0, 0, -1))
# wall lamps over the arches
for a, t, n, c, r, h in TUN:
    p = np.r_[a + t * c + n * .12, Z0 + h + r + .6]; box(S, 'paint', p - (.18, .18, .12) * np.r_[np.abs(t) + .3 * np.abs(n), 1], p + (.18, .18, .12) * np.r_[np.abs(t) + .3 * np.abs(n), 1])
    quad(S, 'atlas', p + np.r_[n * .2 - t * .16, -.1], np.r_[t * .32, 0], (0, 0, .2), uv='glow', glow=(1.6, 1.3, .9), face=np.r_[n, 0])
# outflow pipes through the pit wall; the gush sheets are their own nodes (scaled by the flood animation)
OUTF = [((-5.0, PIT[2][1]), (0, -1.)), ((5.0, PIT[2][1]), (0, -1.)), ((-PHX, CY + 1.2), (1., 0))]
for k, ((x, y), dv) in enumerate(OUTF):
    dv = A(dv); m = A([x, y]); zc = 1.05; e = np.r_[m + dv * .5, zc]; cyl(S, 'conc', np.r_[m - dv * .4, zc], e, .42, 12, step=1); sd = np.r_[-dv[1], dv[0], 0]; th = np.linspace(0, 2 * np.pi, 13); P2 = e + np.r_[dv * .01, 0] + np.linspace(0, .37, 2)[:, None, None] * (np.cos(th)[None, :, None] * sd + np.sin(th)[None, :, None] * A([0, 0, 1.])); surf(S, 'atlas', P2, aw('dark', np.zeros(P2.shape[:2]), np.zeros(P2.shape[:2])), np.r_[dv, 0], glow=(0, 0, 0))
    cyl(S, 'conc', e - np.r_[dv * .05, 0], e + np.r_[dv * .02, 0], .47, 12, step=1)
    nd = 'Gush_%d' % (k + 1); ORG[nd] = e - (0, 0, .34); side = A([-dv[1], dv[0]]); sv = np.linspace(0, 1, 9); w = np.linspace(-.27, .27, 3)
    path = A([np.r_[m + dv * (.5 + .05 + 1.05 * s), zc - .34 - (zc - .34) * s ** 1.6] for s in sv]); P = path[:, None, :] + np.r_[side, 0][None, None, :] * w[None, :, None] * (1 + .6 * sv[:, None, None])
    surf(nd, 'gush', P, np.stack(np.broadcast_arrays(np.linspace(0, 1, 3)[None], sv[:, None] * 2.5), -1), np.r_[-dv, .3], glow=(.95, 1, .95))
    fp = np.r_[m + dv * 1.65, .03]; quad(nd, 'atlas', fp - np.r_[side * .7 + dv * .45, 0], np.r_[side * 1.4, 0], np.r_[dv * .9, 0], uv='foam', glow=(.9, .95, .9), face=(0, 0, 1))
# drain grate, graffiti
quad(S, 'atlas', (-.7, CY - .7, .004), (1.4, 0, 0), (0, 1.4, 0), uv='drain', face=(0, 0, 1))
quad(S, 'atlas', (1.6, PIT[2][1] - .07, .3), (3.2, 0, 0), (0, 0, .8), uv='graf1', face=(0, -1, 0)); quad(S, 'atlas', (-8.6, PIT[2][1] - .07, .45), (3.6, 0, 0), (0, 0, .9), uv='graf2', face=(0, -1, 0))
quad(S, 'atlas', (PHX - .08, CY + 1.6, .4), (0, -3.2, 0), (0, 0, .8), uv='graf1', face=(-1, 0, 0))

# ------------------------------------------------------------------ rubbish: the big pieces sit in the strips between the fight area and the walls
def tire(node, x, y, z, yaw, pitch, R_=.32, r_=.12):
    place(x, y, z, yaw, pitch); u = np.linspace(0, 2 * np.pi, 13); v = np.linspace(0, 2 * np.pi, 7); U, V = np.meshgrid(u, v)
    P = np.stack([(R_ + r_ * np.cos(V)) * np.cos(U), (R_ + r_ * np.cos(V)) * np.sin(U), r_ * np.sin(V)], -1); surf(node, 'atlas', P, aw('tire', U / (2 * np.pi), V / (2 * np.pi)), None); unplace()
def can(node, x, y, z, yaw, upright=False):
    place(x, y, z + (0 if upright else .033), yaw, 0 if upright else 90); cyl(node, 'atlas', (0, 0, -.06 if not upright else 0), (0, 0, .06 if not upright else .12), .033, 6, 'can', step=1); unplace()
def paper(node, x, y, z, yaw, s=1., n='paper'):
    place(x, y, z, yaw); w, h = .42 * s, .30 * s; g_ = np.random.default_rng(int(x * 100 + y * 7) % 999); sx, sy = np.meshgrid(np.linspace(0, 1, 3), np.linspace(0, 1, 3)); P = np.dstack([(sx - .5) * w, (sy - .5) * h, .004 + g_.uniform(0, .025, sx.shape)])
    surf(node, 'atlas', P, aw(n, sx, sy), (0, 0, 1)); unplace()
def cbox(node, x, y, z, yaw, w, d, h, pitch=0, crush=0):
    place(x, y, z, yaw, pitch); box(node, 'atlas', (-w / 2, -d / 2, 0), (w / 2, d / 2, h * (1 - crush)), uv='card', step=9); unplace()
def barrel(node, x, y, z, yaw, lying=False):
    place(x, y, z + (.29 if lying else 0), yaw, 90 if lying else 0); o = -.44 if lying else 0; cyl(node, 'atlas', (0, 0, o), (0, 0, o + .88), .29, 10, 'barrel', step=9); P2 = np.zeros((2, 11, 3)); th = np.linspace(0, 2 * np.pi, 11); P2[1, :, 0] = .29 * np.cos(th); P2[1, :, 1] = .29 * np.sin(th); P2[..., 2] = o + .88
    surf(node, 'paint', P2, P2[..., :2], (0, 0, 1)); unplace()
def pallet(node, x, y, z, yaw, pitch=0):
    place(x, y, z, yaw, pitch)
    for k in range(5): box(node, 'atlas', (-.6, -.4 + k * .18, .1), (.6, -.4 + k * .18 + .12, .13), uv='wood', faces='xXyYZ', step=9)
    for k in (-.5, 0, .5): box(node, 'atlas', (k - .05, -.4, 0), (k + .05, .4, .1), uv='wood', faces='xXyYZ', step=9)
    unplace()
YF, YN = PIT[2][1], PIT[6][1]                                                    # far / near wall lines
for (x, y, rx, ry, rz, yaw, nm) in ((-9.6, YF - .45, .38, .32, .34, 20, 'bag'), (-9.0, YF - .7, .30, .26, .28, 80, 'bag2'), (-9.4, YF - 1.25, .33, .3, .3, 140, 'bag'), (8.2, YF - .5, .36, .3, .3, 40, 'bag'), (2.2, YF - .55, .3, .26, .28, 10, 'bag2'), (9.4, YN + .6, .36, .3, .3, 60, 'bag'),
                                    (-6.8, YN + .55, .3, .28, .27, 0, 'bag2'), (-7.4, YN + .6, .34, .28, .29, 30, 'bag'), (9.95, CY + 1.6, .3, .3, .3, 0, 'bag'), (-9.9, CY - 2.3, .32, .28, .3, 45, 'bag2')):
    blob(S, 'atlas', x, y, 0, rx, ry, rz, yaw, flat=.25, uvname=nm, seed=int(abs(x * 10 + y)))
for x, y, yaw, w, d, h, pt, cr in ((-8.3, YF - .5, 15, .55, .45, .45, 0, 0), (-7.7, YF - .45, -10, .4, .4, .35, 0, .3), (6.2, YF - .5, 30, .6, .5, .4, 0, 0), (6.9, YF - .55, 0, .45, .4, .4, 0, .5), (-3.0, YN + .45, 20, .5, .45, .45, 0, 0), (9.8, CY - 1.0, 60, .5, .5, .4, 0, .2)):
    cbox(S, x, y, 0, yaw, w, d, h, pt, cr)
tire(S, -4.2, YF - .5, .12, 0, 0); tire(S, -4.2, YF - .5, .36, 20, 0); tire(S, 4.0, YN + .5, .3, 70, 70); tire(S, 9.9, CY + .2, .12, 0, 0)
barrel(S, -10.0, CY + .6, 0, 0); barrel(S, -1.0, YF - .45, 0, 60, True); barrel(S, 7.6, YN + .45, 0, 0)
pallet(S, -1.6, YN + .5, 0, 90, 12); pallet(S, 3.4, YF - .45, 0, 0, -8)
for _ in range(44):
    x, y = rng.uniform(-PHX + .5, PHX - .5), rng.uniform(YN + .3, YF - .3)
    if pitdist(A([[x, y, 0.]]))[0] > .3: paper(S, x, y, 0, rng.uniform(0, 360), rng.uniform(.7, 1.2), ('paper', 'paper2')[rng.integers(0, 2)])
for _ in range(26):
    x, y = rng.uniform(-PHX + .5, PHX - .5), rng.uniform(YN + .3, YF - .3)
    if pitdist(A([[x, y, 0.]]))[0] > .3: can(S, x, y, 0, rng.uniform(0, 360), rng.random() < .2)
# floating rubbish rides on the water node
W = 'Water'; ORG[W] = A([0, 0, 0.])
fan(W, 'water', oct(PHX - .1, PHY - .1, PCH, CY), 0, (0, 0, 1), nu=6, nv=4, glow=None)
for k in range(16):
    x, y = rng.uniform(-8.5, 8.5), rng.uniform(YN + .6, YF - .6)
    if k < 8: can(W, x, y, -.025, rng.uniform(0, 360))
    elif k < 13: paper(W, x, y, -.003, rng.uniform(0, 360), .8, ('paper', 'paper2')[k % 2])
    else: blob(W, 'atlas', x, y, -.06, .2, .17, .14, rng.uniform(0, 360), knot=False, uvname='bag2', seed=k)

# ================================================================== glTF
buf = bytearray(); views, accs, meshes, images = [], [], [], []
def view(b, target=None):
    while len(buf) % 4: buf.append(0)
    v = dict(buffer=0, byteOffset=len(buf), byteLength=len(b)); buf.extend(b); views.append({**v, 'target': target} if target else v); return len(views) - 1
def acc(a, typ, ct, target=None, mm=False, **k):
    d = dict(bufferView=view(a.tobytes(), target), componentType=ct, count=a.size if typ == 'SCALAR' else len(a), type=typ, **k)
    if mm: d['min'], d['max'] = np.atleast_1d(a.min(0)).tolist(), np.atleast_1d(a.max(0)).tolist()
    accs.append(d); return len(accs) - 1
gl = lambda a: np.ascontiguousarray(np.c_[a[:, 0], a[:, 2], -a[:, 1]].astype('<f4')); texs = list(TEX); tot = 0; idx = {}
NODES = [S, W] + ['Gush_%d' % (k + 1) for k in range(len(OUTF))]
for node in NODES:
    pr = []; o = ORG.get(node, np.zeros(3))
    for (nd, tex), g in G.items():
        if nd != node: continue
        P_, N_, UV, C, I = [np.concatenate(g[k]) for k in ('P', 'N', 'UV', 'C', 'T')]; tot += len(I); lin = np.c_[np.clip(C, 0, 1), np.ones(len(C))]
        pr.append(dict(attributes=dict(POSITION=acc(gl(P_ - o), 'VEC3', 5126, 34962, True), NORMAL=acc(gl(N_), 'VEC3', 5126, 34962), TEXCOORD_0=acc(UV.astype('<f4'), 'VEC2', 5126, 34962), COLOR_0=acc((lin * 255).round().astype('u1'), 'VEC4', 5121, 34962, normalized=True)),
                       indices=acc(I.astype('<u4').ravel(), 'SCALAR', 5125, 34963), material=texs.index(tex)))
    idx[node] = len(meshes); meshes.append(dict(name=node, primitives=pr)); print('%-10s %6d tris' % (node, sum(accs[p['indices']]['count'] // 3 for p in pr)))
for n, t in TEX.items():
    b = io.BytesIO(); Image.fromarray(t).save(b, 'PNG', optimize=True) if t.shape[2] == 4 else Image.fromarray(t).save(b, 'JPEG', quality=90); images.append(dict(name='sewer_' + n, bufferView=view(b.getvalue()), mimeType='image/png' if t.shape[2] == 4 else 'image/jpeg'))
g3 = lambda p: [float(p[0]), float(p[2]), float(-p[1])]
nodes = [dict(name=n, mesh=idx[n], translation=g3(ORG.get(n, np.zeros(3)))) for n in NODES]
nodes += [dict(name='Spawn_P1', translation=[-1.35, 0, 3.6], rotation=[0, .70710678, 0, .70710678]), dict(name='Spawn_P2', translation=[1.35, 0, 3.6], rotation=[0, -.70710678, 0, .70710678]), dict(name='Camera_Fight', translation=[0, 1.75, 7.4])]
nodes.append(dict(name='Sewer_Map', children=list(range(len(nodes))), extras=dict(knee=KNEE, loop=24.0, warn=10.8, rise=(12.0, 15.5), drain=(20.0, 23.5))))
# 24 s loop: water hidden under the floor (calm puddles) until 11 s, pipes open (11.3), water to knee height (12 - 15.5), holds, pipes close (18.5), drains (20 - 23.5)
LOOP = 24.0; t = np.arange(0, LOOP + .01, .1); lvl = -.06 + (KNEE + .06) * (ss(12, 15.5, t) - ss(20, 23.5, t)) + .012 * np.sin(t * 2.1) * ss(12, 15.5, t) * (1 - ss(19, 21, t)); gs = np.maximum(ss(11.3, 11.8, t) - ss(18.5, 19.2, t), .001)
ti = acc(t.astype('<f4'), 'SCALAR', 5126, mm=True); sam, ch = [], []
sam.append(dict(input=ti, output=acc(np.stack([np.zeros_like(t), lvl, np.zeros_like(t)], -1).astype('<f4'), 'VEC3', 5126), interpolation='LINEAR')); ch.append(dict(sampler=0, target=dict(node=1, path='translation')))
for k in range(len(OUTF)): sam.append(dict(input=ti, output=acc(np.stack([gs, gs, gs], -1).astype('<f4'), 'VEC3', 5126), interpolation='LINEAR')); ch.append(dict(sampler=len(sam) - 1, target=dict(node=2 + k, path='scale')))
def mat(i, n):
    m = dict(name='sewer_' + n, doubleSided=n in ('fence', 'gush', 'atlas'), extensions=dict(KHR_materials_unlit={}), pbrMetallicRoughness=dict(baseColorTexture=dict(index=i), metallicFactor=0, roughnessFactor=.9))
    if n in ('fence', 'atlas'): m.update(alphaMode='MASK', alphaCutoff=.5)
    if n == 'gush': m['alphaMode'] = 'BLEND'
    if n == 'water': m['alphaMode'] = 'BLEND'; m['pbrMetallicRoughness']['baseColorFactor'] = [1, 1, 1, .9]
    return m
js = dict(asset=dict(version='2.0', generator='build_sewer'), extensionsUsed=['KHR_materials_unlit'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, materials=[mat(i, n) for i, n in enumerate(texs)],
          textures=[dict(source=i, sampler=0) for i in range(len(texs))], images=images, samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], animations=[dict(name='Flood_Loop', samplers=sam, channels=ch)], buffers=[dict(byteLength=0)])
while len(buf) % 4: buf.append(0)
js['buffers'][0]['byteLength'] = len(buf); j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh: fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', tot, 'tris', round((28 + len(j) + len(buf)) / 1e6, 2), 'MB')
