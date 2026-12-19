"""THE CAMP: a girl gang's hideout in an old industrial loft, at night (PS2/PS3 style). Raw concrete walls, polished concrete floor,
a steel mezzanine with a black railing and a steel stair, a brick wall full of paintings over the bed, posters on the black upper wall,
a leather sofa, persian and tribal rugs, a corrugated roof on steel beams, warm pendant lamps, a ceiling fan and a pink neon sign.
usage: build_camp.py out.glb
Work space in metres: x = along the fight lane, y = depth (camera side negative), z = up, floor = 0.
glTF: X = x, Y = z, Z = -y; the fight area (glTF Z .32..6.75, X +-9.3) is the same as on the other maps.
Nodes: Camp (the room), Fan (ceiling fan, spun by the game round its own origin), Neon (sign, kept lit when the game cuts the lights)."""
import sys, json, struct, io
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
OUT = sys.argv[1]; A = np.array; rng = np.random.default_rng(23)
FB, FI = 'C:/Windows/Fonts/arialbd.ttf', 'C:/Windows/Fonts/impact.ttf'
font = lambda s, f=FB: ImageFont.truetype(f, s)
RX0, RX1, RY0, RY1, RZ = -12.0, 12.0, -10.0, 5.5, 7.2      # room
PY, PZ = 0.0, .35                                           # raised platform at the back (bed area): front edge, height
MY, MZ, MT = .6, 3.2, .25                                   # mezzanine: front edge, underside, slab thickness
MTOP = MZ + MT
SX0, SX1, SY0, SY1 = -11.75, -10.55, -4.6, .55              # stair: side to side, foot to head
FAN = A([0, -3.6, 6.15])

# ================================================================== TEXTURES
def wn(h, w, s, amp=1.0):
    n = rng.normal(0, 1, (h, w)).astype(np.float32); p = int(min(4 * s + 2, min(h, w))); n = cv2.copyMakeBorder(n, p, p, p, p, cv2.BORDER_WRAP); n = cv2.GaussianBlur(n, (0, 0), s)[p:-p, p:-p]; return n / n.std() * amp
def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def dirt(c, amt=1.0):
    h, w = c.shape[:2]; n = wn(h, w, w / 14) + .6 * wn(h, w, w / 45) + .35 * wn(h, w, 2); return c * (1 - amt * .035 * n - amt * .07 * ss(.9, 2.6, n))[..., None] + wn(h, w, .8, 3 * amt)[..., None]
def solid(h, w, c): return np.ones((h, w, 3), np.float32) * A(c, np.float32)
def grid(c, dx, dy, w, col, brick=False):
    h, W = c.shape[:2]; yy, xx = np.mgrid[0:h, 0:W]; row = yy // dy; ox = (row % 2) * (dx // 2) if brick else 0
    m = ((xx + ox) % dx < w) | (yy % dy < w); tone = np.random.default_rng(2).normal(1, .07, (h // dy + 1, W // dx + 2)); c = c * tone[row, ((xx + ox) // dx) % (W // dx)][..., None]
    hi = (((xx + ox) % dx < w + 2) | (yy % dy < w + 2)) & ~m; c[hi] *= 1.08; c[m] = A(col); return c
def streaks(h, w, k=1.0, s=2.5):
    v = wn(1, w, s) + .6 * wn(1, w, s * 4); return (ss(.6, 2.0, v) * k)[0][None, :] * (.4 + .6 * np.linspace(1, 0, h)[:, None] ** .6)
def aniso(h, w, sx, sy):                                                         # streaky noise (wood grain, brushed steel)
    n = rng.normal(0, 1, (h, w)).astype(np.float32); p = int(min(4 * max(sx, sy) + 2, min(h, w) - 1)); n = cv2.copyMakeBorder(n, p, p, p, p, cv2.BORDER_WRAP)
    n = cv2.GaussianBlur(n, (0, 0), sigmaX=sx, sigmaY=sy)[p:-p, p:-p]; return n / n.std()
def cracks(c, n, col):
    N = c.shape[0]
    for _ in range(n):
        p0 = rng.integers(0, N, 2).astype(float); d = rng.normal(0, 1, 2); pts = [p0]
        for _ in range(10): d = d + rng.normal(0, .6, 2); pts.append(pts[-1] + d / np.linalg.norm(d) * rng.uniform(10, 30))
        cv2.polylines(c, [np.int32(pts)], False, col, 1, cv2.LINE_AA)
    return c
TEX = {}
def T_floor():                                                                    # polished concrete, saw cuts every 3 m, a few cracks; 6 m tile
    N = 1024; c = solid(N, N, (96, 93, 88)) * (1 + .11 * wn(N, N, 90) + .05 * wn(N, N, 22) + .03 * wn(N, N, 2))[..., None]
    c *= (1 - .22 * ss(1.8, 2.6, wn(N, N, 1.2)))[..., None]; c = c * (1 - .12 * ss(.8, 2, wn(N, N, 40))[..., None]) + A([60, 50, 40.]) * .12 * ss(.8, 2, wn(N, N, 40))[..., None]
    yy, xx = np.mgrid[0:N, 0:N]; c[(xx % 512 < 3) | (yy % 512 < 3)] *= .5; return dirt(cracks(c, 12, (50, 48, 46)), 1.0)
def T_conc():                                                                     # raw cast concrete: formwork panels, tie holes, blotches, run-down stains; 4 m tile
    N = 512; c = solid(N, N, (124, 120, 112)) * (1 + .09 * wn(N, N, 40) + .06 * wn(N, N, 8))[..., None]
    b = ss(.5, 1.8, wn(N, N, 22) + .5 * wn(N, N, 5)); c *= (1 - .32 * b)[..., None]
    yy, xx = np.mgrid[0:N, 0:N]; c[(xx % 154 < 2) | (yy % 77 < 2)] *= .82
    for x in range(38, N, 77):
        for y in range(38, N, 77): cv2.circle(c, (x, y), 3, (54, 52, 48), -1, cv2.LINE_AA)
    c *= (1 - .32 * streaks(N, N, 1, 3))[..., None]; return dirt(c, 1.6)
def T_brick():                                                                    # old red brick, part whitewashed; 2.4 m tile
    c = grid(solid(512, 512, (142, 70, 50)), 52, 18, 3, (170, 160, 142), True); c *= (1 + .06 * wn(512, 512, 2))[..., None]
    w = ss(.9, 1.9, wn(512, 512, 26) + .4 * wn(512, 512, 4))[..., None]; c = c * (1 - .55 * w) + A([196, 188, 172.]) * .55 * w; return dirt(c, 1.8)
def T_black(): return dirt(solid(512, 512, (30, 28, 27)) * (1 + .1 * wn(512, 512, 30) + .05 * wn(512, 512, 2))[..., None], .8)
def T_steel():
    N = 256; c = solid(N, N, (42, 42, 45)) * (1 + .1 * wn(N, N, 10) + .08 * aniso(N, N, 12, .6))[..., None]; r = ss(1.6, 2.4, wn(N, N, 3))[..., None]; return c * (1 - .5 * r) + A([92, 52, 30.]) * .5 * r
def T_wood():                                                                     # dark plank floor, planks along u; 2 m tile
    N = 512; c = solid(N, N, (74, 48, 30)); yy = np.arange(N); pl = yy // 46; tone = np.random.default_rng(4).normal(1, .1, pl.max() + 1)
    c *= tone[pl][:, None, None]; c *= (1 + .14 * aniso(N, N, 30, .8))[..., None]; c[(yy % 46) < 2] *= .45
    xx = np.arange(N); off = (pl * 197) % N; c[((xx[None, :] + off[:, None]) % 512 < 2)] *= .5; return dirt(c, 1.2)
def T_roof():                                                                     # corrugated sheet; 1.5 m tile
    N = 512; xx = np.arange(N); c = solid(N, N, (96, 96, 98)) * (1 + .22 * np.sin(xx / 26 * 2 * np.pi))[None, :, None]
    r = ss(.7, 2.0, wn(N, N, 10) + streaks(N, N, 1.2, 4)); c = c * (1 - .45 * r[..., None]) + A([110, 62, 34.]) * .45 * r[..., None]; c[:, :][np.arange(N) % 256 < 3] *= .5; return dirt(c, 1.5)
def T_leather():
    N = 256; c = solid(N, N, (34, 25, 20)) * (1 + .14 * wn(N, N, 7) + .06 * wn(N, N, 1))[..., None]; h = ss(1.2, 2.6, wn(N, N, 14))[..., None] * .55; c = c * (1 - h) + A([74, 60, 50.]) * h
    c[(np.arange(N) % 128) < 2] *= .5; return c
def T_linen():
    N = 256; w = np.abs(wn(N, N, 6)) + .5 * np.abs(wn(N, N, 2)); return solid(N, N, (204, 192, 172)) * (1.05 - .09 * w)[..., None]
def T_neon():                                                                     # the sign: white-hot tubes in a pink halo, alpha = glow
    W, H = 1024, 256; j = Image.new('L', (W, H), 0); q = ImageDraw.Draw(j); q.text((W // 2, H // 2), 'THE CAMP', font=font(170, FI), fill=255, anchor='mm')
    core = A(j.filter(ImageFilter.GaussianBlur(1.2))).astype(np.float32) / 255; tube = A(j.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1))).astype(np.float32) / 255
    halo = A(j.filter(ImageFilter.GaussianBlur(14))).astype(np.float32) / 255; a = np.clip(tube * 1.4 + halo * 1.1 + core * .25, 0, 1)
    c = np.zeros((H, W, 4), np.float32); col = A([255, 70, 150.]); c[..., :3] = col * (1 - tube[..., None]) + A([255, 236, 246.]) * tube[..., None]; c[..., 3] = a * 255; return c
R = {}; AT = 2048
def figure(q, W, H, col, g):
    cx = W * g.uniform(.4, .6); top = H * .16; hr = W * .085
    q.ellipse((cx - hr, top, cx + hr, top + 2.2 * hr), fill=col); q.polygon([(cx - W * .15, top + 2.5 * hr), (cx + W * .15, top + 2.5 * hr), (cx + W * .22, H * .96), (cx - W * .22, H * .96)], fill=col)
    for s in (-1, 1): q.line([(cx + s * W * .13, top + 2.8 * hr), (cx + s * W * g.uniform(.25, .36), H * g.uniform(.3, .55)), (cx + s * W * g.uniform(.18, .34), H * g.uniform(.12, .3))], fill=col, width=int(W * .06))
def art(W, H, seed, kind, frame=(18, 16, 14), fw=10, mat=0):
    g = np.random.default_rng(seed); j = Image.new('RGB', (W, H), (0, 0, 0)); q = ImageDraw.Draw(j)
    if kind == 'figure': q.rectangle((0, 0, W, H), fill=(226, 184, 52)); figure(q, W, H, (186, 36, 34), g); q.ellipse((W * .62, H * .1, W * .9, H * .38), outline=(30, 30, 30), width=6)
    elif kind == 'abstract':
        q.rectangle((0, 0, W, H), fill=(22, 22, 24))
        for _ in range(7):
            col = tuple(int(v) for v in [(220, 50, 40), (60, 170, 80), (240, 200, 60), (40, 110, 200), (230, 230, 220)][g.integers(5)]); x, y = g.uniform(0, W), g.uniform(0, H); r = g.uniform(.08, .25) * W
            if g.random() < .5: q.ellipse((x - r, y - r, x + r, y + r), fill=col)
            else: q.line([(x, y), (x + g.uniform(-W, W) * .6, y + g.uniform(-H, H) * .6), (x + g.uniform(-W, W) * .5, y + g.uniform(-H, H) * .5)], fill=col, width=int(W * .07))
    elif kind == 'pop':
        cs = [(230, 60, 120), (40, 180, 220), (250, 210, 40), (30, 30, 30), (240, 120, 30)]; g.shuffle(cs); q.rectangle((0, 0, W // 2, H // 2), fill=cs[0]); q.rectangle((W // 2, 0, W, H // 2), fill=cs[1]); q.rectangle((0, H // 2, W // 2, H), fill=cs[2]); q.rectangle((W // 2, H // 2, W, H), fill=cs[3])
        figure(q, W, H, cs[4], g)
    elif kind == 'ink':
        q.rectangle((0, 0, W, H), fill=(232, 228, 218)); p = A([W / 2, H / 2])
        for _ in range(int(g.integers(3, 6))):
            pts = [p.copy()]; d = g.normal(0, 1, 2)
            for _ in range(14): d = d + g.normal(0, .8, 2); pts.append(np.clip(pts[-1] + d / np.linalg.norm(d) * W * .07, W * .1, W * .9))
            q.line([tuple(x) for x in pts], fill=(20, 20, 20), width=int(g.integers(3, 9)), joint='curve')
    elif kind == 'portrait':
        for y in range(H): v = int(190 - 120 * y / H); q.line((0, y, W, y), fill=(v, v, v))
        figure(q, W, H, (24, 24, 24), g); q.ellipse((W * .45, H * .2, W * .55, H * .27), fill=(120, 120, 120))
    elif kind == 'stripes':
        x = 0
        while x < W: w_ = int(g.integers(W // 14, W // 5)); q.rectangle((x, 0, x + w_, H), fill=tuple(int(v) for v in g.integers(30, 230, 3))); x += w_
    elif kind.startswith('text:'):
        bg, fg = ((20, 20, 20), (236, 232, 222)) if g.random() < .5 else ((236, 232, 222), (20, 20, 20)); q.rectangle((0, 0, W, H), fill=bg)
        q.text((W // 2, H * .42), kind[5:], font=font(int(W * .26), FI), fill=fg if g.random() < .6 else (200, 40, 40), anchor='mm', align='center', spacing=-4); q.rectangle((W * .12, H * .78, W * .88, H * .8), fill=fg)
    if mat: q.rectangle((fw, fw, W - 1 - fw, H - 1 - fw), outline=(232, 228, 220), width=mat)
    q.rectangle((0, 0, W - 1, H - 1), outline=frame, width=fw); return A(j).astype(np.float32) * (1 + .05 * wn(H, W, 1.5))[..., None]
def persian(W, H, bg, border, accent, cream):
    j = Image.new('RGB', (W, H), bg); q = ImageDraw.Draw(j); b = max(18, W // 10); lw = max(3, b // 7)
    q.rectangle((0, 0, W - 1, H - 1), fill=border); q.rectangle((b, b, W - 1 - b, H - 1 - b), fill=bg)
    q.rectangle((b // 3, b // 3, W - 1 - b // 3, H - 1 - b // 3), outline=cream, width=lw); q.rectangle((b - lw, b - lw, W - 1 - b + lw, H - 1 - b + lw), outline=cream, width=lw)
    for x in np.arange(b, W - b, b * .9):
        for y in (b / 2, H - 1 - b / 2): q.regular_polygon((x, y, b * .2), 4, fill=accent)
    for y in np.arange(b, H - b, b * .9):
        for x in (b / 2, W - 1 - b / 2): q.regular_polygon((x, y, b * .2), 4, fill=accent)
    s = b * .8
    for i, y in enumerate(np.arange(b * 1.6, H - b * 1.4, s)):
        for x in np.arange(b * 1.6 + (s / 2 if i % 2 else 0), W - b * 1.4, s): q.regular_polygon((x, y, s * .15), 4, fill=accent)
    dia = lambda cx, cy, rx, ry, col: q.polygon([(cx, cy - ry), (cx + rx, cy), (cx, cy + ry), (cx - rx, cy)], fill=col)
    for f, col in ((.36, border), (.29, cream), (.22, accent), (.13, bg), (.05, cream)):
        dia(W / 2, H / 2, W * f, H * f * .75, col)
        for cx, cy in ((b, b), (W - b, b), (b, H - b), (W - b, H - b)): dia(cx, cy, W * f * .5, H * f * .38, col)
    q.rectangle((0, 0, W - 1, b // 3), fill=border); q.rectangle((0, H - 1 - b // 3, W - 1, H - 1), fill=border)
    a = A(j).astype(np.float32) * (1 + .1 * wn(H, W, 1.2))[..., None]; w = ss(1.2, 2.2, wn(H, W, 18))[..., None]; return dirt(a * (1 - .3 * w) + A([180, 160, 140.]) * .3 * w, 1.0)
def tribal(W, H):
    j = Image.new('RGB', (W, H), (226, 220, 204)); q = ImageDraw.Draw(j); b = 28; K, Rr = (24, 22, 22), (164, 38, 34)
    q.rectangle((0, 0, W - 1, H - 1), outline=K, width=b); q.rectangle((b + 8, b + 8, W - 9 - b, H - 9 - b), outline=Rr, width=8)
    for k, y in enumerate(range(b + 46, H - b - 30, 64)): q.line([(x, y + (16 if (x // 34) % 2 else -16)) for x in range(b + 16, W - b, 34)], fill=K if k % 2 == 0 else Rr, width=9)
    for x in range(b + 90, W - b - 60, 150): q.polygon([(x, H / 2 - 56), (x + 44, H / 2), (x, H / 2 + 56), (x - 44, H / 2)], fill=Rr, outline=K, width=7); q.regular_polygon((x, H / 2, 12), 4, fill=K)
    a = A(j).astype(np.float32) * (1 + .08 * wn(H, W, 1.2))[..., None]; return dirt(a, 1.4)
def T_atlas():
    im = Image.new('RGBA', (AT, AT), (0, 0, 0, 0))
    def put(n, r, c, al=None):
        R[n] = r; x0, y0, x1, y1 = r; c = np.clip(c, 0, 255).astype(np.uint8); assert c.shape[:2] == (y1 - y0, x1 - x0), n
        a = np.full(c.shape[:2], 255, np.uint8) if al is None else np.clip(al, 0, 255).astype(np.uint8); im.paste(Image.fromarray(np.dstack([c, a])), (x0, y0))
    put('rug1', (0, 0, 512, 768), persian(512, 768, (128, 26, 28), (36, 30, 52), (196, 140, 60), (222, 206, 172)))
    put('rug2', (512, 0, 1280, 512), tribal(768, 512))
    put('rug3', (1280, 0, 1536, 384), persian(256, 384, (34, 44, 82), (140, 32, 30), (200, 160, 80), (220, 204, 170)))
    put('rug4', (1024, 1280, 1536, 1664), persian(512, 384, (170, 140, 104), (96, 40, 30), (120, 60, 40), (226, 214, 190)))
    kinds = ['figure', 'abstract', 'pop', 'ink', 'portrait', 'stripes', 'abstract', 'figure']
    for k in range(8): put('art%d' % k, (k * 256, 768, k * 256 + 256, 1024), art(256, 256, 100 + k, kinds[k], frame=((150, 112, 50) if k % 3 == 0 else (16, 14, 12)), mat=10 if k % 2 else 0))
    pk = ['portrait', 'ink', 'text:NO\nRULES', 'portrait', 'text:RIOT', 'ink', 'text:BAD\nGIRLS', 'portrait']
    for k in range(8): put('post%d' % k, (k * 192, 1024, k * 192 + 192, 1280), art(192, 256, 200 + k, pk[k], frame=(226, 222, 214), fw=6))
    put('art8', (0, 1280, 512, 1664), art(512, 384, 31, 'figure', frame=(140, 104, 46), fw=16)); put('art9', (512, 1280, 896, 1664), art(384, 384, 37, 'abstract', fw=14))
    c = solid(128, 256, (222, 222, 216)); c[96:112, 16:240] = (90, 90, 92); c[100:104] *= .5; c[20:28, 200:230] = (60, 200, 120); c[:4] *= .8; put('ac', (1536, 0, 1792, 128), dirt(c, .6))
    yy, xx = np.mgrid[0:128, 0:128]; r = np.hypot(xx - 64, yy - 64) / 62; put('glow', (1792, 0, 1920, 128), solid(128, 128, (255, 246, 224)) * (1 - .25 * r[..., None]), (r < 1) * 255); put('dark', (1920, 0, 2048, 128), solid(128, 128, (6, 6, 6)))
    c = solid(256, 128, (22, 22, 24)); yy, xx = np.mgrid[0:256, 0:128]
    for cy, rr in ((70, 44), (180, 56)): m = np.hypot(xx - 64, yy - cy) < rr; c[m] = 40; c[np.hypot(xx - 64, yy - cy) < rr * .35] = 14
    put('grille', (1536, 128, 1664, 384), c)
    lf = Image.new('RGBA', (256, 256), (0, 0, 0, 0)); q = ImageDraw.Draw(lf); g = np.random.default_rng(5)
    for _ in range(22):
        a_ = g.uniform(-2.6, -.5); L = g.uniform(70, 125); x0, y0 = 128 + g.uniform(-20, 20), 250; x1, y1 = x0 + np.cos(a_) * L * 1.4, y0 + np.sin(a_) * L * 1.6; col = tuple(int(v) for v in A([46, 96, 44]) * g.uniform(.7, 1.3)) + (255,)
        q.line([(x0, y0), (x1, y1)], fill=(40, 70, 36, 255), width=3); q.ellipse((x1 - 18, y1 - 30, x1 + 18, y1 + 30), fill=col)
    put('leaf', (1664, 128, 1920, 384), A(lf)[..., :3].astype(np.float32), A(lf)[..., 3])
    c = solid(256, 128, (60, 50, 40)); x = 0; g = np.random.default_rng(9)
    while x < 128: w_ = int(g.integers(8, 20)); c[int(g.integers(0, 60)):, x:x + w_] = g.integers(40, 200, 3); c[:, x:x + 1] *= .4; x += w_
    put('books', (1920, 128, 2048, 384), c)
    c = solid(128, 128, (150, 30, 40)); yy, xx = np.mgrid[0:128, 0:128]; c[((xx + yy) // 16) % 2 == 0] = (220, 190, 120); c[(np.abs(xx - 64) + np.abs(yy - 64)) < 30] = (30, 30, 60); put('pillow', (1280, 384, 1408, 512), dirt(c, .8))
    put('bulb', (1408, 384, 1536, 512), solid(128, 128, (255, 236, 200)))
    j = Image.new('RGB', (256, 512), (70, 80, 76)); q = ImageDraw.Draw(j); q.rectangle((14, 14, 241, 497), outline=(50, 58, 56), width=6); q.rectangle((70, 60, 186, 170), fill=(18, 20, 22)); q.rectangle((30, 260, 226, 284), fill=(150, 150, 146)); q.ellipse((200, 300, 220, 320), fill=(170, 170, 160))
    q.text((128, 420), 'NO ENTRY', font=font(30), fill=(200, 200, 190), anchor='mm'); put('door', (1536, 1024, 1792, 1536), dirt(A(j).astype(np.float32), 1.4))
    j = Image.new('RGB', (256, 256), (60, 36, 22)); q = ImageDraw.Draw(j)
    for r_ in range(3):
        for c_ in range(2): x0, y0 = 14 + c_ * 116, 14 + r_ * 78; q.rectangle((x0, y0, x0 + 110, y0 + 70), fill=(78, 48, 28), outline=(36, 22, 12), width=4); q.ellipse((x0 + 48, y0 + 28, x0 + 62, y0 + 42), fill=(196, 160, 80))
    put('cabinet', (1792, 1024, 2048, 1280), A(j).astype(np.float32) * (1 + .08 * aniso(256, 256, 20, 1))[..., None])
    put('woodtex', (1792, 1280, 2048, 1536), solid(256, 256, (112, 74, 44)) * (1 + .15 * aniso(256, 256, 24, .8))[..., None])
    put('shade', (896, 1280, 1024, 1408), solid(128, 128, (24, 26, 24)) * (1 + .1 * wn(128, 128, 4))[..., None])
    return A(im)
for n in ('floor', 'conc', 'brick', 'black', 'steel', 'wood', 'roof', 'leather', 'linen', 'neon', 'atlas'): TEX[n] = np.clip(globals()['T_' + n](), 0, 255).astype(np.uint8)
SIZE = dict(floor=6., conc=4., brick=2.4, black=3., steel=1., wood=2., roof=1.5, leather=.8, linen=1.2)
def aw(n, u, v):
    x0, y0, x1, y1 = R[n]; return np.stack([(x0 + .5 + (x1 - x0 - 1) * np.asarray(u)) / AT, (y0 + .5 + (y1 - y0 - 1) * np.asarray(v)) / AT], -1)

# ================================================================== LIGHTS (baked per vertex): warm pendants, bulbs under the mezzanine, picture lights, the neon, a cold spill from the left
WARM, BULB, PINK, COLD = A([1.0, .76, .48]), A([1.0, .7, .4]), A([1.0, .3, .58]), A([.55, .68, 1.0])
DOWN = A([0, 0, -1.])
LAMPS = [((x, -3.6, 4.9), 30., WARM, DOWN, -.3, .45) for x in (-5.2, 5.2)] + [((FAN[0], FAN[1], 5.9), 12., WARM, DOWN, -.2, .4)] + \
        [((x, 2.7, MZ - .12), 3.2, BULB, DOWN, -.6, .1) for x in (-8, -4, 0, 4, 8)] + [((x, 4.7, 3.0), 1.5, WARM, A([0, 1, -.8]), .2, .7) for x in (-5.2, -.4, 3.4, 7.6)] + \
        [((0, 5.0, 6.15), 7., PINK, A([0, -1, -.3]), -1.2, -1.)] + [((x, 4.6, MTOP + .25), 3., WARM, A([0, .6, 1]), -.2, .3) for x in (-7, 0, 7)] + \
        [((11.2, -1.8, 1.65), 4., WARM, DOWN, -1.2, -1.)] + [((-11.0, -6.5, 5.2), 7., COLD, A([1, .3, -.6]), -1.2, -1.)]
LP = A([l[0] for l in LAMPS], float); LW = A([l[1] for l in LAMPS]); LC = A([l[2] for l in LAMPS]); LD = A([l[3] / np.linalg.norm(l[3]) for l in LAMPS]); LO = A([l[4] for l in LAMPS]); LI = A([l[5] for l in LAMPS])
AMB = A([.055, .048, .042])
def light(P, N):
    d = LP[None] - P[:, None]; r2 = (d ** 2).sum(-1); u = d / np.sqrt(r2 + 1e-6)[..., None]; lam = np.clip((u * N[:, None]).sum(-1) * .85 + .15, 0, 1); cs = -(u * LD[None]).sum(-1); sp = ss(LO, LI, cs)
    x, y, z = P.T; under = (y > MY + .05) & (z < MZ - .02)
    occ = np.where(under[:, None] & (LP[None, :, 1] < MY) , .35, 1.)                    # the mezzanine shades the bed area from the lamps in front of it
    e = ((lam * sp * occ * LW / (r2 + 2.5))[..., None] * LC[None]).sum(1); ao = np.ones(len(P))
    fl = np.where(y > PY, PZ, 0.); vert = np.abs(N[:, 2]) < .5
    ao = np.where(vert, ao * (.62 + .38 * ss(0, 1.0, z - fl)), ao)
    wd = np.minimum.reduce([x - RX0, RX1 - x, y - RY0, RY1 - y]); ao = np.where(N[:, 2] > .5, ao * (.68 + .32 * ss(0, 1.3, wd)), ao)
    ao = np.where((N[:, 2] < -.5) & (z > RZ - 1), ao * .6, ao); ao = np.where(under, ao * .8, ao)
    col = e * ao[:, None] + AMB * ao[:, None]; return np.clip(1.25 * (1 - np.exp(-1.2 * col)) ** 1.5, 0, 1)

# ================================================================== GEOMETRY
G, ORG = {}, {}; XF = [np.eye(3), np.zeros(3)]
def rot(yaw=0, pitch=0, roll=0):
    y, p, r = np.radians([yaw, pitch, roll]); Rz = A([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]]); Rx = A([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]); Ry = A([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]]); return Rz @ Rx @ Ry
def place(x=0, y=0, z=0, yaw=0, pitch=0, roll=0): XF[0] = rot(yaw, pitch, roll); XF[1] = A([x, y, z], float)
def unplace(): XF[0] = np.eye(3); XF[1] = np.zeros(3)
def surf(node, tex, P, UV, face=None, glow=None, mul=None, N=None):
    P = np.asarray(P, float) @ XF[0].T + XF[1]; UV = np.asarray(UV, float)
    Pu = np.gradient(P, axis=1) if P.shape[1] > 1 else np.zeros_like(P); Pv = np.gradient(P, axis=0) if P.shape[0] > 1 else np.zeros_like(P); Ng = np.cross(Pu, Pv)
    N = Ng if N is None else np.broadcast_to(np.asarray(N, float) @ XF[0].T, P.shape).copy()
    if face is not None and (Ng.reshape(-1, 3) @ (XF[0] @ A(face, float))).sum() < 0: P, UV, N = P[:, ::-1], UV[:, ::-1], N[:, ::-1]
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
    for f in faces: quad(node, tex, *F[f], uv=(uv.get(f, uv.get('*')) if isinstance(uv, dict) else uv), step=step, glow=glow)
def cyl(node, tex, p, q, r, n=8, uv=None, step=2.5, glow=None, r2=None, cap=False):
    p, q = A(p, float), A(q, float); d = q - p; L = np.linalg.norm(d); a = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 * L else [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(d / L, a); r2 = r if r2 is None else r2
    th = np.linspace(0, 2 * np.pi, n + 1); nv = max(1, int(np.ceil(L / step))); t = np.linspace(0, 1, nv + 1); rr = r + (r2 - r) * t
    ring = np.cos(th)[None, :, None] * a + np.sin(th)[None, :, None] * b; P = p + t[:, None, None] * d + rr[:, None, None] * ring
    if isinstance(uv, str): UV = aw(uv, np.broadcast_to(th / (2 * np.pi), (nv + 1, n + 1)), np.broadcast_to(1 - t[:, None], (nv + 1, n + 1)))
    else: sz = SIZE[tex]; UV = np.stack(np.broadcast_arrays(th[None] * max(r, r2) / sz, -t[:, None] * L / sz), -1)
    surf(node, tex, P, UV, None, glow, N=np.broadcast_to(ring, P.shape) if r == r2 else None)
    if cap: P2 = q + np.linspace(0, 1, 2)[:, None, None] * r2 * ring[0][None]; surf(node, tex, P2, aw(uv, np.zeros(P2.shape[:2]) + .5, np.zeros(P2.shape[:2]) + .5) if isinstance(uv, str) else P2[..., :2] / SIZE[tex], d, glow)
def blob(node, tex, x, y, z, rx, ry, rz, yaw=0, n=9, m=6, flat=0, uvname=None, seed=0):
    g_ = np.random.default_rng(seed); th = np.linspace(0, 2 * np.pi, n + 1); ph = np.linspace(-np.pi / 2, np.pi / 2, m + 1); T_, Ph = np.meshgrid(th, ph); k = 1 + .08 * g_.normal(0, 1, T_.shape); k[:, -1] = k[:, 0]; k[0] = k[0].mean(); k[-1] = k[-1].mean()
    P = np.stack([rx * k * np.cos(Ph) * np.cos(T_), ry * k * np.cos(Ph) * np.sin(T_), rz * np.maximum(np.sin(Ph) * k, -flat if flat else -9)], -1)
    place(x, y, z, yaw); surf(node, tex, P, aw(uvname, T_ / (2 * np.pi), (Ph + np.pi / 2) / np.pi) if uvname else np.stack([T_, Ph], -1) * .3, None); unplace()
def disk(node, tex, c, r, z, uv, n=14, face=(0, 0, 1)):
    th = np.linspace(0, 2 * np.pi, n + 1); P = A(c, float)[None, None, :] + np.linspace(0, 1, 2)[:, None, None] * r * np.stack([np.cos(th), np.sin(th), 0 * th], -1)[None]; P[..., 2] = z
    surf(node, tex, P, aw(uv, .5 + .5 * P[..., 0] / r * 0 + .5 * np.cos(th)[None] * np.linspace(0, 1, 2)[:, None] * .98, .5 + .5 * np.sin(th)[None] * np.linspace(0, 1, 2)[:, None] * .98), face)
def onwall(n, wall, a, cz, w, h, off=.03):
    """an atlas picture on a wall; a = position along the wall, read left to right as seen from the room"""
    if wall == 'back': quad(C, 'atlas', (a - w / 2, RY1 - off, cz - h / 2), (w, 0, 0), (0, 0, h), uv=n, step=9, face=(0, -1, 0))
    elif wall == 'left': quad(C, 'atlas', (RX0 + off, a - w / 2, cz - h / 2), (0, w, 0), (0, 0, h), uv=n, step=9, face=(1, 0, 0))
    elif wall == 'right': quad(C, 'atlas', (RX1 - off, a + w / 2, cz - h / 2), (0, -w, 0), (0, 0, h), uv=n, step=9, face=(-1, 0, 0))
    else: quad(C, 'atlas', (a + w / 2, RY0 + off, cz - h / 2), (-w, 0, 0), (0, 0, h), uv=n, step=9, face=(0, 1, 0))

# ------------------------------------------------------------------ shell
C = 'Camp'
quad(C, 'floor', (RX0, RY0, 0), (RX1 - RX0, 0, 0), (0, PY - RY0, 0), step=1.0, face=(0, 0, 1))
quad(C, 'wood', (RX0, PY, PZ), (RX1 - RX0, 0, 0), (0, RY1 - PY, 0), step=1.0, face=(0, 0, 1))                  # the raised floor at the back
quad(C, 'steel', (RX0, PY, 0), (RX1 - RX0, 0, 0), (0, 0, PZ), step=1.0, face=(0, -1, 0)); box(C, 'steel', (RX0, PY - .04, PZ - .03), (RX1, PY + .03, PZ + .01), faces='yZ', step=2)
quad(C, 'conc', (RX0, RY1, 0), (0, RY0 - RY1, 0), (0, 0, RZ), step=1.0, face=(1, 0, 0)); quad(C, 'conc', (RX1, RY0, 0), (0, RY1 - RY0, 0), (0, 0, RZ), step=1.0, face=(-1, 0, 0))
quad(C, 'conc', (RX1, RY0, 0), (RX0 - RX1, 0, 0), (0, 0, RZ), step=1.2, face=(0, 1, 0))
quad(C, 'brick', (RX0, RY1, PZ), (RX1 - RX0, 0, 0), (0, 0, MZ - PZ), step=.8, face=(0, -1, 0)); quad(C, 'black', (RX0, RY1, MTOP), (RX1 - RX0, 0, 0), (0, 0, RZ - MTOP), step=1.0, face=(0, -1, 0))
quad(C, 'roof', (RX0, RY0, RZ), (RX1 - RX0, 0, 0), (0, RY1 - RY0, 0), step=1.5, face=(0, 0, -1))
for x in np.arange(-10.5, 11, 3.):                                               # roof beams and purlins
    box(C, 'steel', (x - .1, RY0, RZ - .42), (x + .1, RY1, RZ), faces='xXz', step=2); box(C, 'steel', (x - .16, RY0, RZ - .45), (x + .16, RY1, RZ - .42), faces='xXzZ', step=2)
for y in np.arange(-8.5, 5, 2.5): box(C, 'steel', (RX0, y - .05, RZ - .2), (RX1, y + .05, RZ), faces='yYz', step=2)
# ------------------------------------------------------------------ mezzanine
quad(C, 'wood', (RX0, MY, MTOP), (RX1 - RX0, 0, 0), (0, RY1 - MY, 0), step=1.2, face=(0, 0, 1)); quad(C, 'steel', (RX0, MY, MZ), (RX1 - RX0, 0, 0), (0, RY1 - MY, 0), step=1.0, face=(0, 0, -1))
for y in np.arange(MY + .8, RY1, 1.2): box(C, 'steel', (RX0, y - .06, MZ - .2), (RX1, y + .06, MZ), faces='yYz', step=2)
box(C, 'steel', (RX0, MY - .14, MZ - .3), (RX1, MY + .02, MTOP + .06), faces='yzZ', step=1.0)              # the I-beam fascia
for x in (-8.5, -3, 3, 8.5): box(C, 'steel', (x - .11, MY - .1, PZ), (x + .11, MY + .12, MZ - .3), faces='xXyY', step=1)
RL = MY - .06
for x in np.arange(SX1 + .25, RX1, 1.25): cyl(C, 'steel', (x, RL, MTOP), (x, RL, MTOP + 1.02), .025, 6, step=3)
for zz, rr in ((1.0, .032), (.66, .014), (.33, .014)): cyl(C, 'steel', (SX1 + .25, RL, MTOP + zz), (RX1, RL, MTOP + zz), rr, 6, step=3)
box(C, 'steel', (SX1 + .25, RL - .01, MTOP), (RX1, RL + .01, MTOP + .1), faces='yY', step=3)
# ------------------------------------------------------------------ steel stair up the left wall
n_ = 14; rise, run = MTOP / n_, (SY1 - SY0) / n_
for k in range(n_):
    y = SY0 + k * run; z = (k + 1) * rise; box(C, 'wood', (SX0, y, z - .05), (SX1, y + run + .05, z), faces='yZxX', step=2)
for x in (SX0 - .03, SX1 + .03):
    quad(C, 'steel', (x, SY0 - .15, -.05), (0, SY1 - SY0 + .2, MTOP + .05), (0, 0, .32), step=1.5, face=(np.sign(x - (SX0 + SX1) / 2), 0, 0))
for k in range(0, n_ + 1, 3): y = SY0 + k * run + run / 2; z = (k + 1) * rise; cyl(C, 'steel', (SX1 + .05, y, z), (SX1 + .05, y, z + .95), .022, 6, step=3)
cyl(C, 'steel', (SX1 + .05, SY0 + run / 2, rise + .95), (SX1 + .05, SY1 - run / 2, MTOP + .95), .028, 6, step=2)
# ------------------------------------------------------------------ walls: art, posters, AC, door
for k, (a, cz, w, h) in enumerate([(-9.6, 1.8, .9, .9), (-7.4, 2.25, .7, .7), (-7.2, 1.35, .6, .6), (3.4, 2.0, 1.4, 1.05), (1.5, 2.45, .6, .6), (1.45, 1.55, .55, .55), (7.6, 2.0, 1.0, 1.0), (9.6, 2.4, .6, .6), (9.7, 1.5, .7, .7), (-5.2, 2.15, 1.1, 1.1)]):
    onwall('art%d' % (k % 8) if k not in (3, 9) else ('art8' if k == 3 else 'art9'), 'back', a, cz, w, h)
onwall('art9', 'back', -1.6, 2.05, 1.1, 1.1)
for x in (-5.2, -.4, 3.4, 7.6):                                                    # picture lights
    box(C, 'steel', (x - .3, RY1 - .2, 2.95), (x + .3, RY1 - .02, 3.02)); quad(C, 'atlas', (x - .28, RY1 - .19, 2.949), (.56, 0, 0), (0, .16, 0), uv='bulb', glow=(1.5, 1.2, .8), face=(0, 0, -1))
g_ = np.random.default_rng(3); xs = list(np.arange(-10.6, 10.8, .78))
for k, x in enumerate(xs):
    if abs(x) < 2.9: continue
    for row, zc in enumerate((4.35, 5.4, 6.4)):
        if g_.random() < .22: continue
        s = g_.uniform(.48, .62); onwall('post%d' % g_.integers(8), 'back', x + g_.uniform(-.06, .06), zc + g_.uniform(-.08, .08), s, s * 1.33)
for z0 in (3.85, 4.75): onwall('post%d' % (int(z0) % 8), 'back', -2.2 + (z0 > 4) * 4.4, z0, .5, .66)
onwall('art2', 'right', -4.4, 1.9, .9, .9); onwall('art5', 'right', -3.0, 2.15, .6, .6); onwall('art0', 'right', 1.5, 5.2, 1.2, 1.2); onwall('post2', 'left', -7.5, 4.6, .8, 1.06); onwall('art4', 'left', 2.8, 5.0, .9, .9)
box(C, 'atlas', (RX0 + .02, -3.2, 5.3), (RX0 + .26, -2.0, 5.76), uv={'X': 'ac', '*': 'ac'}, faces='XyYzZ', step=9)                      # wall AC unit
cyl(C, 'steel', (RX0 + .1, -2.1, 5.3), (RX0 + .1, -2.1, .2), .02, 5, step=4)
onwall('door', 'right', -8.3, 1.08, 1.0, 2.1, off=.02); box(C, 'steel', (RX1 - .08, -8.88, 0), (RX1, -7.72, 2.22), faces='xyYZ', step=3)
# ------------------------------------------------------------------ neon (own node so the game can keep it lit in a blackout)
N_ = 'Neon'; ORG[N_] = A([0, RY1 - .12, 6.1]); quad(N_, 'neon', (-2.7, RY1 - .12, 5.42), (5.4, 0, 0), (0, 0, 1.35), uv=(0, 1, 1, 0), step=9, glow=(1, 1, 1), face=(0, -1, 0))
# ------------------------------------------------------------------ ceiling fan (own node, spun round its origin) and pendant lamps
F_ = 'Fan'; ORG[F_] = FAN.copy()
cyl(C, 'steel', FAN + (0, 0, .05), (FAN[0], FAN[1], RZ - .42), .025, 6, step=3); cyl(F_, 'steel', FAN - (0, 0, .12), FAN + (0, 0, .08), .17, 12, step=1, cap=False)
cyl(F_, 'atlas', FAN - (0, 0, .12), FAN - (0, 0, .2), .17, 12, uv='shade', r2=.06, step=1)
for k in range(5):
    a = k * 2 * np.pi / 5; d = A([np.cos(a), np.sin(a), 0]); s_ = A([-np.sin(a), np.cos(a), 0]); p0 = FAN + d * .2 - (0, 0, .02)
    quad(F_, 'atlas', p0 - s_ * .08, d * .95, s_ * .17 + A([0, 0, .03]), uv='woodtex', step=9, face=(0, 0, -1)); quad(F_, 'atlas', p0 - s_ * .08 + A([0, 0, .006]), d * .95, s_ * .17 + A([0, 0, .03]), uv='woodtex', step=9, face=(0, 0, 1))
for x in (-5.2, 5.2):
    cyl(C, 'steel', (x, -3.6, RZ - .42), (x, -3.6, 5.32), .008, 4, step=9); cyl(C, 'atlas', (x, -3.6, 5.32), (x, -3.6, 4.98), .05, 12, uv='shade', r2=.34, step=1)
    quad(C, 'atlas', (x - .24, -3.36, 4.995), (.48, 0, 0), (0, -.48, 0), uv='glow', glow=(1.8, 1.45, 1.0), face=(0, 0, -1))
for x in (-8, -4, 0, 4, 8):                                                        # bare bulbs under the mezzanine
    cyl(C, 'steel', (x, 2.7, MZ - .2), (x, 2.7, MZ), .006, 4, step=9); cyl(C, 'atlas', (x, 2.7, MZ - .2), (x, 2.7, MZ - .32), .045, 8, uv='bulb', r2=.02, step=9, glow=(1.6, 1.3, .9))
# ------------------------------------------------------------------ furniture
# bed on the platform, under the paintings
box(C, 'steel', (4.0, 3.15, PZ), (6.5, 5.45, PZ + .28), faces='xXyZ', step=2)
box(C, 'linen', (4.05, 3.2, PZ + .28), (6.45, 5.42, PZ + .52), faces='xXyZ', step=.6); box(C, 'linen', (3.97, 3.1, PZ + .18), (6.53, 4.5, PZ + .56), faces='xXyZ', step=.6)
for x in (4.65, 5.85): blob(C, 'linen', x, 5.05, PZ + .62, .42, .2, .12, seed=int(x * 10))
blob(C, 'atlas', 5.3, 4.8, PZ + .66, .3, .1, .2, yaw=8, uvname='pillow', seed=3)
quad(C, 'atlas', (3.5, .9, PZ + .005), (3.6, 0, 0), (0, 4.4, 0), uv='rug1', step=1.0, face=(0, 0, 1))
for x in (3.05, 7.45): box(C, 'atlas', (x - .26, 4.95, PZ), (x + .26, 5.42, PZ + 1.3), uv={'y': 'grille', '*': 'dark'}, faces='xXyZ', step=9)     # speakers
# wardrobe, dresser, books, plant on the left of the platform
box(C, 'atlas', (-9.6, 4.75, PZ), (-8.2, 5.45, PZ + 2.0), uv={'y': 'cabinet', '*': 'woodtex'}, faces='xXyZ', step=9)
box(C, 'atlas', (-7.4, 5.0, PZ), (-5.9, 5.45, PZ + .85), uv={'y': 'cabinet', '*': 'woodtex'}, faces='xXyZ', step=9); box(C, 'atlas', (-7.2, 5.15, PZ + .85), (-6.4, 5.4, PZ + 1.05), uv={'y': 'books', '*': 'books'}, faces='xXyZ', step=9)
def plant(x, y, z, s=1.):
    cyl(C, 'atlas', (x, y, z), (x, y, z + .45 * s), .17 * s, 10, uv='shade', r2=.22 * s, step=9)
    for a in (0, 60, 120): place(x, y, z + .38 * s, a); quad(C, 'atlas', (-.55 * s, 0, 0), (1.1 * s, 0, 0), (0, 0, 1.2 * s), uv='leaf', step=9, face=(0, -1, 0)); unplace()
plant(-10.9, 4.9, PZ, 1.1); plant(8.6, 4.9, PZ, 1.2); plant(-8.0, 4.9, MTOP, .9); plant(9.4, 4.4, MTOP, 1.0); plant(11.3, -.6, 0, 1.0)
# leather sofa on the right, facing the fight, with a rug, a round table and a floor lamp
place(10.85, -4.3, 0)
box(C, 'leather', (-.8, -1.9, .1), (.7, 1.9, .45), faces='xXyYZ', step=.5); box(C, 'leather', (.3, -1.9, .45), (.75, 1.9, 1.0), faces='xXyYZ', step=.5)
for s in (-1, 1): box(C, 'leather', (-.8, s * 1.9 - (.28 if s > 0 else 0), .1), (.75, s * 1.9 + (.0 if s > 0 else .28), .7), faces='xXyYZ', step=.5)
for x in (-.7, .65):
    for y in (-1.8, 1.8): box(C, 'steel', (x - .03, y - .03, 0), (x + .03, y + .03, .1), faces='xXyY', step=9)
unplace()                                                                          # blob() places itself, so the cushions go in world coordinates
for y in (-1.0, .2, 1.2): blob(C, 'leather', 10.65, -4.3 + y, .5, .55, .55, .1, seed=int(y * 10 + 50), flat=.5)
for y in (-.9, .9): blob(C, 'linen', 11.2, -4.3 + y, .8, .14, .3, .28, seed=int(y * 10 + 70))
quad(C, 'atlas', (9.4, -7.4, .004), (2.4, 0, 0), (0, 5.2, 0), uv='rug4', step=1.0, face=(0, 0, 1))
cyl(C, 'steel', (10.4, -7.9, 0), (10.4, -7.9, .42), .04, 6, step=9); cyl(C, 'atlas', (10.4, -7.9, .42), (10.4, -7.9, .46), .5, 16, uv='woodtex', step=9, cap=True)
blob(C, 'atlas', 10.3, -7.85, .5, .2, .2, .04, uvname='pillow', seed=8, flat=.5)
cyl(C, 'steel', (11.2, -1.8, 0), (11.2, -1.8, 1.55), .02, 6, step=9); cyl(C, 'atlas', (11.2, -1.8, 1.85), (11.2, -1.8, 1.5), .12, 12, uv='glow', r2=.24, step=9, glow=(1.5, 1.15, .75))
# rugs on the main floor: the big tribal one in the fight lane, a navy one at the foot of the stair
quad(C, 'atlas', (-3.9, -6.3, .003), (7.8, 0, 0), (0, 4.6, 0), uv='rug2', step=.9, face=(0, 0, 1)); quad(C, 'atlas', (-9.9, -8.8, .004), (2.0, 0, 0), (0, 3.0, 0), uv='rug3', step=1.0, face=(0, 0, 1))
# odds and ends on the floor edges: a duffel bag, a crate, a mic stand
blob(C, 'leather', -9.6, -1.0, .16, .4, .2, .18, yaw=20, seed=11, flat=.6); box(C, 'atlas', (-10.2, 1.4, PZ), (-9.6, 2.0, PZ + .55), uv='woodtex', faces='xXyYZ', step=9)
cyl(C, 'steel', (8.8, 2.0, PZ), (8.8, 2.0, PZ + 1.5), .012, 5, step=9)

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
NODES = [C, F_, N_]
for node in NODES:
    pr = []; o = ORG.get(node, np.zeros(3))
    for (nd, tex), g in G.items():
        if nd != node: continue
        P_, N2, UV, Cc, I = [np.concatenate(g[k]) for k in ('P', 'N', 'UV', 'C', 'T')]; tot += len(I); lin = np.c_[np.clip(Cc, 0, 1), np.ones(len(Cc))]
        pr.append(dict(attributes=dict(POSITION=acc(gl(P_ - o), 'VEC3', 5126, 34962, True), NORMAL=acc(gl(N2), 'VEC3', 5126, 34962), TEXCOORD_0=acc(UV.astype('<f4'), 'VEC2', 5126, 34962), COLOR_0=acc((lin * 255).round().astype('u1'), 'VEC4', 5121, 34962, normalized=True)),
                       indices=acc(I.astype('<u4').ravel(), 'SCALAR', 5125, 34963), material=texs.index(tex)))
    idx[node] = len(meshes); meshes.append(dict(name=node, primitives=pr)); print('%-6s %6d tris' % (node, sum(accs[p['indices']]['count'] // 3 for p in pr)))
for n, t in TEX.items():
    b = io.BytesIO(); Image.fromarray(t).save(b, 'PNG', optimize=True) if t.shape[2] == 4 else Image.fromarray(t).save(b, 'JPEG', quality=90); images.append(dict(name='camp_' + n, bufferView=view(b.getvalue()), mimeType='image/png' if t.shape[2] == 4 else 'image/jpeg'))
g3 = lambda p: [float(p[0]), float(p[2]), float(-p[1])]
nodes = [dict(name=n, mesh=idx[n], translation=g3(ORG.get(n, np.zeros(3)))) for n in NODES]
nodes += [dict(name='Spawn_P1', translation=[-1.35, 0, 3.6], rotation=[0, .70710678, 0, .70710678]), dict(name='Spawn_P2', translation=[1.35, 0, 3.6], rotation=[0, -.70710678, 0, .70710678]), dict(name='Camera_Fight', translation=[0, 1.75, 7.4])]
nodes.append(dict(name='Camp_Map', children=list(range(len(nodes))), extras=dict(out_every=28.0, out_len=3.6, mezz=MTOP, deck=PZ)))
def mat(i, n):
    m = dict(name='camp_' + n, doubleSided=n in ('atlas', 'neon'), extensions=dict(KHR_materials_unlit={}), pbrMetallicRoughness=dict(baseColorTexture=dict(index=i), metallicFactor=0, roughnessFactor=.9))
    if n == 'atlas': m.update(alphaMode='MASK', alphaCutoff=.5)
    if n == 'neon': m['alphaMode'] = 'BLEND'
    return m
js = dict(asset=dict(version='2.0', generator='build_camp'), extensionsUsed=['KHR_materials_unlit'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, materials=[mat(i, n) for i, n in enumerate(texs)],
          textures=[dict(source=i, sampler=0) for i in range(len(texs))], images=images, samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], buffers=[dict(byteLength=0)])
while len(buf) % 4: buf.append(0)
js['buffers'][0]['byteLength'] = len(buf); j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh: fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', tot, 'tris', round((28 + len(j) + len(buf)) / 1e6, 2), 'MB')
