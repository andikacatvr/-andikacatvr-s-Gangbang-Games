# --- church-specific part of build_church.py (assemble.py glues the shared helpers from the snow builder around it) ---
NX, AX, Y0, Y1 = 17.5, 24.0, -40.0, 26.0                  # nave half width (pier line), aisle wall, west wall, east wall
FX, RR, TOP, DECK, HY0, HY1 = 9.4, 3.2, 3.5, 15.6, -9.5, 0.2    # halfpipe: flat half length, transition radius, deck height, deck end, near / far side
SPRING, APEX, ARC, ARCT = 24.0, 31.0, 10.0, 14.5
PIERS_Y = [-31, -24, -17, -10, -3, 4, 11, 18]
CH = .6                                                    # chancel floor height (3 steps)

# ================================================================== TEXTURES
def T_stone():
    N = 512; rows = np.arange(N) // 64; off = (rows % 2) * 64; X = np.arange(N)[None, :] + off[:, None]
    c = solid(N, N, (150, 140, 122)) * (1 + .06 * wn(N, N, 1.5))[..., None]; bv = rng.normal(0, .06, (8, 8)); c *= (1 + bv[rows[:, None] % 8, (X // 128) % 8])[..., None]
    c[(X % 128 < 3) | ((np.arange(N) % 64)[:, None] < 3)] *= .55; return dirt(c, 1.3)
def T_plaster():
    N = 512; c = solid(N, N, (170, 132, 98)) * (1 + .08 * wn(N, N, 30))[..., None]; pe = ss(1.2, 1.5, wn(N, N, 5) + .5 * wn(N, N, 1.5))[..., None]; c = c * (1 - pe) + A([206, 198, 182.]) * pe
    c[:40] = c[:40] * .5 + A([120, 40, 36.]) * .5; return dirt(c, 1.6)
def T_vault():
    N = 512; yy, xx = np.mgrid[0:N, 0:N]; c = solid(N, N, (140, 112, 76)) * (1 + .1 * wn(N, N, 20))[..., None]
    r = np.hypot(xx % 64 - 32, yy % 64 - 32); ring = (np.abs(r - 22) < 2.5) | (np.abs(r - 9) < 2.2) | ((np.abs(xx % 64 - 32) < 1.5) & (r < 20)); c[ring] = c[ring] * .35 + A([206, 172, 92.]) * .65
    rib = (np.abs(xx - yy) < 10) | (np.abs(xx + yy - N) < 10); c[rib] = A([112, 104, 92.]) * (1 + .05 * wn(N, N, 2))[rib][:, None]; return dirt(c, 1.4)
def T_tile():
    N = 512; yy, xx = np.mgrid[0:N, 0:N]; chk = ((xx // 64 + yy // 64) % 2).astype(bool); c = np.where(chk[..., None], A([120, 56, 44.]), A([146, 140, 128.])) * (1 + .07 * wn(N, N, 3))[..., None]
    c[(xx % 64 < 2) | (yy % 64 < 2)] *= .6; return dirt(c, 2.0)
def T_wood():                                                                    # masonite ramp skin, 4 m: sheets, screw rows, wheel scuffs along u
    N = 512; c = solid(N, N, (150, 134, 112)) * (1 + .05 * wn(N, N, 12) + .03 * wn(N, N, 1))[..., None]; yy, xx = np.mgrid[0:N, 0:N]
    sc = ss(.8, 2.2, wn(N, N, 1.2) * .4 + np.abs(wn(N, 1, 3)) * 1.2) * ss(-.5, 1, wn(N, N, 25)); c *= (1 - .35 * sc)[..., None]
    c[(xx % 156 < 2) | (yy % 156 < 2)] *= .82; c[((xx % 156) % 26 < 2) & ((yy % 156) % 39 < 2)] *= .7; return c
def T_ply():
    N = 512; c = solid(N, N, (176, 146, 106)) * (1 + .1 * wn(N, 1, 1.5) + .06 * wn(N, N, 6))[..., None]; c[:, (np.arange(N) % 156) < 3] *= .55; return dirt(c, 1.2)
def lancet(W, H, pal, seed, med=3):
    g = np.random.default_rng(seed); j = Image.new('RGBA', (W, H), (0, 0, 0, 0)); q = ImageDraw.Draw(j); cw = W // 6
    for y in range(0, H, cw):
        for x in range(0, W, cw): q.rectangle((x, y, x + cw, y + cw), fill=tuple(int(v) for v in pal[g.integers(len(pal))]) + (255,), outline=(18, 14, 12, 255), width=4)
    for k in range(med):
        cy = int(H * (.32 + .55 * k / max(1, med - 1))) if med > 1 else H // 2; r = int(W * .34); q.ellipse((W // 2 - r, cy - r, W // 2 + r, cy + r), fill=tuple(pal[(k + 2) % len(pal)]) + (255,), outline=(18, 14, 12, 255), width=7)
        r2 = int(r * .55); q.regular_polygon((W // 2, cy, r2), 4 + k, rotation=int(g.integers(0, 90)), fill=tuple(pal[(k + 4) % len(pal)]) + (255,), outline=(18, 14, 12, 255), width=5)
    q.rectangle((0, 0, W - 1, H - 1), outline=(30, 26, 22, 255), width=14); a = A(j).astype(np.float32)
    ah = int(W * .87); yy, xx = np.mgrid[0:H, 0:W]; inside = (yy >= ah) | ((np.hypot(xx - W, yy - ah) <= W) & (np.hypot(xx, yy - ah) <= W)); edge = inside & ~((yy >= ah) & (xx > 10) & (xx < W - 10) | ((np.hypot(xx - W, yy - ah) <= W - 12) & (np.hypot(xx, yy - ah) <= W - 12)))
    a[..., :3] *= (1 + .12 * wn(H, W, 3))[..., None]; a[edge, :3] = (30, 26, 22); a[..., 3] = inside * 255; return a
def rose(N, pal):
    j = Image.new('RGBA', (N, N), (0, 0, 0, 0)); q = ImageDraw.Draw(j); c = N // 2
    q.ellipse((4, 4, N - 4, N - 4), fill=(30, 26, 22, 255)); q.ellipse((16, 16, N - 16, N - 16), fill=tuple(pal[0]) + (255,))
    for k in range(12):
        a_ = k * np.pi / 6; x, y = c + np.cos(a_) * N * .3, c + np.sin(a_) * N * .3; r = N * .12; q.ellipse((x - r, y - r, x + r, y + r), fill=tuple(pal[1 + k % (len(pal) - 1)]) + (255,), outline=(30, 26, 22, 255), width=6)
    q.ellipse((c - N * .14, c - N * .14, c + N * .14, c + N * .14), fill=tuple(pal[2]) + (255,), outline=(30, 26, 22, 255), width=8); return A(j).astype(np.float32)
PAL = [(40, 70, 170), (170, 30, 40), (210, 160, 50), (40, 120, 70), (110, 50, 140), (60, 140, 200)]
def T_glass():
    c = np.zeros((1024, 1024, 4), np.float32); c[:, :512] = lancet(512, 1024, PAL, 1); c[:512, 512:] = rose(512, PAL); c[512:, 512:] = cv2.resize(lancet(256, 512, [(50, 60, 150), (150, 40, 60), (200, 170, 70), (70, 110, 160)], 2, 2), (512, 512), interpolation=cv2.INTER_AREA); return c
GLS = dict(lancet=(0, 1, .5, 0), rose=(.5, .5, 1, 0), small=(.5, 1, 1, .5))          # quad uv: bottom edge first (v grows downward in the image)
def T_shaft():
    H, W = 256, 128; u = np.linspace(-1, 1, W)[None]; v = np.linspace(0, 1, H)[:, None]; a = ss(1, .6, np.abs(u)) * (1 - v) ** 1.3 * (.6 + .4 * ss(-1.2, 1.2, wn(1, W, 3)))
    c = np.zeros((H, W, 4), np.float32); c[..., :3] = 255; c[..., 3] = np.clip(a, 0, 1) * 255; return c
def T_halo():
    N = 128; yy, xx = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1; a = np.clip(1 - np.hypot(xx, yy), 0, 1) ** 1.8; c = np.zeros((N, N, 4), np.float32); c[..., :3] = 255; c[..., 3] = a * 255; return c
def T_pool():
    N = 256; yy, xx = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1; a = np.clip(1 - np.hypot(xx, yy), 0, 1) ** 1.2 * (1 + .2 * wn(N, N, 5)); c = np.zeros((N, N, 4), np.float32); c[..., :3] = 255; c[..., 3] = np.clip(a, 0, 1) * 255; return c
# ---- graffiti: 4 x 4 sheet of 512 cells, each drawn at its own aspect
def layer(W, H, draw):
    j = Image.new('L', (W, H), 0); draw(ImageDraw.Draw(j)); return A(j).astype(np.float32) / 255
def piece(text, W, H, c0, c1, out, seed, f=FI, rot=-5, size=None):
    g = np.random.default_rng(seed); s = size or int(min(H * .55, W / max(1, len(text)) * 1.75)); fnt = font(s, f); so = int(s * .09)
    fill = layer(W, H, lambda q: q.text((W // 2, H // 2), text, font=fnt, anchor='mm', fill=255)); outl = layer(W, H, lambda q: q.text((W // 2, H // 2), text, font=fnt, anchor='mm', stroke_width=so, fill=255, stroke_fill=255))
    shad = layer(W, H, lambda q: q.text((W // 2 + so, H // 2 + so), text, font=fnt, anchor='mm', stroke_width=int(so * 1.6), fill=255, stroke_fill=255))
    t = np.linspace(0, 1, H)[:, None, None]; grad = A(c0, float) * (1 - t) + A(c1, float) * t; c = np.zeros((H, W, 3)); a = np.maximum(shad, outl)
    c[:] = 12; c = c * (1 - outl[..., None]) + A(out, float) * outl[..., None]; c = c * (1 - fill[..., None]) + grad * fill[..., None]
    hi = fill * ss(.6, 1.6, wn(H, W, 6)) * (np.arange(H)[:, None] < H * .5); c = c * (1 - .6 * hi[..., None]) + 255 * .6 * hi[..., None]
    for _ in range(int(W / 40)):                                                   # drips
        x = g.integers(0, W); col = np.nonzero(outl[:, x] > .5)[0]
        if len(col): y0 = col.max(); L = g.integers(10, int(H * .25)); c[y0:y0 + L, max(0, x - 2):x + 2] = out; a[y0:y0 + L, max(0, x - 2):x + 2] = 1
    im = Image.fromarray(np.dstack([np.clip(c, 0, 255), a * 255]).astype(np.uint8)).rotate(rot, resample=Image.BICUBIC); return A(im).astype(np.float32)
def portrait(W, H):
    j = Image.new('RGBA', (W, H), (0, 0, 0, 0)); q = ImageDraw.Draw(j)
    q.ellipse((W * .05, H * .05, W * .95, H * .95), fill=(240, 200, 40, 255)); q.ellipse((W * .2, H * .12, W * .8, H * .95), fill=(30, 30, 60, 255))
    q.ellipse((W * .28, H * .22, W * .72, H * .86), fill=(120, 150, 230, 255)); q.polygon([(W * .28, H * .5), (W * .72, H * .5), (W * .72, H * .86), (W * .28, H * .86)], fill=(90, 110, 200, 255))
    for ex in (.40, .60): q.ellipse((W * (ex - .06), H * .44, W * (ex + .06), H * .52), fill=(250, 250, 250, 255)); q.ellipse((W * (ex - .025), H * .455, W * (ex + .025), H * .505), fill=(20, 20, 30, 255))
    q.polygon([(W * .5, H * .52), (W * .46, H * .64), (W * .53, H * .64)], fill=(70, 90, 180, 255)); q.chord((W * .41, H * .66, W * .59, H * .76), 0, 180, fill=(220, 40, 80, 255))
    q.polygon([(W * .2, H * .2), (W * .5, H * .08), (W * .8, H * .2), (W * .74, H * .36), (W * .5, H * .26), (W * .26, H * .36)], fill=(25, 22, 40, 255)); q.line((W * .1, H * .9, W * .9, H * .1), fill=(230, 40, 60, 255), width=int(W * .02))
    return A(j).astype(np.float32)
def wingeye(W, H):
    j = Image.new('RGBA', (W, H), (0, 0, 0, 0)); q = ImageDraw.Draw(j); cx, cy = W / 2, H * .5
    for s_ in (-1, 1):
        for k in range(7): a_ = np.radians(-60 + k * 18); L = W * (.42 - .02 * k); x1, y1 = cx + s_ * np.cos(a_) * L, cy + np.sin(a_) * L * .9; q.line((cx + s_ * W * .1, cy, x1, y1), fill=((200, 60, 200), (120, 220, 255), (250, 250, 250))[k % 3] + (255,), width=int(H * .07))
    q.ellipse((cx - W * .2, cy - H * .16, cx + W * .2, cy + H * .16), fill=(250, 250, 240, 255), outline=(30, 10, 40, 255), width=8); q.ellipse((cx - H * .13, cy - H * .13, cx + H * .13, cy + H * .13), fill=(150, 40, 200, 255)); q.ellipse((cx - H * .06, cy - H * .06, cx + H * .06, cy + H * .06), fill=(10, 10, 10, 255))
    return A(j).astype(np.float32)
def skullhalo(W, H):
    j = Image.new('RGBA', (W, H), (0, 0, 0, 0)); q = ImageDraw.Draw(j); cx = W / 2
    q.ellipse((cx - W * .42, H * .04, cx + W * .42, H * .7), outline=(250, 210, 40, 255), width=int(W * .05)); q.ellipse((cx - W * .28, H * .15, cx + W * .28, H * .65), fill=(240, 240, 230, 255)); q.rectangle((cx - W * .17, H * .55, cx + W * .17, H * .8), fill=(240, 240, 230, 255))
    for ex in (-.12, .12): q.ellipse((cx + W * (ex - .08), H * .33, cx + W * (ex + .08), H * .47), fill=(20, 20, 20, 255))
    q.polygon([(cx, H * .48), (cx - W * .04, H * .56), (cx + W * .04, H * .56)], fill=(20, 20, 20, 255))
    for k in range(5): q.line((cx - W * .14 + k * W * .07, H * .62, cx - W * .14 + k * W * .07, H * .78), fill=(20, 20, 20, 255), width=4)
    for k, c_ in enumerate(((60, 200, 120), (230, 60, 60))): q.rounded_rectangle((cx - W * .45, H * (.84 + k * .07), cx + W * .45, H * (.89 + k * .07)), 8, fill=c_ + (255,))
    return A(j).astype(np.float32)
def boards(W, H):
    j = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    for a_ in (35, -35):
        b = Image.new('RGBA', (W, H), (0, 0, 0, 0)); q = ImageDraw.Draw(b); q.rounded_rectangle((W * .12, H * .42, W * .88, H * .58), int(H * .08), fill=(40, 110, 200, 235)); [q.ellipse((W * x - 14, H * y - 14, W * x + 14, H * y + 14), fill=(40, 110, 200, 235)) for x in (.27, .73) for y in (.38, .62)]
        j = Image.alpha_composite(j, b.rotate(a_, resample=Image.BICUBIC))
    a = A(j).astype(np.float32); a[..., 3] *= (.75 + .25 * ss(-1, 1, wn(H, W, 3))); return a
def tags(W, H, seed):
    g = np.random.default_rng(seed); j = Image.new('RGBA', (W, H), (0, 0, 0, 0)); q = ImageDraw.Draw(j)
    for k in range(14):
        w = ['BIMO', 'ZNK', 'oke!', 'RUDE', 'K4P', 'NUTS', 'yeah', 'DOX', 'PIK', 'LOLO', 'GRR', 'SAE'][g.integers(12)]; col = [(250, 250, 250), (30, 30, 30), (230, 50, 50), (60, 200, 230), (250, 210, 40), (180, 90, 230)][g.integers(6)]
        t = Image.new('RGBA', (W, H), (0, 0, 0, 0)); ImageDraw.Draw(t).text((g.integers(30, W - 60), g.integers(20, H - 30)), w, font=font(int(g.integers(28, 70)), (FB, FI)[k % 2]), fill=col + (255,)); j = Image.alpha_composite(j, t.rotate(int(g.integers(-15, 15)), resample=Image.BICUBIC))
    return A(j).astype(np.float32)
GR = {}
def T_graf():
    c = np.zeros((2048, 2048, 4), np.float32); cells = [
        ('holy', (1000, 420), lambda W, H: piece('HOLY GRIND', W, H, (255, 230, 60), (230, 60, 40), (30, 10, 60), 1)),
        ('rip', (1000, 300), lambda W, H: piece('ROLL IN PEACE', W, H, (120, 220, 255), (30, 90, 220), (250, 250, 250), 2, FB, -2)),
        ('face', (500, 620), portrait), ('wing', (700, 420), wingeye), ('skull', (500, 600), skullhalo), ('boards', (512, 512), boards),
        ('kapel', (900, 500), lambda W, H: piece('CHAPEL\nSK8', W, H, (250, 120, 200), (150, 40, 220), (20, 20, 20), 3, FI, 3, 190)),
        ('amin', (900, 400), lambda W, H: piece('AMEN', W, H, (230, 230, 240), (120, 130, 150), (20, 20, 30), 4)),
        ('iron', (900, 400), lambda W, H: piece('IRON ST', W, H, (60, 230, 120), (20, 120, 60), (10, 10, 10), 5, FI, 4)),
        ('nyerah', (1100, 340), lambda W, H: piece('NEVER GIVE UP', W, H, (255, 160, 40), (230, 40, 40), (250, 250, 230), 6, FB, -3)),
        ('tags1', (800, 400), lambda W, H: tags(W, H, 7)), ('tags2', (800, 400), lambda W, H: tags(W, H, 8)), ('tags3', (500, 800), lambda W, H: tags(W, H, 9)),
        ('drop', (900, 400), lambda W, H: piece('DROP IN', W, H, (255, 255, 255), (250, 200, 40), (200, 20, 40), 10, FI, -6))]
    for i, (n, (W, H), f) in enumerate(cells):
        r_, k_ = divmod(i, 4); im = f(W, H); c[r_ * 512:(r_ + 1) * 512, k_ * 512:(k_ + 1) * 512] = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA); GR[n] = (k_ / 4 + .002, (r_ + 1) / 4 - .002, (k_ + 1) / 4 - .002, r_ / 4 + .002)
    return c
R = {}
def T_atlas():
    im = Image.new('RGBA', (1024, 1024), (0, 0, 0, 0))
    def put(n, r, c, al=None):
        R[n] = r; x0, y0 = r[:2]; c = np.clip(c, 0, 255).astype(np.uint8); a = np.full(c.shape[:2], 255, np.uint8) if al is None else np.clip(al, 0, 255).astype(np.uint8); im.paste(Image.fromarray(np.dstack([c, a])), (x0, y0))
    yy, xx = np.mgrid[0:64, 0:64]; r = np.hypot(xx - 32, yy - 32) / 31
    for k, (n, col) in enumerate((('warm', (255, 200, 120)), ('bulb', (255, 236, 190)), ('neonM', (255, 60, 200)), ('neonC', (60, 230, 255)), ('flame', (255, 180, 70)), ('white', (255, 255, 255)))):
        put(n, (k * 64, 0, k * 64 + 64, 64), solid(64, 64, col) * (1 - .2 * r[..., None]), (r < 1) * 255 if n in ('warm', 'bulb', 'flame') else None)
    for k, (n, col, am) in enumerate((('candle', (232, 222, 196), .3), ('shade', (40, 42, 44), .8), ('metal', (150, 152, 156), .8), ('black', (20, 20, 22), .5), ('wdark', (70, 46, 30), 1.2), ('gold', (190, 150, 60), 1.2),
                                       ('red', (150, 30, 30), 1), ('fabric', (200, 110, 50), 1.2), ('fabric2', (50, 80, 150), 1.2), ('green', (60, 90, 60), 1), ('cream', (210, 200, 176), 1))):
        put(n, (k * 64, 64, k * 64 + 64, 128), dirt(solid(64, 64, col), am))
    c = solid(64, 256, (24, 24, 26)) * (1 + .1 * wn(64, 256, 1))[..., None]; put('deck', (0, 128, 256, 192), c)
    j = Image.new('RGB', (256, 64), (230, 60, 40)); q = ImageDraw.Draw(j); q.polygon([(0, 64), (80, 0), (140, 0), (60, 64)], fill=(250, 210, 40)); q.text((180, 32), 'IRON', font=font(30, FI), fill=(20, 20, 20), anchor='mm'); put('deckb', (256, 128, 512, 192), A(j).astype(np.float32))
    c = solid(64, 64, (236, 232, 220)); put('wheel', (512, 128, 576, 192), c)
    j = Image.new('RGB', (128, 128), (18, 18, 20)); q = ImageDraw.Draw(j); [q.ellipse((64 - r_, y - r_, 64 + r_, y + r_), fill=(40, 40, 44), outline=(70, 70, 76), width=3) for y, r_ in ((36, 24), (92, 34))]; put('speaker', (576, 128, 704, 256), A(j).astype(np.float32))
    j = Image.new('RGB', (256, 64), (16, 16, 18)); q = ImageDraw.Draw(j); [q.ellipse((x - 24, 8, x + 24, 56), fill=(50, 50, 56), outline=(120, 120, 130), width=2) for x in (50, 206)]; [q.rectangle((110 + k * 9, 12, 114 + k * 9, 52), fill=(80, 255, 200) if k % 2 else (255, 80, 200)) for k in range(4)]; put('dj', (704, 128, 960, 192), A(j).astype(np.float32))
    return A(im)
TEX = {}
for n in ('stone', 'plaster', 'vault', 'tile', 'wood', 'ply', 'glass', 'graf', 'atlas', 'shaft', 'halo', 'pool'): TEX[n] = np.clip(globals()['T_' + n](), 0, 255).astype(np.uint8)
SIZE = dict(stone=4., plaster=4., vault=7., tile=4., wood=4., ply=4.)
def aw(n, u, v):
    x0, y0, x1, y1 = R[n]; return np.stack([(x0 + .5 + (x1 - x0 - 1) * np.asarray(u)) / 1024, (y0 + .5 + (y1 - y0 - 1) * np.asarray(v)) / 1024], -1)

# ================================================================== LIGHTS (night: lamps, candles, neon, moonlight through glass)
LAMPS = []; WARM = A([1.0, .72, .42]); MOON = A([.42, .58, 1.0])
LANE = [(-10.0, 8.0), (-3.5, 8.6), (3.5, 8.6), (10.0, 8.0)]                       # pendant lamps over the halfpipe (x, z)
for x, z in LANE: LAMPS.append(((x, -4.8, z - .5), 11.0, WARM, A([0, 0, -1.]), -.45, .2, 1e9))
LAMPS.append(((0, 19.0, 2.4), 4.5, A([1, .6, .28]), A([0, 0, -1.]), -1.1, -1., 10.0))
for x in (-10.5, -6.0, 6.0, 10.5): LAMPS.append(((x, 2.1, 1.1), 1.4, A([1, .6, .28]), A([0, 0, -1.]), -1.1, -1., 6.0))
LAMPS += [((9.0, 5.8, 1.2), 3.0, A([1, .25, .8]), A([0, 0, -1.]), -1.1, -1., 9.0), ((-15.2, -4.6, 4.6), 3.5, A([.25, .85, 1.0]), A([0, 0, -1.]), -1.1, -1., 9.0), ((15.2, -4.6, 4.6), 3.5, A([.25, .85, 1.0]), A([0, 0, -1.]), -1.1, -1., 9.0)]
FAIRY = [8.0, 13.0, 18.0]
for y in FAIRY:
    for x in (-12, -4, 4, 12): LAMPS.append(((x, y, 8.2), .9, WARM, A([0, 0, -1.]), -1.1, -1., 8.0))
WIN_E = [(0.0, 3.2, 5.0, 21.0), (-6.0, 2.6, 6.5, 19.0), (6.0, 2.6, 6.5, 19.0)]       # east lancets: x centre, width, z0, z1
DMOON = A([0, -1, -.8]); DMOON = DMOON / np.linalg.norm(DMOON)
for x, w, z0, z1 in WIN_E: LAMPS.append(((x, 25.0, (z0 + z1) / 2), 16.0, MOON, DMOON, .55, .85, 1e9))
POOLS = [((0.0, 12.5), PAL[0]), ((-6.0, 14.0), PAL[1]), ((6.0, 14.0), PAL[2]), ((-1.5, 10.5), PAL[1]), ((1.8, 13.5), PAL[4])]
for (x, y), col in POOLS: LAMPS.append(((x, y, CH + 2.5), 1.6, A(col) / 255 * 1.6, A([0, 0, -1.]), -1.1, -1., 4.0))
BAYS = [(a + b) / 2 for a, b in zip(PIERS_Y[:-1], PIERS_Y[1:])] + [(PIERS_Y[-1] + Y1) / 2]
for s in (-1, 1):
    for y in BAYS: LAMPS.append(((s * (AX - .8), y, 8.0), 3.0, MOON, A([-s, 0, -.6]) / np.linalg.norm([1, 0, .6]), .2, .6, 1e9))
LAMPS += [((s * 12.0, y, 12.0), 2.0, MOON, A([-s, 0, -.5]) / np.linalg.norm([1, 0, .5]), .1, .5, 1e9) for s in (-1, 1) for y in (8.0, 14.0, 20.0)]      # choir windows
LR = A([l[6] for l in LAMPS]); LP = A([l[0] for l in LAMPS], float); LW = A([l[1] for l in LAMPS]); LC = A([l[2] for l in LAMPS]); LD = A([np.asarray(l[3]) / np.linalg.norm(l[3]) for l in LAMPS]); LO = A([l[4] for l in LAMPS]); LI = A([l[5] for l in LAMPS])
AMB = A([.05, .055, .09])
#@LIGHT
#@GEOM
def cylu(node, tex, p, q, r, n, uv, glow=None):                                 # cylinder with a uv rectangle (u0, v0, u1, v1) wrapped around it
    p, q = A(p, float), A(q, float); d = q - p; Ln = np.linalg.norm(d); a = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 * Ln else [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(d / Ln, a)
    th = np.linspace(0, 2 * np.pi, n + 1); t = np.linspace(0, 1, 3); ring = np.cos(th)[None, :, None] * a + np.sin(th)[None, :, None] * b; P = p + t[:, None, None] * d + r * ring; u0, v0, u1, v1 = uv
    UV = np.stack(np.broadcast_arrays(u0 + (u1 - u0) * th[None] / (2 * np.pi), v0 + (v1 - v0) * t[:, None]), -1); N = np.broadcast_to(ring, P.shape).copy(); g = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    if (g * N).sum() < 0: P, UV, N = P[:, ::-1], UV[:, ::-1], N[:, ::-1]
    surf(node, tex, P, UV, None, glow, N=N)
def cone(node, tex, p, h, r0, r1, n=6, uv='metal', glow=None):
    p = A(p, float); th = np.linspace(0, 2 * np.pi, n + 1); P = np.stack([np.stack([p[0] + r * np.cos(th), p[1] + r * np.sin(th), np.full_like(th, p[2] + z)], -1) for r, z in ((r0, 0), (max(r1, 1e-3), h))])
    N = np.stack([np.stack([np.cos(th), np.sin(th), np.full_like(th, (r0 - r1) / h)], -1)] * 2); UV = aw(uv, np.broadcast_to(th / (2 * np.pi), (2, n + 1)), np.broadcast_to(A([[1.], [0.]]), (2, n + 1)))
    g = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    if (g * N).sum() < 0: P, UV, N = P[:, ::-1], UV[:, ::-1], N[:, ::-1]
    surf(node, tex, P, UV, None, glow, N=N)
def decal(node, p, eu, ev, f, name, glow=None, tex='graf'): quad(node, tex, p, eu, ev, uv=GR[name] if tex == 'graf' else GLS[name], step=99 if glow is not None else 1.5, face=f, glow=glow)

S = 'Church'
# ---- floors: tiled nave and aisles, the chancel up three steps
quad(S, 'tile', (-AX, Y0, 0), (2 * AX, 0, 0), (0, .3 - Y0, 0), step=1.0, face=(0, 0, 1))
for s in (-1, 1): quad(S, 'tile', (min(s * (NX - 1.2), s * AX), .3, 0), (AX - NX + 1.2, 0, 0), (0, Y1 - .3, 0), step=1.2, face=(0, 0, 1))
for i in range(3): box(S, 'stone', (-(NX - 1.2), .3 + .35 * i, 0), (NX - 1.2, 1.35, .2 * (i + 1)), faces='yZ' if i < 2 else 'y', step=1.0)
quad(S, 'tile', (-(NX - 1.2), 1.35, CH), (2 * (NX - 1.2), 0, 0), (0, Y1 - 1.35, 0), step=1.0, face=(0, 0, 1))
for s in (-1, 1): quad(S, 'stone', (s * (NX - 1.2), .3, 0), (0, Y1 - .3, 0), (0, 0, CH), step=2, face=(s, 0, 0))
# ---- the halfpipe across the nave
def prof(n=12):
    th = np.linspace(0, np.pi / 2, n); xs = np.r_[FX + RR * np.sin(th), FX + RR]; zs = np.r_[RR * (1 - np.cos(th)), TOP] + .03; return xs, zs
xs, zs = prof(); arc = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(zs)))]; yv = np.linspace(HY0, HY1, 9)
for s in (-1, 1):
    P = np.stack([np.broadcast_to(s * xs[None], (9, len(xs))), np.broadcast_to(yv[:, None], (9, len(xs))), np.broadcast_to(zs[None], (9, len(xs)))], -1)
    UV = np.stack(np.broadcast_arrays((FX + arc[None]) / 4 * s, -yv[:, None] / 4), -1); surf('Ramp', 'wood', P, UV, face=(-s * .7, 0, .7))
    quad('Ramp', 'ply', (min(s * (FX + RR), s * DECK), HY0, TOP + .03), (DECK - FX - RR, 0, 0), (0, HY1 - HY0, 0), step=1.2, face=(0, 0, 1))
    quad('Ramp', 'ply', (s * DECK, HY0, 0), (0, HY1 - HY0, 0), (0, 0, TOP + .03), step=1.5, face=(s, 0, 0))
    cyl('Ramp', 'atlas', (s * (FX + RR), HY0, TOP + .03), (s * (FX + RR), HY1, TOP + .03), .035, 6, uv='metal', step=9)
    for y_ in (HY0, HY1):                                                       # side panels follow the ramp profile
        xx = np.r_[xs, DECK]; zz = np.r_[zs, TOP + .03]; P = np.stack([np.stack([s * xx, np.full_like(xx, y_), np.zeros_like(xx)], -1), np.stack([s * xx, np.full_like(xx, y_), zz], -1)])
        surf('Ramp', 'ply', P, np.stack([s * xx / 4 * np.ones((2, 1)), -np.stack([np.zeros_like(zz), zz]) / 4], -1), face=(0, np.sign(y_ - (HY0 + HY1) / 2), 0))
    for k, y_ in enumerate(np.linspace(HY0 + .1, HY1 - .1, 5)): cyl('Ramp', 'atlas', (s * (DECK - .1), y_, TOP), (s * (DECK - .1), y_, TOP + 1.05), .03, 5, uv='metal', step=9)
    cyl('Ramp', 'atlas', (s * (DECK - .1), HY0 + .1, TOP + 1.05), (s * (DECK - .1), HY1 - .1, TOP + 1.05), .035, 6, uv='metal', step=9)
    cyl('Neon', 'atlas', (s * (DECK - .14), HY0 + .2, TOP + .92), (s * (DECK - .14), HY1 - .2, TOP + .92), .025, 5, uv='neonC', glow=(1.4, 1.4, 1.4), step=9)
    decal('Ramp', (s * (FX + RR + .15) if s < 0 else s * (DECK - .2), HY0 - .015, .25), (s * -1 * (DECK - FX - RR - .35) if s > 0 else (DECK - FX - RR - .35) * -1 * -1, 0, 0) if False else ((DECK - FX - RR - .35), 0, 0), (0, 0, 3.0), (0, -1, 0), ('kapel', 'drop')[s > 0]) if False else None
    x_a = s * (FX + RR + .15) if s > 0 else s * (DECK - .2)
    decal('Ramp', (x_a, HY0 - .015, .25), (DECK - FX - RR - .35, 0, 0), (0, 0, 3.0), (0, -1, 0), ('kapel', 'drop')[s > 0])
    decal('Ramp', (-x_a - (DECK - FX - RR - .35) if False else (s * (DECK - .2) if s > 0 else s * (FX + RR + .15)), HY1 + .015, .25), (-(DECK - FX - RR - .35), 0, 0), (0, 0, 3.0), (0, 1, 0), 'tags1')
quad('Ramp', 'wood', (-FX, HY0, .03), (2 * FX, 0, 0), (0, HY1 - HY0, 0), step=.8, face=(0, 0, 1))
decal('Ramp', (-2.4, -7.6, .036), (4.8, 0, 0), (0, 4.8, 0), (0, 0, 1), 'boards')
for x_ in (-FX, FX): quad('Ramp', 'ply', (x_ - .0, HY0 - .001, 0), (0, 0, 0) if False else (0, .001, 0), (0, 0, .03), step=99, face=(0, -1, 0)) if False else None
# ---- piers, arcades, clerestory walls, aisles
def arch_z(t, half, h):                                                         # pointed arch: t in [-half, half] -> rise above springing
    r = (half ** 2 + h ** 2) / (2 * half); return np.sqrt(np.maximum(r ** 2 - (half + np.abs(t) - r - (half - r) * 0 - 0) ** 2, 0)) if False else np.sqrt(np.maximum(r ** 2 - (r - half + np.abs(t)) ** 2, 0))
for s in (-1, 1):
    x = s * NX
    for k, y in enumerate(PIERS_Y):
        box(S, 'stone', (x - 1.1, y - 1.1, 0), (x + 1.1, y + 1.1, .5), faces='xXyYZ', step=9)
        if y in (-10, -3, 4): cylu(S, 'graf', (x, y, .5), (x, y, 3.0), .78, 10, GR[('tags3', 'tags2', 'tags1')[k % 3]])
        cyl(S, 'stone', (x, y, .5 if y not in (-10, -3, 4) else 3.0), (x, y, ARC - .45), .75, 10, step=3)
        for dx, dy in ((.8, 0), (-.8, 0), (0, .8), (0, -.8)): cyl(S, 'stone', (x + dx, y + dy, .5), (x + dx, y + dy, ARC - .45), .2, 6, step=4)
        box(S, 'stone', (x - 1.05, y - 1.05, ARC - .45), (x + 1.05, y + 1.05, ARC), faces='xXyYz', step=9); cyl(S, 'stone', (x - s * .85, y, ARC), (x - s * .85, y, SPRING), .22, 6, step=5)
    ys = np.r_[PIERS_Y, Y1]
    for a, b in zip(ys[:-1], ys[1:]):
        half = (b - a) / 2 - 1.05; mid = (a + b) / 2; t = np.linspace(-half, half, 17); zc = ARC + arch_z(t, half, ARCT - ARC)
        P = np.stack([np.stack([np.full_like(t, x - s * .6), mid + t, zc], -1), np.stack([np.full_like(t, x + s * .6), mid + t, zc], -1)]); surf(S, 'stone', P, np.stack(np.broadcast_arrays(t[None] / 4, A([[0.], [.3]])), -1), face=(0, 0, -1))
        yy = np.r_[a, mid - half - .001, mid + t, mid + half + .001, b]; zb = np.r_[ARC, ARC, zc, ARC, ARC] if False else np.r_[ARC, ARC, zc, ARC, ARC]
        for side in (-1, 1):
            xw = x + side * .6; P = np.stack([np.stack([np.full_like(yy, xw), yy, zb], -1), np.stack([np.full_like(yy, xw), yy, np.full_like(yy, SPRING)], -1)])
            surf(S, 'stone', P, np.stack([yy / 4 * np.ones((2, 1)), -np.stack([zb, np.full_like(zb, SPRING)]) / 4], -1), face=(side, 0, 0))
        decal('Glass', (x - s * .62, mid - 1.2 * s, 15.8), (0, 2.4 * s, 0), (0, 0, 6.8), (-s, 0, 0), 'small', glow=(.42, .46, .62), tex='glass')
        xo = s * (AX - .02); decal('Glass', (xo, mid + 1.3 * s, 4.0), (0, -2.6 * s, 0), (0, 0, 8.0), (-s, 0, 0), 'small', glow=(.42, .46, .62), tex='glass')
        if a > -20: decal(S, (xo, mid + 2.6 * s, .4), (0, -5.2 * s, 0), (0, 0, 3.2), (-s, 0, 0), ('amin', 'iron', 'nyerah', 'tags2', 'holy', 'tags1')[int(a + 40) % 6])
    quad(S, 'plaster', (s * AX, Y0, 0), (0, Y1 - Y0, 0), (0, 0, 14), step=2, face=(-s, 0, 0)); quad(S, 'stone', (min(s * (NX + .6), s * AX), Y0, 14), (AX - NX - .6, 0, 0), (0, Y1 - Y0, 0), step=3, face=(0, 0, -1))
    for y in (6, 9, 12, 15, 18, 21):                                            # stacked old pews in the aisles
        box(S, 'atlas', (s * 19.0 - 1.4, y, 0), (s * 19.0 + 1.4, y + .5, .45), uv='wdark', step=9); box(S, 'atlas', (s * 19.0 - 1.4, y + .42, .45), (s * 19.0 + 1.4, y + .52, 1.0), uv='wdark', step=9)
# ---- end walls, vault
def vz(x): W = NX - .6; return SPRING + (APEX - SPRING) * np.clip(1 - (np.abs(x) / W) ** 1.5, 0, 1) ** .6
xg = np.linspace(-(NX - .6), NX - .6, 25)
for yw, f in ((Y1, -1), (Y0, 1)):
    quad(S, 'stone' if f < 0 else 'plaster', (-AX, yw, 0), (2 * AX, 0, 0), (0, 0, SPRING), step=2, face=(0, f, 0))
    P = np.stack([np.stack([xg, np.full_like(xg, yw), np.full_like(xg, SPRING)], -1), np.stack([xg, np.full_like(xg, yw), vz(xg)], -1)]); surf(S, 'stone', P, np.stack([xg / 4 * np.ones((2, 1)), -np.stack([np.full_like(xg, SPRING), vz(xg)]) / 4], -1), face=(0, f, 0))
yg = np.arange(Y0, Y1 + .01, 3.0); X_, Y_ = np.meshgrid(xg, yg); P = np.stack([X_, Y_, vz(X_)], -1); surf(S, 'vault', P, np.stack([X_ / (NX - .6), Y_ / 7.0], -1), face=(0, 0, -1))
for y in list(PIERS_Y) + [Y1 - .3]:
    P = np.stack([np.stack([xg, np.full_like(xg, y - .25), vz(xg) - .2], -1), np.stack([xg, np.full_like(xg, y + .25), vz(xg) - .2], -1)]); surf(S, 'stone', P, np.stack([xg / 4 * np.ones((2, 1)), A([[0.], [.12]]) * np.ones((1, len(xg)))], -1), face=(0, 0, -1))
# ---- east windows, murals, moon shafts and coloured pools
for x, w, z0, z1 in WIN_E: decal('Glass', (x - w / 2, Y1 - .04, z0), (w, 0, 0), (0, 0, z1 - z0), (0, -1, 0), 'lancet', glow=(.5, .56, .74), tex='glass')
decal('Glass', (-2.6, Y1 - .04, 22.2), (5.2, 0, 0), (0, 0, 5.2), (0, -1, 0), 'rose', glow=(.5, .52, .7), tex='glass')
decal(S, (-12.6, Y1 - .05, CH + .2), (5.0, 0, 0), (0, 0, 6.0), (0, -1, 0), 'face'); decal(S, (7.6, Y1 - .05, CH + .4), (5.2, 0, 0), (0, 0, 3.2), (0, -1, 0), 'wing')
decal(S, (-7.4, Y1 - .05, CH + .2), (3.6, 0, 0), (0, 0, 2.4), (0, -1, 0), 'tags2'); decal(S, (3.4, Y1 - .05, CH + .2), (5.0, 0, 0), (0, 0, 1.5), (0, -1, 0), 'rip')
for x, w, z0, z1 in WIN_E:
    for zf in (.95, .55):
        p = A([x - w / 2, Y1 - .3, z0 + (z1 - z0) * zf]); quad('Shafts', 'shaft', p, (w, 0, 0), DMOON * 24, uv=(0, 0, 1, 1), step=99, face=(0, -1, .3), glow=(.20, .24, .36))
for (x, y), col in POOLS: quad('Pools', 'pool', (x - 2.2, y - 3.0, CH + .02), (4.4, 0, 0), (0, 6.0, 0), uv=(0, 0, 1, 1), step=99, face=(0, 0, 1), glow=tuple(A(col) / 255 * .7))
for s in (-1, 1):
    for y in BAYS: quad('Pools', 'pool', (s * (AX - 4.5) - 1.6, y - 1.6, .02), (3.2, 0, 0), (0, 3.2, 0), uv=(0, 0, 1, 1), step=99, face=(0, 0, 1), glow=(.12, .16, .3))
CA_Y, CA_X, CA_S, CA_T, CW = 4.5, 10.0, 12.0, 20.0, 13.0                    # chancel arch: plane, half opening, springing, apex; choir half width
def ca_z(x): r = (CA_X ** 2 + (CA_T - CA_S) ** 2) / (2 * CA_X); return CA_S + np.sqrt(np.maximum(r ** 2 - (r - CA_X + np.abs(x)) ** 2, 0))
xa = np.r_[np.linspace(-(NX - .6), -CA_X - .001, 6), np.linspace(-CA_X, CA_X, 31), np.linspace(CA_X + .001, NX - .6, 6)]
zb = np.where(np.abs(xa) <= CA_X, ca_z(xa), 0.0)
for yw, f in ((CA_Y - .4, -1), (CA_Y + .4, 1)):
    P = np.stack([np.stack([xa, np.full_like(xa, yw), zb], -1), np.stack([xa, np.full_like(xa, yw), vz(xa)], -1)]); surf(S, 'stone', P, np.stack([xa / 4 * np.ones((2, 1)), -np.stack([zb, vz(xa)]) / 4], -1), face=(0, f, 0))
t_ = np.linspace(-CA_X, CA_X, 31); P = np.stack([np.stack([t_, np.full_like(t_, CA_Y - .4), ca_z(t_)], -1), np.stack([t_, np.full_like(t_, CA_Y + .4), ca_z(t_)], -1)]); surf(S, 'stone', P, np.stack(np.broadcast_arrays(t_[None] / 4, A([[0.], [.2]])), -1), face=(0, 0, -1))
for s in (-1, 1):
    x = s * (CA_X + .55)
    for dx, r_ in ((0, .55), (-s * .5, .22), (s * .5, .22)): cyl(S, 'stone', (x + dx, CA_Y - .45, 0), (x + dx, CA_Y - .45, CA_S), r_, 8, step=3)
    box(S, 'stone', (x - .8, CA_Y - 1.0, CA_S - .4), (x + .8, CA_Y - .1, CA_S), faces='xXyz', step=9)
    decal(S, (11.4 if s > 0 else -16.8, CA_Y - .42, .7), (5.4, 0, 0), (0, 0, 3.4), (0, -1, 0), ('kapel', 'amin')[s > 0])
    quad(S, 'plaster', (s * CW, CA_Y + .4, 0), (0, Y1 - CA_Y - .4, 0), (0, 0, SPRING), step=2, face=(-s, 0, 0))                     # choir side walls
    for y in (8.0, 14.0, 20.0):
        decal('Glass', (s * (CW - .03), y + 1.4 * s, 8.0), (0, -2.8 * s, 0), (0, 0, 9.0), (-s, 0, 0), 'small', glow=(.42, .46, .62), tex='glass')
        decal(S, (s * (CW - .04), y + 2.4 * s, CH + .15), (0, -4.8 * s, 0), (0, 0, 3.0), (-s, 0, 0), {8.0: 'iron', 14.0: 'tags1', 20.0: 'nyerah'}[y] if s < 0 else {8.0: 'tags2', 14.0: 'drop', 20.0: 'skull'}[y])
    for y in (5.4, 11.0, 17.0, 23.0):
        cyl(S, 'stone', (s * (CW - .35), y, CH), (s * (CW - .35), y, SPRING), .38, 8, step=4)
        for dy in (-.45, .45): cyl(S, 'stone', (s * (CW - .25), y + dy, CH), (s * (CW - .25), y + dy, SPRING), .15, 5, step=5)
# ---- the altar piece (now a painted shrine), candles, couches, DJ table, grind box, rail
box(S, 'stone', (-2.6, 19.2, CH), (2.6, 20.6, CH + 1.1), faces='xXyZ', step=9); decal(S, (-2.4, 19.18, CH + .1), (4.8, 0, 0), (0, 0, .9), (0, -1, 0), 'holy')
box(S, 'stone', (-2.2, 20.6, CH + 1.1), (2.2, 21.5, 6.5), faces='xXyZ', step=9); decal(S, (-2.1, 20.58, 3.2), (4.2, 0, 0), (0, 0, 2.5), (0, -1, 0), 'wing'); decal(S, (-1.0, 20.58, 1.85), (2.0, 0, 0), (0, 0, 1.3), (0, -1, 0), 'skull')
for k, x in enumerate((-2.0, -1.0, 0.0, 1.0, 2.0)):
    h = (8.0, 8.8, 10.0, 8.8, 8.0)[k]; box(S, 'stone', (x - .17, 20.8, 6.5), (x + .17, 21.2, h), faces='xXyY', step=9); cone(S, 'atlas', (x, 21.0, h), 1.0 + .3 * (k == 2), .26, 0, 4, uv='gold')
g = np.random.default_rng(7)
def candles(cx, cy, cz, n, spread):
    for _ in range(n):
        x, y, h = cx + g.uniform(-spread, spread), cy + g.uniform(-spread * .4, spread * .4), g.uniform(.12, .45)
        cyl(S, 'atlas', (x, y, cz), (x, y, cz + h), .035, 6, uv='candle', step=9)
        for a in (0, 90): place(x, y, cz + h, a); quad('Flames', 'atlas', (-.03, 0, 0), (.06, 0, 0), (0, 0, .1), uv='flame', step=9, face=(0, -1, 0), glow=(1.6, 1.5, 1.3)); unplace()
candles(0, 19.6, CH + 1.1, 11, 2.2)
for x in (-10.5, -6.0, 6.0, 10.5): candles(x, 2.0, CH, 6, .5)
def couch(x, y, yaw, uv):
    place(x, y, CH, yaw); box(S, 'atlas', (-1.1, -.45, 0), (1.1, .45, .45), uv=uv, step=9); box(S, 'atlas', (-1.1, .25, .45), (1.1, .45, .95), uv=uv, step=9)
    for sx_ in (-1, 1): box(S, 'atlas', (sx_ * 1.1 - .18, -.45, .45), (sx_ * 1.1 + .18 * (sx_ > 0) - .18 * (sx_ < 0) + .18, .45, .7), uv=uv, step=9) if False else box(S, 'atlas', (sx_ * 1.1 - .18 if sx_ > 0 else -1.1, -.45, .45), (1.1 if sx_ > 0 else -1.1 + .18, .45, .7), uv=uv, step=9)
    unplace()
couch(-7.5, 9.5, 8, 'fabric'); couch(-3.0, 14.0, -10, 'fabric2'); couch(4.5, 15.0, 175, 'fabric')
for k, (x, y, a) in enumerate(((-9.0, 11.5, 20), (-5.0, 11.8, -30), (-1.0, 9.5, 10), (11.0, 12, 70), (11.6, 13.4, 95), (-11.4, 15, -20))):
    place(x, y, CH, a); box(S, 'atlas', (-.22, -.22, .42), (.22, .22, .46), uv='metal', step=9); box(S, 'atlas', (-.22, .18, .46), (.22, .22, .9), uv='fabric2' if k % 2 else 'red', step=9)
    for dx, dy in ((-.2, -.2), (.2, -.2), (-.2, .2), (.2, .2)): cyl(S, 'atlas', (dx, dy, 0), (dx, dy, .42), .015, 4, uv='metal', step=9)
    unplace()
box(S, 'atlas', (7.8, 6.2, CH), (10.2, 7.0, CH + .95), uv='black', step=9); quad(S, 'atlas', (7.9, 6.25, CH + .955), (2.2, 0, 0), (0, .7, 0), uv='dj', step=9, face=(0, 0, 1), glow=(1, 1, 1))
cyl('Neon', 'atlas', (7.8, 6.17, CH + .9), (10.2, 6.17, CH + .9), .02, 5, uv='neonM', glow=(1.5, 1.5, 1.5), step=9); cyl('Neon', 'atlas', (7.8, 6.17, CH + .05), (10.2, 6.17, CH + .05), .02, 5, uv='neonM', glow=(1.5, 1.5, 1.5), step=9)
for x in (7.1, 10.9):
    box(S, 'atlas', (x - .32, 6.3, CH), (x + .32, 6.9, CH + 1.5), faces='xXYZ', uv='black', step=9); quad(S, 'atlas', (x - .32, 6.29, CH), (.64, 0, 0), (0, 0, 1.5), uv='speaker', step=9, face=(0, -1, 0))
box(S, 'ply', (-3.6, 4.0, CH), (3.6, 4.9, CH + .45), faces='xXyYZ', step=2); cyl(S, 'atlas', (-3.6, 4.0, CH + .45), (3.6, 4.0, CH + .45), .03, 6, uv='metal', step=9); decal(S, (-3.4, 3.985, CH + .02), (6.8, 0, 0), (0, 0, .42), (0, -1, 0), 'nyerah')
for x in (-6.0, -1.0): cyl(S, 'atlas', (x, 6.8, CH), (x, 6.8, CH + .55), .03, 6, uv='metal', step=9)
cyl(S, 'atlas', (-6.3, 6.8, CH + .55), (-.7, 6.8, CH + .55), .035, 6, uv='metal', step=9)
# ---- pendant work lamps, fairy-light strings
for x, z in LANE:
    cyl(S, 'atlas', (x, -4.8, z + .35), (x, -4.8, vz(x) - .1), .012, 4, uv='black', step=40); cone(S, 'atlas', (x, -4.8, z), .38, .5, .08, 8, uv='shade')
    quad('Bulbs', 'atlas', (x - .3, -5.1, z - .01), (.6, 0, 0), (0, .6, 0), uv='bulb', step=9, face=(0, 0, -1), glow=(1.6, 1.5, 1.3)); quad('Halo', 'halo', (x - 1.1, -4.86, z - 1.0), (2.2, 0, 0), (0, 0, 2.0), uv=(0, 1, 1, 0), step=99, face=(0, -1, 0), glow=(.5, .36, .2))
for y in FAIRY:
    xs_ = np.linspace(-12.4, 12.4, 46); zs_ = 9.8 - 2.0 * (1 - (xs_ / 12.4) ** 2)
    for x, z in zip(xs_, zs_):
        for a in (0, 90): place(x, y, z, a); quad('Fairy', 'atlas', (-.05, 0, -.05), (.1, 0, 0), (0, 0, .1), uv='warm', step=9, face=(0, -1, 0), glow=(1.6, 1.5, 1.2)); unplace()
# ---- the loose skateboard (game rolls it through the halfpipe)
ORG['Board'] = A([0., -3.0, 0.])
box('Board', 'atlas', (-.41, -.105, .075), (.41, .105, .09), uv='deck', faces='Z', step=9, glow=(.75, .72, .7)); box('Board', 'atlas', (-.41, -.105, .075), (.41, .105, .09), uv='deckb', faces='xXyYz', step=9, glow=(.75, .72, .7))
for x in (-.27, .27):
    box('Board', 'atlas', (x - .03, -.09, .045), (x + .03, .09, .075), uv='metal', step=9, glow=(.7, .7, .7))
    for y in (-.1, .1): box('Board', 'atlas', (x - .028, y - .02, 0), (x + .028, y + .02, .056), uv='wheel', step=9, glow=(.85, .85, .8))
#@GLTF
NODES = ['Church', 'Ramp', 'Glass', 'Shafts', 'Pools', 'Halo', 'Bulbs', 'Fairy', 'Neon', 'Flames', 'Board']
#@MESHES
g3 = lambda p: [float(p[0]), float(p[2]), float(-p[1])]
nodes = [dict(name=n, mesh=idx[n], translation=[0, 0, 0]) for n in NODES]
nodes += [dict(name='Spawn_P1', translation=[-1.35, 0, 3.6], rotation=[0, .70710678, 0, .70710678]), dict(name='Spawn_P2', translation=[1.35, 0, 3.6], rotation=[0, -.70710678, 0, .70710678])]
nodes.append(dict(name='Church_Map', children=list(range(len(nodes))), extras=dict(board_every=20.0, lightning_every=23.0, flat=FX, radius=RR, top=TOP)))
def mat(i, n):
    m = dict(name='church_' + n, doubleSided=n in ('atlas', 'shaft', 'halo', 'pool'), extensions=dict(KHR_materials_unlit={}), pbrMetallicRoughness=dict(baseColorTexture=dict(index=i), metallicFactor=0, roughnessFactor=.9))
    if n in ('atlas', 'graf', 'glass'): m.update(alphaMode='MASK', alphaCutoff=.5)
    if n in ('shaft', 'halo', 'pool'): m['alphaMode'] = 'BLEND'
    return m
js = dict(asset=dict(version='2.0', generator='build_church'), extensionsUsed=['KHR_materials_unlit'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, materials=[mat(i, n) for i, n in enumerate(texs)],
          textures=[dict(source=i, sampler=0) for i in range(len(texs))], images=images, samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], buffers=[dict(byteLength=0)])
while len(buf) % 4: buf.append(0)
js['buffers'][0]['byteLength'] = len(buf); j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh: fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', tot, 'tris', round((28 + len(j) + len(buf)) / 1e6, 2), 'MB')
