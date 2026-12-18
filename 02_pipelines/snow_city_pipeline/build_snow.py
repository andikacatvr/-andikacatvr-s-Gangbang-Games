"""Snowy city-square fight map (PS2/PS3 style): a blizzard night at a big intersection, giant glowing screens down a foggy avenue,
plowed snow banks, traffic lights, an abandoned SUV with its hazards on, cars and people fading into the snow.
usage: build_snow.py out.glb
Work space in metres: x = the cross street (fight lane), y = depth (camera side negative; the avenue runs off to +y), z = up, road = 0.
glTF: X = x, Y = z, Z = -y. The fight area is the usual one: game x +-9.3, z .32..6.75.
The screens use two materials (snow_screenA / snow_screenB), each a 4 x 4 sheet: column = screen, row = ad. The game steps the rows.
Night colour, fog and falling snow are the game's job (three.js fog + particles); this file bakes the light into the vertices."""
import sys, json, struct, io
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
OUT = sys.argv[1]; A = np.array; rng = np.random.default_rng(5)
FB, FI, FR = 'C:/Windows/Fonts/arialbd.ttf', 'C:/Windows/Fonts/impact.ttf', 'C:/Windows/Fonts/arial.ttf'
font = lambda s, f=FB: ImageFont.truetype(f, s)
AV, SW, FAR, NEAR, AVL = 10.0, 4.0, 0.0, -9.5, 42.0          # the avenue now ends at a billboard tower (y = AVL)
Y_EL = 10.0                                                     # elevated railway crossing the avenue          # avenue half width, sidewalk, cross street far / near kerb, avenue length
LOOP = 24.0

def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
# ================================================================== TEXTURES
def wn(h, w, s, amp=1.0):
    n = rng.normal(0, 1, (h, w)).astype(np.float32); p = int(min(4 * s + 2, min(h, w))); n = cv2.copyMakeBorder(n, p, p, p, p, cv2.BORDER_WRAP); n = cv2.GaussianBlur(n, (0, 0), s)[p:-p, p:-p]; return n / n.std() * amp
def dirt(c, amt=1.0):
    h, w = c.shape[:2]; n = wn(h, w, w / 14) + .6 * wn(h, w, w / 45) + .35 * wn(h, w, 2); return c * (1 - amt * .035 * n - amt * .07 * ss(.9, 2.6, n))[..., None] + wn(h, w, .8, 3 * amt)[..., None]
def solid(h, w, c): return np.ones((h, w, 3), np.float32) * A(c, np.float32)
def T_road():                                                                    # wet night asphalt, 8 m: aggregate, patches, a few cracks, polished tyre lanes
    N = 512; c = solid(N, N, (58, 60, 64)) * (1 + .07 * wn(N, N, 24) + .05 * wn(N, N, 6) + .06 * wn(N, N, .7))[..., None]; v = np.arange(N)[:, None] / N
    g = np.random.default_rng(11); ys, xs = g.integers(0, N, 2600), g.integers(0, N, 2600); c[ys, xs] *= g.uniform(1.15, 1.5, (2600, 1))
    pt = ss(.6, 1.4, wn(N, N, 40)); c *= (1 - .10 * pt)[..., None]
    cr = np.abs(wn(N, N, 9)) < .025; c[cr] *= .55
    tr = np.zeros((N, 1))
    for c0 in (.14, .30, .64, .80): tr = np.maximum(tr, np.exp(-((v - c0 - .01 * wn(N, 1, 30)) / .04) ** 2))
    c *= (1 - .12 * tr)[..., None]
    pd = ss(.5, 1.3, wn(N, N, 34) + .4 * wn(N, N, 6)) * (1 - .5 * tr)                                    # rain puddles: darker, smooth, a cold sheen
    sh = ss(.2, 1.0, wn(N, N, 3)) * pd; c = c * (1 - .55 * pd[..., None]) + A([22, 26, 34.]) * .55 * pd[..., None] + A([70, 80, 96.]) * .35 * sh[..., None]; return c
def T_snow(): N = 512; return solid(N, N, (232, 238, 246)) * (1 - .06 * ss(-1, 2, wn(N, N, 18)) + .025 * wn(N, N, 1.5))[..., None]
def T_walk(): N = 256; c = solid(N, N, (104, 106, 110)) * (1 + .06 * wn(N, N, 10))[..., None]; c *= .82; c[(np.arange(N) % 128 < 3)[:, None] | (np.arange(N) % 128 < 3)[None, :]] *= .8; return c
def T_car():
    """1024 x 1024: side 0-255 (front at the right), paint 256-383, glass 384-511, front 512-767 left, rear 512-767 right, rim 768-1023 left"""
    c = np.zeros((1024, 1024, 3), np.float32); v = np.linspace(0, 1, 256)[:, None, None]
    c[:256] = A([16, 17, 20.]) + A([70, 74, 82.]) * np.exp(-((v - .28) / .07) ** 2) + A([20, 20, 24.]) * (1 - v)      # black paint, a highlight band along the shoulder
    j = Image.new('RGB', (1024, 256)); q = ImageDraw.Draw(j); g = np.random.default_rng(4)
    for layer, col, sc_ in ((0, (200, 24, 10), 1.0), (1, (255, 110, 10), .78), (2, (255, 210, 60), .52)):            # flames licking back from the front wheel
        for k in range(7):
            yb = 70 + k * 20; xb = 800 - abs(k - 3) * 25; ln = (260 + g.uniform(-40, 60) - abs(k - 3) * 30) * sc_; th = 16 * sc_
            pts = [(xb, yb - th)] + [(xb - ln * t, yb - th * (1 - t) + 18 * np.sin(t * 7 + k) * t) for t in np.linspace(0, 1, 9)[1:]] + [(xb - ln * t, yb + th * (1 - t) + 18 * np.sin(t * 7 + k) * t) for t in np.linspace(1, 0, 9)[:-1]] + [(xb, yb + th)]
            q.polygon(pts, fill=col)
    fl = A(j).astype(np.float32); m = fl.sum(-1, keepdims=True) > 0; c[:256] = np.where(m, fl * .9 + c[:256] * .1, c[:256])
    c[:256, 430:434] *= .3; c[:256, 640:644] *= .3; c[20:24] *= .4                                                 # door seams, belt chrome line
    for xc in (180, 820):                                                                                         # wheel arches
        yy, xx = np.mgrid[0:256, 0:1024]; c[:256][((xx - xc) ** 2 / 115 ** 2 + (yy - 256) ** 2 / 175 ** 2) < 1] = (6, 6, 8)
    c[230:256] *= .5
    t = np.linspace(0, 1, 128)[:, None, None]; c[256:384] = A([14, 15, 18.]) + A([60, 64, 72.]) * np.exp(-((t - .35) / .12) ** 2)
    c[384:512] = A([20, 26, 34.]) + A([50, 60, 74.]) * np.clip(1 - np.abs(np.linspace(-1, 1, 1024)[None, :, None] * 2 + np.linspace(-1, 1, 128)[:, None, None]), 0, 1)
    f = Image.new('RGB', (512, 256), (14, 15, 18)); q = ImageDraw.Draw(f)
    q.rounded_rectangle((170, 40, 342, 150), 18, fill=(30, 32, 36)); [q.line((178, y, 334, y), fill=(190, 196, 206), width=4) for y in range(52, 146, 14)]   # chrome grille
    for x0 in (20, 362): q.rounded_rectangle((x0, 50, x0 + 130, 120), 30, fill=(250, 252, 255)); q.ellipse((x0 + 14, 58, x0 + 64, 112), fill=(210, 230, 255)); q.ellipse((x0 + 70, 62, x0 + 116, 108), fill=(210, 230, 255))
    q.rounded_rectangle((120, 180, 392, 236), 20, fill=(6, 6, 8)); q.rectangle((206, 196, 306, 222), fill=(230, 230, 230)); c[512:768, :512] = A(f)
    r = Image.new('RGB', (512, 256), (14, 15, 18)); q = ImageDraw.Draw(r)
    for x0 in (14, 358): q.rounded_rectangle((x0, 60, x0 + 140, 110), 14, fill=(230, 20, 26)); q.rectangle((x0 + 10, 70, x0 + 130, 80), fill=(255, 120, 110))
    q.rectangle((206, 150, 306, 180), fill=(230, 230, 230)); q.rounded_rectangle((60, 200, 452, 236), 12, fill=(6, 6, 8)); c[512:768, 512:] = A(r)
    w = Image.new('RGB', (256, 256), (10, 10, 12)); q = ImageDraw.Draw(w); q.ellipse((10, 10, 246, 246), fill=(150, 154, 162)); q.ellipse((30, 30, 226, 226), fill=(40, 42, 46))
    for k in range(10): a = k * np.pi / 5; q.polygon([(128 + 20 * np.cos(a - .25), 128 + 20 * np.sin(a - .25)), (128 + 104 * np.cos(a - .1), 128 + 104 * np.sin(a - .1)), (128 + 104 * np.cos(a + .1), 128 + 104 * np.sin(a + .1)), (128 + 20 * np.cos(a + .25), 128 + 20 * np.sin(a + .25))], fill=(200, 204, 212))
    q.ellipse((104, 104, 152, 152), fill=(220, 224, 230)); c[768:, :256] = A(w)
    return c
def T_subent():
    """512 x 512: rows 0-383 tiled stair wall (dark band with tags on top), rows 384-511 the black SUBWAY sign"""
    c = solid(512, 512, (214, 200, 150)) * (1 + .05 * wn(512, 512, 30))[..., None]
    t = np.arange(512); c[(t % 32 < 2)] *= .62; c[:, (t % 32 < 2)] *= .62
    c[:96] = solid(96, 512, (30, 32, 34)) * (1 + .1 * wn(96, 512, 8))[..., None]; c[96:104] = (60, 120, 100)
    j = Image.new('L', (512, 96), 0); q = ImageDraw.Draw(j); g = np.random.default_rng(6)
    for k in range(5):
        x = 20 + k * 100; pts = [(x + i * 9 + g.integers(-4, 4), 48 + 26 * np.sin(i * 1.3 + k) + g.integers(-6, 6)) for i in range(9)]; q.line(pts, fill=255, width=3)
    c[:96] = c[:96] * (1 - A(j)[..., None] / 255 * .8) + A([235, 235, 235.]) * (A(j)[..., None] / 255 * .8)
    c = dirt(c[:384], .7); out = np.zeros((512, 512, 3), np.float32); out[:384] = c
    sg = Image.new('RGB', (512, 128), (20, 20, 22)); q = ImageDraw.Draw(sg); q.rectangle((0, 0, 511, 6), fill=(230, 230, 230))
    q.text((30, 66), 'Subway', font=font(70, FB), fill=(245, 245, 245), anchor='lm'); q.ellipse((330, 44, 374, 88), fill=(240, 240, 240)); q.text((352, 66), 'I', font=font(30, FB), fill=(20, 20, 22), anchor='mm')
    q.text((384, 58), 'IRON ST', font=font(22, FB), fill=(240, 240, 240), anchor='lm'); q.text((384, 82), 'STATION', font=font(22, FB), fill=(240, 240, 240), anchor='lm'); out[384:] = A(sg)
    return out
def T_rail(): return dirt(solid(64, 64, (46, 126, 104)), 1.2)
def facade(base, lit, seed, win=(26, 52), gap=(10, 12)):
    """1024 px = 16 m: window grid; some windows lit warm, a few cold-blue offices"""
    g = np.random.default_rng(seed); N = 1024; c = solid(N, N, base) * (1 + .05 * wn(N, N, 40))[..., None]; px = 64                   # 1 m = 64 px
    cw, ch = win[0] + gap[0], win[1] + gap[1]
    for y in range(8, N - ch, ch):
        for x in range(6, N - cw, cw):
            r = g.random(); col = (36, 42, 50) if r > lit else ((255, 214, 150) if g.random() < .7 else (190, 220, 255))
            c[y:y + win[1], x:x + win[0]] = A(col) * (.75 + .25 * g.random()) if r <= lit else A(col) * (.8 + .5 * g.random())
    c[:, (np.arange(N) % (cw * 4)) < 5] *= .7; return dirt(c, .8)
def T_fac1(): return facade((58, 62, 70), .34, 1)
def T_fac2(): return facade((92, 88, 84), .40, 2, win=(20, 40), gap=(16, 22))
def T_fac3(): return facade((40, 46, 56), .28, 3, win=(56, 30), gap=(4, 10))
def T_pole(): return dirt(solid(128, 128, (52, 54, 58)), 1)
def T_halo():
    N = 256; yy, xx = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1; r = np.maximum(np.abs(xx) ** 3 + np.abs(yy) ** 3, 0) ** (1 / 3); a = np.clip(1 - r, 0, 1) ** 1.6
    c = np.zeros((N, N, 4), np.float32); c[..., :3] = 255; c[..., 3] = a * 255; return c
def T_pool():
    N = 256; yy, xx = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1; a = np.clip(1 - np.hypot(xx, yy), 0, 1) ** 1.3 * (1 + .15 * wn(N, N, 6)); c = np.zeros((N, N, 4), np.float32); c[..., :3] = 255; c[..., 3] = np.clip(a, 0, 1) * 255; return c
def T_girder():                                                                  # painted riveted steel, 3 m: green paint, rust blooms, stiffeners, rivet rows
    N = 384; yy, xx = np.mgrid[0:N, 0:N]; c = solid(N, N, (92, 108, 92)) * (1 + .07 * wn(N, N, 8))[..., None]
    rust = ss(1.0, 1.8, wn(N, N, 7) + .6 * wn(N, N, 2) + .8 * (yy / N) ** 2)[..., None]; c = c * (1 - rust) + A([120, 66, 36.]) * (1 + .2 * wn(N, N, 1.5))[..., None] * rust
    c[(xx % 192 < 8)] *= .72; c[(xx % 192 > 8) & (xx % 192 < 12)] *= 1.12; riv = ((xx % 24 < 4) & ((yy % 128 < 4) | (yy % 128 > 123))); c[riv] *= .6; c[np.roll(riv, 1, 0)] *= 1.3; return dirt(c, 1.3)
def T_eltrain():                                                                 # one 14.5 m car side: brushed steel, lit windows, doors, number
    j = Image.new('RGB', (1024, 256), (176, 180, 186)); q = ImageDraw.Draw(j)
    for x in range(0, 1024, 6): q.line((x, 0, x, 255), fill=(166 + (x * 7) % 20, 170 + (x * 7) % 20, 176 + (x * 7) % 20))
    for dx in (120, 400, 680, 930):
        q.rectangle((dx - 34, 50, dx + 34, 250), fill=(150, 154, 160), outline=(70, 72, 76), width=3); q.line((dx, 50, dx, 250), fill=(70, 72, 76), width=3)
        for sx_ in (-1, 1): q.rectangle((dx + sx_ * 18 - 10, 70, dx + sx_ * 18 + 10, 140), fill=(255, 226, 170))
    for wx in (250, 540, 810): q.rounded_rectangle((wx - 70, 62, wx + 70, 140), 10, fill=(255, 220, 160), outline=(60, 60, 64), width=4)
    q.text((560, 30), '2047', font=font(26), fill=(20, 20, 20), anchor='mm'); q.rectangle((0, 240, 1023, 255), fill=(60, 60, 64)); return A(j).astype(np.float32)
def T_steam():
    H, W = 256, 128; x = np.linspace(-1, 1, W)[None]; y = np.linspace(0, 1, H)[:, None]; a = np.clip(1 - np.abs(x) / (.35 + .5 * (1 - y)), 0, 1) * (.4 + .6 * ss(-1, 1.5, wn(H, W, 9))) * ss(1, .75, y) * ss(0, .5, y)
    c = np.zeros((H, W, 4), np.float32); c[..., :3] = 236; c[..., 3] = a * 150; return c
# ---- screens: 4 x 4 sheet per material, each cell 512 x 512, drawn at the screen's own aspect then squeezed in
def ad(w, h, bg, title, sub='', fg=(255, 255, 255), acc=None, shape=None, tf=FI, ts=None):
    j = Image.new('RGB', (w, h), bg[0]); q = ImageDraw.Draw(j)
    if len(bg) > 1:
        for y in range(h): t = y / h; q.line((0, y, w, y), fill=tuple(int(bg[0][k] * (1 - t) + bg[1][k] * t) for k in range(3)))
    if shape: shape(q, w, h)
    ts = ts or int(min(w / max(4, len(title.split('\n')[0])) * 1.6, h * .3)); q.multiline_text((w // 2, int(h * .44)), title, font=font(ts, tf), fill=fg, anchor='mm', align='center', spacing=4)
    if sub: q.multiline_text((w // 2, int(h * .78)), sub, font=font(max(12, ts // 3), FB), fill=acc or fg, anchor='mm', align='center')
    return A(j)
def sun(cx, cy, r, col):
    def f(q, w, h):
        X, Y = cx * w, cy * h
        for k in range(24): a = k * np.pi / 12; q.line((X + np.cos(a) * r * .5, Y + np.sin(a) * r * .5, X + np.cos(a) * r, Y + np.sin(a) * r), fill=col, width=max(2, int(r / 14)))
        q.ellipse((X - r * .38, Y - r * .38, X + r * .38, Y + r * .38), fill=col)
    return f
def dots(col):
    def f(q, w, h):
        g = np.random.default_rng(9)
        for _ in range(40): x, y, r = g.uniform(0, w), g.uniform(h * .55, h), g.uniform(6, 18); q.ellipse((x - r, y - r, x + r, y + r), fill=col)
    return f
def tail(q, w, h):
    q.polygon([(w * .55, h), (w * .72, h * .05), (w * .86, h * .05), (w * .80, h)], fill=(250, 250, 250))
    for k, c in enumerate(((200, 40, 50), (250, 250, 250), (30, 60, 140))): q.polygon([(w * (.60 + k * .05), h * .75), (w * (.74 + k * .035), h * .15), (w * (.77 + k * .035), h * .15), (w * (.64 + k * .05), h * .75)], fill=c)
def glove(q, w, h): q.ellipse((w * .70, h * .25, w * .95, h * .70), fill=(210, 30, 30)); q.rounded_rectangle((w * .74, h * .6, w * .9, h * .85), 12, fill=(240, 240, 240))
def stripes(c1, c2):
    def f(q, w, h):
        for x in range(-h, w, 60): q.polygon([(x, h), (x + h, 0), (x + h + 30, 0), (x + 30, h)], fill=c2)
    return f
def ticker(q, w, h): q.rectangle((0, h * .8, w, h), fill=(200, 20, 30)); q.text((10, h * .9), 'NEWS • BLIZZARD TONIGHT • ROADS CLOSED • ', font=font(int(h * .09)), fill=(255, 255, 255), anchor='lm')
SCREENS = {   # material -> 4 screens (aspect w/h) -> 4 ads
 'A': [(.45, [ad(300, 660, [(246, 246, 242)], 'THE BEST\nGIFT\nIS\nTIME', 'happy new year', (40, 40, 46), (200, 50, 50), sun(.5, .16, 70, (226, 70, 70)), FB, 52),
              ad(300, 660, [(252, 214, 40)], 'COCOA\nLAND', 'hot chocolate\nevery night', (150, 30, 30), (120, 40, 20), dots((210, 40, 40)), FI, 80),
              ad(300, 660, [(30, 10, 10), (140, 20, 10)], 'IRON\nSTREET\nBRAWL', 'TONIGHT', (255, 200, 60), (255, 255, 255), stripes(0, (80, 16, 10)), FI, 78),
              ad(300, 660, [(240, 244, 255), (170, 200, 240)], 'SNOW\nFALLS\nPRICES\nFALL', '70% off', (20, 50, 120), (220, 40, 60), None, FI, 70)]),
        (1.75, [ad(700, 400, [(120, 180, 240), (220, 236, 250)], 'FLY\nTO BALI', 'warmth awaits', (20, 40, 90), (20, 40, 90), tail),
                ad(700, 400, [(250, 212, 30)], 'BZZT!', 'power for overtime', (220, 40, 30), (40, 30, 20), stripes(0, (236, 190, 20))),
                ad(700, 400, [(20, 20, 24)], 'GLOVES\nOF STEEL', 'now in cinemas', (230, 230, 230), (200, 30, 30), glove),
                ad(700, 400, [(60, 20, 70), (200, 60, 120)], 'AURORA', 'night perfume', (255, 230, 250))]),
        (2.0, [ad(720, 360, [(10, 10, 12)], 'DYNASTY', 'winter collection', (210, 200, 180), (160, 150, 130)),
               ad(720, 360, [(240, 120, 20)], 'SPICY NOODLES\nLEVEL 10', 'free if you finish', (255, 250, 230), (90, 20, 0)),
               ad(720, 360, [(20, 20, 22)], 'NEWS 24', '', (255, 255, 255), None, ticker),
               ad(720, 360, [(18, 18, 20)], 'IRON ST GYM', 'boxing • muay thai • wrestling', (240, 240, 240), (200, 30, 30), glove)]),
        (2.0, [ad(720, 360, [(30, 110, 60)], 'COFFEE\n24 HRS', 'always open', (255, 255, 255), (220, 240, 200)),
               ad(720, 360, [(250, 250, 250)], 'METRO', 'news every hour', (20, 20, 20), (200, 30, 30)),
               ad(720, 360, [(24, 60, 140)], 'CODING\nCLASS', 'night classes', (255, 255, 255), (190, 214, 255)),
               ad(720, 360, [(160, 20, 40), (60, 0, 20)], 'SNOW\nTHEATER', 'showtime 8 PM', (255, 230, 200), (255, 200, 120))])],
 'B': [(1.2, [ad(600, 500, [(250, 250, 250)], 'SALE', 'year end', (220, 30, 40)), ad(600, 500, [(30, 30, 30)], 'JAZZ', 'saturday night', (250, 200, 80)), ad(600, 500, [(60, 160, 220)], 'ICE CREAM?\nNOW?', '', (255, 255, 255)), ad(600, 500, [(200, 30, 30)], 'PIZZA', '30-min delivery', (255, 240, 200))]),
       (.6, [ad(360, 600, [(20, 20, 60), (80, 30, 120)], 'NEON\nNIGHT', 'klub', (255, 120, 230)), ad(360, 600, [(240, 240, 240)], 'CITY\nMUSEUM', 'free entry', (20, 20, 20)), ad(360, 600, [(250, 212, 30)], 'TAXI', '', (20, 20, 20)), ad(360, 600, [(30, 90, 50)], 'HOT\nTEA', '', (255, 255, 255))]),
       (2.4, [ad(800, 330, [(0, 0, 0)], 'NEW YEAR', 'countdown', (255, 220, 80)), ad(800, 330, [(220, 30, 40)], 'ICED COLA', '', (255, 255, 255)), ad(800, 330, [(30, 30, 30)], 'CINEMA', 'showing 9 PM', (255, 255, 255), (250, 200, 60)), ad(800, 330, [(250, 250, 250)], '24 STORE', '', (40, 140, 60))]),
       (1.5, [ad(600, 400, [(240, 200, 220)], 'SWEETS', 'bakery', (160, 40, 80)), ad(600, 400, [(10, 30, 60)], 'SPORT', 'live tonight', (255, 255, 255), (250, 200, 60)), ad(600, 400, [(255, 255, 255)], 'HOTEL', 'rooms available', (30, 30, 30)), ad(600, 400, [(90, 40, 20)], 'BURGER', '', (255, 220, 120))])]}
def model(q, w, h, cx, hat=(14, 14, 18), dress=(236, 236, 240), skin=(226, 186, 160)):
    """an original fashion-ad figure: wide-brim hat, long dark hair, a white knit dress (dot pattern)"""
    hh = h * .16; hx = cx; top = h * .06
    q.polygon([(hx - hh * .55, top + hh * .55), (hx - hh * .62, top + hh * 2.2), (hx + hh * .62, top + hh * 2.2), (hx + hh * .55, top + hh * .55)], fill=(40, 24, 18))  # hair
    q.ellipse((hx - hh * .38, top + hh * .45, hx + hh * .38, top + hh * 1.35), fill=skin)                                          # face
    q.ellipse((hx - hh * .16, top + hh * .78, hx - hh * .06, top + hh * .86), fill=(40, 30, 30)); q.ellipse((hx + hh * .06, top + hh * .78, hx + hh * .16, top + hh * .86), fill=(40, 30, 30))
    q.ellipse((hx - hh * .1, top + hh * 1.12, hx + hh * .1, top + hh * 1.18), fill=(170, 60, 60))
    q.ellipse((hx - hh * 1.25, top + hh * .38, hx + hh * 1.25, top + hh * .7), fill=hat); q.rounded_rectangle((hx - hh * .55, top - hh * .05, hx + hh * .55, top + hh * .55), int(hh * .25), fill=hat)  # hat
    q.rectangle((hx - hh * .14, top + hh * 1.3, hx + hh * .14, top + hh * 1.55), fill=skin)                                       # neck
    q.polygon([(hx - hh * .75, top + hh * 1.55), (hx + hh * .75, top + hh * 1.55), (hx + hh * 1.05, h * 1.02), (hx - hh * 1.05, h * 1.02)], fill=dress)  # dress
    for yy in np.arange(top + hh * 1.7, h, hh * .16):
        for xx in np.arange(hx - hh, hx + hh, hh * .16):
            if abs(xx - hx) < hh * (.75 + .3 * (yy - top - hh * 1.55) / (h - top - hh * 1.55)): q.ellipse((xx - 2, yy - 2, xx + 2, yy + 2), fill=(180, 184, 196))
    for sx in (-1, 1): q.polygon([(hx + sx * hh * .72, top + hh * 1.6), (hx + sx * hh * 1.0, top + hh * 1.65), (hx + sx * hh * 1.1, h * .82), (hx + sx * hh * .86, h * .82)], fill=dress)  # sleeves
def wrap_ads():
    """4 panoramic frames for the wrap screen, drawn at the screen's aspect (31.4 x 5.6 m) then squeezed into 2048 x 512 rows"""
    W, H = 3500, 512; out = []
    j = Image.new('RGB', (W, H)); q = ImageDraw.Draw(j)
    for y in range(H): t = y / H; q.line((0, y, W, y), fill=(int(196 - 30 * t), int(214 - 24 * t), int(238 - 20 * t)))
    model(q, W, H, W * .40); model(q, W, H, W * .12, hat=(120, 20, 30), dress=(30, 30, 36)); q.text((W * .80, H * .42), 'LUMA', font=font(200, FB), fill=(214, 26, 36), anchor='mm'); q.text((W * .80, H * .74), 'winter knit collection', font=font(44, FB), fill=(60, 66, 80), anchor='mm')
    out.append(A(j))
    j = Image.new('RGB', (W, H), (236, 40, 132)); q = ImageDraw.Draw(j); stripes(0, (214, 30, 116))(q, W, H); glove(q, W * 1.1, H); q.text((W * .38, H * .40), 'YOU KNOW YOU WANNA FIGHT', font=font(170, FI), fill=(255, 255, 255), anchor='mm'); q.text((W * .38, H * .78), 'IRON STREET BRAWL  •  TONIGHT  •  IRON SQUARE', font=font(48, FB), fill=(255, 232, 70), anchor='mm')
    out.append(A(j))
    j = Image.new('RGB', (W, H)); q = ImageDraw.Draw(j)
    for y in range(H): t = y / H; q.line((0, y, W, y), fill=(int(14 + 30 * t), int(20 + 40 * t), int(60 + 90 * t)))
    sun(.72, .5, 230, (160, 210, 255))(q, W, H); model(q, W, H, W * .88, hat=(240, 240, 250), dress=(200, 220, 255), skin=(236, 206, 186)); q.text((W * .32, H * .42), 'WHITE NIGHT', font=font(190, FB), fill=(240, 246, 255), anchor='mm'); q.text((W * .32, H * .76), 'the new fragrance  •  LUMA', font=font(46, FB), fill=(150, 200, 255), anchor='mm')
    out.append(A(j))
    out.append(wave(W, H))
    return out
def wave(w, h):
    yy, xx = np.mgrid[0:h, 0:w] / h; c = np.zeros((h, w, 3)); c[:] = (A([10, 40, 110.]) * (1 - yy[..., None]) + A([30, 120, 200.]) * yy[..., None])
    for k in range(7): crest = .25 + .1 * k + .05 * np.sin(xx * (6 + k) + k); foam = np.exp(-((yy - crest) / .012) ** 2) * (.5 + .5 * np.sin(xx * 40 + k * 3) ** 2); c += foam[..., None] * A([200, 230, 255.])
    return np.clip(c, 0, 255)
SCREENS['C'] = [(1.47, [ad(590, 400, [(70, 10, 20), (170, 30, 40)], 'THE LAST\nROUND', 'a new musical • now playing', (255, 210, 90), (255, 240, 220)),
                       ad(590, 400, [(250, 238, 214)], 'HOT COCOA\n2 FOR 1', 'every night after 8', (110, 50, 20), (180, 40, 40), dots((150, 80, 40))),
                       ad(590, 400, [(40, 200, 230), (20, 60, 170)], 'ICE CITY\nDERBY', 'roller derby • fri 9 pm', (255, 255, 255), (255, 240, 120)),
                       wave(590, 400)]),
                (2.86, [ad(860, 300, [(240, 50, 140)], 'YOU KNOW YOU\nWANNA FIGHT', 'IRON STREET BRAWL • TONIGHT', (255, 255, 255), (255, 230, 60), None, FI),
                        ad(860, 300, [(30, 10, 60), (110, 30, 150)], 'NEON NIGHTS', 'winter festival', (90, 240, 255), (255, 120, 230)),
                        ad(860, 300, [(210, 20, 30)], 'WINTER SALE -70%', 'everything must go', (255, 255, 255), (255, 230, 120)),
                        ad(860, 300, [(250, 250, 255), (160, 200, 240)], 'SNOWBOARD CUP', 'live on channel 9', (20, 40, 110), (200, 30, 60))]),
                (2.0, [ad(720, 360, [(8, 8, 10)], 'UNBREAKABLE', 'the new phone', (255, 255, 255), (255, 140, 30)),
                       ad(720, 360, [(250, 120, 20)], 'FRESH RAMEN', 'open till 4 am', (255, 250, 235), (90, 20, 0)),
                       ad(720, 360, [(20, 10, 30)], 'SKATE CHAPEL', 'open all night', (255, 110, 210), (120, 230, 255)),
                       ad(720, 360, [(255, 210, 20)], 'CITY TAXI', 'one tap ride', (20, 20, 20), (20, 20, 20))]),
                (.89, [ad(360, 405, [(6, 6, 8)], 'IRON\nSQ', '', (255, 255, 255), None, None, FI, 150),
                       ad(360, 405, [(10, 14, 40)], '2027', 'countdown', (255, 210, 70), (200, 220, 255)),
                       ad(360, 405, [(200, 20, 30)], 'STAY\nWARM', '', (255, 255, 255), None, None, FI, 120),
                       wave(360, 405)])]
AVGF = {}
def sheet_wrap():                                                                   # sheet D: one wide screen, 4 frames = 4 full-width rows
    c = np.zeros((2048, 2048, 3), np.float32); fr = wrap_ads()
    for f, im in enumerate(fr): c[f * 512:(f + 1) * 512] = cv2.resize(im.astype(np.float32), (2048, 512), interpolation=cv2.INTER_AREA)
    AVGF['D'] = [[im.reshape(-1, 3).mean(0) / 255 for im in fr]]; return c, [np.mean([im.reshape(-1, 3).mean(0) for im in fr], 0) / 255]
def T_store():                                                                      # rows 0-511 lit store window (8 m), 512-767 red shop sign, 768-1023 dark glass band
    c = solid(1024, 1024, (40, 48, 58)); yy, xx = np.mgrid[0:512, 0:1024]
    c[:512] = A([255, 236, 206.]) * (.78 + .22 * np.cos(np.pi * (yy / 512 - .35)))[..., None]
    g = np.random.default_rng(9)
    for k in range(26):                                                             # clothes on racks: coloured slabs
        x0 = int(g.integers(0, 1000)); w = int(g.integers(14, 30)); y0 = int(g.integers(190, 260)); col = g.choice([(214, 40, 50), (30, 30, 36), (230, 230, 236), (60, 90, 160), (190, 150, 110)])
        c[y0:y0 + int(g.integers(120, 200)), x0:x0 + w] = col
    c[170:178] = (60, 60, 66); c[430:512] = c[430:512] * .55                        # rail, counter shade
    for x in range(0, 1024, 128): c[:512, x:x + 10] = (26, 28, 32)
    c[:22] = (26, 28, 32); c[490:512] = (26, 28, 32)
    j = Image.new('RGB', (1024, 256), (26, 22, 26)); q = ImageDraw.Draw(j); q.text((512, 132), 'LUMA', font=font(190, FB), fill=(236, 28, 40), anchor='mm'); c[512:768] = A(j)
    c[768:] = solid(256, 1024, (34, 40, 50)) * (1 + .25 * np.linspace(1, -1, 256))[:, None, None]
    for x in range(0, 1024, 128): c[768:, x:x + 6] = (18, 20, 24)
    return c
def sheet(m):
    c = np.zeros((2048, 2048, 3), np.float32); avg = []
    for s, (asp, frames) in enumerate(SCREENS[m]):
        for f, im in enumerate(frames): c[f * 512:(f + 1) * 512, s * 512:(s + 1) * 512] = cv2.resize(im.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA)
        avg.append(np.mean([im.reshape(-1, 3).mean(0) for im in frames], 0) / 255); AVGF.setdefault(m, []).append([im.reshape(-1, 3).mean(0) / 255 for im in frames])
    return c, avg
R = {}
def T_atlas():
    im = Image.new('RGBA', (1024, 1024), (0, 0, 0, 0))
    def put(n, r, c, al=None):
        R[n] = r; x0, y0, x1, y1 = r; c = np.clip(c, 0, 255).astype(np.uint8); a = np.full(c.shape[:2], 255, np.uint8) if al is None else np.clip(al, 0, 255).astype(np.uint8); im.paste(Image.fromarray(np.dstack([c, a])), (x0, y0))
    yy, xx = np.mgrid[0:64, 0:64]; r = np.hypot(xx - 32, yy - 32) / 31
    for k, (n, col) in enumerate((('red', (255, 50, 40)), ('yellow', (255, 190, 40)), ('green', (60, 255, 170)), ('lamp', (236, 244, 255)), ('warm', (255, 214, 150)), ('orange', (255, 140, 30)), ('white', (255, 255, 255)))):
        put(n, (k * 64, 0, k * 64 + 64, 64), solid(64, 64, col) * (1 - .25 * r[..., None]), (r < 1) * 255)
    put('dark', (448, 0, 512, 64), solid(64, 64, (8, 9, 11))); put('black', (512, 0, 576, 64), solid(64, 64, (22, 23, 26))); put('glass', (576, 0, 640, 64), solid(64, 64, (40, 48, 58)) * (1 + .2 * np.linspace(-1, 1, 64))[:, None, None])
    put('hydrant', (640, 0, 704, 64), dirt(solid(64, 64, (190, 30, 30)), 1)); put('boxblue', (704, 0, 768, 64), dirt(solid(64, 64, (30, 70, 150)), 1)); put('signal', (768, 0, 832, 64), solid(64, 64, (30, 32, 28))); yy_, xx_ = np.mgrid[0:64, 0:64]
    dr = solid(64, 64, (255, 214, 160)) * (.8 + .2 * np.cos((yy_ / 64 - .3) * 3))[..., None]; dr[:, :5] = dr[:, -5:] = dr[:4] = (30, 26, 24); dr[:, 30:34] = (30, 26, 24); dr[30:33] = (30, 26, 24); dr[34:38, 24:28] = dr[34:38, 36:40] = (200, 180, 120); put('door', (896, 0, 960, 64), dr)
    aw_ = solid(64, 64, (150, 26, 30)); aw_[:, (xx_[0] // 8) % 2 == 1] = (232, 222, 200); aw_[54:] *= .7; put('awn', (960, 0, 1024, 64), dirt(aw_, .5))
    put('carred', (832, 0, 896, 64), dirt(solid(64, 64, (150, 22, 24)), .6) * (1 + .3 * ss(.5, 1, np.linspace(1, 0, 64)))[:, None, None])
    # walking people silhouettes (128 x 256 each)
    for k in range(4):
        j = Image.new('L', (128, 256), 0); q = ImageDraw.Draw(j); g = np.random.default_rng(k); sx = 64 + int(g.integers(-6, 6))
        q.ellipse((sx - 13, 18, sx + 13, 46), fill=255); q.rounded_rectangle((sx - 24, 44, sx + 24, 150), 14, fill=255); q.polygon([(sx - 16, 140), (sx - 30 + k * 4, 248), (sx - 16 + k * 2, 248), (sx, 160)], fill=255); q.polygon([(sx + 4, 150), (sx + 26 - k * 6, 248), (sx + 12 - k * 3, 248), (sx - 6, 160)], fill=255)
        if k % 2: q.rectangle((sx + 18, 70, sx + 34, 118), fill=255)
        put('ped%d' % k, (k * 128, 64, k * 128 + 128, 320), solid(256, 128, (24, 26, 30)), A(j))
    # shop fronts 256 x 128: lit windows + sign
    for k, (txt, bg, fg) in enumerate((('COFFEE 24 HRS', (30, 110, 60), (255, 255, 255)), ('SOUVENIR', (180, 30, 40), (255, 240, 200)), ('PIZZA', (240, 200, 60), (120, 20, 10)), ('IRON SQ', (14, 14, 16), (255, 255, 255)))):
        j = Image.new('RGB', (256, 128), (40, 36, 34)); q = ImageDraw.Draw(j); q.rectangle((0, 0, 255, 34), fill=bg); q.text((128, 17), txt, font=font(22), fill=fg, anchor='mm')
        q.rectangle((10, 44, 120, 124), fill=(255, 220, 160)); q.rectangle((136, 44, 246, 124), fill=(255, 226, 170)); q.rectangle((60, 90, 90, 124), fill=(120, 80, 50)); put('shop%d' % k, (512 + (k % 2) * 256, 64 + (k // 2) * 128, 768 + (k % 2) * 256, 192 + (k // 2) * 128), A(j).astype(np.float32))
    # car parts
    put('carbody', (0, 320, 128, 448), dirt(solid(128, 128, (20, 21, 24)), .6) * (1 + .35 * ss(.5, 1, np.linspace(1, 0, 128)))[:, None, None]); put('snowtop', (128, 320, 256, 448), solid(128, 128, (236, 240, 248)) * (1 + .04 * wn(128, 128, 4))[..., None])
    c = solid(64, 128, (10, 10, 12)); c[16:48, 4:28] = (255, 40, 30); c[16:48, 100:124] = (255, 40, 30); put('carback', (256, 320, 384, 384), c)
    c = solid(64, 128, (10, 10, 12)); c[20:44, 4:30] = (250, 250, 240); c[20:44, 98:124] = (250, 250, 240); c[26:38, 40:88] = (60, 60, 64); put('carfront', (384, 320, 512, 384), c)
    yy, xx = np.mgrid[0:64, 0:64]; c = solid(64, 64, (16, 16, 18)); c[np.hypot(xx - 32, yy - 32) < 16] = (90, 90, 96); put('wheel', (512, 320, 576, 384), c)
    j = Image.new('RGB', (256, 64), (16, 16, 18)); q = ImageDraw.Draw(j); q.text((128, 32), 'IRON SQUARE', font=font(34), fill=(240, 240, 240), anchor='mm'); put('sqsign', (576, 320, 832, 384), A(j).astype(np.float32))
    j = Image.new('RGB', (128, 64), (20, 20, 20)); q = ImageDraw.Draw(j); q.polygon([(40, 52), (40, 22), (48, 14), (56, 22), (56, 10), (64, 6), (72, 10), (72, 22), (80, 18), (88, 26), (80, 52)], fill=(255, 120, 30)); put('dontwalk', (832, 320, 960, 384), A(j).astype(np.float32))
    j = Image.new('RGB', (256, 64), (30, 110, 60)); q = ImageDraw.Draw(j); q.text((128, 32), 'IRON AVE 7', font=font(36), fill=(255, 255, 255), anchor='mm'); put('street', (0, 448, 256, 512), A(j).astype(np.float32))
    c = solid(64, 256, (236, 240, 246)); c[:, (np.arange(256) % 64) < 34] = (196, 202, 210); put('zebra', (256, 448, 512, 512), c)
    for k, icon in enumerate(('!', 'snow', 'fist')):                         # red-bordered warning triangles, 128 x 128
        j = Image.new('RGBA', (128, 128), (0, 0, 0, 0)); q = ImageDraw.Draw(j); q.polygon([(64, 4), (124, 120), (4, 120)], fill=(210, 25, 25, 255)); q.polygon([(64, 26), (106, 108), (22, 108)], fill=(250, 248, 240, 255))
        if icon == '!': q.rectangle((59, 52, 69, 86), fill=(15, 15, 15, 255)); q.ellipse((58, 92, 70, 104), fill=(15, 15, 15, 255))
        elif icon == 'snow':
            for a in range(3): t_ = np.radians(a * 60); q.line((64 - 20 * np.cos(t_), 78 - 20 * np.sin(t_), 64 + 20 * np.cos(t_), 78 + 20 * np.sin(t_)), fill=(15, 15, 15, 255), width=5)
        else: q.rounded_rectangle((46, 62, 82, 92), 8, fill=(15, 15, 15, 255)); q.rectangle((50, 92, 72, 104), fill=(15, 15, 15, 255)); [q.line((46 + 9 * i, 62, 46 + 9 * i, 76), fill=(250, 248, 240, 255), width=2) for i in range(1, 4)]
        a_ = A(j).astype(np.float32); put('tri%d' % k, (k * 128, 512, k * 128 + 128, 640), a_[..., :3], a_[..., 3])
    for k, txt in enumerate(('ROAD CLOSED', 'SLIPPERY', 'FIGHT ZONE')):
        j = Image.new('RGB', (256, 64), (250, 248, 240)); q = ImageDraw.Draw(j); q.rectangle((0, 0, 255, 63), outline=(15, 15, 15), width=5); q.text((128, 32), txt, font=font(30 if len(txt) > 11 else 36), fill=(15, 15, 15), anchor='mm'); put('plate%d' % k, (384 + (k % 2) * 256, 512 + (k // 2) * 64, 640 + (k % 2) * 256, 576 + (k // 2) * 64), A(j).astype(np.float32))
    j = Image.new('RGB', (512, 64), (245, 245, 245)); q = ImageDraw.Draw(j)
    for x in range(-64, 512, 64): q.polygon([(x, 64), (x + 32, 0), (x + 64, 0), (x + 32, 64)], fill=(220, 40, 20))
    q.rectangle((150, 12, 362, 52), fill=(245, 245, 245)); q.text((256, 32), 'ROAD CLOSED', font=font(30), fill=(200, 20, 20), anchor='mm'); put('barrier', (0, 640, 512, 704), A(j).astype(np.float32))
    j = Image.new('RGBA', (1024, 64), (0, 0, 0, 0)); q = ImageDraw.Draw(j); gg = np.random.default_rng(4); x = 10
    for k in range(9):
        w_ = ['RKO', 'ZEN', 'BIMO', 'SNOW', 'OK!', 'VAPR', 'NUT', 'GRIM', 'IRON'][k]; f_ = font(int(gg.integers(34, 50)), FI); q.text((x, 32), w_, font=f_, fill=(245, 245, 240, 255), anchor='lm', stroke_width=3, stroke_fill=(30, 30, 30, 255)); x += int(gg.integers(80, 130))
    a_ = A(j).astype(np.float32); put('eltags', (0, 704, 1024, 768), a_[..., :3], a_[..., 3])
    j = Image.new('RGB', (256, 64), (250, 200, 30)); q = ImageDraw.Draw(j); q.rectangle((2, 2, 253, 61), outline=(20, 20, 20), width=4); q.text((128, 32), 'CLEARANCE 4.3 m', font=font(26), fill=(20, 20, 20), anchor='mm'); put('clear', (0, 768, 256, 832), A(j).astype(np.float32))
    return A(im)
TEX = {}
for n in ('road', 'snow', 'walk', 'fac1', 'fac2', 'fac3', 'pole', 'steam', 'atlas', 'halo', 'pool', 'girder', 'eltrain', 'store', 'car', 'subent', 'rail'): TEX[n] = np.clip(globals()['T_' + n](), 0, 255).astype(np.uint8)
AVG = {}
for m in ('A', 'B', 'C'): s_, AVG[m] = sheet(m); TEX['screen' + m] = np.clip(s_, 0, 255).astype(np.uint8)
s_, AVG['D'] = sheet_wrap(); TEX['screenD'] = np.clip(s_, 0, 255).astype(np.uint8)
SIZE = dict(rail=1., road=8., snow=3., walk=2., fac1=16., fac2=16., fac3=16., pole=1., girder=3., store=8.)
def aw(n, u, v):
    x0, y0, x1, y1 = R[n]; return np.stack([(x0 + .5 + (x1 - x0 - 1) * np.asarray(u)) / 1024, (y0 + .5 + (y1 - y0 - 1) * np.asarray(v)) / 1024], -1)
def cell(m, s): return (s / 4 + .002, .25 - .002, (s + 1) / 4 - .002, .002)            # quad uv: bottom-left .. top-right of column s, row 0

# ================================================================== PLACEMENT (screens + lamps first: the light needs them)
# screen = (material, slot, corner p, eu, ev) ; curved one handled apart
CURVE = dict(c=(-20.0, 10.0), r=6.0, z0=6.0, z1=26.0)                              # rounded corner tower: screen wraps the corner of the avenue (left)
FLAT = [('A', 1, (13.75, 30.0, 3.0), (0, -12.6, 0), (0, 0, 7.2), (-1, 0, 0)),             # right side of the avenue, facing the street (text reads left -> right)
        ('A', 2, (13.75, 15.0, 2.6), (0, -8.0, 0), (0, 0, 4.0), (-1, 0, 0)),
        ('A', 0, (13.75, 38.5, 9.0), (0, -5.0, 0), (0, 0, 11.0), (-1, 0, 0)),
        ('B', 1, (-13.75, 10.5, 2.8), (0, 5.0, 0), (0, 0, 8.3), (1, 0, 0)),             # left side
        ('B', 3, (-13.75, 17.0, 2.6), (0, 12.5, 0), (0, 0, 8.3), (1, 0, 0)),
        ('B', 2, (-13.75, 30.5, 3.0), (0, 10.0, 0), (0, 0, 4.2), (1, 0, 0)),
        ('B', 0, (-13.75, 30.5, 8.2), (0, 10.0, 0), (0, 0, 8.3), (1, 0, 0)),
        ('A', 3, (-36.0, 3.8, 4.5), (10, 0, 0), (0, 0, 5), (0, -1, 0)),                # far frontage of the cross street, facing the camera
        ('B', 0, (24.0, 3.8, 6.0), (7.2, 0, 0), (0, 0, 6), (0, -1, 0)),
        ('A', 2, (14.6, 3.8, 4.4), (8.6, 0, 0), (0, 0, 4.3), (0, -1, 0)),
        ('B', 3, (-34.0, 3.8, 11.0), (14, 0, 0), (0, 0, 7), (0, -1, 0))]
YB, HB, RB = 15.0, 10.0, 3.0                                                         # the wrap building: front at y 20 across the avenue road (x +-10), rounded corners r 3
SZ = (2.2, 3.7, 3.85, 7.9)                                                          # store top, band top, wrap screen bottom / top
YW = YB - .06
WALL = [('C', 2, (-6.6, YW, 2.42), (4.0, 0, 0), (0, 0, 1.36)), ('B', 2, (2.6, YW, 2.42), (4.0, 0, 0), (0, 0, 1.36))]   # the two smaller screens beside the shop sign
OLDWALL = [('C', 0, (-12.5, YW, 1.4), (10.8, 0, 0), (0, 0, 7.35)), ('B', 3, (1.5, YW, 1.4), (11.0, 0, 0), (0, 0, 7.33)), ('C', 1, (-11.0, YW, 13.6), (22.0, 0, 0), (0, 0, 7.7)),
        ('C', 2, (-12.8, YW, 22.4), (12.0, 0, 0), (0, 0, 6.0)), ('A', 3, (.4, YW, 22.4), (12.0, 0, 0), (0, 0, 6.0)), ('C', 3, (-4.0, YW, 29.4), (8.0, 0, 0), (0, 0, 9.0)),
        ('A', 0, (13.5, YW, 6.0), (5.0, 0, 0), (0, 0, 11.0)), ('B', 1, (-19.0, YW, 5.0), (5.4, 0, 0), (0, 0, 9.0))]
FLAT += [(m, sl, p, eu, ev, (0, -1, 0)) for m, sl, p, eu, ev in WALL]
YN = NEAR - 4.5 + .2                                                                # the block behind the camera: its own wall of screens (text reads left -> right seen from the square)
BACK = [('B', 0, (31.0, YN, 3.4), (-9.0, 0, 0), (0, 0, 7.5)), ('C', 1, (12.0, YN, 6.2), (-16.0, 0, 0), (0, 0, 5.6)), ('B', 2, (12.0, YN, 2.9), (-7.6, 0, 0), (0, 0, 3.0)),
        ('A', 3, (-6.0, YN, 2.9), (-10.0, 0, 0), (0, 0, 5.0)), ('C', 0, (-20.0, YN, 2.9), (-10.0, 0, 0), (0, 0, 6.8)), ('A', 2, (-34.0, YN, 3.6), (-8.6, 0, 0), (0, 0, 4.3)),
        ('B', 1, (45.0, YN, 3.0), (-5.0, 0, 0), (0, 0, 8.3)), ('C', 2, (3.0, YN, 12.6), (-12.0, 0, 0), (0, 0, 6.0)), ('A', 0, (-24.0, YN, 10.4), (-5.0, 0, 0), (0, 0, 11.0))]
FLAT += [(m, sl, p, eu, ev, (0, 1, 0)) for m, sl, p, eu, ev in BACK]
LAMPS = []
def sat(c): c = A(c, float); c = (c - c.min() * .85) / max(c.max() - c.min() * .85, 1e-3); return np.clip(c ** 1.5, .03, 1)          # push the screen colour to a saturated LED hue
def scr_light(p, eu, ev, col, n, k=1.0):
    if A(p)[1] > AVL - 1: k *= 1.6
    p, eu, ev, n = A(p, float), A(eu, float), A(ev, float), A(n, float); area = np.linalg.norm(eu) * np.linalg.norm(ev)
    for a in (.2, .5, .8):
        for b in (.25, .75): LAMPS.append((p + eu * a + ev * b + n * 1.5, area * .30 * k, sat(col), n, -.35, .3, 13.0))
for m, s, p, eu, ev, f in FLAT: scr_light(p, eu, ev, AVG[m][s], f)
def wpath(side=27.0, n=7):
    """the building's plan outline, left side -> left corner -> front -> right corner -> right side: points, outward normals"""
    pts, nrm = [(-HB, side), (-HB, YB + RB)], [(-1, 0), (-1, 0)]
    for a in np.linspace(np.pi, 1.5 * np.pi, n)[1:]: pts.append((-HB + RB + RB * np.cos(a), YB + RB + RB * np.sin(a))); nrm.append((np.cos(a), np.sin(a)))
    for a in np.linspace(1.5 * np.pi, 2 * np.pi, n): pts.append((HB - RB + RB * np.cos(a), YB + RB + RB * np.sin(a))); nrm.append((np.cos(a), np.sin(a)))
    pts.append((HB, side)); nrm.append((1, 0)); pts, nrm = A(pts, float), A(nrm, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]; return pts, nrm, L
WP, WN, WL = wpath()
for a, b in zip(range(0, len(WP) - 1, 2), range(2, len(WP) + 1, 2)):               # the wrap screen lights the street in pieces
    b = min(b, len(WP) - 1); pa, pb = WP[a], WP[b]; nm = WN[a] + WN[b]; nm /= np.linalg.norm(nm); u0 = WL[a] / WL[-1]; fr = AVGF['D'][0]
    scr_light((*pa, SZ[2]), (*(pb - pa), 0), (0, 0, SZ[3] - SZ[2]), np.mean(fr, 0), (*nm, 0), 1.6)
LAMPS += [((x, YB - 1.0, 1.6), 1.4, A([1.0, .9, .74]), A([0, -1., 0]), -.5, .2) for x in (-7.0, 0.0, 7.0)]      # the store window light
th = np.radians(np.linspace(-90, 0, 4)); cc = A(CURVE['c']); r0 = CURVE['r']
for t0, t1 in zip(th[:-1], th[1:]):
    pa = cc + CURVE['r'] * A([np.cos(t0), np.sin(t0)]); pb = cc + CURVE['r'] * A([np.cos(t1), np.sin(t1)]); nm = (pa + pb) / 2 - cc; nm /= np.linalg.norm(nm); scr_light((*pa, CURVE['z0']), (*(pb - pa), 0), (0, 0, CURVE['z1'] - CURVE['z0']), AVG['A'][0], (*nm, 0), 1.3)
STREETL = [(sx * (AV + 1.2), y) for sx in (-1, 1) for y in np.arange(14, AVL, 24.)] + [(x, NEAR - 1.4) for x in (-16, 16, -40, 40)] + [(x, FAR + 2.2) for x in (-40, 40)]
for x, y in STREETL: LAMPS.append(((x - np.sign(x) * 2.2 if abs(x) < 20 else x, y if abs(x) < 20 else y + (1.8 if y < 0 else -1.8), 8.2), 5.0, A([.86, .92, 1.0]), A([0, 0, -1.]), -.1, .5))
SHOPS = [(-1, 8), (-1, 34), (1, 36)]
for sx, y in SHOPS: LAMPS.append(((sx * (AV + SW - .6), y, 2.0), 1.6, A([1.0, .82, .58]), A([-sx, 0, -.2]), -.4, .2))
LAMPS += [((x, Y_EL, 11.4), 2.2, A([1., .62, .25]), A([0, 0, -1.]), -1.1, -1., 9.0) for x in (-9.0, 0.0, 9.0)]          # sodium lamps under the viaduct
DOORS = [(x, NEAR - 4.5, 0, 1) for x in (-46.0, -29.0, -16.5, -2.0, 9.0, 21.0, 36.0)] + [(-14.0, y, 1, 0) for y in (18.5, 24.0, 28.6)] + [(14.0, y, -1, 0) for y in (6.0, 11.0, 18.5, 24.5)] + [(x, 4.0, 0, -1) for x in (-23.0, -33.0, -44.0, -51.0, 16.8, 21.4, 26.0, 37.0, 47.0, 53.0)]
for x, y, nx, ny in DOORS: LAMPS.append(((x + nx * 1.0, y + ny * 1.0, 2.3), .8, A([1.0, .82, .55]), A([0, 0, -1.]), -.3, .3, 6.0))
CARS = [(-8.55, 4.0, -90, True), (8.55, 9.5, -90, True), (8.55, 3.2, 90, False), (15.6, -1.25, 180, True), (-15.8, -1.3, 0, False), (-22.4, -8.25, 180, False), (22.5, -8.2, 0, True)]
for x, y, yaw, on in CARS:
    if on: d_ = A([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.]); LAMPS.append(((x + d_[0] * 3.2, y + d_[1] * 3.2, .7), 2.4, A([.85, .92, 1.0]), A([d_[0], d_[1], -.25]), -.2, .5, 10.0))
SX0, SX1, SY0, SY1, SD = -12.95, -11.25, 4.6, 10.2, -3.4                                  # the subway stair hole in the left avenue sidewalk
LAMPS += [((x, SY0 - .1, 2.3), 1.2, A([.75, 1.0, .85]), A([0, 0, -1.]), -.3, .3, 7.0) for x in (SX0 - .15, SX1 + .15)] + [(((SX0 + SX1) / 2, 8.6, -1.0), 1.6, A([1.0, .9, .7]), A([0, -.6, -1.]), -.3, .3, 6.0)]
ARC = [(-70.0, -20.0), (14.0, 70.0)]                                               # the porch arcade along the cross street frontage (y 1.8 .. 4, roof 3.2 m)
for x0, x1 in ARC: LAMPS.extend([((x, 2.9, 3.0), .9, A([1.0, .85, .62]), A([0, 0, -1.]), -.3, .3, 6.0) for x in np.arange(x0 + 2.25, x1, 9.0)])
LAMPS.extend([((x, y, 9.0), 7.0, A([.80, .88, 1.0]), A([0, 0, -1.]), -1.1, -1.) for x in (-6.0, 6.0) for y in (-6.5, -1.0)])   # floodlights over the closed-off junction
LAMPS.append(((-5.0, 3.3, 8.4), 12.0, A([1.0, .93, .8]), A([0, 0, -1.]), -.3, .3))                 # the three-headed lamp
LR = A([l[6] if len(l) > 6 else 1e9 for l in LAMPS]); LP = A([l[0] for l in LAMPS], float); LW = A([l[1] for l in LAMPS]); LC = A([l[2] for l in LAMPS]); LD = A([np.asarray(l[3]) / np.linalg.norm(l[3]) for l in LAMPS]); LO = A([l[4] for l in LAMPS]); LI = A([l[5] for l in LAMPS])
AMB = A([.11, .13, .18])
def light(P, N, node):
    e = np.zeros((len(P), 3))
    for j in range(len(LW)):
        m = (np.abs(P[:, 0] - LP[j, 0]) < 45) & (np.abs(P[:, 1] - LP[j, 1]) < 45)
        if not m.any(): continue
        d = LP[j] - P[m]; r2 = (d ** 2).sum(-1); u = d / np.sqrt(r2 + 1e-6)[:, None]; lam = np.clip((u * N[m]).sum(-1) * .8 + .2, 0, 1); cs = -(u @ LD[j]); sp = ss(LO[j], LI[j], cs) if LI[j] > -1 else 1
        e[m] += (lam * sp * LW[j] / (r2 + 4.0) * np.exp(-r2 / LR[j] ** 2))[:, None] * LC[j]
    z = P[:, 2]; ao = np.where(N[:, 2] > .5, 1, .8 + .2 * ss(0, 3, z)); col = (e + AMB) * ao[:, None]; return np.clip(1.25 * (1 - np.exp(-1.2 * col)) ** 1.35, 0, 1)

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
    if face is not None and (N.reshape(-1, 3) @ (XF[0] @ A(face, float))).sum() < 0: N = -N
    nl = np.linalg.norm(N, axis=-1, keepdims=True); N = np.where(nl > 1e-9, N / np.maximum(nl, 1e-9), A([0, 0, 1.]))
    nv, nu = P.shape[0] - 1, P.shape[1] - 1; Pf, Nf = P.reshape(-1, 3), N.reshape(-1, 3)
    C = np.tile(A(glow, float), (len(Pf), 1)) if glow is not None else light(Pf + ORG.get(node, 0), Nf, node)
    if mul is not None: C = C * np.asarray(mul, float).reshape(-1)[:, None]
    i = np.arange((nu + 1) * (nv + 1)).reshape(nv + 1, nu + 1); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    g = G.setdefault((node, tex), dict(P=[], N=[], UV=[], C=[], T=[], n=0)); g['T'].append(np.r_[np.c_[a, b, c], np.c_[a, c, d]] + g['n']); g['n'] += len(Pf)
    for k, q in zip(('P', 'N', 'UV', 'C'), (Pf, Nf, UV.reshape(-1, 2), C)): g[k].append(q)
def quad(node, tex, p, eu, ev, uv=None, step=1.2, glow=None, face=None, mul=None):
    p, eu, ev = A(p, float), A(eu, float), A(ev, float); lu, lv = np.linalg.norm(eu), np.linalg.norm(ev); nu, nv = max(1, int(np.ceil(lu / step))), max(1, int(np.ceil(lv / step)))
    s, t = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)); P = p + s[..., None] * eu + t[..., None] * ev
    if isinstance(uv, str): UV = aw(uv, s, 1 - t)
    elif uv is None: sz = SIZE[tex]; au = p @ (eu / lu) / sz; av = -(p @ (ev / lv)) / sz; UV = np.stack([au + s * lu / sz, av - t * lv / sz], -1)
    else: u0, v0, u1, v1 = uv; UV = np.stack([u0 + (u1 - u0) * s, v0 + (v1 - v0) * t], -1)
    f = face if face is not None else np.cross(eu, ev); surf(node, tex, P, UV, f, glow, mul, N=A(f, float) / np.linalg.norm(f))
def box(node, tex, lo, hi, uv=None, faces='xXyYzZ', step=1.2, glow=None):
    (x0, y0, z0), (x1, y1, z1) = lo, hi; dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    F = dict(y=((x0, y0, z0), (dx, 0, 0), (0, 0, dz), (0, -1, 0)), Y=((x1, y1, z0), (-dx, 0, 0), (0, 0, dz), (0, 1, 0)), x=((x0, y1, z0), (0, -dy, 0), (0, 0, dz), (-1, 0, 0)), X=((x1, y0, z0), (0, dy, 0), (0, 0, dz), (1, 0, 0)), Z=((x0, y0, z1), (dx, 0, 0), (0, dy, 0), (0, 0, 1)), z=((x0, y1, z0), (dx, 0, 0), (0, -dy, 0), (0, 0, -1)))
    for f in faces: p, eu, ev, fc = F[f]; quad(node, tex, p, eu, ev, uv=uv, step=step, glow=glow, face=fc)
def cyl(node, tex, p, q, r, n=8, uv=None, step=2.5, glow=None):
    p, q = A(p, float), A(q, float); d = q - p; Ln = np.linalg.norm(d); a = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 * Ln else [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(d / Ln, a)
    th = np.linspace(0, 2 * np.pi, n + 1); nv = max(1, int(np.ceil(Ln / step))); t = np.linspace(0, 1, nv + 1); ring = np.cos(th)[None, :, None] * a + np.sin(th)[None, :, None] * b; P = p + t[:, None, None] * d + r * ring
    UV = aw(uv, np.broadcast_to(th / (2 * np.pi), (nv + 1, n + 1)), np.broadcast_to(1 - t[:, None], (nv + 1, n + 1))) if isinstance(uv, str) else np.stack(np.broadcast_arrays(th[None] * r / SIZE[tex], -t[:, None] * Ln / SIZE[tex]), -1)
    N = np.broadcast_to(ring, P.shape).copy(); g = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    if (g * N).sum() < 0: P, UV, N = P[:, ::-1], UV[:, ::-1], N[:, ::-1]
    surf(node, tex, P, UV, None, glow, N=N)
def blob(node, tex, x, y, z, rx, ry, rz, yaw=0, n=9, m=5, seed=0, uvname=None):
    """lumpy half-buried mound (snow pile)"""
    g_ = np.random.default_rng(seed); n, m = 16, 6; th = np.linspace(0, 2 * np.pi, n + 1); ph = np.linspace(-.15, np.pi / 2, m + 1); T_, Ph = np.meshgrid(th, ph)
    k = 1 + .10 * np.sin(2 * T_ + g_.uniform(0, 6)) + .07 * np.sin(3 * T_ + g_.uniform(0, 6)) + .05 * np.sin(5 * T_ + g_.uniform(0, 6)) * np.cos(Ph); k[-1] = k[-1].mean()
    P = np.stack([rx * k * np.cos(Ph) * np.cos(T_), ry * k * np.cos(Ph) * np.sin(T_), rz * np.sin(Ph) * k], -1); place(x, y, z, yaw)
    UV = aw(uvname, T_ / (2 * np.pi), Ph / np.pi) if uvname else np.stack([P[..., 0] / 3 + x / 3, P[..., 1] / 3 + P[..., 2] / 3], -1); surf(node, tex, P, UV, None); unplace()

S = 'City'
# ---- ground: cross street (tracks along x), avenue (tracks along y), the box junction, sidewalks + kerbs
quad(S, 'road', (-80, NEAR, 0), (160, 0, 0), (0, FAR - NEAR, 0), step=1.6, face=(0, 0, 1))
quad(S, 'road', (-AV, AVL, 0), (0, -(AVL - FAR), 0), (2 * AV, 0, 0), step=2.5, face=(0, 0, 1))
for sx in (-1, 1):
    x0 = sx * AV; x1 = sx * (AV + SW)
    if sx > 0: quad(S, 'walk', (min(x0, x1), FAR, .15), (SW, 0, 0), (0, AVL, 0), step=3, face=(0, 0, 1))
    else:
        quad(S, 'walk', (-AV - SW, FAR, .15), (SW, 0, 0), (0, SY0 - FAR, 0), step=3, face=(0, 0, 1)); quad(S, 'walk', (-AV - SW, SY1, .15), (SW, 0, 0), (0, AVL - SY1, 0), step=3, face=(0, 0, 1))
        quad(S, 'walk', (-AV - SW, SY0, .15), (SX0 + AV + SW, 0, 0), (0, SY1 - SY0, 0), step=3, face=(0, 0, 1)); quad(S, 'walk', (SX1, SY0, .15), (-AV - SX1, 0, 0), (0, SY1 - SY0, 0), step=3, face=(0, 0, 1))
    quad(S, 'walk', (x0, FAR, 0), (0, AVL, 0), (0, 0, .15), step=4, face=(-sx, 0, 0))
    quad(S, 'walk', (min(sx * (AV + SW), sx * 80), FAR, .15), (80 - AV - SW, 0, 0), (0, 4.0, 0), step=3, face=(0, 0, 1)); quad(S, 'walk', (min(sx * AV, sx * 80), FAR, 0), (80 - AV, 0, 0), (0, 0, .15), step=4, face=(0, -1, 0))
quad(S, 'walk', (-80, NEAR - 4.5, .15), (160, 0, 0), (0, 4.5, 0), step=3, face=(0, 0, 1)); quad(S, 'walk', (-80, NEAR, 0), (160, 0, 0), (0, 0, .15), step=4, face=(0, 1, 0))
# ---- buildings: blocks down both sides of the avenue, along the far side of the cross street, a wall behind the camera, a far end
def tower(x0, x1, y0, y1, h, tex, faces):
    box(S, tex, (x0, y0, 0), (x1, y1, h), faces=faces, step=6)
    if 'Z' not in faces: pass
g = np.random.default_rng(3)
for sx in (-1, 1):
    y = 30.0 if sx > 0 else 16.0
    while y < AVL:
        w = g.uniform(14, 26); h = g.uniform(28, 95); tex = ('fac1', 'fac2', 'fac3')[g.integers(0, 3)]
        x_in = sx * (AV + SW); tower(min(x_in, x_in + sx * 22), max(x_in, x_in + sx * 22), y, y + w, h, tex, 'xX'[sx < 0] + 'y'); y += w
for sx in (-1, 1):
    x = 26.0 if sx < 0 else 14.0
    if sx < 0: x = 26.0
    while x < 80:
        w = g.uniform(12, 22); h = g.uniform(25, 80); tex = ('fac1', 'fac2', 'fac3')[g.integers(0, 3)]; xa, xb = sorted((sx * x, sx * (x + w)))
        tower(xa, xb, 4.0, 30.0, h, tex, 'y' + ('x' if sx > 0 else 'X')); x += w
for x in np.arange(-80, 80, 20.): tower(x, x + 20, NEAR - 30, NEAR - 4.5, g.uniform(25, 60), ('fac1', 'fac2')[int(x) % 2], 'Y')
tower(-60, 60, AVL, AVL + 20, 110, 'fac1', 'y')
# the rounded corner tower (left) with its curved screen, and the shop band under it
c0, r0 = A(CURVE['c']), CURVE['r']; ths = np.radians(np.linspace(-90, 0, 13))
ring = c0[None] + r0 * np.c_[np.cos(ths), np.sin(ths)]
P = np.stack([np.broadcast_to(ring[None, :, 0], (2, 13)), np.broadcast_to(ring[None, :, 1], (2, 13)), np.broadcast_to(A([CURVE['z0'], CURVE['z1']])[:, None], (2, 13))], -1)
u0, v0, u1, v1 = cell('A', 0); UV = np.stack(np.broadcast_arrays(np.linspace(u0, u1, 13)[None], A([v0, v1])[:, None]), -1); surf('ScreenA', 'screenA', P, UV, None, glow=(1, 1, 1), N=np.dstack([np.broadcast_to(np.cos(ths), (2, 13)), np.broadcast_to(np.sin(ths), (2, 13)), np.zeros((2, 13))]))
for z0, z1, tex in ((0, CURVE['z0'], 'fac3'), (CURVE['z1'], 64, 'fac3')):
    P = np.stack([np.broadcast_to(ring[None, :, 0], (2, 13)), np.broadcast_to(ring[None, :, 1], (2, 13)), np.broadcast_to(A([z0, z1])[:, None], (2, 13))], -1); L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    surf(S, tex, P, np.stack(np.broadcast_arrays(L_[None] / 16, -A([z0, z1])[:, None] / 16), -1), None, N=np.dstack([np.broadcast_to(np.cos(ths), (2, 13)), np.broadcast_to(np.sin(ths), (2, 13)), np.zeros((2, 13))]))
quad(S, 'fac3', (-26.0, 4.0, 0), (6.0, 0, 0), (0, 0, 64), step=6, face=(0, -1, 0)); quad(S, 'fac3', (-14.0, 10.0, 0), (0, 6.0, 0), (0, 0, 64), step=6, face=(1, 0, 0))
for k in range(4): a_, b_ = ring[k * 3], ring[k * 3 + 3]; quad(S, 'atlas', (*(a_ + (b_ - a_) * .05), .3), (*((b_ - a_) * .9), 0), (0, 0, 2.6), uv='shop%d' % (k % 4), step=9, face=(*(((a_ + b_) / 2 - c0) / r0), 0), glow=(1, 1, 1))
# the flat screens (their own nodes so the game can find the materials easily; all share the two screen materials)
for i, (m, sl, p, eu, ev, f) in enumerate(FLAT):
    quad('Screen' + m, 'screen' + m, p, eu, ev, uv=cell(m, sl), step=9, face=f, glow=(1, 1, 1))
    pe = A(p, float) - A(f, float) * .3; lo_ = np.minimum(pe, pe + A(eu) + A(ev)) - .15; hi_ = np.maximum(pe, pe + A(eu) + A(ev)) + .15; box(S, 'atlas', tuple(lo_), tuple(hi_), uv='black', faces='Zz', step=9)
def fogk(p): d = np.hypot(A(p)[0] * .6, A(p)[1] + 11); return float(np.exp(-(.012 * d) ** 2))
def glow_around(p, eu, ev, f, col, grow=1.9, pool=10.0):
    p, eu, ev, f = A(p, float), A(eu, float), A(ev, float), A(f, float); c = p + eu / 2 + ev / 2; fk = fogk(c); cl = tuple(sat(col) * .75 * fk)
    quad('Halo', 'halo', c - eu * grow / 2 - ev * grow / 2 + f * -.08 + A([0, 0, 0]), eu * grow, ev * grow, uv=(0, 1, 1, 0), step=99, face=f, glow=cl)
    w = np.linalg.norm(eu); u_ = eu / w; ctr = c * A([1, 1, 0]) + f * pool * .45
    for z_, lo_, hi_ in ((.17, 0, 4.0), (.03, 4.0, pool)):                                    # pavement then road: two pieces at the two heights
        a0 = c * A([1, 1, 0]) + f * lo_ - u_ * w * .8; quad('Halo', 'pool', a0 + A([0, 0, z_]), u_ * w * 1.6, f * (hi_ - lo_), uv=(0, lo_ / pool, 1, hi_ / pool), step=99, face=(0, 0, 1), glow=tuple(sat(col) * .9 * fk))
for m, sl, p, eu, ev, f in FLAT: glow_around(p, eu, ev, f, AVG[m][sl], pool=12.0 if abs(f[0]) > .5 else 7.0)
for a0 in (-80, -50, -20):                                                       # the curved screen: three halo pieces and a big pool
    t0 = np.radians(a0 - 5); t1 = np.radians(a0 + 25); pa = cc + (r0 + .05) * A([np.cos(t0), np.sin(t0)]); pb = cc + (r0 + .05) * A([np.cos(t1), np.sin(t1)]); nm = ((pa + pb) / 2 - cc) / np.linalg.norm((pa + pb) / 2 - cc)
    quad('Halo', 'halo', (*(pa - (pb - pa) * .3), CURVE['z0'] - 4), (*((pb - pa) * 1.6), 0), (0, 0, CURVE['z1'] - CURVE['z0'] + 8), uv=(0, 1, 1, 0), step=99, face=(*nm, 0), glow=tuple(sat(AVG['A'][0]) * .5))
quad('Halo', 'pool', (-22.0, -2.0, .03), (14.0, 0, 0), (0, 16.0, 0), uv=(0, 0, 1, 1), step=99, face=(0, 0, 1), glow=tuple(sat(AVG['A'][0]) * .45))
for nd, x in (('Spill_L', -8.0), ('Spill_R', 8.0)):                               # coloured LED spill across the fight lane; the game tints it with the current ad colour
    quad(nd, 'pool', (x - 8, -9.0, .035), (16, 0, 0), (0, 11.0, 0), uv=(0, 0, 1, 1), step=99, face=(0, 0, 1), glow=(.42, .42, .42))
for m, sl, p, eu, ev in WALL:
    p, eu = A(p, float), A(eu, float); box(S, 'pole', (p[0] - .1, YW - .25, p[2] - .12), (p[0] + eu[0] + .1, YW, p[2] - .02), faces='yZ', step=9)
# ---- the wrap building: store front, band with the red sign, the curved screen, facade above, deep sides
def wsurf(node, tex, z0, z1, uv, glow=None, pts=WP, nrm=WN, L=WL):
    n = len(pts); Pq = np.stack([np.broadcast_to(pts[None, :, 0], (2, n)), np.broadcast_to(pts[None, :, 1], (2, n)), np.broadcast_to(A([z0, z1])[:, None], (2, n))], -1)
    Nq = np.dstack([np.broadcast_to(nrm[:, 0], (2, n)), np.broadcast_to(nrm[:, 1], (2, n)), np.zeros((2, n))]); surf(node, tex, Pq, uv(L, n), None, glow=glow, N=Nq)
wsurf(S, 'store', 0, SZ[0], lambda L, n: np.stack(np.broadcast_arrays((L / 8)[None], A([.495, .006])[:, None]), -1), glow=(1, 1, 1))
wsurf(S, 'store', SZ[0], SZ[1], lambda L, n: np.stack(np.broadcast_arrays((L / 8)[None], A([.99, .76])[:, None]), -1))
wsurf(S, 'fac1', SZ[1], SZ[2], lambda L, n: np.stack(np.broadcast_arrays((L / 16)[None], -A([SZ[1], SZ[2]])[:, None] / 16), -1))
wsurf('ScreenD', 'screenD', SZ[2], SZ[3], lambda L, n: np.stack(np.broadcast_arrays((.001 + .998 * L / L[-1])[None], A([.249, .001])[:, None]), -1), glow=(1, 1, 1))
wsurf(S, 'fac1', SZ[3], 72, lambda L, n: np.stack(np.broadcast_arrays((L / 16)[None], -A([SZ[3], 72])[:, None] / 16), -1))
for sx in (-1, 1):
    quad(S, 'fac3', (sx * HB, 27.0 if sx < 0 else 40.0, 0), (0, (13.0 if sx < 0 else -13.0), 0), (0, 0, 72), step=6, face=(sx, 0, 0))
    wp_ = A([[sx * HB, 27.0]]); box(S, 'pole', (min(sx * HB, sx * (HB + .3)), 26.8, SZ[2] - .2), (max(sx * HB, sx * (HB + .3)), 27.2, SZ[3] + .2), step=9)   # screen edge frames
for z_ in (SZ[2] - .12, SZ[3] + .02):                                                # thin black rims along the screen
    wsurf(S, 'atlas', z_, z_ + .1, lambda L, n: np.broadcast_to(np.array([[[.53, .03]]]), (2, n, 2)).copy(), pts=WP + WN * .06)
quad(S, 'store', (-2.1, YB - .07, 2.42), (4.2, 0, 0), (0, 0, 1.36), uv=(0, .745, 1, .505), step=9, face=(0, -1, 0), glow=(1.25, 1.25, 1.25))   # LUMA in red
quad('Halo', 'halo', (-3.4, YB - .12, 1.8), (6.8, 0, 0), (0, 0, 2.8), uv=(0, 1, 1, 0), step=99, face=(0, -1, 0), glow=(.45, .06, .08))
cw = sat(np.mean(AVGF['D'][0], 0)); fk = fogk((0, YB, 8))
quad('Halo', 'halo', (-HB - 4, YB - .15, SZ[2] - 3.5), (2 * HB + 8, 0, 0), (0, 0, SZ[3] - SZ[2] + 7), uv=(0, 1, 1, 0), step=99, face=(0, -1, 0), glow=tuple(cw * .6 * fk))
for z_, lo_, hi_ in ((.03, 0, 9.0),): quad('Halo', 'pool', (-HB - 2, YB - hi_, z_), (2 * HB + 4, 0, 0), (0, hi_, 0), uv=(0, 1, 1, 0), step=99, face=(0, 0, 1), glow=tuple(cw * .8 * fk))
E = 'El'
EL_UP = 5.6; place(0, 0, EL_UP)                                                     # the el sits 5.6 m higher than drawn (deck 12 m): out of the fight view, the screens show under it
for yg in (Y_EL - 2.2, Y_EL + 1.8):
    box(E, 'girder', (-75, yg, 6.4), (75, yg + .4, 8.2), faces='yYz', step=3); box(E, 'girder', (-75, yg - .2, 8.1), (75, yg + .6, 8.3), faces='yYZz', step=6); box(E, 'girder', (-75, yg - .2, 6.3), (75, yg + .6, 6.45), faces='yYz', step=6)
quad(E, 'atlas', (-14.0, Y_EL - 2.42, 6.6), (28.0, 0, 0), (0, 0, 1.4), uv='eltags', step=99, face=(0, -1, 0)); quad(E, 'atlas', (-1.6, Y_EL - 2.43, 5.85), (3.2, 0, 0), (0, 0, .8), uv='clear', step=9, face=(0, -1, 0))
box(E, 'girder', (-75, Y_EL - 1.8, 8.1), (75, Y_EL + 1.8, 8.25), faces='z', step=3)
for x in np.arange(-72, 73, 3.0): box(E, 'girder', (x - .15, Y_EL - 1.8, 6.15), (x + .15, Y_EL + 1.8, 6.5), faces='xXz', step=9)
for x in (-13.6, 13.6, -38.0, 38.0):
    for yc in (Y_EL - 2.0, Y_EL + 2.0):
        box(E, 'girder', (x - .32, yc - .32, -EL_UP), (x + .32, yc + .32, 6.4), faces='xXyY', step=2); box(E, 'girder', (x - .45, yc - .45, -EL_UP), (x + .45, yc + .45, .5 - EL_UP), faces='xXyYZ', step=9)
        for sx_ in (-1, 1):                                                       # curved knee brackets up to the girders (the arches under an el)
            th_ = np.linspace(0, np.pi / 2, 6); px = x + sx_ * (.3 + 2.6 * (1 - np.cos(th_))); pz = 3.6 + 2.8 * np.sin(th_)
            for a_, b_ in zip(range(5), range(1, 6)): cyl(E, 'girder', (px[a_], yc, pz[a_]), (px[b_], yc, pz[b_]), .1, 4, step=9)
    box(E, 'girder', (x - .25, Y_EL - 2.0, 5.6), (x + .25, Y_EL + 2.0, 6.3), faces='xXz', step=9)
for x in (-9.0, 0.0, 9.0): box(E, 'atlas', (x - .3, Y_EL - .2, 5.95), (x + .3, Y_EL + .2, 6.15), uv='black', step=9); quad(E, 'atlas', (x - .25, Y_EL - .15, 5.94), (.5, 0, 0), (0, .3, 0), uv='orange', step=9, face=(0, 0, -1), glow=(1.6, 1.3, 1.0))
for yg in (Y_EL - 2.1, Y_EL + 2.1):
    cyl(E, 'atlas', (-75, yg, 9.2), (75, yg, 9.2), .04, 4, uv='black', step=40)
    for x in np.arange(-72, 73, 4.0): cyl(E, 'atlas', (x, yg, 8.3), (x, yg, 9.2), .03, 4, uv='black', step=9)
T_ = 'ElTrain'
for k in range(5):
    x0 = -37.5 + k * 15.0
    for sy, f_ in ((-1.45, (0, -1, 0)), (1.45, (0, 1, 0))): quad(T_, 'eltrain', (x0 if sy < 0 else x0 + 14.5, Y_EL + sy, 8.5), (14.5 if sy < 0 else -14.5, 0, 0), (0, 0, 3.4), uv=(0, 1, 1, 0), step=99, face=f_, glow=(.8, .82, .88))
    quad(T_, 'atlas', (x0, Y_EL - 1.45, 11.9), (14.5, 0, 0), (0, 2.9, 0), uv='glass', step=99, face=(0, 0, 1), glow=(.9, .9, .9))
    for xe, fx_ in ((x0, -1), (x0 + 14.5, 1)): quad(T_, 'atlas', (xe, Y_EL - 1.45 if fx_ > 0 else Y_EL + 1.45, 8.5), (0, 2.9 * fx_, 0), (0, 0, 3.4), uv='black', step=99, face=(fx_, 0, 0), glow=(.4, .4, .42))
    quad(T_, 'atlas', (x0, Y_EL - 1.45, 8.5), (14.5, 0, 0), (0, 2.9, 0), uv='black', step=99, face=(0, 0, -1), glow=(.3, .3, .3))
unplace()
# shop fronts along the avenue (glowing windows, signs)
for k, (sx, y) in enumerate(SHOPS):
    x = sx * (AV + SW) - sx * .02; quad(S, 'atlas', (x, y + 4 * sx, .2), (0, -8 * sx, 0), (0, 0, 3.2), uv='shop%d' % (k % 4), step=9, face=(-sx, 0, 0), glow=(1, 1, 1))
for x in (-40, -32, 30, 38): quad(S, 'atlas', (x, 3.98, .2), (6, 0, 0), (0, 0, 3), uv='shop%d' % (abs(x) % 4), step=9, face=(0, -1, 0), glow=(1, 1, 1))
quad(S, 'atlas', (-26.0, 3.97, 3.4), (8, 0, 0), (0, 0, 2.0), uv='sqsign', step=9, face=(0, -1, 0), glow=(.95, .95, .95))
# ---- street furniture: lamp posts, traffic signals (glows in their own nodes), hydrant, newspaper box
for (x, y) in STREETL:
    if abs(x) < 20: hx, hy = x - np.sign(x) * 2.2, y
    else: hx, hy = x, y + (1.8 if y < 0 else -1.8)
    cyl(S, 'pole', (x, y, 0), (x, y, 8.4), .09, 6, step=4); cyl(S, 'pole', (x, y, 8.3), (hx, hy, 8.3), .05, 5, step=9); box(S, 'pole', (hx - .35, hy - .2, 8.1), (hx + .35, hy + .2, 8.3), faces='xXyYZ', step=9)
    quad(S, 'atlas', (hx - .3, hy - .16, 8.09), (.6, 0, 0), (0, .32, 0), uv='lamp', glow=(1.4, 1.45, 1.5), step=9, face=(0, 0, -1))
SIG = [((-AV - 1.2, FAR + 1.2), (1, 0)), ((AV + 1.2, NEAR - 1.0), (-1, 0)), ((AV + 1.2, FAR + 1.2), (0, -1)), ((-AV - 1.2, NEAR - 1.0), (0, 1))]
for (x, y), (dx, dy) in SIG:
    cyl(S, 'pole', (x, y, 0), (x, y, 6.2), .12, 7, step=4); L_ = 7.5; ex, ey = x + dx * L_, y + dy * L_; cyl(S, 'pole', (x, y, 6.0), (ex, ey, 6.0), .07, 6, step=9)
    for frac in (.55, 1.0):
        hx, hy = x + dx * L_ * frac, y + dy * L_ * frac
        box(S, 'atlas', (hx - .2, hy - .2, 4.9), (hx + .2, hy + .2, 6.0), uv='signal', step=9)
        for j, (col, nd) in enumerate((('red', 'Sig_R'), ('yellow', 'Sig_Y'), ('green', 'Sig_G'))):
            zc = 5.75 - j * .33
            for sg in (-1, 1):
                if dy == 0: quad(nd, 'atlas', (hx - .12, hy + sg * .205, zc - .12), (.24, 0, 0), (0, 0, .24), uv=col, glow=(1.5, 1.5, 1.5), step=9, face=(0, sg, 0))
                else: quad(nd, 'atlas', (hx + sg * .205, hy - .12, zc - .12), (0, .24, 0), (0, 0, .24), uv=col, glow=(1.5, 1.5, 1.5), step=9, face=(sg, 0, 0))
    box(S, 'atlas', (x - .17, y - .17, 2.6), (x + .17, y + .17, 3.0), uv='signal', step=9); quad('Sig_W', 'atlas', (x - .14, y - .175, 2.64), (.28, 0, 0), (0, 0, .32), uv='dontwalk', glow=(1.3, 1.3, 1.3), step=9, face=(0, -1, 0))
    quad(S, 'atlas', (x - .7, y - .13, 3.4), (1.4, 0, 0), (0, 0, .32), uv='street', step=9, face=(0, -1, 0))
cyl(S, 'atlas', (-11.0, -8.6, .15), (-11.0, -8.6, .85), .16, 8, uv='hydrant', step=9); box(S, 'atlas', (-11.6, 1.2, .15), (-11.0, 1.7, 1.25), uv='boxblue', step=9)
# ---- cars: the abandoned SUV at the +x end (hazards in 'SUV_Lights'), snowed-in cars down the avenue
def car(node, x, y, yaw, L=5.0, W=2.0, H=1.85, snow=.5, lights=None, body='carbody'):
    place(x, y, 0, yaw)
    box(node, 'atlas', (-L / 2, -W / 2, .35), (L / 2, W / 2, 1.05), uv=body, step=9); box(node, 'atlas', (-L / 2 + .8, -W / 2 + .08, 1.05), (L / 2 - .5, W / 2 - .08, H), uv='glass', faces='xXyY', step=9)
    quad(node, 'atlas', (-L / 2 + .8, -W / 2 + .08, H), (L - 1.3, 0, 0), (0, W - .16, 0), uv='snowtop', step=9, face=(0, 0, 1)); quad(node, 'atlas', (L / 2 - .5, -W / 2, 1.06), (.5, 0, 0), (0, W, 0), uv='snowtop', step=9, face=(0, 0, 1)); quad(node, 'atlas', (-L / 2, -W / 2, 1.06), (.8, 0, 0), (0, W, 0), uv='snowtop', step=9, face=(0, 0, 1))
    quad(node, 'atlas', (-L / 2 - .005, W / 2, .55), (0, -W, 0), (0, 0, .4), uv='carback', step=9, face=(-1, 0, 0)); quad(node, 'atlas', (L / 2 + .005, -W / 2, .55), (0, W, 0), (0, 0, .4), uv='carfront', step=9, face=(1, 0, 0))
    for wx in (-L / 2 + .9, L / 2 - .9):
        for wy in (-W / 2 - .02, W / 2 + .02): quad(node, 'atlas', (wx - .38, wy, 0), (.76, 0, 0), (0, 0, .76), uv='wheel', step=9, face=(0, np.sign(wy), 0))
    unplace()
    if lights:
        place(x, y, 0, yaw)
        for px_, py_ in ((-L / 2 - .02, -W / 2 + .1), (-L / 2 - .02, W / 2 - .38), (L / 2 + .02, -W / 2 + .1), (L / 2 + .02, W / 2 - .38)):
            quad(lights, 'atlas', (px_, py_, .62), (0, .28, 0), (0, 0, .2), uv='orange', glow=(1.8, 1.6, 1.4), step=9, face=(np.sign(px_), 0, 0))
        unplace()
# ---- the subway entrance: stairs down, tiled walls, handrails, green railing, SUBWAY signs, globe lamps
W_ = SX1 - SX0; nst = 17; run = (SY1 - .4 - SY0) / nst; rise = (.15 - SD) / nst
for k in range(nst):
    y0_, z0_ = SY0 + k * run, .15 - k * rise
    quad(S, 'walk', (SX0, y0_, z0_ - rise), (W_, 0, 0), (0, 0, rise), step=9, face=(0, -1, 0)); quad(S, 'walk', (SX0, y0_, z0_ - rise), (W_, 0, 0), (0, run, 0), step=9, face=(0, 0, 1))
quad(S, 'walk', (SX0, SY1 - .4, SD), (W_, 0, 0), (0, .4, 0), step=9, face=(0, 0, 1))
H_ = .15 - SD + .02
for x_, f_ in ((SX0, 1), (SX1, -1)):                                                 # side walls: the dark band (tags) at the top, tiles below
    quad(S, 'subent', (x_, SY1 if f_ > 0 else SY0, SD - .02), (0, (SY0 - SY1) if f_ > 0 else (SY1 - SY0), 0), (0, 0, H_), uv=(0, 380 / 512, (SY1 - SY0) / 4, 0), step=9, face=(f_, 0, 0))
quad(S, 'subent', (SX0, SY1, SD - .02), (W_, 0, 0), (0, 0, H_), uv=(0, 380 / 512, W_ / 4, 0), step=9, face=(0, -1, 0))
quad(S, 'atlas', (SX0 + .25, SY1 - .02, SD), (W_ - .5, 0, 0), (0, 0, 2.2), uv='dark', step=9, face=(0, -1, 0))       # the passage on to the platforms
quad(S, 'atlas', (SX0 + .45, SY1 - .03, SD + 2.3), (W_ - .9, 0, 0), (0, 0, .25), uv='lamp', step=9, face=(0, -1, 0), glow=(1.6, 1.5, 1.3))
for x_ in (SX0 + .12, SX1 - .12):                                                    # steel handrails
    cyl(S, 'atlas', (x_, SY0 - .1, 1.05), (x_, SY1 - .5, SD + .9), .03, 5, uv='white', step=9)
G_ = 1.12
for (xa, ya), (xb, yb) in (((SX0 - .05, SY0), (SX0 - .05, SY1 + .05)), ((SX1 + .05, SY0), (SX1 + .05, SY1 + .05)), ((SX0 - .05, SY1 + .05), (SX1 + .05, SY1 + .05))):
    Ln = np.hypot(xb - xa, yb - ya); ux, uy = (xb - xa) / Ln, (yb - ya) / Ln
    for zr in (.18, .62, G_ - .04, G_ + .05):                                        # rails
        box(S, 'rail', (min(xa, xb) - .035, min(ya, yb) - .035, zr), (max(xa, xb) + .035, max(ya, yb) + .035, zr + .07), step=9)
    for t_ in np.arange(0, Ln + .01, .24):                                           # bars
        px_, py_ = xa + ux * t_, ya + uy * t_; box(S, 'rail', (px_ - .02, py_ - .02, .15), (px_ + .02, py_ + .02, G_), faces='xXyY', step=9)
for x_, f_ in ((SX1 + .1, 1), (SX0 - .1, -1)):                                       # the black signs on both side railings
    quad(S, 'subent', (x_, SY0 + 1.4 if f_ > 0 else SY0 + 4.2, .66), (0, 2.8 * f_, 0), (0, 0, .7), uv=(0, 1, 1, 384 / 512), step=9, face=(f_, 0, 0), glow=(.95, .95, .95))
quad(S, 'subent', (SX0 + .05, SY1 + .12, .66), (W_ - .1, 0, 0), (0, 0, .5), uv=(0, 1, 1, 384 / 512), step=9, face=(0, -1, 0), glow=(.9, .9, .9))
for x_ in (SX0 - .15, SX1 + .15):                                                    # globe lamps on posts at the mouth
    cyl(S, 'rail', (x_, SY0 - .1, .15), (x_, SY0 - .1, 2.05), .05, 6, step=9); box(S, 'rail', (x_ - .1, SY0 - .2, 2.0), (x_ + .1, SY0, 2.1), step=9)
    box(S, 'atlas', (x_ - .16, SY0 - .26, 2.12), (x_ + .16, SY0 + .06, 2.44), uv='green', step=9, glow=(1.5, 1.6, 1.5))
    quad('Halo', 'halo', (x_ - .7, SY0 - .3, 1.6), (1.4, 0, 0), (0, 0, 1.4), uv=(0, 1, 1, 0), step=99, face=(0, -1, 0), glow=(.25, .6, .4))
LX, LY = -5.0, 3.3                                                                   # three-headed street lamp
cyl(S, 'pole', (LX, LY, 0), (LX, LY, 9.0), .1, 6, step=4); cyl(S, 'pole', (LX - 1.6, LY, 8.6), (LX + 1.6, LY, 8.6), .04, 5, step=9)
for dx, dz in ((-1.55, 8.55), (0.0, 9.05), (1.55, 8.55)):
    box(S, 'pole', (LX + dx - .22, LY - .12, dz - .1), (LX + dx + .22, LY + .12, dz + .05), faces='xXyYZ', step=9); quad(S, 'atlas', (LX + dx - .18, LY - .1, dz - .11), (.36, 0, 0), (0, .2, 0), uv='lamp', step=9, face=(0, 0, -1), glow=(1.6, 1.6, 1.6))
    quad('Halo', 'halo', (LX + dx - .9, LY - .3, dz - .9), (1.8, 0, 0), (0, 0, 1.8), uv=(0, 1, 1, 0), step=99, face=(0, -1, 0), glow=(.55, .52, .46))
def tri_sign(x, y, k, plate, yaw=0, h=1.55):
    place(x, y, 0, yaw); cyl(S, 'pole', (0, 0, 0), (0, 0, h + .75), .03, 5, step=9)
    quad(S, 'atlas', (-.45, -.04, h), (.9, 0, 0), (0, 0, .82), uv='tri%d' % k, step=9, face=(0, -1, 0), glow=(.95, .95, .95)); quad(S, 'atlas', (-.45, -.04, h - .3), (.9, 0, 0), (0, 0, .24), uv='plate%d' % plate, step=9, face=(0, -1, 0), glow=(.92, .92, .92))
    blob(S, 'snow', x, y, 0, .35, .35, .18, 0, seed=abs(int(x * 7 + y * 3)))
def barricade(x, y, L=2.4, yaw=0, lamp=True):
    place(x, y, 0, yaw)
    for sx_ in (-1, 1):
        for sy_ in (-1, 1): cyl(S, 'pole', (sx_ * (L / 2 - .15), sy_ * .28, 0), (sx_ * (L / 2 - .15), 0, 1.05), .03, 4, step=9)
    box(S, 'atlas', (-L / 2, -.05, .72), (L / 2, .05, 1.0), uv='barrier', faces='yYZ', step=9); box(S, 'atlas', (-L / 2, -.05, .3), (L / 2, .05, .45), uv='barrier', faces='yY', step=9)
    quad(S, 'snow', (-L / 2, -.06, 1.0), (L, 0, 0), (0, .12, 0), step=9, face=(0, 0, 1))
    if lamp:
        for sx_ in (-1, 1): box('Barrier_Lights', 'atlas', (sx_ * (L / 2 - .15) - .08, -.08, 1.02), (sx_ * (L / 2 - .15) + .08, .08, 1.2), uv='orange', step=9, glow=(1.9, 1.7, 1.5))
    unplace()
# ---- building fronts: doors with a step, an awning and two wall lamps; a porch arcade along the cross street
for x, y, nx, ny in DOORS:
    n = A([nx, ny, 0.]); t = A([-ny, nx, 0.]); b = A([x, y, 0.])
    quad(S, 'atlas', b - t * 1.1 + n * .02, t * 2.2, (0, 0, 2.85), uv='black', step=9, face=tuple(n))
    quad(S, 'atlas', b - t * .8 + n * .04, t * 1.6, (0, 0, 2.4), uv='door', step=9, face=tuple(n), glow=(1.15, 1.15, 1.15))
    c1 = b - t * 1.3; c2 = b + t * 1.3 + n * .9; box(S, 'walk', tuple(np.minimum(c1, c2)), tuple(np.maximum(c1, c2) + A([0, 0, .16])), faces='xXyYZ', step=9)
    c1 = b - t * 1.35 + A([0, 0, 2.55]); c2 = b + t * 1.35 + n * 1.05 + A([0, 0, 2.68]); box(S, 'atlas', tuple(np.minimum(c1, c2)), tuple(np.maximum(c1, c2)), uv='awn', step=9)
    for sg in (-1, 1): quad(S, 'atlas', b + t * (sg * 1.35 - .1) + n * .05 + A([0, 0, 1.95]), t * .2, (0, 0, .26), uv='warm', step=9, face=tuple(n), glow=(1.6, 1.5, 1.4))
for x0, x1 in ARC:
    box(S, 'walk', (x0, 1.8, 3.2), (x1, 4.0, 3.42), faces='xXyzZ', step=4)
    box(S, 'pole', (x0, 1.8, 4.12), (x1, 1.9, 4.22), faces='yYZ', step=9)
    for x in np.arange(x0 + .75, x1, 1.5): cyl(S, 'pole', (x, 1.85, 3.42), (x, 1.85, 4.12), .025, 4, step=9)
    for x in np.arange(x0 + 2.25, x1, 4.5): cyl(S, 'pole', (x, 2.0, 0.15), (x, 2.0, 3.2), .14, 6, step=4); box(S, 'pole', (x - .2, 1.8, 0.15), (x + .2, 2.2, .35), faces='xXyYZ', step=9)
    for x in np.arange(x0 + 2.25, x1, 9.0): quad(S, 'atlas', (x - .3, 2.6, 3.19), (.6, 0, 0), (0, .5, 0), uv='lamp', step=9, face=(0, 0, -1), glow=(1.5, 1.4, 1.2))
# ---- tuned black sedans: lofted body, glass greenhouse, grille + headlights, spoked rims
def creg(x0, y0, x1, y1, u, v): return np.stack([(x0 + (x1 - x0) * np.asarray(u)) / 1024, (y0 + (y1 - y0) * np.asarray(v)) / 1024], -1)
def sedan(x, y, yaw, on):
    Lc = 4.9; place(x, y, 0, yaw); n = 17; xs = np.linspace(-Lc / 2, Lc / 2, n); u = (xs + Lc / 2) / Lc
    w = .92 * (1 - .2 * np.abs(2 * u - 1) ** 5); zb = .30 + 0 * u; zt = .95 - .13 * ss(.66, 1, u) - .04 * ss(.25, 0, u)
    for sd in (-1, 1):                                                                                 # body sides (flames)
        Z = np.stack([zb, .58 + 0 * u, zt]); Wd = np.stack([w * .96, w * 1.0, w * .95]) * sd
        Pq = np.stack([np.broadcast_to(xs, (3, n)), Wd, Z], -1); UV = creg(0, 0, 1024, 254, np.broadcast_to(u, (3, n)), np.broadcast_to(A([1., .55, .02])[:, None], (3, n)))
        if sd < 0: Pq, UV = Pq[::-1], UV[::-1]
        surf(S, 'car', Pq, UV, None)
    K = np.linspace(-1, 1, 7); Pq = np.stack([np.broadcast_to(xs, (7, n)), K[:, None] * w * .95, zt + .04 * (1 - K[:, None] ** 2)], -1)
    surf(S, 'car', Pq, creg(0, 258, 1024, 382, np.broadcast_to(u, (7, n)), np.broadcast_to((K[:, None] + 1) / 2, (7, n))), None)          # hood, deck, trunk
    g0, r0_, r1_, g1 = .25, .37, .58, .70; ug = np.linspace(g0, g1, 15); xg = ug * Lc - Lc / 2; wg = np.interp(ug, u, w) * .93; zg = np.interp(ug, u, zt)
    tt = np.where(ug < r0_, (ug - g0) / (r0_ - g0), np.where(ug > r1_, (g1 - ug) / (g1 - r1_), 1.)); tt = np.sin(np.clip(tt, 0, 1) * np.pi / 2)
    zr = zg + (1.41 - zg) * tt; wr = wg + (.70 - wg) * tt
    for sd in (-1, 1):                                                                                 # side windows
        Pq = np.stack([np.broadcast_to(xg, (2, 15)), np.stack([wg, wr]) * sd, np.stack([zg, zr])], -1); UV = creg(0, 386, 1024, 510, np.broadcast_to((ug - g0) / (g1 - g0), (2, 15)), np.broadcast_to(A([1., 0.])[:, None], (2, 15)))
        if sd < 0: Pq, UV = Pq[::-1], UV[::-1]
        surf(S, 'car', Pq, UV, None)
    K = np.linspace(-1, 1, 5)
    for a_, b_, reg in ((g0, r0_, 'g'), (r0_, r1_, 'p'), (r1_, g1, 'g')):                             # rear glass, roof, windshield
        m_ = (ug >= a_ - 1e-6) & (ug <= b_ + 1e-6); k_ = m_.sum(); Pq = np.stack([np.broadcast_to(xg[m_], (5, k_)), K[:, None] * wr[m_], zr[m_] + .03 * (1 - K[:, None] ** 2)], -1)
        UV = creg(0, 386, 1024, 510, np.broadcast_to((ug[m_] - a_) / (b_ - a_), (5, k_)), np.broadcast_to((K[:, None] + 1) / 2, (5, k_))) if reg == 'g' else creg(0, 258, 1024, 382, np.broadcast_to((ug[m_] - a_) / (b_ - a_), (5, k_)), np.broadcast_to((K[:, None] + 1) / 2, (5, k_)))
        surf(S, 'car', Pq, UV, None)
    we, wb = w[-1] * .95, w[0] * .95
    quad(S, 'car', (Lc / 2, -we, zb[-1]), (0, 2 * we, 0), (0, 0, zt[-1] - zb[-1]), uv=(2 / 1024, 766 / 1024, 510 / 1024, 514 / 1024), step=9, face=(1, 0, 0))
    quad(S, 'car', (-Lc / 2, wb, zb[0]), (0, -2 * wb, 0), (0, 0, zt[0] - zb[0]), uv=(514 / 1024, 766 / 1024, 1022 / 1024, 514 / 1024), step=9, face=(-1, 0, 0))
    for wx in (-1.47, 1.5):
        for sd in (-1, 1):
            yo = sd * .80; cyl(S, 'atlas', (wx, yo - .13, .34), (wx, yo + .13, .34), .34, 10, uv='black', step=9)
            th = np.linspace(0, 2 * np.pi, 13); ring = np.stack([wx + .27 * np.cos(th), np.full(13, yo + sd * .135), .34 + .27 * np.sin(th)], -1); ctr = np.broadcast_to(A([wx, yo + sd * .135, .34]), (13, 3))
            Pq = np.stack([ctr, ring]) if sd > 0 else np.stack([ring, ctr]); UV = creg(768, 0, 1024, 256, 0, 0)
            uvr = np.stack([(128 + 118 * np.cos(th)) / 1024, (768 + 128 + 118 * np.sin(th)) / 1024], -1); uvc = np.broadcast_to(A([128 / 1024, 896 / 1024]), (13, 2))
            surf(S, 'car', Pq, np.stack([uvc, uvr]) if sd > 0 else np.stack([uvr, uvc]), None)
    if on:
        for sd in (-1, 1):
            quad(S, 'atlas', (Lc / 2 + .01, sd * (we - .1) - .16, .58), (0, .32, 0), (0, 0, .14), uv='lamp', step=9, face=(1, 0, 0), glow=(2.2, 2.2, 2.3))
            quad('Halo', 'halo', (Lc / 2 + .05, sd * (we - .1) - .55, .2), (0, 1.1, 0), (0, 0, .9), uv=(0, 1, 1, 0), step=99, face=(1, 0, 0), glow=(.55, .6, .7))
        quad('Halo', 'pool', (Lc / 2 + .2, -1.4, .03), (5.0, 0, 0), (0, 2.8, 0), uv=(0, 0, 1, 1), step=99, face=(0, 0, 1), glow=(.28, .3, .34))
    for sd in (-1, 1): quad(S, 'atlas', (-Lc / 2 - .01, sd * (wb - .12) + .14, .55), (0, -.28, 0), (0, 0, .09), uv='red', step=9, face=(-1, 0, 0), glow=(1.7, 1.3, 1.3))
    unplace()
for x, y, yaw, on in CARS: sedan(x, y, yaw, on)
# ---- people: three walkers crossing the avenue (their own nodes, animated), a few standing figures far off
WALK = [(13.9, 0, 0.0, 1.0), (12.8, 1, 7.0, -1.0), (12.0, 2, 14.0, 1.0), (13.4, 3, 3.0, -1.0)]
for k, (y, kind, t0, d) in enumerate(WALK):
    nd = 'Walker_%d' % (k + 1); ORG[nd] = A([0., y, 0.]); quad(nd, 'atlas', (-.42, 0, 0), (.84, 0, 0), (0, 0, 1.75), uv='ped%d' % kind, step=9, face=(0, -1, 0), glow=(1, 1, 1))
for k, (x, y) in enumerate(((-12.2, 9.0), (-11.6, 9.3), (12.0, 21), (-12.4, 26), (11.6, 16.5), (-6.0, 13.8))):
    quad(S, 'atlas', (x - .42, y, .15), (.84, 0, 0), (0, 0, 1.75), uv='ped%d' % (k % 4), step=9, face=(0, -1, 0), glow=(1, 1, 1))
# ---- steam from a manhole down the avenue (scrolled by the game)
for k, (x, y) in enumerate(((3.0, 13.0), (-6.5, 12.6))):
    for a in (0, 90): place(x, y, 0, a); quad(S, 'steam', (-1.2, 0, 0), (2.4, 0, 0), (0, 0, 5.0), uv=(0, 1, 1, 0), step=9, face=(0, -1, 0), glow=(.9, .92, .95)); unplace()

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
NODES = ['City', 'ScreenA', 'ScreenB', 'ScreenC', 'ScreenD', 'El', 'ElTrain', 'Halo', 'Sig_R', 'Sig_Y', 'Sig_G', 'Sig_W', 'SUV_Lights', 'Barrier_Lights', 'Spill_L', 'Spill_R'] + ['Walker_%d' % (k + 1) for k in range(len(WALK))]
for node in NODES:
    pr = []
    for (nd, tex), g_ in G.items():
        if nd != node: continue
        P_, N_, UV, C, I = [np.concatenate(g_[k]) for k in ('P', 'N', 'UV', 'C', 'T')]; tot += len(I); lin = np.c_[np.clip(C, 0, 1), np.ones(len(C))]
        pr.append(dict(attributes=dict(POSITION=acc(gl(P_), 'VEC3', 5126, 34962, True), NORMAL=acc(gl(N_), 'VEC3', 5126, 34962), TEXCOORD_0=acc(UV.astype('<f4'), 'VEC2', 5126, 34962), COLOR_0=acc((lin * 255).round().astype('u1'), 'VEC4', 5121, 34962, normalized=True)),
                       indices=acc(I.astype('<u4').ravel(), 'SCALAR', 5125, 34963), material=texs.index(tex)))
    idx[node] = len(meshes); meshes.append(dict(name=node, primitives=pr)); print('%-11s %6d tris' % (node, sum(accs[p['indices']]['count'] // 3 for p in pr)))
for n, t in TEX.items():
    b = io.BytesIO(); Image.fromarray(t).save(b, 'PNG', optimize=True) if t.shape[2] == 4 else Image.fromarray(t).save(b, 'JPEG', quality=88); images.append(dict(name='snow_' + n, bufferView=view(b.getvalue()), mimeType='image/png' if t.shape[2] == 4 else 'image/jpeg'))
g3 = lambda p: [float(p[0]), float(p[2]), float(-p[1])]
EMIT = []
for m, sl, p, eu, ev, f in FLAT:
    c = A(p, float) + A(eu) / 2 + A(ev) / 2; EMIT.append(dict(m=m, s=sl, p=g3(c), n=g3(A(f, float)), u=g3(A(eu, float)), v=g3(A(ev, float))))
for a0 in (-75, -45, -15):
    t0 = np.radians(a0); cc_ = A(CURVE['c']); nm = A([np.cos(t0), np.sin(t0)]); c = cc_ + CURVE['r'] * nm; tg = A([-np.sin(t0), np.cos(t0)]) * 3.0
    EMIT.append(dict(m='A', s=0, p=g3(A([c[0], c[1], (CURVE['z0'] + CURVE['z1']) / 2])), n=g3(A([nm[0], nm[1], 0])), u=g3(A([tg[0], tg[1], 0])), v=g3(A([0, 0, CURVE['z1'] - CURVE['z0']]))))
for a in range(0, len(WP) - 1, 2):
    b = min(a + 2, len(WP) - 1); pa, pb = WP[a], WP[b]; nm = WN[a] + WN[b]; nm /= np.linalg.norm(nm); c = (pa + pb) / 2
    EMIT.append(dict(m='D', s=0, p=g3(A([c[0], c[1], (SZ[2] + SZ[3]) / 2])), n=g3(A([nm[0], nm[1], 0])), u=g3(A([*(pb - pa), 0])), v=g3(A([0, 0, SZ[3] - SZ[2]]))))
nodes = [dict(name=n, mesh=idx[n], translation=g3(ORG.get(n, np.zeros(3)))) for n in NODES]
nodes += [dict(name='Spawn_P1', translation=[-1.35, 0, 3.6], rotation=[0, .70710678, 0, .70710678]), dict(name='Spawn_P2', translation=[1.35, 0, 3.6], rotation=[0, -.70710678, 0, .70710678])]
nodes.append(dict(name='Snow_Map', children=list(range(len(nodes))), extras=dict(loop=LOOP, gust_every=30.0, gust_len=7.0, suv=[11.3, 4.2], el_y=Y_EL, emit=EMIT, avg={m: [[[round(float(v), 3) for v in sat(c)] for c in fr] for fr in AVGF[m]] for m in AVGF})))
# walkers cross the avenue (24 s loop), each starting at its own time
t = np.arange(0, LOOP + 1e-6, .1); ti = acc(t.astype('<f4'), 'SCALAR', 5126, mm=True); sam, ch = [], []
for k, (y, kind, t0, d) in enumerate(WALK):
    ph = ((t - t0) % LOOP) / LOOP; x = d * (-13 + 26 * ph); wrap = np.abs(np.diff(np.r_[x, x[-1]])) > 5; vis = ~(wrap | np.r_[False, wrap[:-1]])
    tr = np.stack([x, np.zeros_like(t), -np.full_like(t, y)], -1); n_ = NODES.index('Walker_%d' % (k + 1))
    sam.append(dict(input=ti, output=acc(tr.astype('<f4'), 'VEC3', 5126), interpolation='LINEAR')); ch.append(dict(sampler=len(sam) - 1, target=dict(node=n_, path='translation')))
    sc = np.repeat(vis[:, None].astype(float), 3, 1) + 1e-3; sam.append(dict(input=ti, output=acc(sc.astype('<f4'), 'VEC3', 5126), interpolation='STEP')); ch.append(dict(sampler=len(sam) - 1, target=dict(node=n_, path='scale')))
def mat(i, n):
    m = dict(name='snow_' + n, doubleSided=n in ('steam', 'atlas', 'car'), extensions=dict(KHR_materials_unlit={}), pbrMetallicRoughness=dict(baseColorTexture=dict(index=i), metallicFactor=0, roughnessFactor=.9))
    if n == 'atlas': m.update(alphaMode='MASK', alphaCutoff=.5)
    if n in ('steam', 'halo', 'pool'): m['alphaMode'] = 'BLEND'; m['doubleSided'] = True
    return m
js = dict(asset=dict(version='2.0', generator='build_snow'), extensionsUsed=['KHR_materials_unlit'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, materials=[mat(i, n) for i, n in enumerate(texs)],
          textures=[dict(source=i, sampler=0) for i in range(len(texs))], images=images, samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], animations=[dict(name='City_Loop', samplers=sam, channels=ch)], buffers=[dict(byteLength=0)])
while len(buf) % 4: buf.append(0)
js['buffers'][0]['byteLength'] = len(buf); j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh: fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', tot, 'tris', round((28 + len(j) + len(buf)) / 1e6, 2), 'MB')
