"""Subway station fight map (PS2/PS3 style): procedural geometry, painted textures, lighting baked in vertex colours, looping train animation.
usage: build_subway.py out.glb
Work space in metres: x = along the platform, y = depth (0 = platform edge, negative = platform / camera side, positive = tracks), z = up, platform floor = 0.
glTF: X = x, Y = z, Z = -y, so characters (front = +Z) look away from the train by default."""
import sys, json, struct, io
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
OUT = sys.argv[1]; A = np.array; rng = np.random.default_rng(4)
FB = 'C:/Windows/Fonts/arialbd.ttf'; FI = 'C:/Windows/Fonts/impact.ttf'
font = lambda s, f=FB: ImageFont.truetype(f, s)
XE, YB, ZC = 26.0, -8.0, 3.7                                                       # half length of the station, back wall, ceiling
TUN = 54.0                                                                        # the tunnels end in a black wall here

# ================================================================== TEXTURES
def wn(h, w, s, amp=1.0):
    """tileable smooth noise"""
    n = rng.normal(0, 1, (h, w)).astype(np.float32); p = int(min(4 * s + 2, min(h, w))); n = cv2.copyMakeBorder(n, p, p, p, p, cv2.BORDER_WRAP); n = cv2.GaussianBlur(n, (0, 0), s)[p:-p, p:-p]; return n / n.std() * amp
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def dirt(c, amt=1.0):
    h, w = c.shape[:2]; n = wn(h, w, w / 14) + .6 * wn(h, w, w / 45) + .35 * wn(h, w, 2); return c * (1 - amt * .035 * n - amt * .07 * ss(.9, 2.6, n))[..., None] + wn(h, w, .8, 3 * amt)[..., None]
def solid(h, w, c): return np.ones((h, w, 3), np.float32) * A(c, np.float32)
def grid(c, dx, dy, w, col, brick=False):
    h, W = c.shape[:2]; yy, xx = np.mgrid[0:h, 0:W]; row = yy // dy; ox = (row % 2) * (dx // 2) if brick else 0
    m = ((xx + ox) % dx < w) | (yy % dy < w); tone = np.random.default_rng(2).normal(1, .045, (h // dy + 1, W // dx + 2)); c = c * tone[row, ((xx + ox) // dx) % (W // dx)][..., None]
    hi = (((xx + ox) % dx < w + 2) | (yy % dy < w + 2)) & ~m; c[hi] *= 1.10; c[m] = A(col); return c
TEX = {}
def T_floor():
    c = grid(solid(512, 512, (124, 119, 108)), 64, 64, 2, (62, 59, 54)); c += (rng.random((512, 512, 1)) > .93) * 22 - (rng.random((512, 512, 1)) > .93) * 24; c = dirt(c, 1.5)
    for _ in range(46): cv2.circle(c, tuple(int(q) for q in rng.integers(8, 504, 2)), int(rng.integers(1, 4)), (52, 48, 45), -1, cv2.LINE_AA)
    return c
def T_yellow():
    c = grid(solid(256, 256, (206, 154, 22)), 128, 128, 3, (92, 68, 18)); yy, xx = np.mgrid[0:256, 0:256]; r = np.hypot(xx % 16 - 8, yy % 16 - 8); c *= (1 + .20 * (r < 4) - .22 * ((r >= 4) & (r < 5.6)))[..., None]; return dirt(c, 1.6)
def T_tile():
    c = grid(solid(512, 512, (196, 194, 178)), 64, 32, 2, (96, 92, 80), True); c = dirt(c, 1.0); st = wn(1, 512, 5) + .7 * wn(1, 512, 18); c *= (1 - .16 * ss(.8, 2.2, st) * np.linspace(.4, 1, 512)[:, None])[..., None]
    for _ in range(7): x, y = rng.integers(0, 8) * 64, rng.integers(0, 16) * 32; c[y + 2:y + 32, x + 2:x + 64] *= .62
    return c
def T_band():
    c = solid(128, 512, (26, 58, 82)); c = grid(c, 16, 16, 1, (16, 24, 30)); c[:32] = grid(solid(32, 512, (176, 132, 44)), 16, 16, 1, (60, 44, 18)); c[96:] = c[:32]; return dirt(c, 1)
def T_conc():
    c = dirt(solid(512, 512, (104, 101, 94)), 2.0); c[::256] *= .6; c[:, ::256] *= .6; return c
def T_paint():
    c = dirt(solid(256, 256, (44, 78, 66)), 1.4); n = wn(256, 256, 9) + .6 * wn(256, 256, 2.5); r = ss(1.5, 1.9, n)[..., None]; return c * (1 - r) + A([96, 52, 28.]) * (1 + .12 * wn(256, 256, 2))[..., None] * r
def T_track():
    c = solid(512, 512, (58, 54, 50)) * (1 + .30 * wn(512, 512, 2.2) + .12 * wn(512, 512, 22))[..., None]
    for i in range(4): y = i * 128 + 34; c[30:482, y:y + 52] = (70, 56, 43) * (1 + .10 * wn(452, 52, 3))[..., None]; c[30:482, y - 4:y] *= .4
    return c
def bullet(d, x, y, r, col, ch, fg='white'): d.ellipse((x - r, y - r, x + r, y + r), fill=col); d.text((x, y + r * .04), ch, font=font(int(r * 1.45)), fill=fg, anchor='mm')
BUL = dict(K=(0, 84, 190), S=(238, 120, 22), B=(238, 196, 20), R=(210, 34, 38), **{'7': (150, 40, 150)})
R = {}                                                                             # atlas rectangles (x0, y0, x1, y1) in px of a 1024 atlas
def T_signs():
    im = Image.new('RGBA', (1024, 1024), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    def box(n, r, c): R[n] = ('signs', r); d.rectangle((r[0], r[1], r[2] - 1, r[3] - 1), fill=c); return r
    for k, (n, txt) in enumerate((('hang1', 'L'), ('hang2', 'R'))):                  # hanging direction signs
        y = 118 * k; box(n, (0, y, 1024, y + 112), (16, 26, 34)); d.rectangle((0, y, 1023, y + 5), fill=(190, 194, 196))
        x = 60
        for b in ('KSB' if k == 0 else 'R7'): bullet(d, x, y + 60, 34, BUL[b], b, 'black' if b == 'B' else 'white'); x += 80
        d.text((x - 20, y + 60), 'Iron Street\nDowntown' if k == 0 else 'Harbor Line\nUptown', font=font(38), fill='white', anchor='lm', spacing=2)
        d.rectangle((640, y + 12, 800, y + 106), fill=(206, 36, 30)); d.text((720, y + 58), 'Exit', font=font(60), fill='white', anchor='mm')
        d.polygon([(985, y + 59), (925, y + 18), (925, y + 44), (840, y + 44), (840, y + 74), (925, y + 74), (925, y + 100)], fill='white')
    box('name', (0, 240, 640, 368), (24, 50, 74)); d.rectangle((6, 246, 633, 361), outline=(196, 150, 54), width=8); d.text((320, 305), 'IRON STREET', font=font(76), fill=(232, 228, 208), anchor='mm')
    for x in range(0, 640, 10): d.line((x, 240, x, 368), fill=(14, 26, 36), width=1)
    for y in range(240, 368, 10): d.line((0, y, 640, y), fill=(14, 26, 36), width=1)
    box('exit', (648, 240, 1024, 368), (206, 36, 30)); d.text((836, 304), 'EXIT', font=font(96), fill='white', anchor='mm')
    P = [(0, 376, 220, 706), (228, 376, 448, 706), (456, 376, 676, 706), (684, 376, 904, 706)]
    r = box('post1', P[0], (128, 16, 18)); d.polygon([(0, 560), (220, 470), (220, 706), (0, 706)], fill=(18, 16, 18)); d.text((110, 420), 'FIGHT\nNIGHT', font=font(64, FI), fill=(244, 220, 170), anchor='ma', align='center'); d.text((110, 578), 'KRISTIN\nvs RUTH', font=font(36, FI), fill='white', anchor='ma', align='center'); d.text((110, 693), 'IRON ST. PLATFORM', font=font(17), fill=(230, 60, 50), anchor='mm')
    r = box('post2', P[1], (236, 190, 40)); d.ellipse((268, 440, 408, 580), fill=(214, 60, 30)); d.text((338, 510), 'BZZT!', font=font(52, FI), fill='white', anchor='mm'); d.text((338, 630), 'ENERGY DRINK', font=font(26), fill=(30, 26, 20), anchor='mm'); d.text((338, 665), 'stay standing', font=font(20), fill=(30, 26, 20), anchor='mm')
    r = box('post3', P[2], (24, 34, 66)); d.text((566, 410), 'BRITTANY', font=font(42, FI), fill=(240, 130, 190), anchor='ma'); d.text((566, 462), 'LIVE IN TOWN', font=font(24), fill='white', anchor='ma')
    for i in range(9): h = int(rng.integers(30, 130)); d.rectangle((476 + i * 20, 660 - h, 490 + i * 20, 660), fill=(240, 130 + 10 * i, 60 + 18 * i))
    r = box('map', P[3], (226, 224, 212)); d.text((794, 384), 'METRO MAP', font=font(26), fill=(20, 30, 40), anchor='ma')
    for c, pts in zip(BUL.values(), ([(700, 440), (760, 500), (760, 690)], [(700, 560), (800, 560), (890, 470)], [(720, 690), (820, 590), (820, 420)], [(700, 640), (890, 640)], [(880, 420), (880, 560), (790, 650), (790, 690)])):
        d.line(pts, fill=c, width=7, joint='curve'); [d.ellipse((x - 6, y - 6, x + 6, y + 6), fill='white', outline='black', width=2) for x, y in pts]
    box('clock', (912, 376, 1024, 488), (12, 14, 14)); d.rounded_rectangle((916, 404, 1019, 460), 6, fill=(26, 8, 4)); d.text((968, 432), '23:47', font=font(36), fill=(255, 120, 30), anchor='mm')
    box('notice', (912, 496, 1024, 608), (236, 236, 226)); d.rectangle((912, 496, 1023, 528), fill=(204, 40, 34)); d.text((968, 512), 'DANGER', font=font(22), fill='white', anchor='mm'); d.text((968, 568), 'Stand behind\nyellow line', font=font(15), fill='black', anchor='mm', align='center')
    box('vend', (0, 714, 200, 1014), (172, 22, 26)); d.rectangle((14, 730, 146, 930), fill=(20, 26, 30))
    for j in range(5):
        for i in range(5): c = [(220, 50, 40), (40, 130, 210), (240, 190, 40), (60, 170, 80), (230, 230, 230)][(i + 2 * j) % 5]; d.rounded_rectangle((22 + i * 25, 738 + j * 39, 40 + i * 25, 768 + j * 39), 4, fill=c)
    d.rectangle((14, 950, 146, 990), fill=(16, 16, 18)); d.rectangle((158, 750, 188, 830), fill=(60, 62, 64)); d.text((173, 890), 'C\nO\nL\nA', font=font(22), fill='white', anchor='mm', align='center')
    # graffiti, see-through background
    for n, r, txt, c1, c2, s in (('graf1', (208, 714, 620, 860), 'KING5', (236, 60, 150), (40, 200, 230), 130), ('graf2', (628, 714, 1024, 860), 'BRAWL', (250, 180, 30), (190, 40, 30), 120), ('graf3', (208, 868, 480, 1014), 'RUFF', (90, 220, 90), (24, 60, 130), 110)):
        R[n] = ('signs', r); g = Image.new('RGBA', (r[2] - r[0], r[3] - r[1]), (0, 0, 0, 0)); e = ImageDraw.Draw(g); w, h = g.size
        e.text((w / 2, h / 2), txt, font=font(s, FI), fill=c1 + (255,), anchor='mm', stroke_width=9, stroke_fill=(14, 14, 18, 255)); m = Image.new('RGBA', g.size, (0, 0, 0, 0)); e2 = ImageDraw.Draw(m); e2.text((w / 2, h / 2), txt, font=font(s, FI), fill=c2 + (255,), anchor='mm'); a_ = A(m); a_[:h // 2, :, 3] = 0; g.alpha_composite(Image.fromarray(a_)); g = g.transform(g.size, Image.AFFINE, (1, .18, -h * .09, -.06, 1, w * .03), Image.BILINEAR); im.paste(g, r[:2])
    box('lamp', (488, 868, 616, 932), (255, 252, 228)); box('red', (488, 940, 548, 1000), (255, 40, 24)); box('wood', (628, 868, 884, 996), (112, 72, 40))
    for y in range(868, 996, 32): d.rectangle((628, y, 883, y + 3), fill=(40, 26, 16))
    box('can', (892, 868, 1020, 996), (50, 56, 58))
    for x in range(892, 1020, 12): d.line((x, 868, x, 996), fill=(26, 30, 32), width=3)
    a = A(im).astype(np.float32); c = dirt(a[..., :3], .8); lm = R['lamp'][1]; c[lm[1]:lm[3], lm[0]:lm[2]] = a[lm[1]:lm[3], lm[0]:lm[2], :3]; return np.dstack([c, np.where(a[..., 3] > 110, 255, 0)])
def T_car():
    im = np.zeros((1024, 1024, 4), np.float32); im[..., 3] = 255
    def steel(h, w, v=1.0): return solid(h, w, (150, 148, 142)) * v * (1 + .05 * wn(1, w, 1.2) + .03 * wn(h, 1, 2.5) + .05 * wn(h, w, w / 5))[..., None]
    def put(n, r, c, al=None): R[n] = ('car', r); im[r[1]:r[3], r[0]:r[2], :3] = c; im[r[1]:r[3], r[0]:r[2], 3] = 255 if al is None else al
    ppm = 374 / 2.7; Yz = lambda z: int((2.35 - z) * ppm)                           # z in m -> row
    def rr(m, x0, y0, x1, y1, r, v): i = Image.fromarray(m); ImageDraw.Draw(i).rounded_rectangle((x0, y0, x1, y1), r, fill=v); return A(i)
    def side(w, wins, inner, extra=None):
        c = steel(374, w) if not inner else solid(374, w, (176, 172, 152)) * (1 + .02 * wn(374, w, 20))[..., None]; al = np.full((374, w), 255, np.uint8); zz = 2.35 - np.arange(374) / ppm
        if not inner:
            g = ss(.55, .05, zz) * ss(-.3, -.05, zz) * .75; c = c * (1 - g[:, None, None]) + A([186, 132, 34.]) * (1 + .12 * wn(374, w, 9))[..., None] * g[:, None, None]      # warm reflection of the yellow edge, as on the photo
            c *= (1 - .42 * ss(1.95, 2.35, zz) + .16 * np.exp(-((zz - 1.35) / .28) ** 2))[:, None, None]
            for z in (.92, .42): y = Yz(z); c[y - 4:y - 1] = 226; c[y - 1:y + 3] *= .9; c[y + 3:y + 6] *= .45
        for x0, x1 in wins:
            y0, y1 = Yz(1.95), Yz(1.02); o = rr(np.zeros((374, w), np.uint8), x0 - 9, y0 - 9, x1 + 9, y1 + 9, 24, 1) > 0; i_ = rr(np.zeros((374, w), np.uint8), x0, y0, x1, y1, 16, 1) > 0; e = rr(np.zeros((374, w), np.uint8), x0 - 4, y0 - 4, x1 + 4, y1 + 4, 20, 1) > 0
            c[o] = 204 if not inner else 150; c[e] = 92; al[i_] = 0
        if extra is not None:
            j = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)); extra(ImageDraw.Draw(j), Yz); c = A(j).astype(np.float32)
        return np.clip(dirt(c, .45 if not inner else .6), 0, 255), al
    def deco(d, Y):                                                                # number plate + (fictional) operator badge, as laid out on the photo
        d.rectangle((196, Y(2.10), 316, Y(1.82)), fill=(12, 12, 14)); d.text((256, (Y(2.10) + Y(1.82)) // 2), '2046', font=font(36), fill='white', anchor='mm'); d.rectangle((196, Y(1.82), 316, Y(1.72)), fill=(176, 88, 150))
        cy = Y(1.36); d.ellipse((214, cy - 44, 298, cy + 44), fill=(228, 228, 220), outline=(120, 120, 118), width=2); d.ellipse((240, cy - 34, 272, cy - 2), fill=(196, 34, 36)); d.text((256, cy - 18), 'IC', font=font(17), fill='white', anchor='mm'); d.text((256, cy + 16), 'Iron City\nMetro', font=font(13), fill=(20, 30, 60), anchor='mm', align='center', spacing=1)
    put('longO', (0, 0, 512, 374), *side(512, [(40, 150), (362, 472)], False, deco)); put('longI', (512, 0, 1024, 374), *side(512, [(40, 150), (362, 472)], True))
    put('shortO', (0, 374, 256, 748), *side(256, [(76, 180)], False)); put('shortI', (256, 374, 512, 748), *side(256, [(76, 180)], True))
    c = steel(374, 128, .92); al = np.full((374, 128), 255, np.uint8); m = rr(np.zeros((374, 128), np.uint8), 20, 44, 108, 196, 22, 1) > 0; i_ = rr(np.zeros((374, 128), np.uint8), 28, 52, 100, 188, 16, 1) > 0; c[m] = 60; al[i_] = 0; c[:, :3] = 24; c[:, -3:] = 24; c[300:] = c[300:] * .7 + A([186, 132, 34.]) * .22; put('door', (512, 374, 640, 748), dirt(c, .5), al)
    c = steel(374, 384, .95); j = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(j); d.rounded_rectangle((24, 40, 150, 190), 14, fill=(14, 18, 22), outline=(60, 60, 60), width=5); d.rounded_rectangle((234, 40, 360, 190), 14, fill=(14, 18, 22), outline=(60, 60, 60), width=5); d.rectangle((158, 34, 226, 330), fill=(96, 96, 94), outline=(40, 40, 40), width=3); d.rounded_rectangle((168, 50, 216, 170), 8, fill=(14, 18, 22)); bullet(d, 87, 225, 26, BUL['K'], 'K')
    d.rectangle((40, 262, 110, 296), fill=(255, 250, 220), outline=(30, 30, 30), width=4); d.rectangle((274, 262, 344, 296), fill=(255, 250, 220), outline=(30, 30, 30), width=4); d.text((297, 225), '2046', font=font(30), fill=(16, 16, 18), anchor='mm'); put('cab', (640, 374, 1024, 748), dirt(A(j).astype(np.float32), .6))
    put('steel', (0, 748, 256, 1004), steel(256, 256, .95)); c = solid(256, 256, (38, 38, 40)); c += (rng.random((256, 256, 1)) > .9) * 60; put('ifloor', (256, 748, 512, 1004), c)
    c = solid(128, 256, (214, 88, 34)) * (1 + .03 * wn(128, 256, 12))[..., None]
    for x in range(0, 256, 64): c[:, x:x + 3] *= .4; c[:, x + 8:x + 18] *= 1.14
    put('seat', (512, 748, 768, 876), c); c = solid(128, 256, (186, 184, 168)); c[44:84] = (255, 255, 236); put('iceil', (768, 748, 1024, 876), c)
    g = np.zeros((128, 256), np.uint8)
    for x in range(-128, 384, 42): cv2.line(g, (x, 0), (x + 128, 128), 255, 5); cv2.line(g, (x + 128, 0), (x, 128), 255, 5)
    g[:5] = 255; g[-5:] = 255; put('gate', (512, 876, 768, 1004), solid(128, 256, (150, 146, 138)), g); put('under', (768, 876, 1024, 1004), dirt(solid(128, 256, (30, 29, 28)), 1.5)); return im
for n in ('floor', 'yellow', 'tile', 'band', 'conc', 'paint', 'track', 'signs', 'car'): TEX[n] = np.clip(globals()['T_' + n](), 0, 255).astype(np.uint8)
SIZE = dict(floor=4., yellow=.64, tile=2.4, band=2.4, conc=4., paint=1.5, track=2.6)     # metres covered by one repeat

# ================================================================== LIGHTS (baked per vertex)
LAMPS = [(x, y, 3.32) for x in np.arange(-22, 23, 4.) for y in (-2.1, -5.6)] + [(x, 3.75, 3.5) for x in np.arange(-20, 21, 8.)]
LP = A([(x + o, y, z) for x, y, z in LAMPS for o in (-.6, .6)]); LPOW = np.where(LP[:, 1] > 0, .55, 1.0); LPOW[(np.abs(LP[:, 0] + 14) < 1) & (LP[:, 1] < -5)] = .15      # one dead lamp
WARM, AMB = A([1.0, .95, .78]), A([.085, .115, .12]); BLOB = []
def light(P, N):
    d = LP[None] - P[:, None]; r2 = (d ** 2).sum(-1); c = (d * N[:, None]).sum(-1) / np.sqrt(r2 + 1e-6); e = (np.clip(c * .85 + .15, 0, 1) * LPOW / (r2 + 1.2)).sum(1) * 1.55
    z, y, x = P[:, 2], P[:, 1], P[:, 0]; e = e * np.where(z < -.02, .40, 1) * np.exp(-np.maximum(np.abs(x) - XE + 1, 0) / 6.5)
    up, wall = N[:, 2] > .5, np.abs(N[:, 2]) < .5; ao = np.ones(len(P)); ao = np.where(wall & (z >= 0), .72 + .28 * ss(0, .9, z), ao); ao = np.where(wall, ao * (1 - .30 * ss(3.0, 3.7, z)), ao); ao = np.where(up & (np.abs(z) < .01), ao * (.60 + .40 * ss(YB, YB + 1.1, y)), ao)
    for bx, by, rx, ry in BLOB: ao = np.where(up & (np.abs(z) < .01), ao * (1 - .55 * np.exp(-(((x - bx) / rx) ** 2 + ((y - by) / ry) ** 2))), ao)
    s = np.clip((x - 17.5) / 2.2, -1, 1); st = .9 * (1 - s ** 2) * ss(-6.0, -9.5, y) * np.where(np.abs(x - 17.5) < 2.2, 1, 0)                          # cold daylight down the stairs
    col = (e * ao)[:, None] * WARM + AMB * ao[:, None] * np.exp(-np.maximum(np.abs(x) - XE + 1, 0) / 9)[:, None] + st[:, None] * A([.55, .70, .95]); return np.clip(1.25 * (1 - np.exp(-1.15 * col)) ** 1.55, 0, 1)

# ================================================================== GEOMETRY
G = {}
def quad(node, tex, p, eu, ev, uv=None, step=1.2, glow=None, lit=None):
    """p = lower-left corner, eu = right, ev = up, seen from the front; uv = atlas name or (u0, v0, u1, v1) in repeats"""
    p, eu, ev = A(p, float), A(eu, float), A(ev, float); lu, lv = np.linalg.norm(eu), np.linalg.norm(ev); nu, nv = max(1, int(np.ceil(lu / step))), max(1, int(np.ceil(lv / step))); n = np.cross(eu, ev); n /= np.linalg.norm(n)
    if isinstance(uv, str): tex, r = R[uv]; u0, v0, u1, v1 = [q / 1024 for q in (r[0] + 1, r[1] + 1, r[2] - 1, r[3] - 1)]; v0, v1 = v1, v0
    elif uv is None: s = SIZE[tex]; au = p @ (eu / lu) / s; av = -(p @ (ev / lv)) / s; u0, u1, v0, v1 = au, au + lu / s, av, av - lv / s
    else: u0, v0, u1, v1 = uv
    s, t = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)); s, t = s.ravel(), t.ravel(); P = p + s[:, None] * eu + t[:, None] * ev; N = np.tile(n, (len(P), 1)); UV = np.c_[u0 + (u1 - u0) * s, v0 + (v1 - v0) * t]
    C = np.tile(A(glow, float), (len(P), 1)) if glow is not None else light(P if lit is None else P + A(lit), N); i = np.arange((nu + 1) * (nv + 1)).reshape(nv + 1, nu + 1); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    g = G.setdefault((node, tex), dict(P=[], N=[], UV=[], C=[], T=[], n=0)); g['T'].append(np.r_[np.c_[a, b, c], np.c_[a, c, d]] + g['n']); g['n'] += len(P)
    for k, q in zip(('P', 'N', 'UV', 'C'), (P, N, UV, C)): g[k].append(q)
def box(node, tex, lo, hi, uv=None, faces='xXyYzZ', step=1.2, glow=None):
    (x0, y0, z0), (x1, y1, z1) = lo, hi; dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    F = dict(y=((x0, y0, z0), (dx, 0, 0), (0, 0, dz)), Y=((x1, y1, z0), (-dx, 0, 0), (0, 0, dz)), x=((x0, y1, z0), (0, -dy, 0), (0, 0, dz)), X=((x1, y0, z0), (0, dy, 0), (0, 0, dz)), Z=((x0, y0, z1), (dx, 0, 0), (0, dy, 0)), z=((x0, y1, z0), (dx, 0, 0), (0, -dy, 0)))
    for f in faces: quad(node, tex, *F[f], uv=uv, step=step, glow=glow)
def cyl(node, tex, p, q, r, n=8, uv=None, step=2.5, glow=None):
    p, q = A(p, float), A(q, float); d = q - p; a = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 * np.linalg.norm(d) else [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(d / np.linalg.norm(d), a); t = np.linspace(0, 2 * np.pi, n + 1); c = [r * (np.cos(x) * a + np.sin(x) * b) for x in t]
    for i in range(n): quad(node, tex, p + c[i], c[i + 1] - c[i], d, uv=uv, step=step, glow=glow)

S = 'Station'; COLS = [-21, -14, -7, 7, 14, 21]
BLOB += [(x, -.95, .5, .5) for x in COLS] + [(-4.2, -7.5, 1.3, .55), (4.2, -7.5, 1.3, .55), (-10.5, -7.4, .9, .7), (7.1, -7.4, .5, .5), (-7.2, -7.5, .5, .5), (22.6, -7.2, 1.2, .8)]
# platform
quad(S, 'floor', (-XE, YB, 0), (2 * XE, 0, 0), (0, -YB - .64, 0), step=.65); quad(S, 'yellow', (-XE, -.64, 0), (2 * XE, 0, 0), (0, .64, 0), step=.65)
box(S, 'yellow', (-XE, -.10, -.14), (XE, .0, 0), faces='Y'); quad(S, 'conc', (XE, -.06, -1.15), (-2 * XE, 0, 0), (0, 0, 1.01))
# track bed, rails, third rail (through the tunnels as well)
quad(S, 'track', (-TUN, -.06, -1.15), (2 * TUN, 0, 0), (0, 7.9, 0), uv=(-TUN / 2.6, 2.4, TUN / 2.6, 0), step=2.0)
for yc in (1.60, 5.60):
    for o in (-.72, .72): box(S, 'car', (-TUN, yc + o - .04, -1.13), (TUN, yc + o + .04, -.98), uv='steel', faces='yYZ', step=4)
    box(S, 'conc', (-TUN, yc + 1.12, -1.1), (TUN, yc + 1.24, -.90), faces='yYZ', step=4)
# back wall with stair opening at x 16..19
SX0, SX1, SH = 16.0, 19.0, 2.6
for x0, x1, z0 in ((-XE, SX0, 0), (SX1, XE, 0)):
    quad(S, 'tile', (x1, YB, 0), (x0 - x1, 0, 0), (0, 0, 2.45), step=.9)
for x0, x1, z0 in ((-XE, SX0, 2.45), (SX0, SX1, SH), (SX1, XE, 2.45)):
    if z0 == 2.45: quad(S, 'band', (x1, YB, 2.45), (x0 - x1, 0, 0), (0, 0, .36), uv=(-x1 / 2.4, 1, -x0 / 2.4, 0)); z0 = 2.81
    quad(S, 'tile', (x1, YB, z0), (x0 - x1, 0, 0), (0, 0, ZC - z0))
box(S, 'conc', (-XE, YB, 0), (SX0, YB + .05, .16), faces='YZ'); box(S, 'conc', (SX1, YB, 0), (XE, YB + .05, .16), faces='YZ')
for i in range(15):                                                                # stairs going up to the street
    y, z = YB - .30 * i, .17 * i; quad(S, 'conc', (SX1, y, z), (SX0 - SX1, 0, 0), (0, 0, .17), step=.8); quad(S, 'conc', (SX0, y - .30, z + .17), (SX1 - SX0, 0, 0), (0, .30, 0), step=.8); quad(S, 'yellow', (SX0, y - .05, z + .172), (SX1 - SX0, 0, 0), (0, .05, 0), step=2)
quad(S, 'tile', (SX0, YB - 4.6, 0), (0, 4.6, 0), (0, 0, 5.4), step=.9); quad(S, 'tile', (SX1, YB, 0), (0, -4.6, 0), (0, 0, 5.4), step=.9); quad(S, 'signs', (SX1, YB - 4.6, 2.5), (SX0 - SX1, 0, 0), (0, 0, 2.9), uv='lamp', glow=(.24, .33, .50)); quad(S, 'conc', (SX0, YB, SH), (SX1 - SX0, 0, 0), (0, -4.6, 2.6))
for x in (SX0 + .12, SX1 - .12): cyl(S, 'car', (x, YB + .1, .95), (x, YB - 4.3, 3.4), .03, 5, 'steel')
# far wall, end walls with tunnel mouths, tunnels
quad(S, 'tile', (-XE, 7.8, -.1), (2 * XE, 0, 0), (0, 0, 2.2), step=1.3); quad(S, 'band', (-XE, 7.8, 2.1), (2 * XE, 0, 0), (0, 0, .36), uv=(-XE / 2.4, 1, XE / 2.4, 0)); quad(S, 'tile', (-XE, 7.8, 2.46), (2 * XE, 0, 0), (0, 0, 1.5)); quad(S, 'conc', (-XE, 7.78, -1.15), (2 * XE, 0, 0), (0, 0, 1.05))
for sg in (-1, 1):
    a, b = (0, 1) if sg > 0 else (1, 0); ys = (YB, -.06)
    quad(S, 'tile', (sg * XE, ys[1 - a] if sg > 0 else ys[0], 0), (0, (ys[0] - ys[1]) * sg, 0), (0, 0, ZC), step=.9)                     # platform end walls
    quad(S, 'conc', (sg * XE, 7.8 if sg > 0 else -.06, 3.05), (0, -7.86 * sg, 0), (0, 0, .95))                                        # above the tunnel mouth
    x0, x1 = sorted((sg * XE, sg * TUN)); quad(S, 'conc', (x1, -.06, -1.15), (x0 - x1, 0, 0), (0, 0, 4.2), step=2.5); quad(S, 'conc', (x0, 7.8, -1.15), (x1 - x0, 0, 0), (0, 0, 4.2), step=2.5); quad(S, 'conc', (x0, 7.8, 3.05), (x1 - x0, 0, 0), (0, -7.86, 0), step=2.5)
    quad(S, 'conc', (sg * TUN, 7.8 if sg > 0 else -.06, -1.15), (0, -7.86 * sg, 0), (0, 0, 4.2), glow=(0, 0, 0), step=9)
    for x in (XE + 5, XE + 12, XE + 19): quad(S, 'signs', (sg * x + .1 * 1, -.03, 1.9), (-.35, 0, 0), (0, 0, .16), uv='lamp', glow=(.5, .62, .9) if sg > 0 else (.9, .35, .2))
# ceiling, beams, pipes, lamps
quad(S, 'conc', (-XE, 7.8, ZC + .25), (2 * XE, 0, 0), (0, -7.8, 0), step=1.6); quad(S, 'conc', (-XE, 0, ZC), (2 * XE, 0, 0), (0, YB, 0), step=1.6); quad(S, 'conc', (XE, 0, ZC), (-2 * XE, 0, 0), (0, 0, .25))
for x in np.arange(-24, 25, 4.): box(S, 'paint', (x - .11, YB, ZC - .28), (x + .11, 7.8, ZC), faces='xXz', step=1.6)
box(S, 'paint', (-XE, -1.08, ZC - .42), (XE, -.82, ZC - .02), faces='yYz', step=1.6); box(S, 'paint', (-XE, 3.5, ZC - .42), (XE, 3.72, ZC + .2), faces='yYz', step=1.6)
for y, z, r, t in ((-7.6, 3.42, .09, 'paint'), (-7.35, 3.5, .05, 'conc'), (-3.9, 3.36, .07, 'conc')): cyl(S, t, (-XE, y, z), (XE, y, z), r, 6)
for k, (x, y, z) in enumerate(LAMPS):
    dead = y < -5 and abs(x + 14) < 1; box(S, 'conc', (x - .78, y - .12, z + .06), (x + .78, y + .12, z + .13), faces='xXyY'); box(S, 'signs', (x - .72, y - .075, z), (x + .72, y + .075, z + .06), uv='lamp', faces='xXyYz', step=3, glow=(.16, .17, .16) if dead else (1, 1, .93))
# steel columns: riveted H-beams on the platform edge and between the tracks
for x in COLS:
    for y, z0 in ((-.95, 0), (3.61, -1.15)):
        box(S, 'paint', (x - .16, y - .17, z0), (x + .16, y - .13, ZC - .3), faces='xXyY'); box(S, 'paint', (x - .16, y + .13, z0), (x + .16, y + .17, ZC - .3), faces='xXyY'); box(S, 'paint', (x - .03, y - .13, z0), (x + .03, y + .13, ZC - .3), faces='xX')
        if z0 == 0: box(S, 'conc', (x - .24, y - .25, 0), (x + .24, y + .25, .12), faces='xXyYZ'); quad(S, 'signs', (x - .14, y - .175, 1.75), (.28, 0, 0), (0, 0, .28), uv='notice', step=1)
for x in np.arange(-17.5, 18, 3.5): box(S, 'paint', (x - .08, 3.53, -1.15), (x + .08, 3.69, ZC - .3), faces='xXyY') if x not in COLS else None
# signs
def board(x, y, z, w, h, n, back=True, post=True):
    quad(S, 'signs', (x - w / 2, y, z), (w, 0, 0), (0, 0, h), uv=n, step=1); quad(S, 'signs', (x + w / 2, y + .08, z), (-w, 0, 0), (0, 0, h), uv=n, step=1)
    box(S, 'car', (x - w / 2 - .02, y + .004, z - .02), (x + w / 2 + .02, y + .076, z + h + .02), uv='under', faces='xXzZ')
    if post: [cyl(S, 'car', (x + o, y + .04, z + h), (x + o, y + .04, ZC), .02, 4, 'steel') for o in (-w * .36, w * .36)]
for x, n in ((-10.5, 'hang2'), (0, 'hang1'), (10.5, 'hang2')): board(x, -1.35, 2.62, 4.2, .46, n)
board(17.5, -6.2, 2.62, 1.5, .5, 'exit'); board(5.4, -4.6, 2.72, .62, .42, 'clock')
P = lambda n, x, z, w, h, y=YB + .02: quad(S, 'signs', (x + w / 2, y, z), (-w, 0, 0), (0, 0, h), uv=n, step=.7)
for x in (-18, 0, 11.5): P('name', x, 1.50, 3.2, .64)
for x, n in ((-13.4, 'post2'), (-2.6, 'post1'), (2.6, 'post3'), (9.0, 'map'), (14.4, 'post1'), (21.3, 'post2')): P(n, x, .85, 1.0, 1.5);
P('graf1', -22.6, .45, 2.9, 1.05); P('graf3', -17.5, .35, 1.7, .9); P('graf2', 24.2, 1.2, 2.6, .95)
F = lambda n, x, z, w, h: quad(S, 'signs', (x - w / 2, 7.78, z), (w, 0, 0), (0, 0, h), uv=n, step=.9)
for x in (-16, 0, 16): F('name', x, 1.0, 4.2, .84)
for x, n in ((-21, 'post3'), (-11, 'post1'), (-6, 'post2'), (6, 'post3'), (11, 'post1'), (21, 'post2')): F(n, x, .25, 1.15, 1.72)
F('graf1', 8.6, -.1, 3.2, 1.1); F('graf3', -8.6, -.1, 2.4, 1.1)
# props along the back wall (the arena itself stays empty)
for x in (-4.2, 4.2):
    box(S, 'signs', (x - 1.1, -7.75, .42), (x + 1.1, -7.25, .48), uv='wood', step=.6); box(S, 'signs', (x - 1.1, -7.86, .55), (x + 1.1, -7.80, .95), uv='wood', step=.6); [box(S, 'paint', (x + o - .04, -7.72, 0), (x + o + .04, -7.30, .42), faces='xXyY') for o in (-.95, 0, .95)]
box(S, 'car', (-11.0, -7.95, 0), (-10.05, -7.15, 1.85), uv='under', faces='xXZ'); quad(S, 'signs', (-10.05, -7.15, 0), (-.95, 0, 0), (0, 0, 1.85), uv='vend', glow=(.88, .88, .86), step=1)
for x in (7.1, -7.2): cyl(S, 'signs', (x, -7.45, 0), (x, -7.45, .85), .27, 10, 'can'); cyl(S, 'car', (x, -7.45, .85), (x, -7.45, .90), .29, 10, 'under'); quad(S, 'car', (x - .22, -7.67, .88), (.44, 0, 0), (0, .44, 0), uv='under')
for lo_, hi_ in (((21.9, -7.8, 0), (22.7, -7.1, .6)), ((22.8, -7.7, 0), (23.4, -7.1, .5)), ((22.1, -7.7, .6), (22.7, -7.2, 1.05))): box(S, 'signs', lo_, hi_, uv='wood', step=.6)

# ------------------------------------------------------------------ train (static lighting, as it stands in the station)
T, DL, DR = 'Train_Body', 'Train_Doors_L', 'Train_Doors_R'; Y0, Y1 = .12, 3.02; IN = (.95, .93, .80)
def panel(x0, x1, n):
    w = x1 - x0; quad(T, 'car', (x0, Y0, -.35), (w, 0, 0), (0, 0, 2.7), uv=n + 'O', step=.9); quad(T, 'car', (x1, Y0 + .07, -.35), (-w, 0, 0), (0, 0, 2.7), uv=n + 'I', glow=A(IN) * .78)
    quad(T, 'car', (x1, Y1, -.35), (-w, 0, 0), (0, 0, 2.7), uv=n + 'O', step=1.3); quad(T, 'car', (x0, Y1 - .07, -.35), (w, 0, 0), (0, 0, 2.7), uv=n + 'I', glow=A(IN) * .85)
def wheelset(x):
    box(T, 'car', (x - 1.1, .45, -.92), (x + 1.1, 2.75, -.5), uv='under', faces='xXyYz', glow=(.30, .30, .30))
    for o in (-.75, .75): [cyl(T, 'car', (x + o, y, -.62), (x + o, y + .12, -.62), .36, 10, 'under', glow=(.42, .40, .38)) for y in (.82, 2.20)]
for ci, cx in enumerate((-15.5, 0, 15.5)):
    for a_, b_, n in ((-7.5, -5.65, 'short'), (-4.35, -.65, 'long'), (.65, 4.35, 'long'), (5.65, 7.5, 'short')): panel(cx + a_, cx + b_, n)
    for dx in (-5, 0, 5):
        x = cx + dx
        for z0, z1 in ((-.35, 0.0), (1.95, 2.35)): quad(T, 'car', (x - .65, Y0, z0), (1.3, 0, 0), (0, 0, z1 - z0), uv='steel'); quad(T, 'car', (x + .65, Y1, z0), (-1.3, 0, 0), (0, 0, z1 - z0), uv='steel')
        for o in (-.65, .65): box(T, 'car', (x + o - (.0 if o < 0 else .03), Y0 - .012, 0), (x + o + (.03 if o < 0 else 0), Y0 + .08, 1.95), uv='steel', faces='xXy')
        quad(DL, 'car', (x - .65, Y0 + .03, 0), (.65, 0, 0), (0, 0, 1.95), uv='door', step=1); quad(DR, 'car', (x, Y0 + .03, 0), (.65, 0, 0), (0, 0, 1.95), uv='door', step=1); quad(DL, 'car', (x, Y0 + .06, 0), (-.65, 0, 0), (0, 0, 1.95), uv='door', glow=(.6, .6, .52)); quad(DR, 'car', (x + .65, Y0 + .06, 0), (-.65, 0, 0), (0, 0, 1.95), uv='door', glow=(.6, .6, .52))
        for k in (0, 1): quad(T, 'car', (x + .65 - .65 * k, Y1 - .03, 0), (-.65, 0, 0), (0, 0, 1.95), uv='door', step=1); quad(T, 'car', (x - .65 + .65 * k, Y1 - .06, 0), (.65, 0, 0), (0, 0, 1.95), uv='door', glow=(.72, .72, .62))
        quad(T, 'yellow', (x - .65, Y0 - .03, .012), (1.3, 0, 0), (0, .12, 0), step=2)
        cyl(T, 'car', (x + .95, .62, .0), (x + .95, .62, 2.25), .02, 5, 'steel', glow=(.85, .85, .8)); cyl(T, 'car', (x - .95, 2.5, .0), (x - .95, 2.5, 2.25), .02, 5, 'steel', glow=(.85, .85, .8))
    quad(T, 'car', (cx - 7.5, Y0, 0), (15, 0, 0), (0, Y1 - Y0, 0), uv='ifloor', glow=A(IN) * .62); quad(T, 'car', (cx - 7.5, Y1, 2.3), (15, 0, 0), (0, Y0 - Y1, 0), uv='iceil', glow=(1, 1, .92))
    for x0, x1 in ((-4.2, -.8), (.8, 4.2)):
        for y0, y1, yb0, yb1, f in ((.20, .64, .20, .27, 'Y'), (2.50, 2.94, 2.87, 2.94, 'y')): box(T, 'car', (cx + x0, y0, .36), (cx + x1, y1, .44), uv='seat', faces='xXyYZ', glow=A(IN) * .92, step=1.7); box(T, 'car', (cx + x0, yb0, .46), (cx + x1, yb1, .92), uv='seat', faces='xXZ' + f, glow=A(IN) * .85, step=1.7)
    c = [(Y0, 2.35), (Y0 + .28, 2.62), (Y0 + .85, 2.80), (Y1 - .85, 2.80), (Y1 - .28, 2.62), (Y1, 2.35)]                                              # roof
    for (ya, za), (yb, zb) in zip(c, c[1:]): quad(T, 'car', (cx - 7.5, ya, za), (15, 0, 0), (0, yb - ya, zb - za), uv='steel', step=2.5)
    for x in (cx - 5.2, cx + 5.2): wheelset(x)
    box(T, 'car', (cx - 3.2, .5, -.9), (cx + 3.2, 2.6, -.35), uv='under', faces='xXyYz', glow=(.26, .26, .26))
    for sg in (-1, 1):                                                           # car ends
        x = cx + sg * 7.5; outer = (ci == 0 and sg < 0) or (ci == 2 and sg > 0); p, e = ((x, Y0, -.35), (0, Y1 - Y0, 0)) if sg > 0 else ((x, Y1, -.35), (0, Y0 - Y1, 0)); quad(T, 'car', p, e, (0, 0, 2.7), uv='cab' if outer else 'steel', glow=(.62, .62, .58) if outer else (.28, .28, .27))
        quad(T, 'car', (x, p[1], 2.35), (0, e[1], 0), (0, 0, .30), uv='under', glow=(.4, .4, .4)); quad(T, 'car', (x - sg * .02, p[1] + e[1], 0), (0, -e[1], 0), (0, 0, 2.3), uv='steel', glow=A(IN) * .6)
        if outer:
            for y in (.62, 2.52): quad(T, 'signs', (x + sg * .02, y - .13 * np.sign(e[1]), .24), (0, .26 * np.sign(e[1]), 0), (0, 0, .17), uv='lamp' if sg > 0 else 'red', glow=(1, 1, 1))
    if ci < 2: [quad(T, 'car', (cx + 7.5 if y == Y0 + .1 else cx + 8.0, y, 0), (.5 if y == Y0 + .1 else -.5, 0, 0), (0, 0, 1.15), uv='gate', glow=(.55, .53, .45)) for y in (Y0 + .1, Y1 - .1)]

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
for node in (S, T, DL, DR):
    pr = []
    for (nd, tex), g in G.items():
        if nd != node: continue
        P_, N_, UV, C, I = [np.concatenate(g[k]) for k in ('P', 'N', 'UV', 'C', 'T')]; tot += len(I); lin = np.c_[np.clip(C, 0, 1), np.ones(len(C))]
        pr.append(dict(attributes=dict(POSITION=acc(gl(P_), 'VEC3', 5126, 34962, True), NORMAL=acc(gl(N_), 'VEC3', 5126, 34962), TEXCOORD_0=acc(UV.astype('<f4'), 'VEC2', 5126, 34962), COLOR_0=acc((lin * 255).round().astype('u1'), 'VEC4', 5121, 34962, normalized=True)),
                       indices=acc(I.astype('<u4').ravel(), 'SCALAR', 5125, 34963), material=texs.index(tex)))
    idx[node] = len(meshes); meshes.append(dict(name=node, primitives=pr)); print('%-14s %6d tris' % (node, sum(accs[p['indices']]['count'] // 3 for p in pr)))
for n, t in TEX.items():
    b = io.BytesIO(); Image.fromarray(t).save(b, 'PNG', optimize=True) if t.shape[2] == 4 else Image.fromarray(t).save(b, 'JPEG', quality=90); images.append(dict(name='subway_' + n, bufferView=view(b.getvalue()), mimeType='image/png' if t.shape[2] == 4 else 'image/jpeg'))
OFF = 80.0                                                                        # the train waits this far away, inside the closed tunnel
nodes = [dict(name='Station', mesh=idx[S]), dict(name='Train_A_Body', mesh=idx[T]), dict(name='Train_A_Doors_L', mesh=idx[DL]), dict(name='Train_A_Doors_R', mesh=idx[DR]), dict(name='Train_A', children=[1, 2, 3], translation=[0, 0, 0]),
         dict(name='Train_B_Body', mesh=idx[T]), dict(name='Train_B_Doors_L', mesh=idx[DL]), dict(name='Train_B_Doors_R', mesh=idx[DR]), dict(name='Train_B', children=[5, 6, 7], rotation=[0, 1, 0, 0], translation=[OFF, 0, -7.17]),
         dict(name='Spawn_P1', translation=[-2, 0, 4.0], rotation=[0, .70710678, 0, .70710678]), dict(name='Spawn_P2', translation=[2, 0, 4.0], rotation=[0, -.70710678, 0, .70710678]), dict(name='Camera_Fight', translation=[0, 1.75, 7.7])]
nodes.append(dict(name='Subway_Map', children=[0, 4, 8, 9, 10, 11]))
# one 24 s loop: A arrives (1-7 s), doors open (8-9), close (15-16), leaves (16.5-22.5); B rushes past on the far track (9.5-14)
LOOP = 24.0; t = np.arange(0, LOOP + .01, .125); e1 = np.clip((t - 1) / 6, 0, 1); e2 = np.clip((t - 16.5) / 6, 0, 1); xa = -OFF * (1 - e1) ** 2.2 + OFF * e2 ** 2.2; door = .60 * (ss(8, 9, t) - ss(15, 16, t)); xb = OFF - 2 * OFF * np.clip((t - 9.5) / 4.5, 0, 1)
tr = lambda x, z=0: np.stack([x, np.zeros_like(x), np.full_like(x, z)], -1).astype('<f4'); ti = acc(t.astype('<f4'), 'SCALAR', 5126, mm=True); ti_min = accs[ti]
sam, ch = [], []
for nd, v in ((4, tr(xa)), (2, tr(-door)), (3, tr(door)), (8, tr(xb, -7.17))): sam.append(dict(input=ti, output=acc(v, 'VEC3', 5126), interpolation='LINEAR')); ch.append(dict(sampler=len(sam) - 1, target=dict(node=nd, path='translation')))
mats = [dict(name='subway_' + n, doubleSided=n == 'car', extensions=dict(KHR_materials_unlit={}), pbrMetallicRoughness=dict(baseColorTexture=dict(index=i), metallicFactor=0, roughnessFactor=.9), **(dict(alphaMode='MASK', alphaCutoff=.5) if n in ('signs', 'car') else {})) for i, n in enumerate(texs)]
js = dict(asset=dict(version='2.0', generator='build_subway'), extensionsUsed=['KHR_materials_unlit'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, materials=mats,
          textures=[dict(source=i, sampler=0) for i in range(len(texs))], images=images, samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], animations=[dict(name='Subway_Loop', samplers=sam, channels=ch)], buffers=[dict(byteLength=0)])
while len(buf) % 4: buf.append(0)
js['buffers'][0]['byteLength'] = len(buf); j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh: fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', tot, 'tris', round((28 + len(j) + len(buf)) / 1e6, 2), 'MB')
