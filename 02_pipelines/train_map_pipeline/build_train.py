"""Subway-car fight map (PS2/PS3 style): the fight happens inside one long stainless car, and a 40 s loop takes the car
from a stop at the station (doors open), doors close, it pulls out, runs through the tunnel (a train passes the other way), brakes and pulls in again.
The car never moves: the 'World' node (platforms + tunnel) slides past it, the far-side doors and the passing train are their own nodes.
usage: build_train.py out.glb
Work space in metres: x = along the car (direction of travel +x), y = depth (camera side negative), z = up, car floor = 0.
glTF: X = x, Y = z, Z = -y. The car's aisle is game z 2.2..4.8 (car centre z 3.5), x +-11.
Every surface inside the car is single-sided and faces the aisle, so a camera outside the near wall looks straight in (cut-away)."""
import sys, json, struct, io
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
OUT = sys.argv[1]; A = np.array; rng = np.random.default_rng(11)
FB, FI = 'C:/Windows/Fonts/arialbd.ttf', 'C:/Windows/Fonts/impact.ttf'
font = lambda s, f=FB: ImageFont.truetype(f, s)
CY, HW, XL = -3.5, 1.8, 11.0                 # car centre (depth), interior half width, half length
YF, YN = CY + HW, CY - HW                    # far wall (-1.7), near wall (-5.3, camera side)
WZ, CZ = 1.85, 2.32                          # top of the side wall, ceiling centre
DOORS, DW, DH = (-8.1, -2.9, 2.9, 8.1), .65, 1.95
BENCH = [(-10.9, -8.85), (-7.35, -3.65), (-2.15, 2.15), (3.65, 7.35), (8.85, 10.9)]
SEATZ, SEATD = .44, .46
RAIL = -1.1                                  # track bed below the car floor
LOOP, VMAX = 40.0, 16.0
T_CLOSE, T_DEP, T_CRUISE, T_BRAKE, T_STOP, T_OPEN = (6.8, 7.8), 9.0, 17.0, 30.0, 37.0, (38.0, 39.0)
T_OTHER = (21.0, 25.4)

def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
# ---- the run: speed profile, distance between the two (identical) stations
tt = np.arange(0, LOOP + 1e-6, .05); vel = VMAX * (ss(T_DEP, T_CRUISE, tt) - ss(T_BRAKE, T_STOP, tt)); dist = np.r_[0, np.cumsum((vel[1:] + vel[:-1]) / 2 * .05)]; L = float(dist[-1])
print('station spacing %.1f m' % L)

# ================================================================== TEXTURES
def wn(h, w, s, amp=1.0):
    n = rng.normal(0, 1, (h, w)).astype(np.float32); p = int(min(4 * s + 2, min(h, w))); n = cv2.copyMakeBorder(n, p, p, p, p, cv2.BORDER_WRAP); n = cv2.GaussianBlur(n, (0, 0), s)[p:-p, p:-p]; return n / n.std() * amp
def dirt(c, amt=1.0):
    h, w = c.shape[:2]; n = wn(h, w, w / 14) + .6 * wn(h, w, w / 45) + .35 * wn(h, w, 2); return c * (1 - amt * .035 * n - amt * .07 * ss(.9, 2.6, n))[..., None] + wn(h, w, .8, 3 * amt)[..., None]
def solid(h, w, c): return np.ones((h, w, 3), np.float32) * A(c, np.float32)
def grid(c, dx, dy, w, col, brick=False):
    h, W = c.shape[:2]; yy, xx = np.mgrid[0:h, 0:W]; row = yy // dy; ox = (row % 2) * (dx // 2) if brick else 0
    m = ((xx + ox) % dx < w) | (yy % dy < w); tone = np.random.default_rng(2).normal(1, .04, (h // dy + 1, W // dx + 2)); c = c * tone[row, ((xx + ox) // dx) % (W // dx)][..., None]
    hi = (((xx + ox) % dx < w + 2) | (yy % dy < w + 2)) & ~m; c[hi] *= 1.06; c[m] = A(col); return c
def T_steel():                                                                   # brushed stainless, panel seams, rivet rows (1.5 m)
    N = 512; c = solid(N, N, (170, 174, 178)) * (1 + .035 * wn(1, N, .6)[0][None, :, None] + .02 * wn(N, N, 30)[..., None])
    xx = np.arange(N); c[:, (xx % 256) < 2] *= .62; c[:, (xx % 256) == 2] *= 1.12
    for y in (40, 472): c[y:y + 2] *= .7; c[y + 2] *= 1.1
    for x in range(8, N, 32):
        for y in (52, 460): cv2.circle(c, (x, y), 2, (200, 204, 208), -1)
    return dirt(c, .6)
def T_floor():
    N = 512; c = solid(N, N, (70, 64, 60)) * (1 + .05 * wn(N, N, 20))[..., None]; m = rng.random((N, N)); c[m < .05] *= 1.35; c[m > .97] *= .6; c = cv2.GaussianBlur(c, (0, 0), .6); return dirt(c, 1.2)
def T_seat():                                                                    # one moulded seat per texture width (u along the bench), v front -> back
    H, W = 256, 128; u = np.linspace(0, 1, W)[None]; v = np.linspace(0, 1, H)[:, None]; c = solid(H, W, (118, 132, 188))
    dish = 1 - .22 * np.exp(-((u - .5) / .26) ** 2) * ss(.08, .3, v) * ss(.62, .45, v); c *= dish[..., None]; c *= (1 - .45 * (ss(.06, 0, u) + ss(.94, 1, u)))[..., None]
    c *= (1 + .18 * ss(.45, .5, v) - .18 * ss(.5, .56, v))[..., None]; c = c * (1 - .25 * ss(.05, 0, v))[..., None]; return dirt(c, .4)
def T_ceil():
    c = grid(solid(256, 256, (210, 210, 204)), 256, 128, 2, (150, 150, 146)); return dirt(c, .5)
def T_glow(): return solid(64, 64, (255, 250, 236))
def T_glass():
    H, W = 256, 256; yy, xx = np.mgrid[0:H, 0:W]; c = np.zeros((H, W, 4), np.float32); c[..., :3] = (120, 138, 150)
    s = ((xx + yy * .6) % 180); a = 46 + 70 * ss(18, 0, np.abs(s - 60)) + 40 * ss(8, 0, np.abs(s - 100)); c[..., 3] = a; return c
def T_tile():                                                                    # white subway tile, 1.2 m: 8 x 16
    c = grid(solid(512, 512, (226, 224, 212)), 64, 32, 3, (150, 146, 134), True); c *= (1 - .12 * ss(.8, 2.2, wn(512, 512, 30)))[..., None]; return dirt(c, 1.0)
def T_plat():
    c = dirt(solid(512, 512, (124, 120, 110)), 2.0); gum = rng.random((512, 512)) < .002; c[cv2.dilate(gum.astype(np.uint8), np.ones((3, 3))) > 0] *= .55; return c
def T_conc(): c = dirt(solid(512, 512, (70, 67, 62)), 2.4); s = wn(1, 512, 3)[0]; c *= (1 - .3 * ss(.6, 2, s))[None, :, None]; return c
def T_ballast(): c = solid(256, 256, (54, 48, 42)) * (1 + .25 * wn(256, 256, 1.2))[..., None]; c[rng.random((256, 256)) < .08] *= .5; return c
def T_paint(): c = dirt(solid(256, 256, (56, 92, 96)), 1.4); r = ss(1.4, 2.0, wn(256, 256, 6) + .6 * wn(256, 256, 2))[..., None]; return c * (1 - r) + A([108, 66, 40.]) * r
def T_beam(): c = dirt(solid(256, 256, (34, 32, 30)), 2.0); r = ss(1.2, 2.0, wn(256, 256, 5))[..., None]; return c * (1 - r) + A([92, 52, 30.]) * r
def T_otrain():                                                                  # the other train's side, 5 m per repeat: lit windows with people
    H, W = 128, 512; c = solid(H, W, (150, 154, 158)) * (1 + .04 * wn(1, W, .7)[0][None, :, None]); g = np.random.default_rng(4)
    for x0 in (30, 150, 290, 410):
        c[34:84, x0:x0 + 80] = (250, 236, 196); c[34:84, x0:x0 + 80] *= (1 - .15 * np.linspace(0, 1, 50))[:, None, None]
        for _ in range(2):
            px = int(g.integers(x0 + 8, x0 + 70)); cv2.ellipse(c, (px, 58), (7, 9), 0, 0, 360, (60, 52, 50), -1); cv2.rectangle(c, (px - 11, 66), (px + 11, 84), (70, 62, 64), -1)
    c[:, 234:254] = (120, 124, 128); c[20:100, 236:252] = (200, 190, 160); return c
R = {}
def T_atlas():
    im = Image.new('RGBA', (1024, 1024), (0, 0, 0, 0))
    def put(n, r, c, al=None):
        R[n] = r; x0, y0, x1, y1 = r; c = np.clip(c, 0, 255).astype(np.uint8); a = np.full(c.shape[:2], 255, np.uint8) if al is None else np.clip(al, 0, 255).astype(np.uint8); im.paste(Image.fromarray(np.dstack([c, a])), (x0, y0))
    def card(w, h, bg, draw):
        j = Image.new('RGB', (w, h), bg); q = ImageDraw.Draw(j); draw(q, w, h); return dirt(A(j).astype(np.float32), .6)
    # ads (512 x 128 each, sit in the slanted band over the windows)
    def ad1(q, w, h):
        q.rectangle((0, 0, w, h), fill=(250, 212, 30)); q.polygon([(0, h), (150, 0), (230, 0), (80, h)], fill=(220, 40, 30)); q.text((330, 50), 'BZZT!', font=font(70, FI), fill=(220, 40, 30), anchor='mm', stroke_width=3, stroke_fill=(30, 20, 10)); q.text((330, 104), 'POWER FOR OVERTIME', font=font(20), fill=(30, 20, 10), anchor='mm')
        q.rounded_rectangle((40, 14, 92, 116), 10, fill=(40, 40, 46)); q.rectangle((44, 40, 88, 80), fill=(250, 212, 30))
    def ad2(q, w, h):
        q.rectangle((0, 0, w, h), fill=(24, 60, 140)); q.text((20, 18), 'CODING COURSE', font=font(40, FI), fill=(255, 255, 255)); q.text((20, 70), 'Pro in 3 months. Night classes open.', font=font(18), fill=(190, 214, 255))
        q.rounded_rectangle((400, 20, 496, 108), 12, fill=(255, 255, 255)); q.text((448, 64), '</>', font=font(40), fill=(24, 60, 140), anchor='mm')
    def ad3(q, w, h):
        q.rectangle((0, 0, w, h), fill=(18, 18, 20)); q.rectangle((0, 0, 14, h), fill=(200, 30, 30)); q.text((36, 16), 'IRON ST GYM', font=font(48, FI), fill=(240, 240, 240)); q.text((36, 78), 'BOXING  •  MUAY THAI  •  WRESTLING', font=font(20), fill=(200, 30, 30))
        q.ellipse((410, 22, 486, 98), fill=(200, 30, 30)); q.rounded_rectangle((424, 52, 470, 96), 10, fill=(200, 30, 30))
    def ad4(q, w, h):
        q.rectangle((0, 0, w, h), fill=(240, 120, 20)); q.text((256, 40), 'SPICY NOODLES LV 10', font=font(42, FI), fill=(255, 250, 230), anchor='mm', stroke_width=3, stroke_fill=(120, 30, 10)); q.text((256, 96), 'dare to try? free if you finish!', font=font(20), fill=(90, 20, 0), anchor='mm')
    for k, f in enumerate((ad1, ad2, ad3, ad4)): put('ad%d' % (k + 1), (0, k * 128, 512, k * 128 + 128), card(512, 128, (0, 0, 0), f))
    # door leaf 128 x 384: steel, tall round-cornered window (transparent), black rubber edge on the meeting side, a sticker
    d = solid(384, 128, (172, 176, 180)) * (1 + .03 * wn(1, 128, .6)[0][None, :, None]); al = np.full((384, 128), 255.)
    win = np.zeros((384, 128), np.uint8); cv2.rectangle(win, (30, 70), (98, 220), 255, -1); win = cv2.GaussianBlur(win, (0, 0), 1); mask = np.zeros_like(win); cv2.rectangle(mask, (34, 74), (94, 216), 255, -1)
    for cx, cy in ((34, 74), (94, 74), (34, 216), (94, 216)): pass
    rim = cv2.dilate(mask, np.ones((9, 9))) > 0; d[rim & (mask == 0)] = (70, 72, 74); al[mask > 0] = 0; d[:, 118:] = (26, 26, 28); d[372:] *= .5
    j = Image.fromarray(np.clip(d, 0, 255).astype(np.uint8)); q = ImageDraw.Draw(j); q.rectangle((30, 250, 98, 272), fill=(200, 40, 30)); q.text((64, 261), 'DO NOT LEAN', font=font(8), fill=(255, 255, 255), anchor='mm'); put('door', (512, 0, 640, 384), dirt(A(j).astype(np.float32), .5), al)
    # end wall door (to the next car) 192 x 384, its window shows the next car
    e = solid(384, 192, (166, 170, 174)); e[60:230, 40:152] = (60, 66, 70)
    nx = solid(170, 112, (40, 44, 48)); yy, xx = np.mgrid[0:170, 0:112]; nx += (ss(6, 0, np.abs(yy - 30 - xx * .1)) * 160)[..., None] + (ss(6, 0, np.abs(yy - 140 + xx * .1)) * 90)[..., None]; nx[80:120, 40:72] = (90, 96, 110)
    e[60:230, 40:152] = nx; e[56:60, 36:156] = e[230:234, 36:156] = (90, 92, 94); put('enddoor', (640, 0, 832, 384), dirt(e, .5))
    # LED destination sign 512 x 64: dot matrix
    s = Image.new('L', (128, 16), 0); q = ImageDraw.Draw(s); q.ellipse((1, 1, 14, 14), outline=255, width=1); q.text((8, 8), 'I', font=font(11), fill=255, anchor='mm'); q.text((22, 8), 'IRON ST   22:00', font=font(12), fill=255, anchor='lm')
    m = cv2.resize(A(s), (512, 64), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255; yy, xx = np.mgrid[0:64, 0:512]; dot = ((xx % 4) < 3) & ((yy % 4) < 3)
    led = solid(64, 512, (14, 10, 10)); led += (m * dot)[..., None] * A([255, 70, 30.]); led[:, :64] = np.where((m * dot)[:, :64, None] > 0, A([255, 150, 40.]), led[:, :64]); put('led', (0, 512, 512, 576), led)
    # station name band 512 x 96 (mosaic style)
    j = Image.new('RGB', (512, 96), (24, 24, 26)); q = ImageDraw.Draw(j); q.rectangle((0, 0, 511, 95), outline=(170, 140, 70), width=6); q.text((256, 50), 'IRON STREET', font=font(60), fill=(238, 234, 222), anchor='mm')
    yy, xx = np.mgrid[0:96, 0:512]; t_ = A(j).astype(np.float32); t_ *= (1 - .12 * (((xx % 8) < 1) | ((yy % 8) < 1)))[..., None]; put('name', (0, 576, 512, 672), dirt(t_, .8))
    # route strip 512 x 64
    j = Image.new('RGB', (512, 64), (236, 234, 226)); q = ImageDraw.Draw(j); q.line((20, 32, 492, 32), fill=(200, 40, 30), width=6)
    for k, nm in enumerate(('HARBOR', 'IRON ST', 'NEW MARKET', 'DOWNTOWN', 'TERMINAL')): x = 30 + k * 113; q.ellipse((x - 7, 25, x + 7, 39), fill=(255, 255, 255), outline=(30, 30, 30), width=3); q.text((x, 52), nm, font=font(11), fill=(30, 30, 30), anchor='mm')
    q.text((20, 10), 'LINE I', font=font(12), fill=(200, 40, 30)); put('route', (512, 384, 1024, 448), A(j).astype(np.float32))
    # glow pads
    yy, xx = np.mgrid[0:64, 0:64]; r = np.hypot(xx - 32, yy - 32) / 31; put('lamp', (832, 0, 896, 64), solid(64, 64, (255, 236, 190)) * (1 - .3 * r[..., None]), (r < 1) * 255)
    put('red', (896, 0, 960, 64), solid(64, 64, (255, 40, 30)) * (1 - .3 * r[..., None]), (r < 1) * 255); put('green', (960, 0, 1024, 64), solid(64, 64, (60, 255, 120)) * (1 - .3 * r[..., None]), (r < 1) * 255)
    j = Image.new('RGB', (192, 64), (20, 120, 50)); q = ImageDraw.Draw(j); q.text((96, 32), 'EMERGENCY ➜', font=font(26), fill=(255, 255, 255), anchor='mm'); put('exit', (832, 64, 1024, 128), A(j).astype(np.float32))
    put('dark', (832, 128, 896, 192), solid(64, 64, (4, 4, 4))); put('white', (896, 128, 960, 192), solid(64, 64, (255, 255, 255)))
    # platform edge: yellow tactile strip 256 x 64
    c = solid(64, 256, (226, 186, 30)); yy, xx = np.mgrid[0:64, 0:256]; c[((xx % 16 - 8) ** 2 + (yy % 16 - 8) ** 2) < 14] *= .82; put('edge', (0, 672, 256, 736), dirt(c, 1))
    # car number + graffiti + station posters
    j = Image.new('RGB', (128, 64), (170, 174, 178)); q = ImageDraw.Draw(j); q.text((64, 32), '5127', font=font(34), fill=(30, 30, 30), anchor='mm'); put('num', (256, 672, 384, 736), A(j).astype(np.float32))
    def graf(txt, fill, out, size, w=512, h=128):
        j = Image.new('RGBA', (w, h), (0, 0, 0, 0)); q = ImageDraw.Draw(j); q.text((w // 2, h // 2), txt, font=font(size, FI), fill=fill, anchor='mm', stroke_width=7, stroke_fill=out); return A(j)
    g = graf('LAST TRAIN', (240, 80, 200), (30, 10, 40), 84); put('graf1', (512, 448, 1024, 576), g[..., :3], g[..., 3]); g = graf('LINE I CREW', (80, 220, 255), (10, 20, 40), 70); put('graf2', (512, 576, 1024, 704), g[..., :3], g[..., 3])
    put('poster1', (0, 736, 256, 1024), cv2.resize(card(512, 128, (0, 0, 0), ad3), (256, 288)).astype(np.float32)); put('poster2', (256, 736, 512, 1024), cv2.resize(card(512, 128, (0, 0, 0), ad1), (256, 288)).astype(np.float32))
    put('bench', (512, 704, 640, 768), dirt(solid(64, 128, (130, 92, 56)) * (1 + .1 * np.sin(np.arange(128) / 3))[None, :, None], 1))
    c = solid(128, 128, (40, 70, 60)); c[:20] = (26, 26, 26); put('bin', (640, 704, 768, 832), dirt(c, 1))
    return A(im)
TEX = {}
for n in ('steel', 'floor', 'seat', 'ceil', 'glow', 'glass', 'tile', 'plat', 'conc', 'ballast', 'paint', 'beam', 'otrain', 'atlas'): TEX[n] = np.clip(globals()['T_' + n](), 0, 255).astype(np.uint8)
SIZE = dict(steel=1.5, floor=1.5, seat=SEATZ, ceil=1.2, glow=1, glass=1.2, tile=1.2, plat=3., conc=3., ballast=2., paint=1.6, beam=1.2, otrain=5.)
def aw(n, u, v):
    x0, y0, x1, y1 = R[n]; return np.stack([(x0 + .5 + (x1 - x0 - 1) * np.asarray(u)) / 1024, (y0 + .5 + (y1 - y0 - 1) * np.asarray(v)) / 1024], -1)

# ================================================================== LIGHTS (baked per vertex; the car and the world have their own sets)
def strip_lamps():
    out = []
    for yw, s in ((YF, -1), (YN, 1)):
        for x in np.arange(-XL + .4, XL - .3, .7): out.append(((x, yw + s * .32, 2.16), .55, (1.0, .97, .9), (0, 0, -1.), -1.1, -1.))
    return out
def world_lamps():
    out = []
    for xc in (0., L):
        for x in np.arange(xc - 38, xc + 38.1, 2.5): out.append(((x, 1.0, 3.25), 2.6, (1.0, .95, .84), (0, 0, -1.), -1.1, -1.))
        for x in np.arange(xc - 36, xc + 36.1, 6.): out.append(((x, -7.6, 2.6), 1.8, (1.0, .9, .75), (0, 1, -.4), -.2, .2))
    for x in np.arange(-70, L + 70, 15.):
        if min(abs(x), abs(x - L)) > 40: out.append(((x, 2.0, 1.5), 1.1, (1.0, .82, .55), (0, -1, -.3), -.4, .1)); out.append(((x + 7.5, -6.8, 1.5), .9, (1.0, .82, .55), (0, 1, -.3), -.4, .1))
    return out
LSET = {}
for k, ls in (('car', strip_lamps()), ('world', world_lamps())):
    LSET[k] = dict(P=A([l[0] for l in ls], float), W=A([l[1] for l in ls]), C=A([l[2] for l in ls]), D=A([np.asarray(l[3]) / np.linalg.norm(l[3]) for l in ls]), O=A([l[4] for l in ls]), I=A([l[5] for l in ls]))
def light(P, N, node):
    k = 'car' if node in ('Car', 'Near') or node.startswith('Door') else 'world'; S_ = LSET[k]; e = np.zeros((len(P), 3))
    for j in range(len(S_['W'])):
        lp = S_['P'][j]; m = np.abs(P[:, 0] - lp[0]) < 26
        if not m.any(): continue
        d = lp - P[m]; r2 = (d ** 2).sum(-1); u = d / np.sqrt(r2 + 1e-6)[:, None]; lam = np.clip((u * N[m]).sum(-1) * .8 + .2, 0, 1); cs = -(u @ S_['D'][j]); sp = ss(S_['O'][j], S_['I'][j], cs) if S_['I'][j] > -1 else 1
        e[m] += (lam * sp * S_['W'][j] / (r2 + 1.2))[:, None] * S_['C'][j]
    x, y, z = P.T; ao = np.ones(len(P))
    if k == 'car':
        under = (z < SEATZ - .01) & ((y > YF - SEATD - .02) | (y < YN + SEATD + .02)); ao = np.where(under, .45, ao); ao *= 1 - .25 * ss(.3, 0, np.minimum(y - YN, YF - y)) * (N[:, 2] > .5); amb = A([.16, .16, .17])
    else:
        st = (np.minimum(np.abs(x), np.abs(x - L)) < 41); amb = np.where(st[:, None], A([.10, .10, .10]), A([.018, .018, .02])); ao = np.where(z < .05, ao * (.75 + .25 * ss(-1.1, 0, z)), ao)
    col = e * ao[:, None] + amb * ao[:, None]; return np.clip(1.25 * (1 - np.exp(-1.15 * col)) ** 1.45, 0, 1)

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
    if face is not None and N is not None and (N.reshape(-1, 3) @ (XF[0] @ A(face, float))).sum() < 0: N = -N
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
def bar(node, p, q, r=.018): cyl(node, 'steel', p, q, r, 6, step=3)

# ------------------------------------------------------------------ the car (static)
C_ = 'Car'
def wall(yw, inward, doors_open_side):
    """side wall: holes for the doors (full height) and the windows; reveals give it thickness"""
    holes = [(d - DW, d + DW, 0., DH) for d in DOORS]; wins = []
    for a, b in BENCH:
        a2 = a + (.75 if any(abs(a - (d + DW)) < .2 for d in DOORS) else .25); b2 = b - (.75 if any(abs(b - (d - DW)) < .2 for d in DOORS) else .25); n = max(1, int((b2 - a2 + .3) // 1.3)); w = min(1.05, (b2 - a2 - .3 * (n - 1)) / n); g = (b2 - a2 - n * w) / max(1, n - 1) if n > 1 else 0; x0 = a2 + (b2 - a2 - n * w - (n - 1) * g) / 2
        for k in range(n): wins.append((x0 + k * (w + g), x0 + k * (w + g) + w, .98, 1.72))
    holes += wins; xs = sorted(set([-XL, XL] + [h[0] for h in holes] + [h[1] for h in holes]))
    for x0, x1 in zip(xs[:-1], xs[1:]):
        xm = (x0 + x1) / 2; cut = sorted([(h[2], h[3]) for h in holes if h[0] <= xm <= h[1]]); zs = [0.]
        for z0, z1 in cut: zs += [z0, z1]
        zs.append(WZ)
        for z0, z1 in zip(zs[0::2], zs[1::2]):
            if z1 - z0 > 1e-3: quad(C_, 'steel', (x0, yw, z0), (x1 - x0, 0, 0), (0, 0, z1 - z0), step=.7, face=(0, inward, 0))
    rv = C_ if yw == YF else 'Near'                                               # camera-side reveals would float in front of an outside camera
    for x0, x1, z0, z1 in wins:                                                   # window reveals + glass (glass faces the aisle only)
        o = -inward * .07
        quad(rv, 'steel', (x0, yw, z0), (x1 - x0, 0, 0), (0, o, 0), step=2, face=(0, 0, 1)); quad(rv, 'steel', (x0, yw, z1), (x1 - x0, 0, 0), (0, o, 0), step=2, face=(0, 0, -1))
        quad(rv, 'steel', (x0, yw, z0), (0, o, 0), (0, 0, z1 - z0), step=2, face=(1, 0, 0)); quad(rv, 'steel', (x1, yw, z0), (0, o, 0), (0, 0, z1 - z0), step=2, face=(-1, 0, 0))
        quad(C_, 'glass', (x0, yw + o, z0), (x1 - x0, 0, 0), (0, 0, z1 - z0), uv=(x0 / 1.2, 0, x1 / 1.2, (z1 - z0) / 1.2), step=9, face=(0, inward, 0), glow=(1, 1, 1))
    for d in DOORS:                                                               # door reveals
        o = -inward * .09
        for x in (d - DW, d + DW): quad(rv, 'steel', (x, yw, 0), (0, o, 0), (0, 0, DH), step=3, face=(np.sign(d - x), 0, 0))
        quad(rv, 'steel', (d - DW, yw, DH), (2 * DW, 0, 0), (0, o, 0), step=3, face=(0, 0, -1)); quad(rv, 'atlas', (d - DW, yw + o * .5, .001), (2 * DW, 0, 0), (0, -o * .4, 0), uv='dark', step=9, face=(0, 0, 1))
    # slanted ad band, light strip, ceiling cove
    y1 = yw + inward * .22; y2 = yw + inward * .42
    xs = np.arange(-XL, XL - 1e-6, 2.2); ads = ['ad1', 'ad2', 'ad3', 'ad4']
    for k, x in enumerate(xs):
        w = min(2.2, XL - x); P = (x, yw, WZ) if inward < 0 else (x + w, yw, WZ); eu = (w if inward < 0 else -w, 0, 0); ev = (0, inward * .22, .27)          # text reads left-to-right from the aisle
        if any(abs(x + w / 2 - d) < 1.0 for d in DOORS) or k % 3 == 2: quad(C_, 'steel', P, eu, ev, step=1, face=(0, inward, -1))
        else: quad(C_, 'atlas', P, eu, ev, uv=ads[(k + (inward > 0) * 2) % 4], step=9, face=(0, inward, -1))
    quad(C_, 'glow', (-XL, y1, WZ + .27), (2 * XL, 0, 0), (0, y2 - y1, .08), uv=(0, 0, 1, 1), step=9, glow=(1.6, 1.55, 1.45), face=(0, 0, -1))
    quad(C_, 'ceil', (-XL, y2, WZ + .35), (2 * XL, 0, 0), (0, CY - y2, CZ - WZ - .35), step=.9, face=(0, 0, -1))
    # overhead grab rail on short posts
    yr = yw + inward * .55; nd = C_ if yw == YF else 'Near'
    bar(nd, (-XL + .3, yr, 2.02), (XL - .3, yr, 2.02), .017)
    for x in np.arange(-XL + .6, XL, 2.2): bar(nd, (x, yr, 2.02), (x, yr, WZ + .37), .012)
for yw, inward in ((YF, -1), (YN, 1)): wall(yw, inward, yw == YF)
quad(C_, 'floor', (-XL, YN, 0), (2 * XL, 0, 0), (0, 2 * HW, 0), step=.8, face=(0, 0, 1))
for x, sg in ((-XL, 1), (XL, -1)):                                                 # end walls with a door into the next car
    for y0, y1 in ((YN, -4.0), (-3.0, YF)): quad(C_, 'steel', (x, y0, 0), (0, y1 - y0, 0), (0, 0, CZ), step=.6, face=(sg, 0, 0))
    quad(C_, 'steel', (x, -4.0, 1.95), (0, 1.0, 0), (0, 0, CZ - 1.95), step=1, face=(sg, 0, 0))
    lab = lambda y0, w, z0, h, n: quad(C_, 'atlas', (x + sg * .006, y0 if sg > 0 else y0 + w, z0), (0, w if sg > 0 else -w, 0), (0, 0, h), uv=n, step=9, face=(sg, 0, 0))     # reads left-to-right from inside
    lab(-4.0, 1.0, 0, 1.95, 'enddoor'); lab(-2.6, .8, 1.3, .1, 'route') if sg > 0 else lab(-5.2, .8, 1.3, .1, 'route'); lab(-4.75, .4, 1.65, .2, 'num') if sg > 0 else lab(-2.65, .4, 1.65, .2, 'num')
# benches: seat, lip, end panels, the stanchion + ladder rails at the door side
for a, b in BENCH:
    for yw, inward in ((YF, -1), (YN, 1)):
        yi = yw + inward * SEATD; n = max(1, int(round((b - a) / .46))); C_ = 'Car' if yw == YF else 'Near'          # the camera-side benches are their own node (hidden while the camera is outside the car)
        quad(C_, 'seat', (a, yw, SEATZ), (b - a, 0, 0), (0, inward * SEATD, 0), uv=(0, 1, n, 0), step=.46, face=(0, 0, 1))
        quad(C_, 'seat', (a, yi, .12), (b - a, 0, 0), (0, 0, SEATZ - .12), uv=(0, .02, n, .0), step=.46, face=(0, inward, 0))
        quad(C_, 'seat', (a, yw, SEATZ), (b - a, 0, 0), (0, inward * .06, .48), uv=(0, .99, n, .7), step=.46, face=(0, inward, .5))
        quad(C_, 'atlas', (a, yi, 0), (b - a, 0, 0), (0, 0, .12), uv='dark', step=9, face=(0, inward, 0))
        for x, sx in ((a, -1), (b, 1)):
            quad(C_, 'seat', (x, yw, 0), (0, inward * SEATD, 0), (0, 0, SEATZ), uv=(0, 0, .3, 1), step=9, face=(sx, 0, 0))
            if any(abs(x - (d + DW)) < .2 or abs(x - (d - DW)) < .2 for d in DOORS):
                px = x + sx * .08; bar(C_, (px, yi + inward * .05, 0), (px, yi + inward * .05, 2.02), .019); bar(C_, (px, yi + inward * .05, 2.02), (px, yw + inward * .55, 2.02), .017)
                for h in (.62, .9, 1.18): bar(C_, (px, yw, h), (px, yi + inward * .05, h), .016)
C_ = 'Car'
# vestibule poles in the aisle (the game's colliders), LED signs
for d in DOORS: bar(C_, (d, CY, 0), (d, CY, CZ), .022); cyl(C_, 'steel', (d, CY, 0), (d, CY, .015), .07, 10, step=9)
for x in (-5.5, 5.5):
    box(C_, 'atlas', (x - .55, CY - .05, CZ - .26), (x + .55, CY + .05, CZ), uv='dark', faces='xXz', step=9)
    quad(C_, 'atlas', (x - .52, CY - .052, CZ - .23), (1.04, 0, 0), (0, 0, .2), uv='led', step=9, face=(0, -1, 0), glow=(1, 1, 1)); quad(C_, 'atlas', (x + .52, CY + .052, CZ - .23), (-1.04, 0, 0), (0, 0, .2), uv='led', step=9, face=(0, 1, 0), glow=(1, 1, 1))
# a bit of life: a newspaper and a can on the seats
quad('Car', 'atlas', (-1.2, YF - .42, SEATZ + .005), (.5, .05, 0), (-.05, .35, 0), uv='poster2', step=9, face=(0, 0, 1))

# far-side door leaves: their own nodes (slide open at the stations); near side leaves are part of the car
DOORN = []
for k, d in enumerate(DOORS):
    for side, sx in (('L', -1), ('R', 1)):
        x0 = d if sx > 0 else d - DW; u = (1, 0, 0, 1) if sx > 0 else (0, 0, 1, 1)          # rubber edge on the meeting side
        for yw, inward in ((YF, -1), (YN, 1)):
            nd = 'Door_%d%s' % (k + 1, side) if yw == YF else C_
            if nd != C_: ORG[nd] = A([d, yw - inward * .03, 0.]); DOORN.append((nd, sx))
            o = ORG.get(nd, np.zeros(3)) if nd != C_ else np.zeros(3); R_ = R['door']
            uv = (R_[0] / 1024 + (u[0]) * (R_[2] - R_[0]) / 1024, R_[3] / 1024, R_[0] / 1024 + u[2] * (R_[2] - R_[0]) / 1024, R_[1] / 1024)
            p = A([x0, yw - inward * .03, 0.]) - o
            if nd == C_: quad(nd, 'atlas', p, (DW, 0, 0), (0, 0, DH), uv=uv, step=.35, face=(0, inward, 0))
            else: quad(nd, 'atlas', p, (DW, 0, 0), (0, 0, DH), uv=uv, step=.35, face=(0, inward, 0))

# ------------------------------------------------------------------ the world: two identical stations L apart, tunnel between and beyond
W_ = 'World'
def station(xc):
    a, b = xc - 40, xc + 40; L_ = b - a
    quad(W_, 'plat', (a, YF + .08, 0), (L_, 0, 0), (0, 4.0 - YF - .08, 0), step=2, face=(0, 0, 1))
    for x in np.arange(a, b, 1.6): quad(W_, 'atlas', (x, YF + .08, .004), (1.6, 0, 0), (0, .55, 0), uv='edge', step=9, face=(0, 0, 1))
    quad(W_, 'conc', (a, YF + .08, RAIL), (L_, 0, 0), (0, 0, -RAIL), step=2, face=(0, -1, 0))
    quad(W_, 'tile', (a, 4.0, 0), (L_, 0, 0), (0, 0, 3.6), step=1.5, face=(0, -1, 0))
    for x in np.arange(a + 5, b - 4, 10.): quad(W_, 'atlas', (x, 3.99, 2.1), (3.2, 0, 0), (0, 0, .6), uv='name', step=9, face=(0, -1, 0))
    for k, x in enumerate(np.arange(a + 10, b - 8, 10.)): quad(W_, 'atlas', (x, 3.98, .9), (1.1, 0, 0), (0, 0, 1.24), uv=('poster1', 'poster2')[k % 2], step=9, face=(0, -1, 0))
    quad(W_, 'conc', (a, -8.2, 3.6), (L_, 0, 0), (0, 12.2, 0), step=2.5, face=(0, 0, -1))
    quad(W_, 'tile', (a, -8.0, RAIL), (L_, 0, 0), (0, 0, 3.6 - RAIL), step=1.5, face=(0, 1, 0))
    for x in np.arange(a + 3, b - 2, 9.): quad(W_, 'atlas', (x + 3.2, -7.99, 1.4), (-3.2, 0, 0), (0, 0, .6), uv='name', step=9, face=(0, 1, 0))
    quad(W_, 'ballast', (a, -8.0, RAIL), (L_, 0, 0), (0, YF + .08 + 8.0, 0), step=2.5, face=(0, 0, 1))
    for x in np.arange(a + 2.5, b, 5.): box(W_, 'paint', (x - .12, 1.55, 0), (x + .12, 1.85, 3.6), step=1.2)
    for x in np.arange(a + 1.25, b, 2.5): box(W_, 'atlas', (x - .6, .92, 3.2), (x + .6, 1.08, 3.3), uv='dark', faces='xXyY', step=9); quad(W_, 'atlas', (x - .58, .94, 3.199), (1.16, 0, 0), (0, .12, 0), uv='lamp', glow=(1.5, 1.45, 1.3), step=9, face=(0, 0, -1))
    for x in np.arange(a + 7, b, 15.):
        box(W_, 'atlas', (x - .9, 3.45, .42), (x + .9, 3.85, .48), uv='bench', step=9)
        for dx in (-.75, .75): box(W_, 'atlas', (x + dx - .05, 3.5, 0), (x + dx + .05, 3.8, .42), uv='dark', faces='xXyY', step=9)
        box(W_, 'atlas', (x + 2.2, 3.55, 0), (x + 2.6, 3.9, .8), uv='bin', faces='xXyYZ', step=9)
    for x in (a, b):                                                              # portal walls round the smaller tunnel bore
        sg = 1 if x == a else -1
        quad(W_, 'tile', (x, 2.2, RAIL), (0, 1.8, 0), (0, 0, 3.6 - RAIL), step=1.5, face=(sg, 0, 0)); quad(W_, 'tile', (x, -8.0, 3.2), (0, 10.2, 0), (0, 0, .4), step=1.5, face=(sg, 0, 0)); quad(W_, 'tile', (x, -8.0, RAIL), (0, 1.0, 0), (0, 0, 4.3), step=1.5, face=(sg, 0, 0))
def tunnel(a, b):
    L_ = b - a
    quad(W_, 'ballast', (a, -7.0, RAIL), (L_, 0, 0), (0, 9.2, 0), step=2.5, face=(0, 0, 1))
    quad(W_, 'conc', (a, 2.2, RAIL), (L_, 0, 0), (0, 0, 3.2 - RAIL), step=1.6, face=(0, -1, 0)); quad(W_, 'conc', (a, -7.0, RAIL), (L_, 0, 0), (0, 0, 3.2 - RAIL), step=1.6, face=(0, 1, 0))
    quad(W_, 'conc', (a, -7.0, 3.2), (L_, 0, 0), (0, 9.2, 0), step=2.5, face=(0, 0, -1))
    for x in np.arange(a + 1, b, 4.5): box(W_, 'beam', (x - .1, -1.5, RAIL), (x + .1, -1.32, 3.2), faces='xXyY', step=1.5)
    for k in range(3): cyl(W_, 'beam', (a, 2.12, .9 + k * .14), (b, 2.12, .9 + k * .14), .035, 5, step=6)
    for x in np.arange(a + 3, b, 15.):
        box(W_, 'atlas', (x - .14, 2.05, 1.4), (x + .14, 2.2, 1.62), uv='dark', faces='xXyz', step=9); quad(W_, 'atlas', (x - .1, 2.049, 1.44), (.2, 0, 0), (0, 0, .14), uv='lamp', glow=(1.6, 1.4, 1.0), step=9, face=(0, -1, 0))
        box(W_, 'atlas', (x + 7.5 - .14, -7.0, 1.4), (x + 7.5 + .14, -6.85, 1.62), uv='dark', faces='xXYz', step=9); quad(W_, 'atlas', (x + 7.5 - .1, -6.849, 1.44), (.2, 0, 0), (0, 0, .14), uv='lamp', glow=(1.6, 1.4, 1.0), step=9, face=(0, 1, 0))
    for k, x in enumerate(np.arange(a + 20, b - 5, 37.)):
        if k % 2 == 0: box(W_, 'atlas', (x - .1, 2.0, .2), (x + .1, 2.2, 1.0), uv='dark', faces='xXy', step=9); quad(W_, 'atlas', (x - .07, 1.999, .78), (.14, 0, 0), (0, 0, .14), uv=('red', 'green')[k % 4 == 0], glow=(1.3, 1.3, 1.3), step=9, face=(0, -1, 0))
        else: quad(W_, 'atlas', (x, 2.19, 2.3), (.9, 0, 0), (0, 0, .3), uv='exit', glow=(1.1, 1.1, 1.1), step=9, face=(0, -1, 0))
    for k, x in enumerate(np.arange(a + 50, b - 10, 90.)): quad(W_, 'atlas', (x, 2.19, .3), (4.2, 0, 0), (0, 0, 1.05), uv=('graf1', 'graf2')[k % 2], step=9, face=(0, -1, 0))
for xc in (0., L): station(xc)
for a, b in ((-75., -40.), (40., L - 40.), (L + 40., L + 75.)): tunnel(a, b)
for x in (-75., L + 75.): quad(W_, 'atlas', (x, -7.0, RAIL), (0, 9.2, 0), (0, 0, 4.3), uv='dark', glow=(0, 0, 0), step=9, face=(-np.sign(x - 1), 0, 0))

# ------------------------------------------------------------------ the train that passes the other way (3 cars, its own node)
O_ = 'Other'; ORG[O_] = A([0., .2, 0.])
for k in range(3):
    x0 = -30 + k * 20.3
    quad(O_, 'otrain', (x0, -1.25 - .2, -.3), (20, 0, 0), (0, 0, 2.6), uv=(0, 1, 4, 0), step=2.5, face=(0, -1, 0), glow=(1, 1, 1))
    quad(O_, 'atlas', (x0, -1.25 - .2, 2.3), (20, 0, 0), (0, 0, .5), uv='dark', glow=(.3, .3, .3), step=9, face=(0, -1, 0))
for x, sg in ((-30., -1), (30.6, 1)):
    quad(O_, 'atlas', (x, -1.45, -.3), (0, 2.9, 0), (0, 0, 2.9), uv='dark', glow=(.25, .25, .25), step=9, face=(sg, 0, 0))
    for y in (-1.1, 1.1): quad(O_, 'atlas', (x + sg * .01, y - .15 - .2, .1), (0, .3, 0), (0, 0, .3), uv='lamp', glow=(2, 2, 1.8), step=9, face=(sg, 0, 0))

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
NODES = [C_, W_, O_] + [n for n, _ in DOORN] + ['Near']
for node in NODES:
    pr = []
    for (nd, tex), g in G.items():
        if nd != node: continue
        P_, N_, UV, C, I = [np.concatenate(g[k]) for k in ('P', 'N', 'UV', 'C', 'T')]; tot += len(I); lin = np.c_[np.clip(C, 0, 1), np.ones(len(C))]
        pr.append(dict(attributes=dict(POSITION=acc(gl(P_), 'VEC3', 5126, 34962, True), NORMAL=acc(gl(N_), 'VEC3', 5126, 34962), TEXCOORD_0=acc(UV.astype('<f4'), 'VEC2', 5126, 34962), COLOR_0=acc((lin * 255).round().astype('u1'), 'VEC4', 5121, 34962, normalized=True)),
                       indices=acc(I.astype('<u4').ravel(), 'SCALAR', 5125, 34963), material=texs.index(tex)))
    idx[node] = len(meshes); meshes.append(dict(name=node, primitives=pr)); print('%-10s %6d tris' % (node, sum(accs[p['indices']]['count'] // 3 for p in pr)))
for n, t in TEX.items():
    b = io.BytesIO(); Image.fromarray(t).save(b, 'PNG', optimize=True) if t.shape[2] == 4 else Image.fromarray(t).save(b, 'JPEG', quality=90); images.append(dict(name='train_' + n, bufferView=view(b.getvalue()), mimeType='image/png' if t.shape[2] == 4 else 'image/jpeg'))
g3 = lambda p: [float(p[0]), float(p[2]), float(-p[1])]
nodes = [dict(name=n, mesh=idx[n], translation=g3(ORG.get(n, np.zeros(3)))) for n in NODES]
nodes += [dict(name='Spawn_P1', translation=[-1.35, 0, 3.5], rotation=[0, .70710678, 0, .70710678]), dict(name='Spawn_P2', translation=[1.35, 0, 3.5], rotation=[0, -.70710678, 0, .70710678])]
ext = dict(loop=LOOP, vmax=VMAX, close=T_CLOSE, depart=T_DEP, cruise=T_CRUISE, brake=T_BRAKE, stop=T_STOP, open=T_OPEN, other=T_OTHER, spacing=L, poles=[[d, -CY] for d in DOORS])
nodes.append(dict(name='Train_Map', children=list(range(len(nodes))), extras=ext))
# animation: world slides -x by the distance run; doors; the other train
t = np.arange(0, LOOP + 1e-6, .05); x = -np.interp(t, tt, dist); ti = acc(t.astype('<f4'), 'SCALAR', 5126, mm=True); sam, ch = [], []
sam.append(dict(input=ti, output=acc(np.stack([x, np.zeros_like(t), np.zeros_like(t)], -1).astype('<f4'), 'VEC3', 5126), interpolation='LINEAR')); ch.append(dict(sampler=0, target=dict(node=1, path='translation')))
op = np.clip(1 - ss(*T_CLOSE, t) + ss(*T_OPEN, t), 0, 1)
for k, (nd, sx) in enumerate(DOORN):
    o = ORG[nd]; tr = np.stack([o[0] + sx * .62 * op, o[2] + 0 * t, -(o[1]) + 0 * t], -1); sam.append(dict(input=ti, output=acc(tr.astype('<f4'), 'VEC3', 5126), interpolation='LINEAR')); ch.append(dict(sampler=len(sam) - 1, target=dict(node=3 + k, path='translation')))
ox = np.where((t >= T_OTHER[0]) & (t <= T_OTHER[1]), 95 - (t - T_OTHER[0]) / (T_OTHER[1] - T_OTHER[0]) * 190, 900.)
sam.append(dict(input=ti, output=acc(np.stack([ox, np.zeros_like(t), -np.full_like(t, ORG[O_][1])], -1).astype('<f4'), 'VEC3', 5126), interpolation='LINEAR')); ch.append(dict(sampler=len(sam) - 1, target=dict(node=2, path='translation')))
def mat(i, n):
    m = dict(name='train_' + n, doubleSided=False, extensions=dict(KHR_materials_unlit={}), pbrMetallicRoughness=dict(baseColorTexture=dict(index=i), metallicFactor=0, roughnessFactor=.9))
    if n == 'atlas': m.update(alphaMode='MASK', alphaCutoff=.5)
    if n == 'glass': m['alphaMode'] = 'BLEND'
    return m
js = dict(asset=dict(version='2.0', generator='build_train'), extensionsUsed=['KHR_materials_unlit'], scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes, meshes=meshes, accessors=accs, bufferViews=views, materials=[mat(i, n) for i, n in enumerate(texs)],
          textures=[dict(source=i, sampler=0) for i in range(len(texs))], images=images, samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], animations=[dict(name='Ride_Loop', samplers=sam, channels=ch)], buffers=[dict(byteLength=0)])
while len(buf) % 4: buf.append(0)
js['buffers'][0]['byteLength'] = len(buf); j = json.dumps(js).encode(); j += b' ' * (-len(j) % 4)
with open(OUT, 'wb') as fh: fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
print('TOTAL', tot, 'tris', round((28 + len(j) + len(buf)) / 1e6, 2), 'MB')
