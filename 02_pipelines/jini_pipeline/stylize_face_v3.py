"""Jini V3: same mesh and UVs as V2, photo face repainted as a hand-painted game texture. usage: stylize_face_v3.py in_HD.glb out_dir
Coordinates are pixels of the 1024 atlas, measured on the V2 texture, so every feature stays exactly where the reference has it."""
import sys, json, struct, numpy as np, cv2
SRC, OUT = sys.argv[1:3]; K = 6
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
b = open(SRC, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); BIN = b[28 + n:]; iv = J['images'][0]['bufferView']; v = J['bufferViews'][iv]; tex = cv2.imdecode(np.frombuffer(BIN, np.uint8, v['byteLength'], v.get('byteOffset', 0)), -1)
def painted(c, steps, r=3, sat=1.0, soft=.35, lift=1.0, edge=0, mix=.2):
    """flat planes of colour with short transitions instead of photographic gradients and skin noise"""
    c = c.copy()
    for _ in range(r): c = cv2.bilateralFilter(c, 0, 14, 9)
    L = cv2.cvtColor(c.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); l = cv2.GaussianBlur(L[..., 0], (0, 0), edge) / 100 * steps if edge else L[..., 0] / 100 * steps; f = np.floor(l); q = (f + ss(.5 - soft, .5 + soft, l - f)) / steps * 100; L[..., 0] = np.clip((mix * L[..., 0] + (1 - mix) * q) * lift, 0, 100); ab = cv2.GaussianBlur(L[..., 1:], (0, 0), 7); L[..., 1:] = ab * sat; return np.clip(cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2BGR) * 255, 0, 255)
for q in J['nodes']: q['name'] = q['name'].replace('_V2', '_V3')
def relight(bgr, keep, sig, lo=70):
    """flatten the photographic light and shadow of the skin; keep = how much of it stays"""
    lab = cv2.cvtColor((bgr / 255).astype(np.float32), cv2.COLOR_BGR2LAB); m = ss(lo, lo + 35, bgr.mean(-1)).astype(np.float32); wide = cv2.GaussianBlur(lab[..., 0] * m, (0, 0), sig) / (cv2.GaussianBlur(m, (0, 0), sig) + 1e-3)
    ref = np.median(lab[..., 0][m > .9]); lab[..., 0] -= (1 - keep) * (wide - ref) * m
    for i in (1, 2): lab[..., i] += .65 * (np.median(lab[..., i][m > .9]) - cv2.GaussianBlur(lab[..., i] * m, (0, 0), sig * .5) / (cv2.GaussianBlur(m, (0, 0), sig * .5) + 1e-3)) * m
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255, 0, 255)
X0, Y0, X1, Y1 = 0, 0, 384, 352; big = cv2.resize(tex[Y0:Y1, X0:X1, :3], None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC); small = cv2.resize(big, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); H = K // 2
yy, xx = np.mgrid[0:small.shape[0], 0:small.shape[1]] / H
flat = relight(cv2.bilateralFilter(small, 0, 20, 9).astype(np.float32), .58, 26 * H); flat = np.clip(flat, 0, 255).astype(np.uint8)
c = painted(flat, 9, 8, .95, .34, 1.0, 4); neck = ss(262, 284, yy)[..., None]; c = c * (1 - neck) + cv2.GaussianBlur(flat, (0, 0), 4).astype(np.float32) * neck
gl = cv2.GaussianBlur(small.astype(np.float32).mean(-1), (0, 0), 2); wd = cv2.GaussianBlur(gl, (0, 0), 16); fc = ss(125, 150, xx) * ss(272, 250, xx) * ss(128, 140, yy) * ss(250, 238, yy); c *= (1 - .16 * fc * np.clip((wd - gl) / 40, 0, 1))[..., None]
c = cv2.resize(c.astype(np.float32), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_CUBIC)
# ---------------------------------------------------------------- brush helpers
def curve(p, m=60):
    p = np.array(p, float); p = np.r_[[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]]; o = []
    for i in range(1, len(p) - 2): t = np.linspace(0, 1, m, endpoint=False)[:, None]; a, b_, c_, d = p[i - 1:i + 3]; o.append(.5 * (2 * b_ + (c_ - a) * t + (2 * a - 5 * b_ + 4 * c_ - d) * t ** 2 + (3 * b_ - a - 3 * c_ + d) * t ** 3))
    return np.r_[np.concatenate(o), [p[-2]]]
def mask(poly, blur=.35): m = np.zeros(c.shape[:2], np.float32); cv2.fillPoly(m, [np.round(np.array(poly) * K).astype(int)], 1.); return cv2.GaussianBlur(m, (0, 0), blur * K)
def paint(m, col, a=1.0): global c; m = (m * a)[..., None]; c = c * (1 - m) + np.array(col[::-1], np.float32) * m
def stroke(p, w, col, a=1.0, blur=.3):
    q = curve(p); ww = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(w)), w); m = np.zeros(c.shape[:2], np.float32)
    for (x, y), r in zip(q, ww): cv2.ellipse(m, (int(x * K), int(y * K)), (max(1, int(r * K)), max(1, int(r * K * .62))), 0, 0, 360, 1., -1)
    paint(cv2.GaussianBlur(m, (0, 0), blur * K), col, a)
def ell(cx, cy, rx, ry, blur=.3): m = np.zeros(c.shape[:2], np.float32); cv2.ellipse(m, (int(cx * K), int(cy * K)), (int(rx * K), int(ry * K)), 0, 0, 360, 1., -1); return cv2.GaussianBlur(m, (0, 0), blur * K)
def smooth_skin(poly, blur, a):
    """wipe a photographic detail with the skin around it before it is drawn again"""
    global c; m = (mask(poly, blur) * a)[..., None]; w = 1 - (cv2.GaussianBlur(mask(poly, .5), (0, 0), 1.5 * K) > .03).astype(np.float32); w *= (c.mean(-1) > 95); n = cv2.GaussianBlur(c * w[..., None], (0, 0), 9 * K) / (cv2.GaussianBlur(w, (0, 0), 9 * K) + 1e-3)[..., None]; c = c * (1 - m) + n * m
smooth_skin([(252, 206), (276, 212), (292, 222), (290, 238), (270, 244), (252, 226)], 4, .75)                                    # hard smile shadow on the cheek
smooth_skin([(206, 262), (222, 270), (246, 266), (262, 258), (256, 254), (228, 262)], 2, .6)                                     # line under the chin
# ---------------------------------------------------------------- brows and eyes: the same narrow smiling eyes, drawn with flat paint
BR = (52, 38, 33)
stroke([(205, 115), (217, 111.5), (232, 108), (247, 107), (262, 111.5)], [1.4, 3.2, 3.4, 2.2, .7], BR, .62, 1.0); stroke([(162, 116.5), (150, 112.5), (139, 108.5), (128, 105)], [1.2, 2.8, 3.2, 2.8], BR, .55, 1.0)
for up, lo, iris, crease, bag, wing in (([(161, 140), (152, 135), (142, 131.4), (130, 130.6), (116, 133)], [(116, 134), (130, 138), (142, 139), (152, 139.6), (161, 140)], (141, 134.8), [(160, 133.6), (150, 129), (139, 126.4), (127, 126)], [(158, 148), (146, 149.6), (134, 148.4)], [(116, 133.6), (108, 133)]),
                                        ([(214, 141.6), (222, 136), (235, 131), (249, 129.8), (262, 133), (273, 139)], [(273, 139.4), (260, 139.2), (246, 139.6), (231, 141.6), (214, 141.6)], (242, 135), [(217, 133), (230, 127.4), (245, 125.4), (260, 127.8), (272, 133)], [(222, 151), (238, 153.4), (256, 150.6)], [(271, 138.2), (280, 140.6)])):
    e = mask(np.r_[curve(up), curve(lo)], .35); paint(e, (92, 74, 66), .9); ix, iy = iris; paint(e * ell(ix, iy, 10.5, 7.0, .6), (26, 18, 16), .95); paint(e * ell(ix, iy + 2.4, 6.8, 2.8, .7), (62, 42, 33), .6); top = mask(np.r_[curve(up), curve(up)[::-1] + [0, 3.0]], .7); paint(e * top, (22, 14, 13), .75)
    stroke(up, [.8, 1.6, 2.0, 2.0, 1.3], (24, 15, 14), .95); stroke(wing, [1.3, .4], (30, 19, 17), .8, .5); stroke(lo, [.7, .5, .5, .5, .6], (104, 68, 56), .6, .5); stroke(crease, [.4, .9, 1.0, .9, .4], (140, 94, 74), .5, .8); stroke(bag, [.4, 1.4, .4], (160, 110, 88), .4, 1.3); paint(ell(ix - 3, iy - 1.0, 1.3, 1.0, .3), (205, 196, 188), .9)
# ---------------------------------------------------------------- nose: one shadow under the tip, two nostrils
stroke([(160, 203), (172, 207), (186, 203.4), (200, 201.4), (212, 201)], [.6, 1.6, 1.0, 1.4, .5], (160, 100, 78), .65, .8); paint(ell(175, 204.4, 6.0, 1.5, .5), (86, 46, 38), .8); paint(ell(206, 200.2, 4.0, 1.1, .5), (104, 60, 48), .6); stroke([(216, 186), (219, 192), (215, 199)], [.5, 1.0, .5], (172, 112, 88), .6, .8)
# ---------------------------------------------------------------- mouth: the wide smile, with the teeth as one painted band
ul = [(127, 217), (149, 212.6), (170, 209), (186, 208.4), (196, 210), (208, 209.8), (226, 212.8), (247, 218.4)]; ui = [(129, 218), (150, 216.8), (170, 215), (190, 214.4), (210, 214.8), (228, 216.6), (246, 219)]
li = [(129, 218.4), (142, 225.4), (160, 230), (185, 231.4), (210, 229.2), (230, 224.6), (246, 219.2)]; ll = [(134, 222.6), (150, 234), (172, 240.4), (192, 241.4), (212, 237.8), (230, 229.4), (242, 221.4)]
paint(mask(np.r_[curve(ul), curve(ui)[::-1]], .8), (142, 88, 78), .55); paint(mask(np.r_[curve(li), curve(ll)[::-1]], 1.0), (184, 116, 102), .45); paint(ell(196, 233.6, 15, 1.6, 1.0), (222, 152, 136), .5)
tt = mask([(146, 218.5), (165, 218), (190, 217), (213, 217), (231, 218.5), (222, 222.6), (208, 225.4), (186, 227), (164, 226.6), (151, 223.6)], .6); md = (c * tt[..., None]).sum((0, 1)) / tt.sum(); c = c * (1 - .62 * tt[..., None]) + (md * .45 + np.array([158, 176, 188]) * .55) * .62 * tt[..., None]      # teeth: one calm band over the softened photo
paint(tt * mask([(140, 214), (236, 214), (236, 218.6), (190, 219.4), (140, 219.6)], 1.0), (120, 86, 78), .5)
stroke([(129, 217.6), (134, 220.6), (142, 224.4), (152, 227.6)], [.8, 1.5, 1.2, .5], (44, 24, 23), .85, .5); stroke([(246, 218.6), (239, 220.4), (230, 223.4), (219, 226.4)], [.8, 1.4, 1.2, .5], (44, 24, 23), .85, .5); stroke([(152, 227.6), (170, 229.4), (186, 229.8), (204, 228.6), (219, 226.4)], [.5, .7, .7, .7, .5], (84, 44, 40), .6, .6)
stroke([(172, 246), (192, 247.4), (211, 244.6)], [.5, 1.8, .5], (186, 124, 98), .5, 1.0)
new = cv2.resize(c, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA); out = tex.copy(); out[Y0:Y1, X0:X1, :3] = np.clip(new, 0, 255)
# ---------------------------------------------------------------- the rest gets the same brush, part by part so that colours never bleed
def brush(x0, y0, x1, y1, steps, r, mix, a, edge=1.2):
    h = out[y0:y1, x0:x1, :3].copy(); out[y0:y1, x0:x1, :3] = np.clip(h * (1 - a) + painted(h, steps, r, 1.0, .35, 1.0, edge, mix) * a, 0, 255)
brush(384, 0, 768, 352, 20, 3, .4, .55); brush(920, 0, 976, 104, 8, 5, .2, .85); brush(0, 352, 640, 672, 12, 4, .3, .8); brush(768, 60, 920, 200, 12, 3, .35, .75); brush(768, 200, 1024, 280, 12, 3, .35, .75); brush(0, 700, 448, 848, 22, 2, .6, .35, .6)
for x in (448, 608): brush(x, 672, x + 160, 1024, 14, 5, .3, .85)
for q in ((640, 352, 780, 672), (780, 352, 920, 672), (768, 680, 896, 990), (896, 680, 1024, 990)): x0, y0, x1, y1 = q; out[y0:y1, x0:x1, :3] = np.clip(relight(out[y0:y1, x0:x1, :3].astype(np.float32), .6, 22), 0, 255); brush(*q, 12, 5, .35, .85, 3)
t = out[0:60, 768:920, :3]; out[0:60, 768:920, :3] = cv2.GaussianBlur(t, (0, 0), 1)
def save(im, path):
    d = cv2.imencode('.png', im)[1].tobytes(); j = json.loads(json.dumps(J)); B = bytearray()
    for i, q in enumerate(j['bufferViews']):
        o = q.get('byteOffset', 0); s = d if i == iv else BIN[o:o + q['byteLength']]
        while len(B) % 4: B.append(0)
        q['byteOffset'] = len(B); q['byteLength'] = len(s); B.extend(s)
    while len(B) % 4: B.append(0)
    j['buffers'] = [dict(byteLength=len(B))]; h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4); open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(B)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(B), 0x004E4942) + bytes(B)); cv2.imwrite(path[:-4] + '_texture.png', im)
save(out, OUT + '/JINI_PS2_V3_HD.glb'); save(cv2.resize(out, (512, 512), interpolation=cv2.INTER_AREA), OUT + '/JINI_PS2_V3.glb')
