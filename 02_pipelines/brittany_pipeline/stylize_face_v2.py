"""Brittany V2: same mesh and UVs as V1, photo face repainted as a hand-painted game texture. usage: stylize_face_v2.py in_HD.glb out_dir
Coordinates are pixels of the 1024 atlas, measured on the V1 texture, so every feature stays exactly where the reference has it."""
import sys, json, struct, numpy as np, cv2
SRC, OUT = sys.argv[1:3]; K = 6
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
b = open(SRC, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); BIN = b[28 + n:]; iv = J['images'][0]['bufferView']; v = J['bufferViews'][iv]; tex = cv2.imdecode(np.frombuffer(BIN, np.uint8, v['byteLength'], v.get('byteOffset', 0)), -1)
def painted(c, steps, r=3, sat=1.0, soft=.35, lift=1.0, edge=0, mix=.2):
    """flat planes of colour with short transitions instead of photographic gradients and skin noise"""
    c = c.copy()
    for _ in range(r): c = cv2.bilateralFilter(c, 0, 14, 9)
    L = cv2.cvtColor(c.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); l = cv2.GaussianBlur(L[..., 0], (0, 0), edge) / 100 * steps if edge else L[..., 0] / 100 * steps; f = np.floor(l); q = (f + ss(.5 - soft, .5 + soft, l - f)) / steps * 100; L[..., 0] = np.clip((mix * L[..., 0] + (1 - mix) * q) * lift, 0, 100); ab = cv2.GaussianBlur(L[..., 1:], (0, 0), 7); L[..., 1:] = ab * sat; return np.clip(cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2BGR) * 255, 0, 255)
X0, Y0, X1, Y1 = 0, 0, 384, 352; big = cv2.resize(tex[Y0:Y1, X0:X1, :3], None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC); small = cv2.resize(big, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
H = K // 2      # the V1 projection left a dark smudge in front of each ear: bridge it with the skin on both sides
for xa, xb in ((284, 338), (48, 98)):
    s = small.astype(np.float32); l, r_ = [cv2.GaussianBlur(s, (0, 0), 6)[:, x * H][:, None] for x in (xa, xb)]; u = np.clip((np.arange(s.shape[1]) / H - xa) / (xb - xa), 0, 1)[None, :, None]; w = ss(170, 182, np.arange(s.shape[0]) / H)[:, None, None] * ss(236, 218, np.arange(s.shape[0]) / H)[:, None, None] * (ss(0, .12, u) * ss(1, .88, u)); small = np.clip(s * (1 - w) + (l * (1 - u) + r_ * u) * w, 0, 255).astype(np.uint8)
c = painted(small, 8, 9, .95, .36, 1.0, 4); neck = ss(236, 262, np.arange(c.shape[0]) * 2 / K)[:, None, None]; c = c * (1 - neck) + cv2.GaussianBlur(small, (0, 0), 3).astype(np.float32) * neck; lum = c.mean(-1); skin = ss(62, 92, lum)[..., None] * (1 - neck)
lab = cv2.cvtColor((c / 255).astype(np.float32), cv2.COLOR_BGR2LAB); sel = np.zeros(lum.shape, bool); sel[170 * K // 2:200 * K // 2, 100 * K // 2:280 * K // 2] = True; lab[..., 1] = lab[..., 1] * .7 + np.median(lab[..., 1][sel]) * .3; lab[..., 2] = lab[..., 2] * .6 + np.median(lab[..., 2][sel]) * .4; c = c * (1 - skin) + np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255, 0, 255) * skin      # one even skin hue, no blotches
g = cv2.GaussianBlur(small.astype(np.float32).mean(-1), (0, 0), 2); wide = cv2.GaussianBlur(g, (0, 0), 16); yy, xx = np.mgrid[0:c.shape[0], 0:c.shape[1]] * (2 / K); face = ss(100, 112, xx) * ss(285, 272, xx) * ss(131, 136, yy) * ss(240, 230, yy); c *= (1 - .30 * face * np.clip((wide - g) / 34, 0, 1))[..., None]   # brows, nose and mouth read as brush strokes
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
# ---------------------------------------------------------------- eyes: painted lids, flat iris, one clean highlight
for up, lo, iris, crease, wing in (([(167, 161.6), (158, 157.6), (146, 155), (132, 156), (118, 159.8)], [(118, 159.8), (130, 163), (143, 164.2), (156, 163.4), (167, 161.6)], (144.5, 159.4), [(163, 154), (153, 150.4), (141, 149), (128, 151), (117, 156)], [(119, 159.4), (112, 158.4)]),
                                   ([(217, 161.6), (226, 157.6), (238, 154.4), (252, 155.6), (267, 159.4)], [(267, 159.4), (254, 162.6), (241, 163.8), (228, 163.2), (217, 161.6)], (240.5, 158.8), [(221, 154), (231, 150.2), (243, 148.6), (256, 150.6), (268, 156)], [(266, 159), (273, 158)])):
    e = mask(np.r_[curve(up), curve(lo)], .25); paint(e, (168, 152, 142)); ix, iy = iris; paint(e * ell(ix, iy, 10.4, 6.6), (25, 18, 16)); paint(e * ell(ix, iy + 1.8, 7.4, 3.8, .6), (50, 35, 28), .75); paint(e * ell(ix, iy, 4.2, 2.9), (12, 8, 8)); top = mask(np.r_[curve(up), curve(up)[::-1] + [0, 2.2]], .7); paint(e * top, (34, 22, 20), .6)
    stroke(up, [.6, 1.2, 1.5, 1.6, 1.2], (24, 15, 14)); stroke(wing, [1.1, .4], (24, 15, 14), .9); stroke(lo, [.7, .5, .5, .5, .6], (112, 72, 60), .6); stroke(crease, [.4, .7, .8, .7, .4], (136, 92, 74), .6, .5); paint(ell(ix - 3, iy - 1.8, 1.3, .9, .25), (208, 202, 196))
# ---------------------------------------------------------------- mouth: slightly open like the reference; nostrils
ul = [(144, 218.6), (160, 214.6), (177, 211.4), (191, 212.4), (205, 211.2), (222, 214.4), (239, 218.4)]; ui = [(146, 218.8), (164, 217), (178, 215.6), (191, 216), (205, 215.5), (220, 216.9), (237, 218.6)]; li = [(146, 219), (166, 219.8), (191, 220.4), (216, 219.8), (237, 218.8)]; ll = [(149, 220), (168, 226), (191, 228.6), (214, 226), (234, 219.8)]
paint(mask(np.r_[curve(ul), curve(ui)[::-1]], .4), (170, 98, 88), .75); paint(mask(np.r_[curve(li), curve(ll)[::-1]], .5), (206, 124, 114), .75); paint(ell(191, 223.6, 17, 1.1, .8), (232, 160, 148), .55)
paint(mask(np.r_[curve(ui), curve(li)[::-1]], .2), (58, 28, 27)); paint(mask([(166, 217.3), (191, 216.3), (217, 217.2), (212, 218.7), (191, 219.1), (171, 218.7)], .3), (176, 158, 148), .85); stroke(ui, [.3, .5, .5, .5, .3], (74, 34, 32), .7); stroke([(172, 232.5), (191, 233.6), (210, 232.5)], [.5, 1.3, .5], (176, 124, 100), .35, .9)
paint(ell(176, 200.2, 5, 1.1, .4), (70, 38, 32), .8); paint(ell(205, 200, 5, 1.1, .4), (70, 38, 32), .8)
new = cv2.resize(c, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA); out = tex.copy(); out[Y0:Y1, X0:X1, :3] = np.clip(new, 0, 255)
h = out[0:352, 384:768, :3]; hp = painted(h, 12, 5, 1.0, .35, 1.0, 1.2); out[0:352, 384:768, :3] = np.clip(h * .15 + hp * .85, 0, 255); t = out[0:144, 768:1024, :3]; out[0:144, 768:1024, :3] = np.clip(cv2.GaussianBlur(t, (0, 0), 1).astype(np.float32), 0, 255)   # hair and upper chest get the same brush
def save(im, path):
    d = cv2.imencode('.png', im)[1].tobytes(); j = json.loads(json.dumps(J)); B = bytearray()
    for i, q in enumerate(j['bufferViews']):
        o = q.get('byteOffset', 0); s = d if i == iv else BIN[o:o + q['byteLength']]
        while len(B) % 4: B.append(0)
        q['byteOffset'] = len(B); q['byteLength'] = len(s); B.extend(s)
    while len(B) % 4: B.append(0)
    j['buffers'] = [dict(byteLength=len(B))]; h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4); open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(B)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(B), 0x004E4942) + bytes(B)); cv2.imwrite(path[:-4] + '_texture.png', im)
save(out, OUT + '/BRITTANY_PS2_V2_HD.glb'); save(cv2.resize(out, (512, 512), interpolation=cv2.INTER_AREA), OUT + '/BRITTANY_PS2_V2.glb')
