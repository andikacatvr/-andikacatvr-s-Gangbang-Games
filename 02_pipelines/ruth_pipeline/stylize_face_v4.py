"""Ruth V4: same mesh and UVs as V3, photo face repainted as a hand-painted game texture. usage: stylize_face_v4.py in_HD.glb out_dir
Coordinates are pixels of the 1024 atlas, measured on the V3 texture, so every feature stays exactly where the reference has it."""
import sys, json, struct, numpy as np, cv2
SRC, OUT = sys.argv[1:3]; K = 6
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
b = open(SRC, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); BIN = b[28 + n:]; iv = J['images'][0]['bufferView']; v = J['bufferViews'][iv]; tex = cv2.imdecode(np.frombuffer(BIN, np.uint8, v['byteLength'], v.get('byteOffset', 0)), -1)
def painted(c, steps, r=3, sat=1.0, soft=.35, lift=1.0, edge=0):
    """flat planes of colour with short transitions instead of photographic gradients and skin noise"""
    c = c.copy()
    for _ in range(r): c = cv2.bilateralFilter(c, 0, 14, 9)
    L = cv2.cvtColor(c.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); l = cv2.GaussianBlur(L[..., 0], (0, 0), edge) / 100 * steps if edge else L[..., 0] / 100 * steps; f = np.floor(l); q = (f + ss(.5 - soft, .5 + soft, l - f)) / steps * 100; L[..., 0] = np.clip((.35 * L[..., 0] + .65 * q) * lift, 0, 100); ab = cv2.GaussianBlur(L[..., 1:], (0, 0), 7); L[..., 1:] = ab * sat; return np.clip(cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2BGR) * 255, 0, 255)
X0, Y0, X1, Y1 = 0, 0, 384, 352; big = cv2.resize(tex[Y0:Y1, X0:X1, :3], None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC); small = cv2.resize(big, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
c = painted(small, 9, 7, .95, .5, 1.07, 3.5); neck = ss(236, 262, np.arange(c.shape[0]) * 2 / K)[:, None, None]; c = c * (1 - neck) + cv2.GaussianBlur(small, (0, 0), 3).astype(np.float32) * 1.06 * neck; lum = c.mean(-1); skin = ss(62, 92, lum)[..., None] * (1 - neck)
lab = cv2.cvtColor((c / 255).astype(np.float32), cv2.COLOR_BGR2LAB); lab[..., 1] = lab[..., 1] * .7 + 10.5 * .3; lab[..., 2] = lab[..., 2] * .6 + 19 * .4; c = c * (1 - skin) + np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255, 0, 255) * skin      # one even skin hue, no blotches
g = cv2.GaussianBlur(small.astype(np.float32).mean(-1), (0, 0), 2); wide = cv2.GaussianBlur(g, (0, 0), 16); yy, xx = np.mgrid[0:c.shape[0], 0:c.shape[1]] * (2 / K); face = ss(88, 100, xx) * ss(285, 268, xx) * ss(138, 144, yy) * ss(240, 230, yy); c *= (1 - .30 * face * np.clip((wide - g) / 34, 0, 1))[..., None]   # brows, nose and mouth read as brush strokes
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
for up, lo, iris, crease, wing in (([(159, 166.5), (149, 162), (136, 158.8), (122, 161), (111, 166.3)], [(111, 166.3), (122, 167.4), (134, 167.7), (148, 167.2), (159, 166.5)], (135, 162.6), [(156, 160.5), (146, 155.4), (134, 153), (119, 155.5), (108, 161)], [(112, 165.5), (106, 166.2)]),
                                   ([(205, 167), (216, 162), (231, 158.2), (246, 160), (259, 163.5)], [(259, 163.5), (248, 165.6), (234, 167), (219, 167.4), (205, 167)], (233, 161.8), [(208, 160.5), (219, 155.2), (232, 152.3), (247, 154.6), (260, 159.5)], [(256, 162.8), (264, 162.2)])):
    e = mask(np.r_[curve(up), curve(lo)], .25); paint(e, (122, 108, 98)); ix, iy = iris; paint(e * ell(ix, iy, 9.6, 6.6), (30, 20, 16)); paint(e * ell(ix, iy + 1.6, 6.8, 4.0, .5), (58, 37, 26), .8); paint(e * ell(ix, iy, 4.0, 2.9), (10, 7, 7)); top = mask(np.r_[curve(up), curve(up)[::-1] + [0, 2.4]], .7); paint(e * top, (26, 17, 15), .7)
    stroke(up, [.6, 1.2, 1.5, 1.5, 1.1], (20, 13, 12)); stroke(wing, [1.2, .4], (22, 14, 12), .9); stroke(lo, [.8, .5, .5, .5, .6], (62, 40, 34), .6); stroke(crease, [.4, .8, .9, .8, .4], (74, 48, 40), .6, .5); paint(ell(ix - 2.8, iy - 1.7, 1.4, .9, .25), (176, 170, 162))
# ---------------------------------------------------------------- mouth: flat lips with a drawn parting line; nose: wings, nostrils, one highlight plane
ul = [(140, 219.2), (156, 216.6), (172, 214), (181, 214.7), (191, 213.8), (210, 216), (232, 218.4)]; mid = [(140, 219.4), (160, 219), (182, 219.8), (206, 219), (232, 218.6)]; ll = [(148, 219.8), (164, 222.8), (183, 224.9), (205, 222.6), (224, 219.4)]
paint(mask(np.r_[curve(ul), curve(mid)[::-1]], .4), (84, 46, 43), .7); paint(mask(np.r_[curve(mid), curve(ll)[::-1]], .5), (114, 66, 60), .7); paint(ell(184, 222, 13, .9, .8), (142, 90, 80), .5); stroke([(136, 218.8)] + mid[1:-1] + [(236, 217.6)], [.4, .9, .9, .9, .4], (36, 19, 18), .9); stroke([(166, 230.5), (184, 231.4), (202, 230)], [.5, 1.4, .5], (84, 58, 46), .4, .9)
paint(ell(168, 204.4, 5, 1.1, .4), (62, 34, 28), .8); paint(ell(195, 204, 5, 1.1, .4), (62, 34, 28), .8)
new = cv2.resize(c, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA); out = tex.copy(); out[Y0:Y1, X0:X1, :3] = np.clip(new, 0, 255)
h = out[0:176, 384:768, :3]; hp = painted(h, 22, 2, 1.0, .25); out[0:176, 384:768, :3] = np.clip(h * .35 + hp * .65, 0, 255); t = out[0:144, 768:1024, :3]; out[0:144, 768:1024, :3] = np.clip(cv2.GaussianBlur(t, (0, 0), 1).astype(np.float32) * 1.06, 0, 255)   # hair and upper chest get the same brush
def save(im, path):
    d = cv2.imencode('.png', im)[1].tobytes(); j = json.loads(json.dumps(J)); B = bytearray()
    for i, q in enumerate(j['bufferViews']):
        o = q.get('byteOffset', 0); s = d if i == iv else BIN[o:o + q['byteLength']]
        while len(B) % 4: B.append(0)
        q['byteOffset'] = len(B); q['byteLength'] = len(s); B.extend(s)
    while len(B) % 4: B.append(0)
    j['buffers'] = [dict(byteLength=len(B))]; h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4); open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(B)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(B), 0x004E4942) + bytes(B)); cv2.imwrite(path[:-4] + '_texture.png', im)
save(out, OUT + '/RUTH_PS2_V4_HD.glb'); save(cv2.resize(out, (512, 512), interpolation=cv2.INTER_AREA), OUT + '/RUTH_PS2_V4.glb')
