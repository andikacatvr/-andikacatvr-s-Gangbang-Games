"""Nina V1 (same paint pass as Beatrix): the raw build (photo face) repainted as a hand-painted game texture. usage: stylize_face.py in_HD.glb out_dir
Coordinates are pixels of the 1024 atlas, measured on the V1 texture, so every feature stays exactly where the reference has it."""
import sys, json, struct, numpy as np, cv2
SRC, OUT = sys.argv[1:3]; K = 6; DY = 0      # DY: Beatrix's features sit a few atlas px lower than Brittany's
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
b = open(SRC, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); BIN = b[28 + n:]; iv = J['images'][0]['bufferView']; v = J['bufferViews'][iv]; tex = cv2.imdecode(np.frombuffer(BIN, np.uint8, v['byteLength'], v.get('byteOffset', 0)), -1)
def painted(c, steps, r=3, sat=1.0, soft=.35, lift=1.0, edge=0, mix=.2):
    """flat planes of colour with short transitions instead of photographic gradients and skin noise"""
    c = c.copy()
    for _ in range(r): c = cv2.bilateralFilter(c, 0, 14, 9)
    L = cv2.cvtColor(c.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); l = cv2.GaussianBlur(L[..., 0], (0, 0), edge) / 100 * steps if edge else L[..., 0] / 100 * steps; f = np.floor(l); q = (f + ss(.5 - soft, .5 + soft, l - f)) / steps * 100; L[..., 0] = np.clip((mix * L[..., 0] + (1 - mix) * q) * lift, 0, 100); ab = cv2.GaussianBlur(L[..., 1:], (0, 0), 7); L[..., 1:] = ab * sat; return np.clip(cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2BGR) * 255, 0, 255)
X0, Y0, X1, Y1 = 0, 0, 384, 352; big = cv2.resize(tex[Y0:Y1, X0:X1, :3], None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC); small = cv2.resize(big, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
c = painted(small, 10, 6, .95, .36, 1.0, 2.5, .5); neck = ss(236, 262, np.arange(c.shape[0]) * 2 / K)[:, None, None]; c = c * (1 - neck) + cv2.GaussianBlur(small, (0, 0), 3).astype(np.float32) * neck; lum = c.mean(-1); skin = ss(62, 92, lum)[..., None] * (1 - neck)
lab = cv2.cvtColor((c / 255).astype(np.float32), cv2.COLOR_BGR2LAB); sel = np.zeros(lum.shape, bool); sel[170 * K // 2:200 * K // 2, 100 * K // 2:280 * K // 2] = True; lab[..., 1] = lab[..., 1] * .7 + np.median(lab[..., 1][sel]) * .3; lab[..., 2] = lab[..., 2] * .6 + np.median(lab[..., 2][sel]) * .4; c = c * (1 - skin) + np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255, 0, 255) * skin      # one even skin hue, no blotches
g = cv2.GaussianBlur(small.astype(np.float32).mean(-1), (0, 0), 2); wide = cv2.GaussianBlur(g, (0, 0), 16); yy, xx = np.mgrid[0:c.shape[0], 0:c.shape[1]] * (2 / K); face = ss(100, 112, xx) * ss(285, 272, xx) * ss(131, 136, yy) * ss(240, 230, yy); c *= (1 - .30 * face * np.clip((wide - g) / 34, 0, 1))[..., None]   # brows, nose and mouth read as brush strokes
FRK = float(__import__('os').environ.get('FRK', .55))      # freckles + fine detail of the photo, laid back over the paint
sm = small.astype(np.float32); det = (sm - cv2.GaussianBlur(sm, (0, 0), 2.2)).mean(-1, keepdims=True); fm = (face * skin[..., 0])[..., None]      # only small dots (freckles), no lines/wrinkles
c = c + np.clip(det, -26, 6) * fm * FRK
yy3, xx3 = np.mgrid[0:c.shape[0], 0:c.shape[1]] * (2 / K)
ue = sum(np.exp(-(((xx3 - ex) / 17) ** 2 + ((yy3 - 175) / 5.5) ** 2)) for ex in (144, 240))       # brighter under the eyes (no tired shadows)
c = c * (1 + .10 * ue)[..., None] + 6 * ue[..., None]
c = cv2.resize(c.astype(np.float32), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_CUBIC)
new = cv2.resize(c, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA); out = tex.copy(); MIX = float(__import__('os').environ.get('MIX', .2)); out[Y0:Y1, X0:X1, :3] = np.clip(new * MIX + tex[Y0:Y1, X0:X1, :3] * (1 - MIX), 0, 255)   # Nina: mostly the render's own face, only a touch of the paint
h = out[0:352, 384:768, :3]; hp = painted(h, 12, 5, 1.0, .35, 1.0, 1.2); out[0:352, 384:768, :3] = np.clip(h * .45 + hp * .55, 0, 255); t = out[0:144, 768:1024, :3]; out[0:144, 768:1024, :3] = np.clip(cv2.GaussianBlur(t, (0, 0), 1).astype(np.float32), 0, 255)   # hair and upper chest get the same brush
def save(im, path):
    d = cv2.imencode('.png', im)[1].tobytes(); j = json.loads(json.dumps(J)); B = bytearray()
    for i, q in enumerate(j['bufferViews']):
        o = q.get('byteOffset', 0); s = d if i == iv else BIN[o:o + q['byteLength']]
        while len(B) % 4: B.append(0)
        q['byteOffset'] = len(B); q['byteLength'] = len(s); B.extend(s)
    while len(B) % 4: B.append(0)
    j['buffers'] = [dict(byteLength=len(B))]; h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4); open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(B)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(B), 0x004E4942) + bytes(B)); cv2.imwrite(path[:-4] + '_texture.png', im)
save(out, OUT + '/NINA_PS2_' + __import__('os').environ.get('VER', 'V1') + '_HD.glb'); save(cv2.resize(out, (512, 512), interpolation=cv2.INTER_AREA), OUT + '/NINA_PS2_' + __import__('os').environ.get('VER', 'V1') + '.glb')
