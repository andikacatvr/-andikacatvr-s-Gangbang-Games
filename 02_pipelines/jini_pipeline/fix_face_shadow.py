"""Jini V18 = V17 with the shadows baked into the face texture lifted.
usage (repo root): python 02_pipelines/jini_pipeline/fix_face_shadow.py [preview.png]
The photo's lighting left dark patches on her right cheek and along the jaw, a dark line under the chin, and thin hair strands painted
over the forehead / temple. In the face rect of the atlas:
  * skin luminance is divided by its own mid-scale blur and multiplied back by a broad blur (shadows only brighten, never darken)
  * thin dark strands on the skin are inpainted
  * eyes, brows, nostrils, lips and teeth are masked out and stay exactly as they were
Texture only: vertices, UVs and node layout unchanged. Coordinates below are pixels of the 2048x1024 HD atlas."""
import sys, os, json, struct, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rig_pipeline')); import glb
R = os.path.join(os.path.dirname(__file__), '..', '..') + '/'
SRC, DST = R + 'Characters_Female/11_Version_Jini/v17/JINI_PS2_V17', R + 'Characters_Female/11_Version_Jini/v18/JINI_PS2_V18'
FACE = (1024, 0, 1410, 352)                                    # x0, y0, x1, y1 of the face rect
# in face-rect pixels: features that must not change (ellipses: cx, cy, rx, ry)
KEEP = [(148, 135, 22, 12), (237, 132, 30, 13),               # eyes
        (152, 112, 22, 5.5), (240, 106, 36, 10),               # brows (hers on the strand side: the thin brow only)
        (186, 191, 36, 12),                                    # nostrils
        (186, 222, 64, 16)]                                    # lips + teeth
SKIN = (190, 175, 128, 150)
ZONE = [(66, 62), (128, 58), (150, 84), (150, 100), (118, 117), (114, 152), (132, 172), (150, 206), (118, 222), (78, 215)]   # her right temple + cheek, under the painted strands: refilled with clean skin                                    # face oval the fix works in (cx, cy, rx, ry); the hairline above stays
def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def fix(img, s):
    x0, y0, x1, y1 = [int(round(v * s)) for v in FACE]; C = img[y0:y1, x0:x1, :3].copy(); h, w = C.shape[:2]
    lab = cv2.cvtColor(C, cv2.COLOR_BGR2LAB).astype(np.float32); L = lab[..., 0]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / s
    oval = ((xx - SKIN[0]) / SKIN[2]) ** 2 + ((yy - SKIN[1]) / SKIN[3]) ** 2
    keep = np.zeros((h, w), np.float32)
    for cx, cy, rx, ry in KEEP: keep = np.maximum(keep, ss(1.3, .95, ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
    work = ss(1.0, .8, oval) * (yy > 52)                                       # inside the face, below the hairline
    skin = (work > .5) & (keep < .05) & (L > 70)                                # reference skin: bright enough, not a feature
    nb = lambda a, sg: cv2.GaussianBlur(a * skin, (0, 0), sg * s) / np.maximum(cv2.GaussianBlur(skin.astype(np.float32), (0, 0), sg * s), 1e-3)
    big = nb(L, 34)
    # 1. thin dark strands / lines on the skin: inpaint
    mid = cv2.GaussianBlur(L, (0, 0), 7 * s); dark = (L < np.minimum(mid, big) - 16) & (work > .3) & (keep < .05)
    dark = cv2.dilate(dark.astype(np.uint8), np.ones((3, 3), np.uint8)); C = cv2.inpaint(C, dark, 4, cv2.INPAINT_TELEA)
    lab = cv2.cvtColor(C, cv2.COLOR_BGR2LAB).astype(np.float32); L = lab[..., 0]
    # 2. broad shadows: lift towards the broad skin level, never darken
    loc = cv2.GaussianBlur(L, (0, 0), 9 * s); lift = np.clip(big - loc, 0, 40) * .9
    k = work * (1 - keep); lab[..., 0] = np.clip(L + lift * k, 0, 255)
    # shadowed skin also went grey-brown: pull its chroma towards the average skin chroma where it was lifted
    for c in (1, 2): ref = (lab[..., c] * skin).sum() / skin.sum(); lab[..., c] += (ref - lab[..., c]) * np.clip(lift / 30, 0, 1) * k * .6
    # 3. the strand-covered temple / cheek: clean skin (fabric of the surrounding skin, no strands), feathered in
    z = np.zeros((h, w), np.uint8); cv2.fillPoly(z, [np.int32(np.array(ZONE) * s)], 1); z = cv2.GaussianBlur(z.astype(np.float32), (0, 0), 6 * s) * (1 - keep)
    good = skin & (lab[..., 0] > big - 6) & (z < .2)
    den = cv2.GaussianBlur(good.astype(np.float32), (0, 0), 22 * s); ref = np.array([(lab[..., c] * good).sum() / good.sum() for c in range(3)])
    clean = np.stack([(cv2.GaussianBlur(lab[..., c] * good, (0, 0), 22 * s) + ref[c] * .02) / (den + .02) for c in range(3)], -1)   # far from any good skin: the average skin
    rng = np.random.default_rng(3); grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.2 * s) * 2.5
    clean[..., 0] += grain; lab = lab * (1 - z[..., None]) + clean * z[..., None]
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    img[y0:y1, x0:x1, :3] = out
    return int(dark.sum()), float(lift[work > .5].max())

def run(src, dst):
    j, B = glb.load(src); B = B[:j['buffers'][0]['byteLength']]; im = j['images'][0]; iv = im['bufferView']; bv = j['bufferViews'][iv]; o = bv.get('byteOffset', 0)
    img = cv2.imdecode(np.frombuffer(B[o:o + bv['byteLength']], np.uint8), -1); s = img.shape[1] / 2048.
    n, mx = fix(img, s); png = cv2.imencode('.png', img)[1].tobytes()
    buf = bytearray()
    for i, v in enumerate(j['bufferViews']):                                   # repack: same views, the image view gets the new PNG
        while len(buf) % 4: buf.append(0)
        data = png if i == iv else B[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
        v['byteOffset'] = len(buf); v['byteLength'] = len(data); buf.extend(data)
    while len(buf) % 4: buf.append(0)
    j['buffers'][0]['byteLength'] = len(buf); h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    with open(dst, 'wb') as fo: fo.write(struct.pack('<III', 0x46546C67, 2, 28 + len(h) + len(buf)) + struct.pack('<II', len(h), 0x4E4F534A) + h + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
    print(os.path.basename(dst), img.shape[:2], 'strand px inpainted %d, max lift %.0f L' % (n, mx))
    return img

if __name__ == '__main__':
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    for suf in ('_HD.glb', '.glb'): img = run(SRC + suf, DST + suf) if suf == '.glb' else run(SRC + suf, DST + suf)
    if len(sys.argv) > 1:
        j, B = glb.load(DST + '_HD.glb'); v = j['bufferViews'][j['images'][0]['bufferView']]; a = cv2.imdecode(np.frombuffer(B[v['byteOffset']:v['byteOffset'] + v['byteLength']], np.uint8), -1)
        j0, B0 = glb.load(SRC + '_HD.glb'); v0 = j0['bufferViews'][j0['images'][0]['bufferView']]; o0 = v0.get('byteOffset', 0); b = cv2.imdecode(np.frombuffer(B0[o0:o0 + v0['byteLength']], np.uint8), -1)
        x0, y0, x1, y1 = FACE; cv2.imwrite(sys.argv[1], cv2.resize(np.hstack([b[y0:y1, x0:x1, :3], a[y0:y1, x0:x1, :3]]), None, fx=1.6, fy=1.6))
