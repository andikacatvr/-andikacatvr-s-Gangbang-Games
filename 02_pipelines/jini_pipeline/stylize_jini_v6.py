"""Create a stylized (less photorealistic, PS2 hand-painted) copy of Jini V6 HD without touching the realistic GLB."""
import json
import os
import struct
import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SRC = os.path.join(ROOT, '09_Rigged_Characters', 'Jini', 'JINI_RIGGED_V6_HD.glb')
BACKUP_REAL = os.path.join(os.path.dirname(__file__), 'JINI_RIGGED_V6_HD_REALISTIC.glb')
DST = os.path.join(os.path.dirname(__file__), 'JINI_RIGGED_V6_HD_STYLIZED.glb')


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def stylize_ps2(bgr):
    """Turn photographic skin/cloth noise into smooth, stylized PS2 game-art planes."""
    out = bgr.copy()
    # Multi-pass bilateral filter removes pores, wrinkles, and harsh photo grain while keeping eyes/lips crisp
    for sigma_c, sigma_s in ((24, 9), (20, 7), (16, 5)):
        out = cv2.bilateralFilter(out, 0, sigma_c, sigma_s)

    # Convert to LAB for gentle tone flattening (less photoreal shadow depth) + slight soft cel-band feel
    lab = cv2.cvtColor(out.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]

    # Flatten extreme photo contrast slightly around mid-tone skin
    mean_L = cv2.GaussianBlur(L, (0, 0), 28)
    L_flat = L - 0.30 * (mean_L - np.median(L))

    # Gentle soft quantization (10 painted tonal steps, blended 45% so it still looks smooth & cohesive with Kristin/Sherlyn)
    steps = 10.0
    l_s = np.clip(L_flat / 100.0 * steps, 0.0, steps)
    f = np.floor(l_s)
    l_q = (f + smoothstep(0.20, 0.80, l_s - f)) / steps * 100.0
    lab[..., 0] = np.clip(0.55 * L_flat + 0.45 * l_q, 0.0, 100.0)

    # Smooth color blotches in a/b channels slightly and give a subtle game-art warmth
    lab[..., 1] = cv2.GaussianBlur(lab[..., 1], (0, 0), 3.0) * 1.04
    lab[..., 2] = cv2.GaussianBlur(lab[..., 2], (0, 0), 3.0) * 1.04

    res = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    res = np.clip(res * 255.0, 0, 255).astype(np.uint8)

    # Soft oil-painting-like edge cleanup using subtle unsharp balance on strong features only
    blur = cv2.GaussianBlur(res, (0, 0), 1.4)
    diff = res.astype(np.float32) - blur.astype(np.float32)
    mask_edge = smoothstep(6.0, 22.0, np.abs(diff).mean(axis=-1, keepdims=True))
    res = np.clip(res.astype(np.float32) + 0.28 * diff * mask_edge, 0, 255).astype(np.uint8)
    return res


def main():
    raw = open(SRC, 'rb').read()
    # Keep a permanent copy of the realistic fixed-neck GLB
    if not os.path.exists(BACKUP_REAL):
        open(BACKUP_REAL, 'wb').write(raw)
        print(f'[BACKUP] Saved realistic GLB -> {BACKUP_REAL}')

    magic, ver, _ = struct.unpack_from('<III', raw, 0)
    jlen, jtype = struct.unpack_from('<II', raw, 12)
    J = json.loads(raw[20:20 + jlen].decode('utf-8'))
    blen, btype = struct.unpack_from('<II', raw, 20 + jlen)
    BIN = raw[28 + jlen:28 + jlen + blen]

    iv = J['images'][0]['bufferView']
    v = J['bufferViews'][iv]
    off = v.get('byteOffset', 0)
    tex = cv2.imdecode(np.frombuffer(BIN, np.uint8, v['byteLength'], off), cv2.IMREAD_UNCHANGED)
    print(f'[INFO] Texture: {tex.shape}')

    # Stylize RGB while preserving exact alpha channel (keeps hair cards crisp!)
    stylized = tex.copy()
    stylized[..., :3] = stylize_ps2(tex[..., :3])

    png_bytes = cv2.imencode('.png', stylized)[1].tobytes()

    # Rebuild bufferViews cleanly preserving ALL nodes, bones, animations, UVs, and materials
    new_J = json.loads(json.dumps(J))
    new_BIN = bytearray()
    for i, bv in enumerate(new_J['bufferViews']):
        old_off = bv.get('byteOffset', 0)
        chunk = png_bytes if i == iv else BIN[old_off:old_off + bv['byteLength']]
        while len(new_BIN) % 4:
            new_BIN.append(0)
        bv['byteOffset'] = len(new_BIN)
        bv['byteLength'] = len(chunk)
        new_BIN.extend(chunk)
    while len(new_BIN) % 4:
        new_BIN.append(0)

    new_J['buffers'] = [{'byteLength': len(new_BIN)}]
    jbytes = json.dumps(new_J, separators=(',', ':')).encode('utf-8')
    while len(jbytes) % 4:
        jbytes += b' '

    total = 12 + 8 + len(jbytes) + 8 + len(new_BIN)
    with open(DST, 'wb') as f:
        f.write(struct.pack('<III', magic, ver, total))
        f.write(struct.pack('<II', len(jbytes), jtype))
        f.write(jbytes)
        f.write(struct.pack('<II', len(new_BIN), btype))
        f.write(new_BIN)

    print(f'[OK] Saved stylized GLB -> {DST} ({total // 1024} KB)')


if __name__ == '__main__':
    main()
