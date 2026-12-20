"""prep_lee.py Lee.png out_dir [Lee_front.png] : cut Lee's turnaround sheet (flat grey backdrop 39) into the cast frame (1080 x 1920, chin y 275, soles y 1868,
centre line on x 540). Scaled from chin to soles like Mikell (his spiky hair stands well above the skull).
  Lee_fb.png + mask.png      front view (sheet x 140..440)
  Lee_bk.png + mask_bk.png   back view (sheet x 820..1130), as photographed: the figure's left on the image left
  Lee_face.png + mask_face.png  the face close-up (sheet bottom left), levelled (it is tilted ~9 deg) and laid over the frame so its eyes sit on the
                             front view's eyes: the head is painted from this one, it has ~3x the detail of the full-body view
With Lee_front.png (the full-size front render, alpha cut-out, 1080 x 1920): it replaces the sheet's front view and the close-up; the sheet's back view is darkened to match it.
  It is scaled chin (y 350) to soles (y 1822) with its centre line on x 504, skin tone brought down to the sheet's (Lee_face.png).
Measured on the sheet: front pupils (272,72) (299,72), chin y 118, soles y 757; close-up pupils (279.5,960.3) (355.5,975) (darkest-blob centroids)."""
import sys, cv2, numpy as np
src, out = sys.argv[1], sys.argv[2]
sh = cv2.imread(src); BG = 39.0
S = (1868 - 275) / (757 - 118)
def mask_of(im):
    d = np.abs(cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.2) - BG).max(2)
    v = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    tex = cv2.GaussianBlur(np.abs(v - cv2.GaussianBlur(v, (0, 0), 3)), (0, 0), 2)          # the clothes are textured, the backdrop is flat
    m = ((d > 5.5) | (tex > 1.6)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); m = (lab == k).astype(np.uint8)
    ff = m.copy(); fl = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 2); return np.where(ff == 2, 0, 1).astype(np.uint8)
def place(x0, x1, cx, name, mname):
    im = sh[0:775, x0:x1].copy(); m = mask_of(im)
    M = np.float32([[S, 0, 540 - (cx - x0) * S], [0, S, 275 - 118 * S]])
    fb = cv2.warpAffine(im, M, (1080, 1920), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(m.astype(np.float32), M, (1080, 1920), flags=cv2.INTER_LINEAR)
    cv2.imwrite(out + '/' + name, fb); cv2.imwrite(out + '/' + mname, ((a > .5) * 255).astype(np.uint8))
    ys, xs = np.nonzero(m); print('%s: outline x %d..%d y %d..%d' % (name, xs.min() + x0, xs.max() + x0, ys.min(), ys.max()))
    return m
mf = place(140, 440, 286.0, 'Lee_fb.png', 'mask.png')
# the back view's centre: between the trouser legs just above the shoes, as on the front (286 there)
mb = mask_of(sh[0:775, 820:1130]); r = np.flatnonzero(mb[700]); BX = 820 + (r.min() + r.max()) / 2; r = np.flatnonzero(mf[700]); FX = 140 + (r.min() + r.max()) / 2
print('legs centre front %.1f (eyes 286) back %.1f' % (FX, BX))
place(820, 1130, BX + (286 - FX), 'Lee_bk.png', 'mask_bk.png')
# the face close-up: similarity transform taking its pupils onto the frame's pupils
fe = [((272 - 286) * S + 540, 275 - (118 - 72) * S), ((299 - 286) * S + 540, 275 - (118 - 72) * S)]
ce = [(279.5, 960.3), (355.5, 975.0)]
a = complex(*fe[1]) - complex(*fe[0]); b = complex(*ce[1]) - complex(*ce[0]); k = a / b; t = complex(*fe[0]) - k * complex(*ce[0])
M = np.float32([[k.real, -k.imag, t.real], [k.imag, k.real, t.imag]])
cu = sh[760:1297, 0:600]; M2 = M.copy(); M2[:, 2] += M[:, :2] @ np.float32([0, 760])          # the crop starts at sheet y 760
face = cv2.warpAffine(cu, M2, (1080, 1920), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(39, 39, 39))
cm = (np.abs(cu.astype(np.float32) - BG).max(2) > 6).astype(np.uint8)
fm = cv2.warpAffine(cm.astype(np.float32), M2, (1080, 1920), flags=cv2.INTER_LINEAR)
cv2.imwrite(out + '/Lee_face.png', face); cv2.imwrite(out + '/mask_face.png', ((fm > .5) * 255).astype(np.uint8))
print('close-up -> frame: scale %.4f, rotation %.2f deg' % (abs(k), np.degrees(np.angle(k))))
T = lambda x, y: tuple(np.round(M @ np.float32([x, y, 1]), 1))
for n, p in dict(nose=(306, 1014), mouthL=(270, 1048), mouthR=(328, 1059), chin=(310, 1103)).items(): print(n, T(*p))

if len(sys.argv) > 3:                                                                       # the full-size front render
    fr = cv2.imread(sys.argv[3], -1); al = fr[..., 3].astype(np.float32) / 255; rgb = fr[..., :3].astype(np.float32) * al[..., None] + BG * (1 - al[..., None])
    s2 = (1868 - 275) / (1822 - 350); M = np.float32([[s2, 0, 540 - 504 * s2], [0, s2, 275 - 350 * s2]])
    fb = cv2.warpAffine(rgb.astype(np.uint8), M, (1080, 1920), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(39, 39, 39))
    a = cv2.warpAffine(al, M, (1080, 1920), flags=cv2.INTER_LINEAR); m = ((a > .5) * 255).astype(np.uint8)
    # the render is lit hot (cheeks at ~255): bring its skin to a warm mid tone like the sheet's, the darks stay where they are
    sk = np.median(rgb[280:300, 452:472].reshape(-1, 3), 0); tgt = np.float32([166, 188, 222])          # BGR
    g = tgt / sk; fb = (fb.astype(np.float32) * g).clip(0, 255).astype(np.uint8); print('face render skin', sk.round(1), '-> scale', g.round(2))
    cv2.imwrite(out + '/Lee_face.png', fb); cv2.imwrite(out + '/mask_face.png', m)          # the face and the hair seen from the front
    # the body's front paint too: the backdrop filled with the nearest cloth (the meshes are a little wider than this outline)
    sm = cv2.resize(fb, (270, 480), interpolation=cv2.INTER_AREA); smk = cv2.resize(m, (270, 480), interpolation=cv2.INTER_NEAREST)
    fill = cv2.resize(cv2.inpaint(sm, 255 - smk, 6, cv2.INPAINT_TELEA), (1080, 1920), interpolation=cv2.INTER_LINEAR)
    k = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.5)[..., None]
    body = (fb * k + fill * (1 - k)).astype(np.uint8); cv2.imwrite(out + '/Lee_fb.png', body); cv2.imwrite(out + '/mask.png', m)
    # the back view (sheet) is greyer than the render: bring its cloth to the render's darkness
    bk = cv2.imread(out + '/Lee_bk.png').astype(np.float32); mb_ = cv2.imread(out + '/mask_bk.png', 0) > 0
    reg = lambda msk: (msk & (np.mgrid[0:1920, 0:1080][0] > 400) & (np.mgrid[0:1920, 0:1080][0] < 1750))
    fmed = np.median(fb[reg(m > 0)].reshape(-1, 3), 0); bmed = np.median(bk[reg(mb_)].reshape(-1, 3), 0); kb = np.clip((fmed + 4) / (bmed + 4), .3, 1.2)
    cv2.imwrite(out + '/Lee_bk.png', (bk * kb).clip(0, 255).astype(np.uint8)); print('cloth front', fmed, 'back', bmed, '-> back x', kb.round(2))
    print('front render -> frame: scale %.4f' % s2)
