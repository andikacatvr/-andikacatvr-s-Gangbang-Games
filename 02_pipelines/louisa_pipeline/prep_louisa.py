"""prep_louisa.py Louisa.png out_dir : put Louisa (white background, 1080x1920) in the cast frame: crown y 44, soles y 1868, body centre on x 572.5.
Her head is rolled ~19 deg (eyes 500,165 / 557,145 in the source), so a second image is written with the head turned upright about the eye midpoint
(Louisa_fb_face.png, same frame; the eye midpoint lands on x 572.5): the head paint samples the face there, everything else uses Louisa_fb.png.
writes Louisa_fb.png, mask.png, Louisa_fb_face.png"""
import sys, cv2, numpy as np
src, out = sys.argv[1], sys.argv[2]
im = cv2.imread(src); m = ((255 - im.astype(int)).max(2) > 12).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(m); keep = [i for i in range(1, n) if st[i, 4] > 400]; m = np.isin(lab, keep).astype(np.uint8)
ff = m.copy(); fl = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 2); m = np.where(ff == 2, 0, 1).astype(np.uint8)
ys, xs = np.nonzero(m); top, bot = ys.min(), ys.max()
S = (1868 - 44) / (bot - top); BODYX = 563.0; tx = 572.5 - BODYX * S; ty = 44 - top * S
M = np.float32([[S, 0, tx], [0, S, ty]])
fb = cv2.warpAffine(im, M, (1080, 1920), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
a = cv2.GaussianBlur(cv2.warpAffine(m.astype(np.float32), M, (1080, 1920), flags=cv2.INTER_LINEAR), (0, 0), .8)[..., None]
fb = (fb * a + 255 * (1 - a)).astype(np.uint8); cv2.imwrite(out + '/Louisa_fb.png', fb); cv2.imwrite(out + '/mask.png', ((a[..., 0] > .5) * 255).astype(np.uint8))
eL, eR = np.float32([500, 165]), np.float32([557, 145]); E = (eL + eR) / 2 * S + np.float32([tx, ty]); ang = np.degrees(np.arctan2(eR[1] - eL[1], eR[0] - eL[0]))
R = cv2.getRotationMatrix2D((float(E[0]), float(E[1])), float(ang), 1.0); R[0, 2] += 572.5 - E[0]
cv2.imwrite(out + '/Louisa_fb_face.png', cv2.warpAffine(fb, R, (1080, 1920), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
print('scale %.4f top %d bot %d  eye mid in frame %.1f %.1f  roll %.1f deg' % (S, top, bot, E[0], E[1], ang))
