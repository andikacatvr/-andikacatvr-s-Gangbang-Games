"""prep_steve.py Steve.png out_dir : put Steve (white background, front view) in the cast frame: chin y 275, soles y 1868, head centre on x 540.
The source is a fashion figure (head ~1/8.7 of his height): the head is enlarged HK times about the chin, fading back to 1 down the neck,
so the face is the size the shared head geometry and the rig expect (eyes ~100 px above the chin, like the rest of the cast).
writes Steve_fb.png (figure on white) and mask.png"""
import sys, cv2, numpy as np
src, out = sys.argv[1], sys.argv[2]
HK = 1.22
im = cv2.imread(src); m = ((255 - im.astype(int)).max(2) > 14).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(m); keep = [i for i in range(1, n) if st[i, 4] > 400]; m = np.isin(lab, keep).astype(np.uint8)
ff = m.copy(); fl = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 2); m = np.where(ff == 2, 0, 1).astype(np.uint8)
ys, xs = np.nonzero(m); top, bot = ys.min(), ys.max()
FACEX = 528.5                                                                     # between the pupils (503 / 553) in the source
CHIN_SRC = 286                                                                    # chin in the source image (measured)
S = (1868 - 275) / (bot - CHIN_SRC); tx = 540 - FACEX * S; ty = 1868 - bot * S
yy, xx = np.mgrid[0:1920, 0:1080].astype(np.float32)
# target -> source: undo the head enlargement (about the chin at (540, 275)), then the global scale
k = np.clip((275 + 40 - yy) / 40, 0, 1); k = k * k * (3 - 2 * k)                   # 1 above the chin, 0 from 40 px below it
g = 1 + (HK - 1) * k
xu = 540 + (xx - 540) / g; yu = 275 + (yy - 275) / g
mx = ((xu - tx) / S).astype(np.float32); my = ((yu - ty) / S).astype(np.float32)
fb = cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderValue=(255, 255, 255))
a = cv2.GaussianBlur(cv2.remap(m.astype(np.float32), mx, my, cv2.INTER_LINEAR), (0, 0), .8)[..., None]
fb = (fb * a + 255 * (1 - a)).astype(np.uint8); cv2.imwrite(out + '/Steve_fb.png', fb); cv2.imwrite(out + '/mask.png', ((a[..., 0] > .5) * 255).astype(np.uint8))
print('scale %.4f top %d bot %d' % (S, top, bot))
