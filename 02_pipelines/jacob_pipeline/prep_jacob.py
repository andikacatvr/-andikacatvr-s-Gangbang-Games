"""prep_jacob.py Jacob.png out_dir : cut Jacob out of the flat dark-grey backdrop (~45,45,45) and put him in the cast frame
(1080 x 1920, chin y 270, soles y 1868, face centre on x 540). Only a front view exists (A-pose).
His head is a little small for the cast (eyes ~94 px over the chin after scaling, the cast has ~100): it is enlarged HK times about the
chin, fading back to 1 down the neck, as in prep_steve.py.
writes Jacob_fb.png (figure on its own colours, backdrop replaced by white) + mask.png"""
import sys, cv2, numpy as np
src, out = sys.argv[1], sys.argv[2]
HK = 1.07
CHIN_T = 270
im = cv2.imread(src); bg = np.median(np.r_[im[:20].reshape(-1, 3), im[-20:].reshape(-1, 3)], 0)
d = np.abs(cv2.GaussianBlur(im.astype(np.float32), (0, 0), .8) - bg).max(2)
m = (d > 12).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
n, lab, st, _ = cv2.connectedComponentsWithStats(m); m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
ff = m.copy(); h, w = m.shape; fl = np.zeros((h + 2, w + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 2); m = np.where(ff == 2, 0, 1).astype(np.uint8)
ys, xs = np.nonzero(m); top, bot = ys.min(), ys.max()
FACEX = 599.0                                                                     # between the pupils (577 / 621) in the source
CHIN_SRC = 167                                                                    # chin in the source image (measured)
S = (1868 - CHIN_T) / (bot - CHIN_SRC); tx = 540 - FACEX * S; ty = 1868 - bot * S
yy, xx = np.mgrid[0:1920, 0:1080].astype(np.float32)
k = np.clip((CHIN_T + 40 - yy) / 40, 0, 1); k = k * k * (3 - 2 * k)                # 1 above the chin, 0 from 40 px below it
g = 1 + (HK - 1) * k
xu = 540 + (xx - 540) / g; yu = CHIN_T + (yy - CHIN_T) / g
mx = ((xu - tx) / S).astype(np.float32); my = ((yu - ty) / S).astype(np.float32)
fb = cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
a = cv2.GaussianBlur(cv2.remap(m.astype(np.float32), mx, my, cv2.INTER_LINEAR), (0, 0), .8)[..., None]
cv2.imwrite(out + '/Jacob_fb.png', (fb * a + 255 * (1 - a)).astype(np.uint8)); cv2.imwrite(out + '/mask.png', ((a[..., 0] > .5) * 255).astype(np.uint8))
ys2 = np.nonzero(a[..., 0] > .5)[0]
print('scale %.4f top %d bot %d -> frame top %d' % (S, top, bot, ys2.min()))
