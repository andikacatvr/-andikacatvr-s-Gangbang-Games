"""prep_ellu.py Ellu.png out_dir : cut Ellu out of the flat dark-grey backdrop (~45,45,45) and place her in the cast frame
(1080 x 1920, crown y 44, soles y 1868, figure bbox centre on x 540). Only a front view exists.
writes Ellu_fb.png (figure on its own colours, backdrop replaced by white) + mask.png"""
import sys, cv2, numpy as np
src, out = sys.argv[1], sys.argv[2]
im = cv2.imread(src); bg = np.median(np.r_[im[:20].reshape(-1, 3), im[-20:].reshape(-1, 3)], 0)
d = np.abs(cv2.GaussianBlur(im.astype(np.float32), (0, 0), .8) - bg).max(2)
m = (d > 12).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
n, lab, st, _ = cv2.connectedComponentsWithStats(m); m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
ff = m.copy(); h, w = m.shape; fl = np.zeros((h + 2, w + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 2); m = np.where(ff == 2, 0, 1).astype(np.uint8)
ys, xs = np.nonzero(m); top, bot = ys.min(), ys.max(); cx = (xs.min() + xs.max()) / 2
S = (1868 - 44) / (bot - top); tx = 540 - cx * S; ty = 44 - top * S
M = np.float32([[S, 0, tx], [0, S, ty]])
fb = cv2.warpAffine(im, M, (1080, 1920), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
a = cv2.GaussianBlur(cv2.warpAffine(m.astype(np.float32), M, (1080, 1920), flags=cv2.INTER_LINEAR), (0, 0), .8)[..., None]
cv2.imwrite(out + '/Ellu_fb.png', (fb * a + 255 * (1 - a)).astype(np.uint8)); cv2.imwrite(out + '/mask.png', ((a[..., 0] > .5) * 255).astype(np.uint8))
print('scale %.4f top %d bot %d centre x %.1f' % (S, top, bot, cx))
