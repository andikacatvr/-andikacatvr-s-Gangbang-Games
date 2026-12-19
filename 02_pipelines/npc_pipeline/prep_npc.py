"""prep_npc.py src.png out_dir NAME : cut the dark hooded figure out of the flat grey studio and place it in the pipeline's 1080x1920 frame
(crown y 44, soles y 1868, same scale as the cast; the frame is 1400 wide with the hood centre on x 700 because the arms are spread wide). writes NAME_fb.png (white bg) + NAME_mask.png"""
import sys, cv2, numpy as np
src, out, name = sys.argv[1:4]
im = cv2.imread(src); f = im.astype(np.float32); lum = f.mean(2)
m = (lum < float(__import__('os').environ.get('THR', 70))).astype(np.uint8)          # figure is near-black, studio ~124, the floor shadow between the legs ~80-110
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(m); m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
ff = m.copy(); h, w = m.shape; fl = np.zeros((h + 2, w + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 2); m = np.where(ff == 2, 0, 1).astype(np.uint8)
ys, xs = np.nonzero(m); top, bot = ys.min(), ys.max(); r = np.flatnonzero(m[top + 25]); cx = (r.min() + r.max()) / 2
S = (1868 - 44) / (bot - top); tx = 700 - cx * S; ty = 44 - top * S
yy, xx = np.mgrid[0:1920, 0:1400].astype(np.float32); mx, my = ((xx - tx) / S).astype(np.float32), ((yy - ty) / S).astype(np.float32)
fb = cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderValue=(255, 255, 255)); a = cv2.GaussianBlur(cv2.remap(m.astype(np.float32), mx, my, cv2.INTER_LINEAR), (0, 0), .8)[..., None]
cv2.imwrite(f'{out}/{name}_fb.png', (fb * a + 255 * (1 - a)).astype(np.uint8)); cv2.imwrite(f'{out}/{name}_mask.png', ((a[..., 0] > .5) * 255).astype(np.uint8))
print(name, 'scale', round(S, 4), 'top', top, 'bot', bot, 'cx', cx)
