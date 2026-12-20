"""prep_mikell.py Mikell.png out_dir : put Mikell (white background, front view) in the cast frame: chin y 275, soles y 1868, head centre on x 540.
Scaled from the chin, not the top of the outline: his curly hair stands ~5 cm above the skull, and the rig wants the head where the rest of the cast has it.
writes Mikell_fb.png (figure on white) and mask.png"""
import sys, cv2, numpy as np
src, out = sys.argv[1], sys.argv[2]
im = cv2.imread(src); m = ((255 - im.astype(int)).max(2) > 14).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(m); keep = [i for i in range(1, n) if st[i, 4] > 400]; m = np.isin(lab, keep).astype(np.uint8)
ff = m.copy(); fl = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 2); m = np.where(ff == 2, 0, 1).astype(np.uint8)
ys, xs = np.nonzero(m); top, bot = ys.min(), ys.max()
hd = np.nonzero(m[top + 5:top + 40])[1]; BODYX = (hd.min() + hd.max()) / 2
CHIN_SRC = 328                                                                    # chin in the source image (measured)
S = (1868 - 275) / (bot - CHIN_SRC); tx = 540 - BODYX * S; ty = 1868 - bot * S
M = np.float32([[S, 0, tx], [0, S, ty]])
fb = cv2.warpAffine(im, M, (1080, 1920), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
a = cv2.GaussianBlur(cv2.warpAffine(m.astype(np.float32), M, (1080, 1920), flags=cv2.INTER_LINEAR), (0, 0), .8)[..., None]
fb = (fb * a + 255 * (1 - a)).astype(np.uint8); cv2.imwrite(out + '/Mikell_fb.png', fb); cv2.imwrite(out + '/mask.png', ((a[..., 0] > .5) * 255).astype(np.uint8))
print('scale %.4f top %d bot %d centre x %.1f' % (S, top, bot, BODYX))
