"""prep_lucius.py Lucius.png out_dir : cut the front and back views out of Lucius's turnaround sheet (dark grey backdrop) and put each in the cast
frame (1080 x 1920, crown y 44, soles y 1868, crown centre on x 540). Also cuts the front face close-up (bottom left panel).
The clothes are as dark as the backdrop, so the mask is rough: build_lucius.py takes the shapes from measured tables and uses the photos as paint;
the frames keep their own backdrop (texels sampled just outside the outline stay dark, like the clothes).
writes Lucius_fb.png + mask.png (front), Lucius_bk.png + mask_bk.png (back, as photographed: the figure's left on the image left), Lucius_face.png"""
import sys, cv2, numpy as np
src, out = sys.argv[1], sys.argv[2]
sheet = cv2.imread(src)
def cut(x0, x1, name, mname):
    im = sheet[0:1000, x0:x1].copy()
    bg = np.median(np.r_[im[:, :20].reshape(-1, 3), im[:, -20:].reshape(-1, 3)], 0).astype(np.float32)
    d = np.abs(cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.2) - bg).max(2)
    v = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    tex = np.abs(v - cv2.GaussianBlur(v, (0, 0), 3))                              # the clothes are textured, the backdrop is smooth
    m = ((d > 6.5) | (cv2.GaussianBlur(tex, (0, 0), 2) > 2.2)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); m = (lab == k).astype(np.uint8)
    ff = m.copy(); fl = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 2); m = np.where(ff == 2, 0, 1).astype(np.uint8)
    ys, xs = np.nonzero(m); top, bot = ys.min(), ys.max()
    head = np.nonzero(m[top + 5:top + 60])[1]; BODYX = (head.min() + head.max()) / 2       # bald crown centre = body centre
    S = (1868 - 44) / (bot - top); tx = 540 - BODYX * S; ty = 44 - top * S
    M = np.float32([[S, 0, tx], [0, S, ty]])
    fb = cv2.warpAffine(im, M, (1080, 1920), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(m.astype(np.float32), M, (1080, 1920), flags=cv2.INTER_LINEAR)
    cv2.imwrite(out + '/' + name, fb); cv2.imwrite(out + '/' + mname, ((a > .5) * 255).astype(np.uint8))
    print('%s scale %.4f top %d bot %d centre x %.1f' % (name, S, top, bot, x0 + BODYX))
cut(0, 430, 'Lucius_fb.png', 'mask.png')
cut(700, 1086, 'Lucius_bk.png', 'mask_bk.png')
cv2.imwrite(out + '/Lucius_face.png', sheet[985:1448, 0:365])
