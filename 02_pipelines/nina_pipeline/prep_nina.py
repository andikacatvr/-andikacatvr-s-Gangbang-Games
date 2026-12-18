"""prep_nina.py Nina.png out_dir : cut Nina out of the flat grey background and place her in the pipeline's 1080x1920 frame.
1) similarity: same scale as the cast (crown y 44, soles y 1868, eye midpoint on x 572.5)
2) a piecewise vertical remap (VMAP) onto the build's layout (chin, jacket hem, cuffs, crotch, pants hem of the old frame),
   so the build's tables apply; build_nina.py maps every vertex back with the inverse, so the model keeps Nina's own proportions.
writes Nina_fb.png (white background), Nina_fb_face.png (2x close-up frame), mask.png"""
import sys, cv2, numpy as np
VMAP = [(0, 0), (44, 44), (173, 173), (279, 286), (760, 767), (858, 878), (1029, 1068), (1768, 1785), (1868, 1868), (1920, 1920)]   # Nina frame -> build frame
if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]
    im = cv2.imread(src); bg = np.median(np.r_[im[:20].reshape(-1, 3), im[-20:].reshape(-1, 3)], 0)
    m = (np.abs(im.astype(int) - bg).max(2) > 5).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    ff = m.copy(); h, w = m.shape; fl = np.zeros((h + 2, w + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 2); m = np.where(ff == 2, 0, 1).astype(np.uint8)
    ys, xs = np.nonzero(m); top, bot = ys.min(), ys.max()
    S = (1868 - 44) / (bot - top); EYE = (508.3, 132.2); tx = 572.5 - EYE[0] * S; ty = 44 - top * S
    inv = lambda yb: np.interp(yb, [b for a, b in VMAP], [a for a, b in VMAP])
    def remap(Wd, Hd, fx, fy):                                   # fx, fy: destination pixel -> build-frame pixel
        yy, xx = np.mgrid[0:Hd, 0:Wd].astype(np.float32); bx, by = fx(xx), fy(yy)
        return ((bx - tx) / S).astype(np.float32), ((inv(by) - ty) / S).astype(np.float32)
    mx, my = remap(1080, 1920, lambda x: x, lambda y: y)
    fb = cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    a = cv2.GaussianBlur(cv2.remap(m.astype(np.float32), mx, my, cv2.INTER_LINEAR), (0, 0), .8)[..., None]
    cv2.imwrite(out + '/Nina_fb.png', (fb * a + 255 * (1 - a)).astype(np.uint8)); cv2.imwrite(out + '/mask.png', ((a[..., 0] > .5) * 255).astype(np.uint8))
    CU_S, CU_O, CU_T = .61, (308.0, 237.0), (572.0, 173.0)
    mx, my = remap(507, 657, lambda u: (u - CU_O[0]) * CU_S + CU_T[0], lambda v: (v - CU_O[1]) * CU_S + CU_T[1])
    cv2.imwrite(out + '/Nina_fb_face.png', cv2.remap(im, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE))
    print('scale', S)
