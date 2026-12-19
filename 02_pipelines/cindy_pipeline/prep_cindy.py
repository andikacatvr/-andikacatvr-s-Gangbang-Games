"""prep_cindy.py Cindy.png out_dir : cut Cindy out of the flat dark-grey background and place her in the pipeline's 1080x1920 frame
(same scale as the cast: crown y 44, soles y 1868, eye midpoint on x 572.5). No vertical remap: the build works in Cindy's own proportions.
writes Cindy_fb.png (white background), Cindy_fb_face.png (close-up frame, CU_S .61), mask.png"""
import sys, os, cv2, numpy as np
EYE = (258.5, 161.5)
if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]; NAME = sys.argv[3] if len(sys.argv) > 3 else 'Cindy'
    if len(sys.argv) > 4: EYE = (float(sys.argv[4]), EYE[1])      # back view: the body's centre line instead of the eyes
    im = cv2.imread(src); H0, W0 = im.shape[:2]; f = im.astype(np.float32)          # GrabCut seeded by colour difference (Ruth's mask.py): the brown top and black hair are close to the dark grey studio
    bg = cv2.GaussianBlur(np.repeat(((f[:, :40].mean(1) + f[:, -40:].mean(1)) / 2)[:, None], W0, 1), (0, 0), 15)
    lab = lambda a: cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    d = np.linalg.norm((lab(cv2.GaussianBlur(im, (0, 0), 1).astype(np.float32)) - lab(bg)) * [1, 2, 2], axis=2)
    g = np.full((H0, W0), cv2.GC_PR_BGD, np.uint8); g[d > 7] = cv2.GC_PR_FGD; g[cv2.erode((d > 16).astype(np.uint8), np.ones((3, 3))) > 0] = cv2.GC_FGD
    far = cv2.dilate((d > 7).astype(np.uint8), np.ones((25, 25))) == 0; g[far] = cv2.GC_BGD
    cv2.grabCut(im, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    m = ((g == 1) | (g == 3)).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    ff = m.copy(); h, w = m.shape; fl = np.zeros((h + 2, w + 2), np.uint8); cv2.floodFill(ff, fl, (0, 0), 2); m = np.where(ff == 2, 0, 1).astype(np.uint8)
    ys, xs = np.nonzero(m); top, bot = ys.min(), ys.max()
    S = (1868 - 44) / (bot - top); tx = 572.5 - EYE[0] * S; ty = 44 - top * S
    if os.environ.get('S0'): S = float(os.environ['S0']); tx = 572.5 - EYE[0] * S; ty = 1868 - bot * S       # back view: the front's scale, standing on the same floor
    def remap(Wd, Hd, fx, fy):
        yy, xx = np.mgrid[0:Hd, 0:Wd].astype(np.float32); bx, by = fx(xx), fy(yy)
        return ((bx - tx) / S).astype(np.float32), ((by - ty) / S).astype(np.float32)
    mx, my = remap(1080, 1920, lambda x: x, lambda y: y)
    fb = cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    a = cv2.GaussianBlur(cv2.remap(m.astype(np.float32), mx, my, cv2.INTER_LINEAR), (0, 0), .8)[..., None]
    cv2.imwrite(out + '/' + NAME + '_fb.png', (fb * a + 255 * (1 - a)).astype(np.uint8)); cv2.imwrite(out + '/' + ('mask.png' if NAME == 'Cindy' else NAME + '_mask.png'), ((a[..., 0] > .5) * 255).astype(np.uint8))
    CU_S, CU_O, CU_T = .61, (308.0, 237.0), (572.0, 173.0)
    mx, my = remap(507, 657, lambda u: (u - CU_O[0]) * CU_S + CU_T[0], lambda v: (v - CU_O[1]) * CU_S + CU_T[1])
    cv2.imwrite(out + '/' + NAME + '_fb_face.png', cv2.remap(im, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE))
    print('scale', S, 'top', top, 'bot', bot)
