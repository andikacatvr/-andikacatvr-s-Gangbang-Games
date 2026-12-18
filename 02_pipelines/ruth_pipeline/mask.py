"""mask.py ref.png mask.png : silhouette of the character on the dark grey studio background (GrabCut seeded by colour difference)"""
import cv2, sys, numpy as np
im = cv2.imread(sys.argv[1]); H, W = im.shape[:2]; f = im.astype(np.float32)
bg = cv2.GaussianBlur(np.repeat(((f[:, :40].mean(1) + f[:, -40:].mean(1)) / 2)[:, None], W, 1), (0, 0), 15)
lab = lambda a: cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
d = np.linalg.norm((lab(cv2.GaussianBlur(im, (0, 0), 1).astype(np.float32)) - lab(bg)) * [1, 2, 2], axis=2)
g = np.full((H, W), cv2.GC_PR_BGD, np.uint8); g[d > 9] = cv2.GC_PR_FGD; g[cv2.erode((d > 18).astype(np.uint8), np.ones((3, 3))) > 0] = cv2.GC_FGD
far = cv2.dilate((d > 9).astype(np.uint8), np.ones((25, 25))) == 0; g[far] = cv2.GC_BGD
cv2.grabCut(im, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
m = ((g == 1) | (g == 3)).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
n, l, st, _ = cv2.connectedComponentsWithStats(m); m = (l == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
cv2.imwrite(sys.argv[2], m * 255)
