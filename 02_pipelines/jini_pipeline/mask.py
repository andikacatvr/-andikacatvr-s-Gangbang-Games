"""mask.py ref.png mask.png : silhouettes of the three full-body views (upper 945 rows) on the dark studio background"""
import cv2, sys, numpy as np
im = cv2.imread(sys.argv[1]); W = im.shape[1]; f = im.astype(np.float32)
bg = np.median(np.concatenate([f[:, :30], f[:, -30:]], 1), 1)[:, None]; bg = cv2.GaussianBlur(np.repeat(bg, W, 1), (0, 0), 15)
lab = lambda a: cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
d = np.linalg.norm((lab(cv2.GaussianBlur(f, (0, 0), .7)) - lab(bg)) * [1, 2, 2], axis=2)[:945]
g = np.full(d.shape, cv2.GC_PR_BGD, np.uint8); g[d > 9] = cv2.GC_PR_FGD; g[cv2.erode((d > 16).astype(np.uint8), np.ones((3, 3))) > 0] = cv2.GC_FGD
g[cv2.dilate((d > 9).astype(np.uint8), np.ones((15, 15))) == 0] = cv2.GC_BGD
cv2.grabCut(im[:945], g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
m = ((g == 1) | (g == 3)).astype(np.uint8); n, l, st, _ = cv2.connectedComponentsWithStats(m); M = np.zeros(im.shape[:2], np.uint8)
for i in np.argsort(-st[1:, 4])[:3] + 1: M[:945][l == i] = 255
cv2.imwrite(sys.argv[2], M)
